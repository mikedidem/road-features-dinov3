"""LoRA (Low-Rank Adaptation) for the DINOv3 backbone.

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022.

A frozen linear layer W (out x in) gets a trainable low-rank update:

    y = W x + b + (alpha / r) * B A dropout(x),   A: r x in,  B: out x r

Initialization follows the reference implementations, Microsoft's loralib
(`loralib/layers.py`, class `Linear`) and Hugging Face PEFT
(`peft/tuners/lora/layer.py`, `reset_lora_parameters`): A gets nn.Linear's default
Kaiming-uniform init (a = sqrt(5)) and B starts at zero, so B A = 0 and the adapted
model starts exactly equal to the pretrained one. Scaling is alpha / r, as in both.

Wrapping (instead of subclassing nn.Linear as loralib does) keeps the original layer
untouched, so DINOv3's `LinearKMaskedBias` (the qkv layer, which masks the key bias
in its own forward) keeps working: the update is simply added to its output.

After training, `merge_lora` folds B A into W and removes the wrappers. The merged
model has the original architecture and parameter names, and runs at exactly the
cost of the frozen model.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f'LoRA rank must be positive, got {rank}')
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.rank = rank
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Stored in the state dict, so a checkpoint can be reloaded without knowing alpha.
        self.register_buffer('lora_scaling', torch.tensor(float(alpha) / rank))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    # The host model may read these from the layer it calls (DINOv3's attention reads
    # `self.qkv.in_features`; its init code reads `.weight` and `.bias`): pass them through.
    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.lora_scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return self.base(x) + update * self.lora_scaling.to(update.dtype)

    def extra_repr(self) -> str:
        return f'rank={self.rank}, scaling={self.lora_scaling.item():g}'


def _targets(model: nn.Module, targets):
    """Linear layers whose qualified name ends with one of `targets` (e.g. 'attn.qkv')."""
    return [
        (name, module) for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and not isinstance(module, LoRALinear)
        and any(name == t or name.endswith('.' + t) for t in targets)
    ]


def _set_module(model: nn.Module, name: str, module: nn.Module) -> None:
    parent_name, _, child = name.rpartition('.')
    setattr(model.get_submodule(parent_name) if parent_name else model, child, module)


def apply_lora(model: nn.Module, targets, rank: int, alpha: float, dropout: float = 0.0):
    """Wrap every matching nn.Linear in `model` with LoRALinear. Returns the wrapped names."""
    found = _targets(model, targets)
    if not found:
        raise ValueError(f'No nn.Linear layers match LoRA targets {targets}')
    for name, module in found:
        _set_module(model, name, LoRALinear(module, rank, alpha, dropout))
    return [name for name, _ in found]


def lora_parameters(model: nn.Module):
    return [p for n, p in model.named_parameters() if n.endswith('lora_A') or n.endswith('lora_B')]


def lora_state_dict(model: nn.Module):
    """Only the adapter tensors (A, B and scaling): what a LoRA specialist adds to the backbone."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if '.lora_' in k}


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fold W <- W + (alpha / r) B A into each wrapped layer and unwrap it. Returns the count."""
    wrapped = [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for name, module in wrapped:
        module.base.weight += module.delta_weight().to(module.base.weight.dtype)
        _set_module(model, name, module.base)
    return len(wrapped)


def load_state_dict_merged(model: nn.Module, state_dict, strict: bool = True):
    """Load a checkpoint saved with or without LoRA wrappers into a plain model.

    If the checkpoint has LoRA tensors, the matching layers are wrapped with the saved
    rank, the weights are loaded, and the adapters are merged, so the result is always
    a plain model with the original architecture.
    """
    suffix = '.lora_A'
    lora_layers = {k[: -len(suffix)]: v.shape[0] for k, v in state_dict.items() if k.endswith(suffix)}
    for name, rank in lora_layers.items():
        base = model.get_submodule(name)
        _set_module(model, name, LoRALinear(base, rank, alpha=rank))  # scaling comes from the checkpoint
    result = model.load_state_dict(state_dict, strict=strict)
    merge_lora(model)
    return len(lora_layers), result


if __name__ == '__main__':
    # Self-check against the reference behaviour, on a stand-in with DINOv3's layer names.
    torch.manual_seed(0)

    class KMaskedQKV(nn.Linear):  # mimics DINOv3's LinearKMaskedBias: custom forward
        def forward(self, x):
            bias = self.bias.clone()
            bias[self.out_features // 3: 2 * self.out_features // 3] = 0
            return nn.functional.linear(x, self.weight, bias)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = KMaskedQKV(8, 24)
            self.proj = nn.Linear(8, 8)

        def forward(self, x):
            C = self.qkv.in_features  # DINOv3's compute_attention reads this from the wrapped layer
            assert self.qkv.weight.shape == (3 * C, C) and self.qkv.bias is not None
            return self.proj(self.qkv(x)[..., :C])

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Module() for _ in range(2)])
            for block in self.blocks:
                block.attn = Attn()

        def forward(self, x):
            for block in self.blocks:
                x = x + block.attn(x)
            return x

    net, x = Net(), torch.randn(4, 5, 8)
    reference = net(x).detach()
    for param in net.parameters():  # the backbone is frozen before LoRA is added, as in training
        param.requires_grad = False
    names = apply_lora(net, ['attn.qkv'], rank=4, alpha=8, dropout=0.1)
    assert names == ['blocks.0.attn.qkv', 'blocks.1.attn.qkv'], names
    net.eval()
    assert torch.allclose(net(x), reference), 'B = 0 at init: output must equal the pretrained model'
    trainable = [n for n, p in net.named_parameters() if p.requires_grad]
    assert trainable == [f'blocks.{i}.attn.qkv.lora_{m}' for i in (0, 1) for m in 'AB'], trainable
    assert net.blocks[0].attn.qkv.lora_scaling.item() == 2.0

    # Train a little so B != 0, then check merge equivalence (dropout off in eval mode).
    optimizer = torch.optim.SGD(lora_parameters(net), lr=0.1)
    for _ in range(5):
        optimizer.zero_grad()
        net.train()
        net(x).pow(2).mean().backward()
        optimizer.step()
    net.eval()
    adapted = net(x).detach()
    assert not torch.allclose(adapted, reference), 'training should change the output'
    saved = {k: v.clone() for k, v in net.state_dict().items()}
    assert merge_lora(net) == 2
    assert not any(isinstance(m, LoRALinear) for m in net.modules())
    assert isinstance(net.blocks[0].attn.qkv, KMaskedQKV), 'merge must restore the original layer type'
    assert torch.allclose(net(x), adapted, atol=1e-6), 'merged model must match the adapted model'

    # Reload a LoRA checkpoint into a fresh plain model.
    fresh = Net()
    count, _ = load_state_dict_merged(fresh, saved)
    fresh.eval()
    assert count == 2 and torch.allclose(fresh(x), adapted, atol=1e-6)
    assert set(fresh.state_dict()) == set(Net().state_dict())
    print('LoRA self-check passed: identity at init, only A/B trainable, merge and reload exact.')
