import torch
import torch.nn as nn

model_feature_layers = {
    'dinov3_vits16': [3, 5, 7, 11],
    'dinov3_vits16plus': [3, 5, 7, 11],
    'dinov3_vitb16': [3, 5, 7, 11],
    'dinov3_vitl16': [7, 11, 15, 23],
    'dinov3_vith16plus': [9, 13, 18, 26],
    'dinov3_vit7b16': [11, 16, 21, 31]
}


def load_model(weights: str=None, model_name: str=None, repo_dir: str=None):
    if weights is not None:
        print('Loading pretrained backbone weights from: ', weights)
        model = torch.hub.load(
            repo_dir, 
            model_name, 
            source='local', 
            weights=weights
        )
    else:
        print('No pretrained weights path given. Loading with random weights.')
        model = torch.hub.load(
            repo_dir, 
            model_name, 
            source='local'
        )
    
    return model

class SimpleDecoder(nn.Module):
    def __init__(self, in_channels, nc=1):
        super().__init__()
        self.decode = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, nc, kernel_size=1)
        )

    def forward(self, x, image=None):
        return self.decode(x)


def conv_gn_relu(in_channels, out_channels, stride=1):
    # GroupNorm instead of BatchNorm: no running statistics, so two trained
    # decoders can later be merged by plain weight averaging.
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )


class DetailDecoder(nn.Module):
    """Predicts at 1/4 input resolution instead of 1/16.

    Two paths, fused at 1/4 resolution:
    - semantic path: ViT patch features (1/16) -> conv -> upsample x2 -> conv -> upsample x2 -> conv
    - detail path: a small conv stem on the RGB image (stride 4) that keeps edges the 16 px
      patches lose. This follows the spatial-prior idea of ViT-Adapter and the progressive
      upsampling of DPT-style heads, kept small and BatchNorm-free.
    """
    def __init__(self, in_channels, nc=1, mid_channels=256, detail_channels=64):
        super().__init__()
        self.semantic_in = conv_gn_relu(in_channels, mid_channels)       # 1/16
        self.semantic_up1 = conv_gn_relu(mid_channels, 128)               # 1/8
        self.semantic_up2 = conv_gn_relu(128, detail_channels)            # 1/4
        self.detail = nn.Sequential(
            conv_gn_relu(3, 32, stride=2),                                # 1/2
            conv_gn_relu(32, detail_channels, stride=2),                  # 1/4
            conv_gn_relu(detail_channels, detail_channels),
        )
        self.fuse = conv_gn_relu(2 * detail_channels, detail_channels)
        self.classifier = nn.Conv2d(detail_channels, nc, kernel_size=1)

    def forward(self, x, image=None):
        if image is None:
            raise ValueError('DetailDecoder needs the input image for its detail path.')
        detail = self.detail(image)
        quarter = detail.shape[-2:]
        eighth = ((quarter[0] + 1) // 2, (quarter[1] + 1) // 2)

        x = self.semantic_in(x)
        x = nn.functional.interpolate(x, size=eighth, mode='bilinear', align_corners=False)
        x = self.semantic_up1(x)
        x = nn.functional.interpolate(x, size=quarter, mode='bilinear', align_corners=False)
        x = self.semantic_up2(x)
        return self.classifier(self.fuse(torch.cat([x, detail], dim=1)))


DECODERS = {'simple': SimpleDecoder, 'detail': DetailDecoder}

class Dinov3Segmentation(nn.Module):
    def __init__(
        self, 
        fine_tune: bool=False, 
        num_classes: int=2,
        weights: str=None,
        model_name: str=None,
        repo_dir: str=None,
        feature_extractor: str='last', # OR 'multi'
        decoder: str='simple', # OR 'detail'
    ):
        super(Dinov3Segmentation, self).__init__()

        self.model_name = model_name

        self.backbone_model = load_model(
            weights=weights, model_name=model_name, repo_dir=repo_dir
        )
        self.num_classes = num_classes

        if fine_tune:
            for name, param in self.backbone_model.named_parameters():
                param.requires_grad = True
        else:
            for name, param in self.backbone_model.named_parameters():
                param.requires_grad = False

        self.feature_extractor_layers = 1 if feature_extractor == 'last' else model_feature_layers[self.model_name]
        decode_head_in_channels = self.backbone_model.norm.normalized_shape[0] if feature_extractor == 'last' else self.backbone_model.norm.normalized_shape[0] * 4

        if decoder not in DECODERS:
            raise ValueError(f'Unknown decoder {decoder!r}; choose from {sorted(DECODERS)}')
        self.decode_head = DECODERS[decoder](
            in_channels=decode_head_in_channels,
            nc=self.num_classes
        )

    def forward(self, x):
        # Backbone forward pass
        features = self.backbone_model.get_intermediate_layers(
            x, 
            n=self.feature_extractor_layers, 
            reshape=True, 
            return_class_token=False, 
            norm=True
        )

        # for i, feat in enumerate(features):
        #     print(f"Feature {i}: {feat.shape}")
            
        concatednated_features = torch.cat(features, dim=1)

        # print('Final feature shape: ', concatednated_features.shape)
        # exit(0)

        # Decoder forward pass
        classifier_out = self.decode_head(concatednated_features, image=x)
        return classifier_out
    
if __name__ == '__main__':
    import os
    from pathlib import Path

    import yaml

    from src.utils.common import get_dinov3_paths

    project = Path(__file__).resolve().parents[2]
    os.environ.setdefault('DINOv3_REPO', str(project / 'dinov3'))
    os.environ.setdefault('DINOv3_WEIGHTS', str(project / 'weights'))
    repo_dir, weights_dir = get_dinov3_paths()
    checkpoint = Path(weights_dir) / 'dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'DINOv3 checkpoint not found: {checkpoint}')

    config_path = project / 'segmentation_configs' / 'street_scene.yaml'
    with config_path.open(encoding='utf-8') as config_file:
        classes = yaml.safe_load(config_file)['ALL_CLASSES']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_size = 320
    patch_size = 16
    torch.manual_seed(42)
    model = Dinov3Segmentation(
        num_classes=len(classes),
        repo_dir=repo_dir,
        weights=str(checkpoint),
        model_name='dinov3_vits16',
        feature_extractor='last',
    ).to(device).eval()

    # Simulate one already-normalized RGB image as batch, channels, height, width.
    dummy_image = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.inference_mode():
        logits = model(dummy_image)
        pixel_logits = nn.functional.interpolate(
            logits, size=dummy_image.shape[-2:], mode='bilinear', align_corners=False
        )
        predicted_mask = pixel_logits.argmax(dim=1)

    grid_size = image_size // patch_size
    expected_shape = (1, len(classes), grid_size, grid_size)
    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(f'Expected logits of shape {expected_shape}, got {tuple(logits.shape)}')
    if not torch.isfinite(logits).all():
        raise RuntimeError('The model returned non-finite logits.')

    print(f'Device: {device}')
    print(f'Classes: {", ".join(classes)}')
    print(f'Dummy input: {tuple(dummy_image.shape)}')
    print(f'Decoder logits: {tuple(logits.shape)}')
    print(f'Upsampled logits: {tuple(pixel_logits.shape)}')
    print(f'Predicted mask: {tuple(predicted_mask.shape)}')
    print('Model smoke test passed.')
