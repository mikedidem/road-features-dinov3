import sys, glob, time, torch
sys.path.insert(0, sys.argv[1])
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
n = int(sys.argv[3])
start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
frames = sorted(glob.glob(sys.argv[2] + '/frames/*.jpg'))[start:start + n]
model = VGGT.from_pretrained('facebook/VGGT-1B').eval()
model.aggregator.half()
_agg = model.aggregator.forward
def _agg_float(*a, **k):
    tokens, idx = _agg(*a, **k)
    return [None if t is None else t.float() for t in tokens], idx
model.aggregator.forward = _agg_float
model = model.to('cuda')
images = load_and_preprocess_images(frames).to('cuda')
print('images', tuple(images.shape))
torch.cuda.reset_peak_memory_stats(); t = time.time()
with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
    pred = model(images)
torch.cuda.synchronize()
E, K = pose_encoding_to_extri_intri(pred['pose_enc'], images.shape[-2:])
print(f'{n} frames: {time.time()-t:.1f}s, peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB')
print('depth', tuple(pred['depth'].shape), 'conf', float(pred['depth_conf'].median()))
print('camera centres (chunk units):')
R, tt = E[0, :, :, :3], E[0, :, :, 3]
print((-(R.transpose(1, 2) @ tt[..., None])[..., 0]).cpu().numpy().round(3))
print('focal px', K[0, 0, 0, 0].item())
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pred['depth'][0, :, :, :, 0].float().cpu().numpy(); c = pred['depth_conf'][0].float().cpu().numpy()
print('conf quantiles', np.quantile(c, [0.1, 0.5, 0.9, 0.99]).round(2))
fig, ax = plt.subplots(3, 3, figsize=(12, 12))
for k, i in enumerate((0, 10, 15)):
    ax[0, k].imshow(images[i].permute(1, 2, 0).float().cpu().numpy()); ax[1, k].imshow(d[i], cmap='turbo', vmax=np.quantile(d[i], 0.95)); ax[2, k].imshow(np.log(c[i]), cmap='gray')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(sys.argv[2] + '/vggt_depth.jpg', dpi=60)
