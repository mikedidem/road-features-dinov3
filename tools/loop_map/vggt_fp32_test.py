import sys, glob, torch, numpy as np
sys.path.insert(0, 'vggt_src')
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
start, n, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
frames = sorted(glob.glob(sys.argv[4] if len(sys.argv) > 4 else 'loop/frames/*.jpg'))[start:start + n]
model = VGGT.from_pretrained('facebook/VGGT-1B').eval()
if mode == 'half':
    model.aggregator.half(); fw = model.aggregator.forward
    model.aggregator.forward = lambda *a, **k: (lambda t, i: ([None if x is None else x.float() for x in t], i))(*fw(*a, **k))
model = model.to('cuda')
images = load_and_preprocess_images(frames).to('cuda')
with torch.no_grad():
    if mode == 'fp32':
        pred = model(images)
    else:
        with torch.cuda.amp.autocast(dtype=torch.float16):
            pred = model(images)
c = pred['depth_conf'][0].float().cpu().numpy()
print(mode, start, n, 'conf>2 %.2f' % (c > 2).mean(), 'median %.2f' % np.median(c), 'p90 %.2f' % np.quantile(c, .9))
