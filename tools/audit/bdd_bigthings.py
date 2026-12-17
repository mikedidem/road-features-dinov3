"""Flag BDD masks where a small-object class covers an implausibly large area (class-id corruption)."""
import io, json, sys, zipfile
import numpy as np
from PIL import Image
SEG, FIVEK, TEST = sys.argv[1:4]
seg = zipfile.ZipFile(SEG)
with zipfile.ZipFile(FIVEK) as z:
    man = json.loads(z.read('manifest.json'))
    names = z.namelist()
train5k = {n.split('/')[-1].rsplit('.', 1)[0] for n in names if n.startswith('train/masks/')}
val5k = {n.split('/')[-1].rsplit('.', 1)[0] for n in names if n.startswith('val/masks/')}
test = {n.split('/')[-1][:-4] for n in zipfile.ZipFile(TEST).namelist() if n.startswith('test/masks/') and n.endswith('.png')}
print('5k train', len(train5k), '5k val', len(val5k), 'test', len(test))
LIMITS = {6: 0.02, 7: 0.05, 5: 0.08}  # light, sign, pole: share of image
out = {}
for split in ('train', 'val'):
    for n in seg.namelist():
        if not (n.startswith(f'labels/{split}/') and n.endswith('.png')): continue
        i = n.split('/')[-1][:-len('_train_id.png')]
        m = np.array(Image.open(io.BytesIO(seg.read(n))))
        share = {c: (m == c).mean() for c in LIMITS}
        bad = [c for c, lim in LIMITS.items() if share[c] > lim]
        if bad: out[i] = {'split': split, 'classes': bad, 'share': {c: round(float(share[c]), 3) for c in bad}}
groups = {'official val': lambda i, v: v['split'] == 'val', '5k train': lambda i, v: i in train5k,
          'test': lambda i, v: i in test}
for g, f in groups.items():
    hit = [i for i, v in out.items() if f(i, v)]
    print(f'{g:<13} flagged {len(hit):>3}  by class: light {sum(6 in out[i]["classes"] for i in hit)}, '
          f'sign {sum(7 in out[i]["classes"] for i in hit)}, pole {sum(5 in out[i]["classes"] for i in hit)}')
json.dump(out, open('bdd_bigthings.json', 'w'), indent=1)
