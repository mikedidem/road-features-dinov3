import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
cache = Path('cache'); out = Path('audit')
for ds in ('bdd_test', 'map_test'):
    ids = sorted(p.stem for p in (cache/'data'/ds/'images').glob('*.jpg'))
    lum = np.array([np.asarray(Image.open(cache/'data'/ds/'images'/f'{i}.jpg').convert('L').reduce(8)).mean() for i in ids])
    np.save(out/f'luma_{ds}.npy', lum); (out/f'luma_{ds}_ids.txt').write_text('\n'.join(ids))
    print(ds, len(ids), 'percentiles 5/25/50/75/95:', np.percentile(lum, [5,25,50,75,95]).round(1))
    print('  histogram (bins of 10):', np.histogram(lum, bins=range(0, 200, 10))[0].tolist())
    if ds == 'bdd_test':
        rng = np.random.default_rng(0); rows = []
        for lo, hi in [(0,40),(40,55),(55,70),(70,85),(85,255)]:
            sel = np.flatnonzero((lum>=lo)&(lum<hi)); pick = rng.choice(sel, min(6, len(sel)), replace=False)
            row = Image.new('RGB', (6*256, 144))
            for k, j in enumerate(pick):
                im = Image.open(cache/'data'/ds/'images'/f'{ids[j]}.jpg').resize((256,144)); d = ImageDraw.Draw(im)
                d.rectangle((0,0,70,14), fill=0); d.text((2,1), f'{lum[j]:.0f}', fill=(255,255,0)); row.paste(im, (k*256, 0))
            d = ImageDraw.Draw(row); rows.append(row); print(f'  [{lo},{hi}): {len(sel)} images')
        sheet = Image.new('RGB', (6*256, 144*len(rows)))
        for k, r in enumerate(rows): sheet.paste(r, (0, k*144))
        sheet.save(out/'luma_sheet.jpg', quality=85)
