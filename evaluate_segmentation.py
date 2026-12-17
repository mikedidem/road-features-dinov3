"""Score a saved segmentation checkpoint with per-class IoU.

Example:
    python evaluate_segmentation.py \
        --checkpoint outputs/bdd100k_5k_frozen_50ep/best_model_iou.pth \
        --images /path/val/images --masks /path/val/masks \
        --config segmentation_configs/street_scene.yaml \
        --feature-extractor last --imgsz 320 320

--mask-res model  scores against masks resized to --imgsz, like training validation.
--mask-res native upsamples logits to each mask's original size (benchmark style).
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.img_seg.datasets import get_images, valid_transforms
from src.img_seg.metrics import IOUEval
from src.img_seg.model import Dinov3Segmentation
from src.img_seg.lora import load_state_dict_merged
from src.utils.common import get_dinov3_paths

project = Path(__file__).resolve().parent
os.environ.setdefault('DINOv3_REPO', str(project / 'dinov3'))
os.environ.setdefault('DINOv3_WEIGHTS', str(project / 'weights'))


class EvalDataset(Dataset):
    def __init__(self, image_paths, mask_paths, img_size, native_masks):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.tfms = valid_transforms(img_size)
        self.native_masks = native_masks

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = cv2.imread(self.image_paths[index], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Could not read image: {self.image_paths[index]}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype('float32')
        mask = cv2.imread(self.mask_paths[index], cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError(f'Expected a single-channel 8-bit mask: {self.mask_paths[index]}')

        if self.native_masks:
            image = self.tfms(image=image)['image']
        else:
            # Same resize as training validation (nearest-neighbour for the mask).
            transformed = self.tfms(image=image, mask=mask)
            image, mask = transformed['image'], transformed['mask']
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.int64))


def check_pairs(images, masks):
    if len(images) != len(masks) or not images:
        raise ValueError(f'Found {len(images)} images and {len(masks)} masks.')
    for image, mask in zip(images, masks):
        if Path(image).stem != Path(mask).stem:
            raise ValueError(f'Image and mask names differ: {image} vs {mask}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True, help='trained model .pth (full model state, e.g. best_model_iou.pth)')
    parser.add_argument('--images', required=True)
    parser.add_argument('--masks', required=True)
    parser.add_argument('--config', default='segmentation_configs/street_scene.yaml')
    parser.add_argument('--model-name', default='dinov3_vits16')
    parser.add_argument('--weights', default='dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
                        help='backbone checkpoint name inside DINOv3_WEIGHTS (builds the architecture)')
    parser.add_argument('--feature-extractor', choices=['last', 'multi'], required=True,
                        help='must match the value used in training')
    parser.add_argument('--decoder', choices=['simple', 'detail'], default='simple',
                        help='must match the value used in training')
    parser.add_argument('--imgsz', type=int, nargs=2, default=[320, 320], help='width height, as in training')
    parser.add_argument('--mask-res', choices=['model', 'native'], default='model')
    parser.add_argument('--batch', type=int, default=8, help='ignored (1) for --mask-res native')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', help='JSON results path (default: next to the checkpoint)')
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as f:
        classes = yaml.safe_load(f)['ALL_CLASSES']

    images, masks, _, _ = get_images(args.images, args.masks, args.images, args.masks)
    check_pairs(images, masks)
    native = args.mask_res == 'native'
    loader = DataLoader(
        EvalDataset(images, masks, args.imgsz, native),
        batch_size=1 if native else args.batch,
        shuffle=False, num_workers=args.workers,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    repo_dir, weights_dir = get_dinov3_paths()
    model = Dinov3Segmentation(
        num_classes=len(classes),
        weights=os.path.join(weights_dir, args.weights),
        model_name=args.model_name,
        repo_dir=repo_dir,
        feature_extractor=args.feature_extractor,
        decoder=args.decoder,
    )
    # Our own checkpoint; final_model.pth also pickles the loss object, so weights_only is off.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    # LoRA checkpoints (best_model_*.pth saved during training) are merged on load.
    lora_layers, _ = load_state_dict_merged(model, checkpoint['model_state_dict'])
    if lora_layers:
        print(f'Merged {lora_layers} LoRA layers from the checkpoint.')
    model.to(device).eval()
    print(f'Checkpoint: {args.checkpoint} (epoch {checkpoint.get("epoch")})')
    print(f'Images: {len(images)} | mask resolution: {args.mask_res} | device: {device}')

    metric = IOUEval(len(classes))
    criterion = nn.CrossEntropyLoss(ignore_index=255, reduction='sum')
    loss_sum, valid_pixels = 0.0, 0
    start = time.perf_counter()
    with torch.inference_mode():
        for pixel_values, target in tqdm(loader, desc='Evaluate'):
            pixel_values, target = pixel_values.to(device), target.to(device)
            logits = nn.functional.interpolate(
                model(pixel_values), size=target.shape[-2:], mode='bilinear', align_corners=False
            )
            loss_sum += criterion(logits, target).item()
            valid_pixels += int((target != 255).sum())
            metric.addBatch(logits.argmax(1), target)
    elapsed = time.perf_counter() - start

    pixel_acc, class_acc, class_iou, miou = metric.getMetric()
    gt_pixels = metric.confusion.sum(axis=1)
    print(f'\n{"class":<15}{"IoU":>8}{"acc":>8}{"GT pixel share":>16}')
    for name, iou, acc, share in zip(classes, class_iou, class_acc, gt_pixels / gt_pixels.sum()):
        print(f'{name:<15}{iou:>8.4f}{acc:>8.4f}{share:>15.2%}')
    print(f'\nmIoU: {miou:.4f} | pixel accuracy: {pixel_acc:.4f} | '
          f'loss: {loss_sum / max(valid_pixels, 1):.4f} | time: {elapsed:.0f}s')

    def clean(values):
        return [None if np.isnan(v) else round(float(v), 6) for v in values]

    results = {
        'checkpoint': str(args.checkpoint),
        'epoch': checkpoint.get('epoch'),
        'images': args.images,
        'num_images': len(images),
        'mask_res': args.mask_res,
        'imgsz': args.imgsz,
        'feature_extractor': args.feature_extractor,
        'decoder': args.decoder,
        'classes': classes,
        'per_class_iou': dict(zip(classes, clean(class_iou))),
        'per_class_acc': dict(zip(classes, clean(class_acc))),
        'miou': round(miou, 6),
        'pixel_acc': round(pixel_acc, 6),
        'confusion_matrix': metric.confusion.tolist(),
    }
    out = Path(args.out) if args.out else Path(args.checkpoint).with_name(
        f'{Path(args.checkpoint).stem}_eval_{args.mask_res}.json')
    out.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'Saved: {out}')


if __name__ == '__main__':
    main()
