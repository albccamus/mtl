"""
PR Curve Generation for Multi-Task Learning Model
==================================================
Generates Precision-Recall curves for:
  1. Detection  — per-class (Person / Vehicle) + mAP curve
  2. Attribute  — mean PR curve + top-K per-attribute curves
  3. Segmentation — per-class pixel-level PR curve (Road / Lane)

Usage
-----
python plot_pr_curves.py --checkpoint checkpoints/best.pt
python plot_pr_curves.py --checkpoint checkpoints/best.pt --out_dir visualizations/pr --n_det 500 --n_attr 500
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from configs.config import cfg
from models.mtl_model import MTLModel
from data.transforms import get_val_transform
from utils.det_postprocess import postprocess_detections
from eval.det_metrics import box_iou, compute_ap

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────
DET_CLASS_NAMES  = ['Person', 'Vehicle']
SEG_CLASS_NAMES  = ['Road', 'Lane']          # class 0=bg skipped
PA100K_ATTR_NAMES = [
    'Female', 'AgeOver60', 'Age18-60', 'AgeLess18',
    'Front', 'Side', 'Back',
    'Hat', 'Glasses', 'HandBag', 'ShoulderBag', 'Backpack',
    'HoldObjectsInFront', 'ShortSleeve', 'LongSleeve',
    'UpperStride', 'UpperLogo', 'UpperPlaid', 'UpperSplice',
    'LowerStripe', 'LowerPattern', 'LongCoat', 'Trousers',
    'Shorts', 'Skirt&Dress', 'boots'
]

COLORS = {
    'Person':  '#E74C3C',
    'Vehicle': '#3498DB',
    'mean':    '#2C3E50',
    'Road':    '#F39C12',
    'Lane':    '#8E44AD',
}

# ─────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str, device: torch.device) -> MTLModel:
    model = MTLModel(
        num_det_classes=cfg.DET_NUM_CLASSES,
        num_attr_classes=cfg.ATTR_NUM_CLASSES,
        num_seg_classes=cfg.SEG_NUM_CLASSES,
        backbone_pretrained=False,
        neck_depth=cfg.NECK_DEPTH,
        reg_max=cfg.REG_MAX,
        use_task_attention=cfg.USE_TASK_ATTENTION,
        attention_reduction=cfg.ATTENTION_REDUCTION,
        use_attention_fusion=cfg.USE_ATTENTION_FUSION,
    )
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'ema_state_dict' in ckpt and ckpt['ema_state_dict']:
        state = ckpt['ema_state_dict']
        print(f"[INFO] Using EMA weights (epoch {ckpt.get('epoch','?')})")
    elif 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
        print(f"[INFO] Using model weights (epoch {ckpt.get('epoch','?')})")
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


# ─────────────────────────────────────────────────────────────
# Detection PR data collection
# ─────────────────────────────────────────────────────────────
def collect_det_data(model, device, n_images, batch_size=8):
    """
    Returns per-class lists of (scores, is_tp) pairs plus total GT counts.
    """
    from data.bdd100k_det import BDD100KDetection, collate_fn_det
    from torch.utils.data import DataLoader

    # Detection transform must include BboxParams so albumentations accepts 'labels'
    transform = get_val_transform(cfg.IMAGE_SIZE, task='detection')
    dataset = BDD100KDetection(split='val', transform=transform)
    n_images = min(n_images, len(dataset))
    subset = torch.utils.data.Subset(dataset, range(n_images))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False,
                        num_workers=4, collate_fn=collate_fn_det)

    # per class: list of (score, tp_flag)
    class_records = {c: {'scores': [], 'tps': []} for c in range(cfg.DET_NUM_CLASSES)}
    class_n_gt    = {c: 0 for c in range(cfg.DET_NUM_CLASSES)}

    iou_thr = 0.5

    with torch.no_grad():
        for batch in tqdm(loader, desc='[Det] Collecting'):
            images  = batch['images'].to(device)
            targets = batch['targets']   # list of dicts: {'bboxes': Tensor, 'labels': Tensor}

            outputs = model(images, task='detection')
            dets = postprocess_detections(
                outputs['det_bbox'], outputs['det_cls'],
                img_size=cfg.IMAGE_SIZE,
                conf_threshold=0.01,          # low threshold → full PR range
                nms_threshold=cfg.DET_NMS_THRESHOLD,
                max_det=cfg.DET_MAX_DETECTIONS,
            )

            for img_idx, det in enumerate(dets):
                gt_b = targets[img_idx]['bboxes']   # [N,4] normalized xyxy
                gt_l = targets[img_idx]['labels']

                if isinstance(gt_b, torch.Tensor):
                    gt_b = gt_b.cpu().numpy()
                    gt_l = gt_l.cpu().numpy()

                pred_b = det['boxes'].cpu().numpy()    # normalized
                pred_s = det['scores'].cpu().numpy()
                pred_l = det['labels'].cpu().numpy()

                for cls_id in range(cfg.DET_NUM_CLASSES):
                    gt_mask  = gt_l == cls_id
                    n_gt_cls = gt_mask.sum()
                    class_n_gt[cls_id] += int(n_gt_cls)

                    pr_mask = pred_l == cls_id
                    if pr_mask.sum() == 0:
                        continue

                    p_b = pred_b[pr_mask]
                    p_s = pred_s[pr_mask]

                    if n_gt_cls == 0:
                        class_records[cls_id]['scores'].extend(p_s.tolist())
                        class_records[cls_id]['tps'].extend([0] * len(p_s))
                        continue

                    gt_b_cls = gt_b[gt_mask]
                    ious = box_iou(p_b, gt_b_cls)         # [P, G]

                    gt_matched = np.zeros(n_gt_cls, dtype=bool)
                    # Sort by score descending for matching
                    order = np.argsort(-p_s)
                    tps = np.zeros(len(p_s))

                    for rank, pi in enumerate(order):
                        if ious.shape[1] == 0:
                            break
                        best_g = int(np.argmax(ious[pi]))
                        if ious[pi, best_g] >= iou_thr and not gt_matched[best_g]:
                            tps[pi] = 1
                            gt_matched[best_g] = True

                    class_records[cls_id]['scores'].extend(p_s.tolist())
                    class_records[cls_id]['tps'].extend(tps.tolist())

    return class_records, class_n_gt


def compute_pr_curve(scores, tps, n_gt):
    """Returns precision, recall arrays (sorted by recall)."""
    if len(scores) == 0 or n_gt == 0:
        return np.array([0., 1.]), np.array([0., 0.])

    scores = np.array(scores)
    tps    = np.array(tps)
    order  = np.argsort(-scores)
    tps    = tps[order]
    fps    = 1 - tps

    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)

    recall    = tp_cum / (n_gt + 1e-9)
    precision = tp_cum / (tp_cum + fp_cum + 1e-9)

    # Append sentinel
    recall    = np.concatenate([[0.], recall,    [recall[-1]]])
    precision = np.concatenate([[1.], precision, [0.]])
    return precision, recall


# ─────────────────────────────────────────────────────────────
# Attribute PR data collection
# ─────────────────────────────────────────────────────────────
def collect_attr_data(model, device, n_images, batch_size=32):
    from data.pa100k_dataset import PA100KDataset, collate_fn_attr
    from torch.utils.data import DataLoader

    transform = get_val_transform(cfg.IMAGE_SIZE)
    try:
        dataset = PA100KDataset(split='val', transform=transform)
    except Exception as e:
        print(f"[WARN] Could not load PA100K val: {e}")
        return None, None

    n_images = min(n_images, len(dataset))
    subset = torch.utils.data.Subset(dataset, range(n_images))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False,
                        num_workers=4, collate_fn=collate_fn_attr)

    all_probs   = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc='[Attr] Collecting'):
            images  = batch['images'].to(device)
            targets = batch['targets']   # list of dicts: {'person_bbox': Tensor, 'attributes': Tensor}

            # Build person_rois from actual person_bbox in each sample
            roi_list = []
            for b_idx, t in enumerate(targets):
                bboxes = t['person_bbox']   # [K, 4] pixel coords in image_size space
                if isinstance(bboxes, torch.Tensor):
                    bboxes = bboxes.cpu()
                K = bboxes.shape[0]
                batch_col = torch.full((K, 1), b_idx, dtype=torch.float32)
                roi_list.append(torch.cat([batch_col, bboxes], dim=1))

            rois = torch.cat(roi_list, dim=0).to(device) if roi_list else None

            outputs = model(images, person_rois=rois, task='attribute')
            attr_logits = outputs['attr']   # [total_rois, 26]
            if attr_logits is None:
                continue

            # Average ROI predictions per image
            probs_per_roi = torch.sigmoid(attr_logits).cpu()
            start = 0
            batch_probs = []
            for t in targets:
                K = t['person_bbox'].shape[0]
                batch_probs.append(probs_per_roi[start:start+K].mean(dim=0).numpy())
                start += K

            batch_targets = [t['attributes'].cpu().numpy() for t in targets]

            all_probs.extend(batch_probs)
            all_targets.extend(batch_targets)

    if not all_probs:
        return None, None

    all_probs   = np.array(all_probs)    # [N, 26]
    all_targets = np.array(all_targets)  # [N, 26]
    return all_probs, all_targets


# ─────────────────────────────────────────────────────────────
# Segmentation PR data collection
# ─────────────────────────────────────────────────────────────
def collect_seg_data(model, device, n_images, batch_size=8):
    from data.bdd100k_seg import BDD100KSegmentation, collate_fn_seg
    from torch.utils.data import DataLoader

    transform = get_val_transform(cfg.IMAGE_SIZE)
    try:
        dataset = BDD100KSegmentation(split='val', transform=transform)
    except Exception as e:
        print(f"[WARN] Could not load BDD100K seg val: {e}")
        return None

    n_images = min(n_images, len(dataset))
    subset = torch.utils.data.Subset(dataset, range(n_images))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False,
                        num_workers=4, collate_fn=collate_fn_seg)

    # Per class (1=road, 2=lane): list of (prob, gt) pixel values
    class_probs   = {c: [] for c in range(1, cfg.SEG_NUM_CLASSES)}
    class_targets = {c: [] for c in range(1, cfg.SEG_NUM_CLASSES)}

    with torch.no_grad():
        for batch in tqdm(loader, desc='[Seg] Collecting'):
            images  = batch['images'].to(device)
            targets = batch['targets']   # list of dicts: {'seg_mask': Tensor}

            # Stack masks into [B, H, W]
            masks = torch.stack([t['seg_mask'] for t in targets], dim=0)  # [B, H, W]

            outputs = model(images, task='det+seg')
            seg_logits = outputs['seg']         # [B, C, H, W]
            seg_probs  = torch.softmax(seg_logits, dim=1).cpu()

            if isinstance(masks, torch.Tensor):
                masks = masks.cpu()

            # Resize masks to model output size if needed
            H, W = seg_probs.shape[2], seg_probs.shape[3]
            if masks.shape[1] != H or masks.shape[2] != W:
                masks = F.interpolate(
                    masks.unsqueeze(1).float(), size=(H, W), mode='nearest'
                ).squeeze(1).long()

            B = images.shape[0]
            for cls_id in range(1, cfg.SEG_NUM_CLASSES):
                p = seg_probs[:, cls_id].reshape(-1).numpy()
                t = (masks == cls_id).reshape(-1).numpy().astype(np.int32)
                # Subsample to limit memory (max 200k pixels per batch)
                if len(p) > 200_000:
                    idx = np.random.choice(len(p), 200_000, replace=False)
                    p, t = p[idx], t[idx]
                class_probs[cls_id].extend(p.tolist())
                class_targets[cls_id].extend(t.tolist())

    return class_probs, class_targets


def compute_seg_pr(probs, targets, n_thresholds=200):
    """Compute PR curve by sweeping confidence thresholds."""
    probs   = np.array(probs,   dtype=np.float32)
    targets = np.array(targets, dtype=np.int32)
    thresholds = np.linspace(0, 1, n_thresholds)

    precisions, recalls = [], []
    for thr in thresholds:
        pred = (probs >= thr).astype(np.int32)
        tp = ((pred == 1) & (targets == 1)).sum()
        fp = ((pred == 1) & (targets == 0)).sum()
        fn = ((pred == 0) & (targets == 1)).sum()
        p = tp / (tp + fp + 1e-9)
        r = tp / (tp + fn + 1e-9)
        precisions.append(p)
        recalls.append(r)

    return np.array(precisions), np.array(recalls)


# ─────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────
def plot_det_pr(class_records, class_n_gt, out_dir: Path, dpi=150):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)

    aps = []
    for cls_id, cls_name in enumerate(DET_CLASS_NAMES):
        rec = class_records[cls_id]
        n_gt = class_n_gt[cls_id]
        prec, recall = compute_pr_curve(rec['scores'], rec['tps'], n_gt)
        ap = compute_ap(recall, prec)
        aps.append(ap)
        color = COLORS.get(cls_name, f'C{cls_id}')
        ax.plot(recall, prec, color=color, linewidth=2,
                label=f'{cls_name}  AP={ap:.3f}')

    mean_ap = np.mean(aps)
    ax.set_xlabel('Recall', fontsize=13)
    ax.set_ylabel('Precision', fontsize=13)
    ax.set_title(f'Detection PR Curve  (mAP@0.5 = {mean_ap:.3f})', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path = out_dir / 'pr_detection.png'
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {save_path}")
    print(f"  Detection mAP@0.5 = {mean_ap:.4f}")
    for cls_id, cls_name in enumerate(DET_CLASS_NAMES):
        print(f"    {cls_name}: AP = {aps[cls_id]:.4f}")


def plot_attr_pr(all_probs, all_targets, out_dir: Path, top_k=6, dpi=150):
    """
    Two sub-figures:
      Left:  Mean PR curve across all 26 attributes
      Right: Top-K individual attribute PR curves (highest AP)
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score

    ap_per_attr = []
    pr_per_attr = []

    for i in range(cfg.ATTR_NUM_CLASSES):
        y_true = all_targets[:, i]
        y_score = all_probs[:, i]
        if len(np.unique(y_true)) < 2:
            ap_per_attr.append(0.)
            pr_per_attr.append(None)
            continue
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        ap_per_attr.append(ap)
        pr_per_attr.append((prec, rec))

    mean_ap = np.mean([a for a in ap_per_attr if a > 0])

    # --- Figure 1: mean PR ---
    # Interpolate all curves onto common recall grid, then average
    recall_grid = np.linspace(0, 1, 200)
    interp_precs = []
    for pr in pr_per_attr:
        if pr is None:
            continue
        prec, rec = pr
        # flip so recall is increasing for np.interp
        interp_p = np.interp(recall_grid, rec[::-1], prec[::-1])
        interp_precs.append(interp_p)
    mean_prec = np.mean(interp_precs, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=dpi)

    ax = axes[0]
    ax.plot(recall_grid, mean_prec, color=COLORS['mean'], linewidth=2.5,
            label=f'Mean  mAP={mean_ap:.3f}')
    ax.fill_between(recall_grid, mean_prec, alpha=0.15, color=COLORS['mean'])
    ax.set_xlabel('Recall', fontsize=13)
    ax.set_ylabel('Precision', fontsize=13)
    ax.set_title(f'Attribute Mean PR  (mAP={mean_ap:.3f})', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.01)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)

    # --- Figure 2: top-K individual attrs ---
    ax2 = axes[1]
    top_indices = np.argsort(ap_per_attr)[::-1][:top_k]
    palette = plt.cm.tab10(np.linspace(0, 0.9, top_k))

    for rank, attr_idx in enumerate(top_indices):
        pr = pr_per_attr[attr_idx]
        if pr is None:
            continue
        prec, rec = pr
        ap = ap_per_attr[attr_idx]
        name = PA100K_ATTR_NAMES[attr_idx] if attr_idx < len(PA100K_ATTR_NAMES) else f'attr{attr_idx}'
        ax2.plot(rec, prec, color=palette[rank], linewidth=1.8,
                 label=f'{name}  {ap:.3f}')

    ax2.set_xlabel('Recall', fontsize=13)
    ax2.set_ylabel('Precision', fontsize=13)
    ax2.set_title(f'Top-{top_k} Attributes by AP', fontsize=13, fontweight='bold')
    ax2.set_xlim(0, 1.01); ax2.set_ylim(0, 1.01)
    ax2.legend(fontsize=9, loc='lower left'); ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    save_path = out_dir / 'pr_attribute.png'
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {save_path}")
    print(f"  Attribute mAP = {mean_ap:.4f}")


def plot_seg_pr(class_probs, class_targets, out_dir: Path, dpi=150):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)

    for cls_id in range(1, cfg.SEG_NUM_CLASSES):
        cls_name = SEG_CLASS_NAMES[cls_id - 1]
        probs   = class_probs[cls_id]
        targets = class_targets[cls_id]

        if len(probs) == 0:
            continue

        prec, rec = compute_seg_pr(probs, targets)

        # Compute AUC via trapezoidal rule
        order = np.argsort(rec)
        auc = np.trapz(prec[order], rec[order])

        color = COLORS.get(cls_name, f'C{cls_id}')
        ax.plot(rec, prec, color=color, linewidth=2,
                label=f'{cls_name}  AUC={auc:.3f}')

    ax.set_xlabel('Recall', fontsize=13)
    ax.set_ylabel('Precision', fontsize=13)
    ax.set_title('Segmentation PR Curve (pixel-level)', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.01)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path = out_dir / 'pr_segmentation.png'
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved -> {save_path}")


def plot_combined(out_dir: Path, dpi=150):
    """
    Load the three individual PNGs and stitch into one 3-panel figure
    suitable for the paper.
    """
    import cv2

    files = ['pr_detection.png', 'pr_attribute.png', 'pr_segmentation.png']
    imgs  = []
    for f in files:
        p = out_dir / f
        if p.exists():
            imgs.append(cv2.imread(str(p)))

    if len(imgs) < 2:
        return

    # Resize to same height
    h_target = max(im.shape[0] for im in imgs)
    resized = []
    for im in imgs:
        scale = h_target / im.shape[0]
        w_new = int(im.shape[1] * scale)
        resized.append(cv2.resize(im, (w_new, h_target)))

    combined = np.concatenate(resized, axis=1)
    save_path = out_dir / 'pr_all_tasks.png'
    cv2.imwrite(str(save_path), combined)
    print(f"  Combined -> {save_path}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, default='checkpoints/best.pt')
    p.add_argument('--out_dir',    type=str, default='visualizations/pr')
    p.add_argument('--n_det',  type=int, default=1000,
                   help='Number of val images for detection PR')
    p.add_argument('--n_attr', type=int, default=1000,
                   help='Number of val images for attribute PR')
    p.add_argument('--n_seg',  type=int, default=500,
                   help='Number of val images for segmentation PR')
    p.add_argument('--batch',  type=int, default=8)
    p.add_argument('--device', type=str, default='')
    p.add_argument('--skip_det',  action='store_true')
    p.add_argument('--skip_attr', action='store_true')
    p.add_argument('--skip_seg',  action='store_true')
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device(
        args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    )
    print(f"[INFO] Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model: {args.checkpoint}")
    model = load_model(args.checkpoint, device)

    # ── Detection ──────────────────────────────────────────
    if not args.skip_det:
        print(f"\n[1/3] Detection PR  ({args.n_det} images) ...")
        try:
            class_records, class_n_gt = collect_det_data(
                model, device, args.n_det, args.batch)
            plot_det_pr(class_records, class_n_gt, out_dir)
        except Exception as e:
            print(f"  [ERROR] Detection PR failed: {e}")

    # ── Attribute ──────────────────────────────────────────
    if not args.skip_attr:
        print(f"\n[2/3] Attribute PR  ({args.n_attr} images) ...")
        try:
            all_probs, all_targets = collect_attr_data(
                model, device, args.n_attr, args.batch * 4)
            if all_probs is not None:
                plot_attr_pr(all_probs, all_targets, out_dir)
        except Exception as e:
            print(f"  [ERROR] Attribute PR failed: {e}")

    # ── Segmentation ───────────────────────────────────────
    if not args.skip_seg:
        print(f"\n[3/3] Segmentation PR  ({args.n_seg} images) ...")
        try:
            class_probs, class_targets = collect_seg_data(
                model, device, args.n_seg, args.batch)
            if class_probs is not None:
                plot_seg_pr(class_probs, class_targets, out_dir)
        except Exception as e:
            print(f"  [ERROR] Segmentation PR failed: {e}")

    # ── Combined figure ────────────────────────────────────
    print("\n[INFO] Stitching combined figure ...")
    plot_combined(out_dir)

    print(f"\n[DONE] All PR curves saved to: {out_dir.resolve()}")


if __name__ == '__main__':
    main()
