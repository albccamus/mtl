"""
Parameter Sensitivity Analysis (Inference-Time)
================================================
Runs the model ONCE per task, caches raw outputs, then sweeps
inference hyperparameters in post-processing — no retraining needed.

Sweeps:
  1. Detection confidence threshold  → mAP@0.5 / Precision / Recall
  2. Detection NMS threshold         → mAP@0.5
  3. Segmentation temperature        → mIoU (Road + Lane)

Usage
-----
python plot_sensitivity.py --checkpoint checkpoints/best.pt
python plot_sensitivity.py --checkpoint checkpoints/best.pt --n_det 300 --n_seg 100
"""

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
import torchvision

sys.path.insert(0, str(Path(__file__).parent))

from configs.config import cfg
from models.mtl_model import MTLModel
from data.transforms import get_val_transform
from utils.det_postprocess import make_anchors, dist2bbox
from eval.det_metrics import box_iou, compute_ap


# ─────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────
def load_model(checkpoint_path, device):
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
        print(f"[INFO] EMA weights  (epoch {ckpt.get('epoch','?')})")
    elif 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
        print(f"[INFO] Model weights (epoch {ckpt.get('epoch','?')})")
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


# ─────────────────────────────────────────────────────────────
# Detection: collect raw predictions (before NMS / conf filter)
# ─────────────────────────────────────────────────────────────
def collect_det_raw(model, device, n_images, batch_size=8):
    """
    Returns:
      raw_preds : list of dicts per image
                  {'boxes': [P,4] norm, 'scores': [P], 'labels': [P]}
                  ALL candidates (conf > 0.001) before NMS
      gt_list   : list of dicts per image
                  {'boxes': [G,4] norm, 'labels': [G]}
    """
    from data.bdd100k_det import BDD100KDetection, collate_fn_det
    from torch.utils.data import DataLoader

    transform = get_val_transform(cfg.IMAGE_SIZE, task='detection')
    dataset   = BDD100KDetection(split='val', transform=transform)
    n_images  = min(n_images, len(dataset))
    loader    = DataLoader(
        torch.utils.data.Subset(dataset, range(n_images)),
        batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn_det
    )

    raw_preds = []
    gt_list   = []
    strides   = [8, 16, 32]

    with torch.no_grad():
        for batch in tqdm(loader, desc='[Det] Caching raw predictions'):
            images  = batch['images'].to(device)
            targets = batch['targets']

            outputs = model(images, task='detection')
            bbox_preds = outputs['det_bbox']   # list of [B,4,H,W]
            cls_preds  = outputs['det_cls']    # list of [B,C,H,W]

            anchor_pts, stride_t = make_anchors(bbox_preds, strides)
            B = images.shape[0]

            for b in range(B):
                all_boxes, all_scores, all_labels = [], [], []

                for lvl, (bp, cp) in enumerate(zip(bbox_preds, cls_preds)):
                    _, C, H, W = cp.shape
                    bbox = bp[b].permute(1, 2, 0).reshape(-1, 4)  # [HW, 4]
                    cls  = cp[b].permute(1, 2, 0).reshape(-1, C)  # [HW, C]

                    scores, labels = torch.max(torch.sigmoid(cls), dim=1)

                    # Keep only plausible candidates (very low threshold)
                    mask = scores > 0.001
                    if mask.sum() == 0:
                        continue

                    bbox   = bbox[mask]
                    scores = scores[mask]
                    labels = labels[mask]

                    start = sum(
                        bbox_preds[i].shape[2] * bbox_preds[i].shape[3]
                        for i in range(lvl)
                    )
                    end = start + H * W
                    anch = anchor_pts[start:end][mask]
                    strd = stride_t[start:end][mask]

                    bbox  = bbox * strd.unsqueeze(1)
                    boxes = dist2bbox(bbox, anch)   # pixel coords
                    boxes = (boxes / cfg.IMAGE_SIZE).clamp(0, 1)

                    all_boxes.append(boxes)
                    all_scores.append(scores)
                    all_labels.append(labels)

                if all_boxes:
                    raw_preds.append({
                        'boxes':  torch.cat(all_boxes).cpu().numpy(),
                        'scores': torch.cat(all_scores).cpu().numpy(),
                        'labels': torch.cat(all_labels).cpu().numpy(),
                    })
                else:
                    raw_preds.append({
                        'boxes':  np.zeros((0, 4), np.float32),
                        'scores': np.zeros(0, np.float32),
                        'labels': np.zeros(0, np.int64),
                    })

                t = targets[b]
                gt_list.append({
                    'boxes':  t['bboxes'].cpu().numpy() if isinstance(t['bboxes'], torch.Tensor) else t['bboxes'],
                    'labels': t['labels'].cpu().numpy() if isinstance(t['labels'], torch.Tensor) else t['labels'],
                })

    print(f"  Cached {len(raw_preds)} images.")
    return raw_preds, gt_list


def apply_nms_and_evaluate(raw_preds, gt_list, conf_thr, nms_thr,
                            num_classes, iou_thr=0.5, max_det=500):
    """Apply conf+NMS filtering to cached predictions and compute mAP."""
    class_records = {c: {'scores': [], 'tps': []} for c in range(num_classes)}
    class_n_gt    = {c: 0 for c in range(num_classes)}

    for pred, gt in zip(raw_preds, gt_list):
        boxes  = pred['boxes']
        scores = pred['scores']
        labels = pred['labels']

        # ── confidence filter ──
        mask = scores > conf_thr
        boxes, scores, labels = boxes[mask], scores[mask], labels[mask]

        # ── per-class NMS ──
        keep_idx = []
        for c in range(num_classes):
            cm = labels == c
            if cm.sum() == 0:
                continue
            b_c = torch.from_numpy(boxes[cm]  * cfg.IMAGE_SIZE)
            s_c = torch.from_numpy(scores[cm])
            k   = torchvision.ops.nms(b_c, s_c, nms_thr)
            ci  = np.where(cm)[0][k.numpy()]
            keep_idx.append(ci)

        if keep_idx:
            keep_idx = np.concatenate(keep_idx)
            if len(keep_idx) > max_det:
                top = np.argsort(-scores[keep_idx])[:max_det]
                keep_idx = keep_idx[top]
            boxes  = boxes[keep_idx]
            scores = scores[keep_idx]
            labels = labels[keep_idx]
        else:
            boxes  = np.zeros((0, 4), np.float32)
            scores = np.zeros(0,      np.float32)
            labels = np.zeros(0,      np.int64)

        gt_b = gt['boxes']
        gt_l = gt['labels']

        for cls_id in range(num_classes):
            gt_mask  = gt_l == cls_id
            class_n_gt[cls_id] += int(gt_mask.sum())

            pm = labels == cls_id
            if pm.sum() == 0:
                continue

            p_b = boxes[pm];  p_s = scores[pm]

            if gt_mask.sum() == 0:
                class_records[cls_id]['scores'].extend(p_s.tolist())
                class_records[cls_id]['tps'].extend([0] * len(p_s))
                continue

            ious = box_iou(p_b, gt_b[gt_mask])
            gt_matched = np.zeros(gt_mask.sum(), dtype=bool)
            order = np.argsort(-p_s)
            tps   = np.zeros(len(p_s))
            for pi in order:
                bg = int(np.argmax(ious[pi]))
                if ious[pi, bg] >= iou_thr and not gt_matched[bg]:
                    tps[pi] = 1
                    gt_matched[bg] = True
            class_records[cls_id]['scores'].extend(p_s.tolist())
            class_records[cls_id]['tps'].extend(tps.tolist())

    aps = []
    for c in range(num_classes):
        rec = class_records[c]
        n_gt = class_n_gt[c]
        if n_gt == 0 or len(rec['scores']) == 0:
            aps.append(0.)
            continue
        sc = np.array(rec['scores']); tp = np.array(rec['tps'])
        order = np.argsort(-sc); tp = tp[order]
        tp_c = np.cumsum(tp); fp_c = np.cumsum(1 - tp)
        recall    = tp_c / (n_gt + 1e-9)
        precision = tp_c / (tp_c + fp_c + 1e-9)
        aps.append(compute_ap(recall, precision))

    map50 = float(np.mean(aps))

    # Also compute overall precision/recall at the given conf_thr
    all_tp = sum(sum(class_records[c]['tps']) for c in range(num_classes))
    all_fp = sum(len(class_records[c]['scores']) - sum(class_records[c]['tps'])
                 for c in range(num_classes))
    all_gt = sum(class_n_gt.values())
    prec   = all_tp / (all_tp + all_fp + 1e-9)
    rec    = all_tp / (all_gt + 1e-9)

    return map50, prec, rec


# ─────────────────────────────────────────────────────────────
# Segmentation: collect raw logits
# ─────────────────────────────────────────────────────────────
def collect_seg_raw(model, device, n_images, batch_size=8):
    from data.bdd100k_seg import BDD100KSegmentation, collate_fn_seg
    from torch.utils.data import DataLoader

    transform = get_val_transform(cfg.IMAGE_SIZE)
    try:
        dataset = BDD100KSegmentation(split='val', transform=transform)
    except Exception as e:
        print(f"[WARN] Seg dataset not available: {e}")
        return None, None

    n_images = min(n_images, len(dataset))
    loader   = DataLoader(
        torch.utils.data.Subset(dataset, range(n_images)),
        batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn_seg
    )

    all_logits = []   # list of [C, H, W] numpy
    all_masks  = []   # list of [H, W] numpy int

    with torch.no_grad():
        for batch in tqdm(loader, desc='[Seg] Caching raw logits'):
            images  = batch['images'].to(device)
            targets = batch['targets']

            outputs    = model(images, task='det+seg')
            seg_logits = outputs['seg'].cpu()   # [B, C, H, W]

            for b in range(images.shape[0]):
                logit = seg_logits[b].numpy()          # [C, H, W]
                mask  = targets[b]['seg_mask']
                if isinstance(mask, torch.Tensor):
                    mask = mask.numpy()
                mask = mask.astype(np.int32)

                H, W = logit.shape[1], logit.shape[2]
                if mask.shape != (H, W):
                    import cv2
                    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

                all_logits.append(logit)
                all_masks.append(mask)

    print(f"  Cached {len(all_logits)} images.")
    return all_logits, all_masks


def compute_miou_at_temperature(all_logits, all_masks, temperature, num_classes):
    """Compute mean IoU (classes 1..C-1, skip background) at given softmax temperature."""
    iou_per_class = {c: [] for c in range(1, num_classes)}

    for logit, mask in zip(all_logits, all_masks):
        # logit: [C, H, W] numpy
        scaled = logit / temperature
        # stable softmax
        e = np.exp(scaled - scaled.max(axis=0, keepdims=True))
        probs = e / e.sum(axis=0, keepdims=True)       # [C, H, W]
        pred  = np.argmax(probs, axis=0)               # [H, W]

        valid = mask != cfg.SEG_IGNORE_INDEX
        for c in range(1, num_classes):
            tp = ((pred == c) & (mask == c) &  valid).sum()
            fp = ((pred == c) & (mask != c) &  valid).sum()
            fn = ((pred != c) & (mask == c) &  valid).sum()
            denom = tp + fp + fn
            if denom > 0:
                iou_per_class[c].append(tp / denom)

    per_class_miou = {c: float(np.mean(v)) if v else 0. for c, v in iou_per_class.items()}
    miou = float(np.mean(list(per_class_miou.values())))
    return miou, per_class_miou


# ─────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────
def plot_sensitivity(results: dict, out_dir: Path, dpi=150):
    """
    results keys:
      'conf'  : {'thresholds': [...], 'map': [...], 'prec': [...], 'rec': [...]}
      'nms'   : {'thresholds': [...], 'map': [...]}
      'temp'  : {'temperatures': [...], 'miou': [...],
                  'road': [...], 'lane': [...]}  (optional)
    """
    n_plots = sum(k in results for k in ('conf', 'nms', 'temp'))
    if n_plots == 0:
        return

    fig_w = n_plots * 5
    fig, axes = plt.subplots(1, n_plots, figsize=(fig_w, 4.5), dpi=dpi)
    if n_plots == 1:
        axes = [axes]

    ax_idx = 0

    # ── 1. Confidence threshold ──
    if 'conf' in results:
        ax  = axes[ax_idx]; ax_idx += 1
        d   = results['conf']
        thr = d['thresholds']
        ax.plot(thr, d['map'],  'o-', color='#E74C3C', lw=2, ms=5, label='mAP@0.5')
        ax.plot(thr, d['prec'], 's--', color='#3498DB', lw=1.5, ms=4, label='Precision')
        ax.plot(thr, d['rec'],  '^--', color='#2ECC71', lw=1.5, ms=4, label='Recall')

        # mark default
        default = cfg.DET_CONF_THRESHOLD
        if thr[0] <= default <= thr[-1]:
            ax.axvline(default, color='gray', linestyle=':', lw=1.2, label=f'Default ({default})')

        ax.set_xlabel('Confidence Threshold', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Detection vs. Conf Threshold', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # ── 2. NMS threshold ──
    if 'nms' in results:
        ax  = axes[ax_idx]; ax_idx += 1
        d   = results['nms']
        thr = d['thresholds']
        ax.plot(thr, d['map'], 'o-', color='#9B59B6', lw=2, ms=5, label='mAP@0.5')

        default = cfg.DET_NMS_THRESHOLD
        if thr[0] <= default <= thr[-1]:
            ax.axvline(default, color='gray', linestyle=':', lw=1.2, label=f'Default ({default})')

        ax.set_xlabel('NMS IoU Threshold', fontsize=12)
        ax.set_ylabel('mAP@0.5', fontsize=12)
        ax.set_title('Detection vs. NMS Threshold', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # ── 3. Segmentation temperature ──
    if 'temp' in results:
        ax  = axes[ax_idx]; ax_idx += 1
        d   = results['temp']
        temps = d['temperatures']
        ax.plot(temps, d['miou'], 'o-', color='#F39C12', lw=2, ms=5, label='mIoU')
        if 'road' in d:
            ax.plot(temps, d['road'], 's--', color='#E67E22', lw=1.5, ms=4, label='Road IoU')
        if 'lane' in d:
            ax.plot(temps, d['lane'], '^--', color='#D35400', lw=1.5, ms=4, label='Lane IoU')

        ax.axvline(1.0, color='gray', linestyle=':', lw=1.2, label='Default (T=1.0)')
        ax.set_xlabel('Softmax Temperature T', fontsize=12)
        ax.set_ylabel('IoU', fontsize=12)
        ax.set_title('Segmentation vs. Temperature', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_path = out_dir / 'sensitivity_analysis.png'
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[INFO] Saved -> {save_path}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, default='checkpoints/best.pt')
    p.add_argument('--out_dir',    type=str, default='visualizations/sensitivity')
    p.add_argument('--n_det', type=int, default=500,
                   help='Images for detection sensitivity')
    p.add_argument('--n_seg', type=int, default=200,
                   help='Images for segmentation sensitivity')
    p.add_argument('--batch',  type=int, default=8)
    p.add_argument('--device', type=str, default='')
    p.add_argument('--skip_det',  action='store_true')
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

    model = load_model(args.checkpoint, device)
    results = {}

    # ── Detection sensitivity ──────────────────────────────
    if not args.skip_det:
        print(f"\n[1/2] Caching detection predictions ({args.n_det} images)...")
        raw_preds, gt_list = collect_det_raw(model, device, args.n_det, args.batch)

        # Sweep confidence threshold (fix NMS at default)
        conf_thresholds = np.round(np.arange(0.05, 0.55, 0.05), 2).tolist()
        maps_conf, precs, recs = [], [], []
        print("  Sweeping conf_threshold ...")
        for ct in tqdm(conf_thresholds, desc='  conf'):
            m, p, r = apply_nms_and_evaluate(
                raw_preds, gt_list, ct, cfg.DET_NMS_THRESHOLD,
                cfg.DET_NUM_CLASSES
            )
            maps_conf.append(m); precs.append(p); recs.append(r)
        results['conf'] = {
            'thresholds': conf_thresholds,
            'map':  maps_conf,
            'prec': precs,
            'rec':  recs,
        }

        # Sweep NMS threshold (fix conf at default)
        nms_thresholds = np.round(np.arange(0.25, 0.70, 0.05), 2).tolist()
        maps_nms = []
        print("  Sweeping nms_threshold ...")
        for nt in tqdm(nms_thresholds, desc='  nms'):
            m, _, _ = apply_nms_and_evaluate(
                raw_preds, gt_list, cfg.DET_CONF_THRESHOLD, nt,
                cfg.DET_NUM_CLASSES
            )
            maps_nms.append(m)
        results['nms'] = {
            'thresholds': nms_thresholds,
            'map': maps_nms,
        }

        # Print table
        print("\n  Conf Threshold | mAP@0.5 | Precision | Recall")
        print("  " + "-" * 48)
        for ct, m, p, r in zip(conf_thresholds, maps_conf, precs, recs):
            marker = " <-- default" if abs(ct - cfg.DET_CONF_THRESHOLD) < 0.01 else ""
            print(f"  {ct:.2f}           | {m:.4f}  | {p:.4f}    | {r:.4f}{marker}")

        print("\n  NMS Threshold | mAP@0.5")
        print("  " + "-" * 28)
        for nt, m in zip(nms_thresholds, maps_nms):
            marker = " <-- default" if abs(nt - cfg.DET_NMS_THRESHOLD) < 0.01 else ""
            print(f"  {nt:.2f}          | {m:.4f}{marker}")

    # ── Segmentation sensitivity ───────────────────────────
    if not args.skip_seg:
        print(f"\n[2/2] Caching segmentation logits ({args.n_seg} images)...")
        all_logits, all_masks = collect_seg_raw(model, device, args.n_seg, args.batch)

        if all_logits:
            temperatures = [0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 2.0]
            mious, roads, lanes = [], [], []
            print("  Sweeping temperature ...")
            for T in tqdm(temperatures, desc='  temp'):
                miou, per_cls = compute_miou_at_temperature(
                    all_logits, all_masks, T, cfg.SEG_NUM_CLASSES
                )
                mious.append(miou)
                roads.append(per_cls.get(1, 0.))
                lanes.append(per_cls.get(2, 0.))

            results['temp'] = {
                'temperatures': temperatures,
                'miou': mious,
                'road': roads,
                'lane': lanes,
            }

            print("\n  Temperature | mIoU   | Road IoU | Lane IoU")
            print("  " + "-" * 46)
            for T, m, ro, la in zip(temperatures, mious, roads, lanes):
                marker = " <-- default" if T == 1.0 else ""
                print(f"  {T:.1f}         | {m:.4f} | {ro:.4f}   | {la:.4f}{marker}")

    # ── Plot ──────────────────────────────────────────────
    if results:
        plot_sensitivity(results, out_dir)
    else:
        print("[WARN] No results to plot.")

    print(f"\n[DONE] Saved to: {out_dir.resolve()}")


if __name__ == '__main__':
    main()
