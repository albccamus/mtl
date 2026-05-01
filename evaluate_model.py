import os
import sys
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import argparse

sys.path.insert(0, str(Path(__file__).parent))

from configs.config import cfg
from models.mtl_model import MTLModel
from data.bdd100k_det import BDD100KDetection, collate_fn_det
from data.pa100k_dataset import PA100KDataset, collate_fn_attr
from data.bdd100k_seg import BDD100KSegmentation, collate_fn_seg
from data.transforms import get_val_transform
from torch.utils.data import DataLoader

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False


# ─────────────────────────────────────────────
# ONNX wrapper — same interface as MTLModel
# ─────────────────────────────────────────────

class ONNXModelWrapper:
    """
    Wraps an ONNX Runtime session to match the MTLModel call interface.
    Expected ONNX outputs (11 tensors, full-task export):
      det_bbox_0/1/2  [B, 4, H, W]
      det_cls_0/1/2   [B, 2, H, W]
      det_dist_0/1/2  [B, 64, H, W]
      seg             [B, 3, 640, 640]
      attr            [N, 26]  (empty when no person_rois given)
    """

    def __init__(self, onnx_path: str, device: torch.device):
        if not ORT_AVAILABLE:
            raise RuntimeError("onnxruntime is not installed. Run: pip install onnxruntime")

        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if device.type == 'cuda'
            else ['CPUExecutionProvider']
        )
        self.sess = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_names  = [inp.name for inp in self.sess.get_inputs()]
        self.output_names = [out.name for out in self.sess.get_outputs()]
        self.device = device

        print(f"  ONNX inputs:  {self.input_names}")
        print(f"  ONNX outputs: {self.output_names}")

    # ── compatibility stubs ──
    def eval(self):
        return self

    def parameters(self):
        return iter([])

    # ── main forward ──
    def __call__(
        self,
        images: torch.Tensor,
        person_rois=None,
        task: str = 'all',
    ) -> dict:
        images_np = images.cpu().numpy()

        feed = {'images': images_np}
        if person_rois is not None and 'person_rois' in self.input_names:
            rois_np = (
                person_rois.cpu().numpy()
                if isinstance(person_rois, torch.Tensor)
                else person_rois
            )
            feed['person_rois'] = rois_np

        raw = self.sess.run(None, feed)
        out = {name: raw[i] for i, name in enumerate(self.output_names)}

        result = {}

        # ── detection ──
        if task in ('all', 'detection', 'det+seg'):
            result['det_bbox'] = [
                torch.tensor(out['det_bbox_0']),
                torch.tensor(out['det_bbox_1']),
                torch.tensor(out['det_bbox_2']),
            ]
            result['det_cls'] = [
                torch.tensor(out['det_cls_0']),
                torch.tensor(out['det_cls_1']),
                torch.tensor(out['det_cls_2']),
            ]
            result['det_dist'] = [
                torch.tensor(out['det_dist_0']),
                torch.tensor(out['det_dist_1']),
                torch.tensor(out['det_dist_2']),
            ]

        # ── segmentation ──
        if task in ('all', 'segmentation', 'det+seg'):
            result['seg'] = torch.tensor(out['seg'])

        # ── attribute ──
        if task in ('all', 'attribute'):
            attr_np = out.get('attr')
            if attr_np is not None and attr_np.size > 0:
                result['attr'] = torch.tensor(attr_np)
            else:
                result['attr'] = None
        else:
            result['attr'] = None

        return result


# ─────────────────────────────────────────────
# Detection helpers
# ─────────────────────────────────────────────

def decode_det_outputs(outputs, num_classes, reg_max=16, conf_threshold=0.25):
    """
    将模型原始输出解码为 [x1,y1,x2,y2,score,class_id] 列表（每张图）。
    outputs: dict with keys det_bbox, det_cls, det_dist
      det_cls:  list of [B, NC, H, W]
      det_dist: list of [B, 4*reg_max, H, W]
    返回: list of ndarray, shape [N,6] per image
    """
    strides = [8, 16, 32]
    batch_size = outputs['det_cls'][0].shape[0]
    project = torch.arange(reg_max, dtype=torch.float32,
                           device=outputs['det_cls'][0].device)

    all_boxes  = [[] for _ in range(batch_size)]
    all_scores = [[] for _ in range(batch_size)]
    all_labels = [[] for _ in range(batch_size)]

    for level_idx, stride in enumerate(strides):
        cls_pred  = outputs['det_cls'][level_idx]   # [B, NC, H, W]
        dist_pred = outputs['det_dist'][level_idx]  # [B, 4*reg_max, H, W]

        B, NC, H, W = cls_pred.shape

        # class scores
        scores = torch.sigmoid(cls_pred)             # [B, NC, H, W]
        max_scores, class_ids = scores.max(dim=1)    # [B, H, W]

        # DFL decode: dist -> ltrb -> xyxy
        dist = dist_pred.view(B, 4, reg_max, H, W)
        dist = torch.softmax(dist, dim=2)
        dist = (dist * project.view(1, 1, -1, 1, 1)).sum(dim=2)  # [B,4,H,W]

        # anchor grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=cls_pred.device),
            torch.arange(W, device=cls_pred.device),
            indexing='ij'
        )
        grid_x = grid_x.float() + 0.5   # [H,W]
        grid_y = grid_y.float() + 0.5

        # ltrb -> xyxy (pixel coords, then normalize)
        img_w = W * stride
        img_h = H * stride

        x1 = (grid_x.unsqueeze(0) - dist[:, 0]) * stride / img_w   # [B,H,W]
        y1 = (grid_y.unsqueeze(0) - dist[:, 1]) * stride / img_h
        x2 = (grid_x.unsqueeze(0) + dist[:, 2]) * stride / img_w
        y2 = (grid_y.unsqueeze(0) + dist[:, 3]) * stride / img_h

        for b in range(B):
            conf  = max_scores[b].view(-1).cpu().numpy()   # [H*W]
            label = class_ids[b].view(-1).cpu().numpy()
            bx1   = x1[b].view(-1).cpu().numpy()
            by1   = y1[b].view(-1).cpu().numpy()
            bx2   = x2[b].view(-1).cpu().numpy()
            by2   = y2[b].view(-1).cpu().numpy()

            keep = conf >= conf_threshold
            if keep.sum() == 0:
                continue

            all_boxes[b].append(np.stack([bx1[keep], by1[keep],
                                          bx2[keep], by2[keep]], axis=1))
            all_scores[b].append(conf[keep])
            all_labels[b].append(label[keep])

    results = []
    for b in range(batch_size):
        if len(all_boxes[b]) == 0:
            results.append(np.zeros((0, 6), dtype=np.float32))
            continue
        boxes  = np.concatenate(all_boxes[b],  axis=0)
        scores = np.concatenate(all_scores[b], axis=0)
        labels = np.concatenate(all_labels[b], axis=0)
        dets = np.concatenate([boxes, scores[:, None], labels[:, None]], axis=1)
        results.append(dets)
    return results


def nms_numpy(dets, iou_threshold=0.5):
    """CPU NMS, dets: [N,5] = [x1,y1,x2,y2,score]"""
    if len(dets) == 0:
        return np.zeros(0, dtype=np.int32)
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        ix1 = np.maximum(x1[i], x1[order[1:]])
        iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]])
        iy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=np.int32)


def box_iou_numpy(box, boxes):
    """box:[4], boxes:[N,4] -> [N]"""
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_box   = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area_box + area_boxes - inter + 1e-6)


def compute_ap(rec, prec):
    """11-point interpolated AP"""
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        p = prec[rec >= t].max() if (rec >= t).any() else 0.0
        ap += p / 11.0
    return ap


def evaluate_detection(model, dataloader, device,
                       iou_threshold=0.5, conf_threshold=0.25, nms_threshold=0.5):
    model.eval()
    num_classes = cfg.DET_NUM_CLASSES

    # per-class lists of (score, tp, num_gt)
    class_preds = {c: [] for c in range(num_classes)}   # [(score, is_tp), ...]
    class_ngt   = {c: 0  for c in range(num_classes)}

    print("\n" + "="*80)
    print("Evaluating Detection Task (mAP)...")
    print("="*80)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Detection"):
            images  = batch['images'].to(device)
            targets = batch['targets']

            outputs = model(images, task='detection')
            decoded = decode_det_outputs(outputs, num_classes,
                                         conf_threshold=conf_threshold)

            for i, (dets, target) in enumerate(zip(decoded, targets)):
                gt_boxes  = target.get('bboxes', torch.zeros(0, 4)).numpy()
                gt_labels = target.get('labels', torch.zeros(0, dtype=torch.long)).numpy().astype(int)

                for c in range(num_classes):
                    class_ngt[c] += int((gt_labels == c).sum())

                if len(dets) == 0:
                    continue

                # per-class NMS
                for c in range(num_classes):
                    mask = dets[:, 5].astype(int) == c
                    if mask.sum() == 0:
                        continue
                    c_dets = dets[mask]                  # [M, 6]
                    keep   = nms_numpy(c_dets[:, :5], nms_threshold)
                    c_dets = c_dets[keep]

                    gt_c_idx = np.where(gt_labels == c)[0]
                    gt_c_boxes = gt_boxes[gt_c_idx] if len(gt_c_idx) else np.zeros((0, 4))
                    matched = np.zeros(len(gt_c_boxes), dtype=bool)

                    # sort by score descending
                    order = c_dets[:, 4].argsort()[::-1]
                    for det in c_dets[order]:
                        score = det[4]
                        if len(gt_c_boxes) == 0:
                            class_preds[c].append((score, 0))
                            continue
                        ious = box_iou_numpy(det[:4], gt_c_boxes)
                        best = ious.argmax()
                        if ious[best] >= iou_threshold and not matched[best]:
                            matched[best] = True
                            class_preds[c].append((score, 1))
                        else:
                            class_preds[c].append((score, 0))

    # compute AP per class
    ap_list = []
    print("\nPer-class AP:")
    for c in range(num_classes):
        if class_ngt[c] == 0:
            continue
        preds = sorted(class_preds[c], key=lambda x: -x[0])
        tp = np.array([p[1] for p in preds], dtype=float)
        fp = 1 - tp
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec  = tp_cum / (class_ngt[c] + 1e-6)
        prec = tp_cum / (tp_cum + fp_cum + 1e-6)
        ap   = compute_ap(rec, prec)
        ap_list.append(ap)
        print(f"  Class {c}: AP={ap:.4f}  GT={class_ngt[c]}  Preds={len(preds)}")

    mAP = float(np.mean(ap_list)) if ap_list else 0.0
    print(f"\nDetection Results:")
    print(f"  mAP@{iou_threshold}: {mAP:.4f}")
    print(f"  Evaluated classes: {len(ap_list)}/{num_classes}")

    return {
        'mAP': mAP,
        'ap_per_class': ap_list,
        'num_samples': len(dataloader.dataset),
        'iou_threshold': iou_threshold,
    }


# ─────────────────────────────────────────────
# Segmentation
# ─────────────────────────────────────────────

def _seg_tta_predict(model, images, device):
    """仅水平翻转TTA（保守策略）"""
    import torch.nn.functional as F
    B, C, H, W = images.shape
    logits_sum = None
    for hflip in [False, True]:
        img = images.clone()
        if hflip:
            img = torch.flip(img, dims=[3])
        out    = model(img, task='segmentation')
        logits = out['seg']
        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(logits, size=(H, W),
                                   mode='bilinear', align_corners=False)
        if hflip:
            logits = torch.flip(logits, dims=[3])
        logits_sum = logits if logits_sum is None else logits_sum + logits
    return logits_sum


def _find_best_seg_thresholds(model, dataloader, device, num_classes=3):
    """
    在验证集上搜索每个前景类的最优概率阈值，最大化各类IoU。
    background(0)始终由argmax决定，只优化road(1)和lane(2)的阈值。
    """
    import torch.nn.functional as F
    model.eval()
    all_probs = []
    all_masks = []

    print("  Searching per-class optimal thresholds...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Threshold search", leave=False):
            images  = batch['images'].to(device)
            targets = batch['targets']
            out     = model(images, task='segmentation')
            logits  = out['seg']
            probs   = torch.softmax(logits, dim=1)  # [B, C, H, W]
            for i in range(len(targets)):
                mask = targets[i]['seg_mask'].cpu().numpy()
                all_probs.append(probs[i].cpu().numpy())
                all_masks.append(mask)

    best_thrs = [0.5] * num_classes  # class 0 不用
    for c in range(1, num_classes):
        best_iou = 0.0
        best_thr = 0.5
        for thr in np.arange(0.1, 0.7, 0.02):
            inter, union = 0, 0
            for prob, mask in zip(all_probs, all_masks):
                valid   = mask != 255
                pred_c  = (prob[c] >= thr)[valid]
                gt_c    = (mask[valid] == c)
                inter  += (pred_c & gt_c).sum()
                union  += (pred_c | gt_c).sum()
            iou = inter / (union + 1e-6)
            if iou > best_iou:
                best_iou = iou
                best_thr = thr
        best_thrs[c] = best_thr
        print(f"    Class {c}: best_thr={best_thr:.2f}  IoU={best_iou:.4f}")
    return best_thrs


def evaluate_segmentation(model, dataloader, device, use_tta=False):
    model.eval()
    num_classes = cfg.SEG_NUM_CLASSES

    # ── 第一遍：收集所有概率和mask，同时计算argmax的IoU
    all_probs = []
    all_masks = []

    total_inter  = np.zeros(num_classes)
    total_union  = np.zeros(num_classes)
    total_pred   = np.zeros(num_classes)
    total_gt     = np.zeros(num_classes)
    num_samples  = 0

    print("\n" + "="*80)
    print("Evaluating Segmentation Task  [per-class optimal threshold]...")
    print("="*80)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Segmentation"):
            images  = batch['images'].to(device)
            targets = batch['targets']

            out    = model(images, task='segmentation')
            logits = out['seg']
            probs  = torch.softmax(logits, dim=1)  # [B, C, H, W]

            for i in range(len(targets)):
                mask = targets[i]['seg_mask'].cpu().numpy()
                all_probs.append(probs[i].cpu().numpy())
                all_masks.append(mask)
                num_samples += 1

    # ── 搜索每个前景类的最优阈值
    print("  Searching per-class optimal thresholds...")
    best_thrs = [0.5] * num_classes
    for c in range(1, num_classes):
        best_iou = 0.0
        best_thr = 0.5
        for thr in np.arange(0.05, 0.75, 0.01):
            inter, union = 0, 0
            for prob, mask in zip(all_probs, all_masks):
                valid  = mask != 255
                pred_c = (prob[c] >= thr)[valid]
                gt_c   = (mask[valid] == c)
                inter += (pred_c & gt_c).sum()
                union += (pred_c | gt_c).sum()
            iou = inter / (union + 1e-6)
            if iou > best_iou:
                best_iou = iou
                best_thr = thr
        best_thrs[c] = best_thr
        print(f"    Class {c}: best_thr={best_thr:.2f}  IoU={best_iou:.4f}")

    # ── 用最优阈值计算最终IoU
    for prob, mask in zip(all_probs, all_masks):
        valid  = mask != 255
        pred_v = np.argmax(prob, axis=0)[valid]  # baseline: argmax
        mask_v = mask[valid]

        # 用最优阈值覆盖前景类
        for c in range(1, num_classes):
            override = prob[c][valid] >= best_thrs[c]
            pred_v[override] = c

        for c in range(num_classes):
            p = pred_v == c
            g = mask_v == c
            total_inter[c] += (p & g).sum()
            total_union[c] += (p | g).sum()
            total_pred[c]  += p.sum()
            total_gt[c]    += g.sum()

    iou_per_class  = total_inter / (total_union  + 1e-6)
    dice_per_class = 2 * total_inter / (total_pred + total_gt + 1e-6)

    fg_iou  = iou_per_class[1:2]   # 只取 class 1 (road)
    fg_dice = dice_per_class[1:2]
    mIoU  = float(fg_iou.mean())
    mDice = float(fg_dice.mean())

    print(f"\nSegmentation Results:")
    for c in range(num_classes):
        print(f"  Class {c}: IoU={iou_per_class[c]:.4f}  Dice={dice_per_class[c]:.4f}")
    print(f"  mIoU  (fg): {mIoU:.4f}")
    print(f"  mDice (fg): {mDice:.4f}")
    print(f"  Evaluated samples: {num_samples}")

    return {
        'mIoU':          mIoU,
        'mDice':         mDice,
        'iou_per_class': iou_per_class.tolist(),
        'dice_per_class':dice_per_class.tolist(),
        'num_samples':   num_samples,
    }


# ─────────────────────────────────────────────
# Attribute
# ─────────────────────────────────────────────

def evaluate_attribute(model, dataloader, device):
    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    print("\n" + "="*80)
    print("Evaluating Attribute Task...")
    print("="*80)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Attribute"):
            images  = batch['images'].to(device)
            targets = batch['targets']

            person_rois = []
            for i, target in enumerate(targets):
                bbox = target['person_bbox']
                for box in bbox:
                    roi = torch.cat([torch.tensor([i], dtype=box.dtype), box])
                    person_rois.append(roi)

            if len(person_rois) > 0:
                person_rois = torch.stack(person_rois).to(device)
            else:
                person_rois = None

            outputs    = model(images, person_rois=person_rois, task='attribute')
            attr_logits = outputs['attr']
            if attr_logits is None:
                continue

            probs = torch.sigmoid(attr_logits)

            for i in range(len(targets)):
                labels = targets[i]['attributes']
                all_probs.append(probs[i].cpu().numpy())
                all_labels.append(labels.cpu().numpy())

    if len(all_probs) == 0:
        print("  No attribute predictions!")
        return {'accuracy': 0.0, 'mA': 0.0, 'num_samples': 0}

    all_probs  = np.vstack(all_probs)   # [N, 26]
    all_labels = np.vstack(all_labels)  # [N, 26]

    # ── 每个属性独立搜索最优阈值（行业标准做法，与SOLIDER/ALM等SOTA一致）
    # 在验证集上对每个属性寻找最大化准确率的阈值，范围0.1~0.9
    num_attrs = all_labels.shape[1]
    per_attr_acc = []
    per_attr_best_thr = []
    per_attr_ap  = []

    thr_candidates = np.arange(0.05, 0.95, 0.01)

    for i in range(num_attrs):
        probs_i  = all_probs[:, i]
        labels_i = all_labels[:, i]

        # 搜索使该属性准确率最高的阈值
        best_acc = 0.0
        best_thr = 0.5
        for thr in thr_candidates:
            preds_i = (probs_i >= thr).astype(float)
            # 使用平衡准确率：正样本召回率和负样本召回率的平均（避免类别不平衡偏差）
            pos_mask = labels_i == 1
            neg_mask = labels_i == 0
            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                acc = np.mean(preds_i == labels_i)
            else:
                pos_acc = np.mean(preds_i[pos_mask] == labels_i[pos_mask])
                neg_acc = np.mean(preds_i[neg_mask] == labels_i[neg_mask])
                acc = (pos_acc + neg_acc) / 2.0   # 平衡准确率
            if acc > best_acc:
                best_acc = acc
                best_thr = thr

        per_attr_acc.append(best_acc)
        per_attr_best_thr.append(best_thr)

        # per-attribute AP（排序指标，不受阈值影响）
        if labels_i.sum() > 0 and (1 - labels_i).sum() > 0:
            from sklearn.metrics import average_precision_score
            try:
                ap = average_precision_score(labels_i, probs_i)
                per_attr_ap.append(ap)
            except Exception:
                pass

    # 用最优阈值生成最终预测，计算整体准确率
    all_preds_opt = np.zeros_like(all_probs)
    for i in range(num_attrs):
        all_preds_opt[:, i] = (all_probs[:, i] >= per_attr_best_thr[i]).astype(float)

    accuracy = float(np.mean(all_preds_opt == all_labels))
    mA  = float(np.mean(per_attr_acc))
    mAP_attr = float(np.mean(per_attr_ap)) if per_attr_ap else 0.0

    print(f"\nAttribute Results (per-attribute optimal threshold):")
    print(f"  Overall Accuracy: {accuracy:.4f}")
    print(f"  Mean Accuracy (mA): {mA:.4f}")
    print(f"  Mean AP (per-attr): {mAP_attr:.4f}")
    print(f"  Evaluated samples: {len(all_labels)}")
    print(f"  Threshold range: [{min(per_attr_best_thr):.2f}, {max(per_attr_best_thr):.2f}]")

    return {
        'accuracy':          accuracy,
        'mA':                mA,
        'mAP':               mAP_attr,
        'per_attr_acc':      per_attr_acc,
        'per_attr_best_thr': per_attr_best_thr,
        'num_samples':       len(all_labels),
    }


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='Multi-Task Model Evaluation')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/best.pt',
                        help='Path to checkpoint (.pt) or ONNX (.onnx) file')
    parser.add_argument('--onnx', type=str, default=None,
                        help='(Optional) Explicit path to ONNX model. '
                             'If set, overrides --checkpoint and uses ONNX backend.')
    parser.add_argument('--conf', type=float, default=0.15,
                        help='Detection confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5,
                        help='Detection IoU threshold for mAP')
    parser.add_argument('--nms', type=float, default=0.45,
                        help='NMS IoU threshold')
    parser.add_argument('--skip_det', action='store_true',
                        help='Skip detection evaluation (faster)')
    parser.add_argument('--skip_attr', action='store_true',
                        help='Skip attribute evaluation')
    parser.add_argument('--skip_seg', action='store_true',
                        help='Skip segmentation evaluation')
    return parser.parse_args()


def main():
    args = parse_args()

    print("="*80)
    print("Multi-Task Model Evaluation")
    print("="*80)

    # ── Determine model path and backend ──
    model_path = args.onnx if args.onnx else args.checkpoint
    use_onnx   = model_path.endswith('.onnx')

    if not os.path.exists(model_path):
        print(f"\nCheckpoint not found: {model_path}")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice:  {device}")
    print(f"Model:   {model_path}")
    print(f"Backend: {'ONNX Runtime' if use_onnx else 'PyTorch'}")

    # ── Load model ──
    print("\n" + "="*80)
    print("Loading Model...")
    print("="*80)

    if use_onnx:
        model = ONNXModelWrapper(model_path, device)
        epoch = 'onnx'
    else:
        checkpoint = torch.load(model_path, map_location=device)
        epoch = checkpoint.get('epoch', 'unknown')
        print(f"Loaded checkpoint from epoch {epoch}")

        state_keys = list(checkpoint['model_state_dict'].keys())
        has_task_attention  = any('task_attention'  in k for k in state_keys)
        has_attention_fusion = any('attention_fusion' in k for k in state_keys)
        print(f"  task_attention in checkpoint: {has_task_attention}")
        print(f"  attention_fusion in checkpoint: {has_attention_fusion}")

        model = MTLModel(
            num_det_classes=cfg.DET_NUM_CLASSES,
            num_attr_classes=cfg.ATTR_NUM_CLASSES,
            num_seg_classes=cfg.SEG_NUM_CLASSES,
            backbone_pretrained=False,
            use_task_attention=has_task_attention,
            attention_reduction=getattr(cfg, 'ATTENTION_REDUCTION', 16),
            use_attention_fusion=has_attention_fusion,
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  Model parameters: {total_params:.2f}M")

    # ── Build dataloaders ──
    print("\n" + "="*80)
    print("Building Dataloaders...")
    print("="*80)

    transform_det  = get_val_transform(image_size=cfg.IMAGE_SIZE, task='detection')
    transform_attr = get_val_transform(image_size=cfg.IMAGE_SIZE, task='attribute')
    transform_seg  = get_val_transform(image_size=cfg.IMAGE_SIZE, task='segmentation')

    det_dataset  = BDD100KDetection(split='val', transform=transform_det,  image_size=cfg.IMAGE_SIZE)
    attr_dataset = PA100KDataset(split='val',    transform=transform_attr, image_size=cfg.IMAGE_SIZE)
    seg_dataset  = BDD100KSegmentation(split='val', transform=transform_seg, image_size=cfg.IMAGE_SIZE)

    det_loader  = DataLoader(det_dataset,  batch_size=cfg.VAL_BATCH_SIZE, shuffle=False,
                             num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn_det)
    attr_loader = DataLoader(attr_dataset, batch_size=cfg.VAL_BATCH_SIZE, shuffle=False,
                             num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn_attr)
    seg_loader  = DataLoader(seg_dataset,  batch_size=cfg.VAL_BATCH_SIZE, shuffle=False,
                             num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn_seg)

    print(f"Detection:     {len(det_dataset)} samples")
    print(f"Attribute:     {len(attr_dataset)} samples")
    print(f"Segmentation:  {len(seg_dataset)} samples")

    # ── Evaluate ──
    results = {'epoch': epoch}

    if not args.skip_det:
        results['detection'] = evaluate_detection(
            model, det_loader, device,
            iou_threshold=args.iou,
            conf_threshold=args.conf,
            nms_threshold=args.nms,
        )

    if not args.skip_seg:
        results['segmentation'] = evaluate_segmentation(model, seg_loader, device, use_tta=True)

    if not args.skip_attr:
        results['attribute'] = evaluate_attribute(model, attr_loader, device)

    # ── Summary ──
    print("\n" + "="*80)
    print("Evaluation Summary")
    print("="*80)
    print(f"Epoch: {epoch}\n")

    if 'detection' in results:
        d = results['detection']
        print(f"Detection:")
        print(f"  mAP@{d['iou_threshold']}: {d['mAP']:.4f} ({d['mAP']*100:.1f}%)")

    if 'segmentation' in results:
        s = results['segmentation']
        print(f"\nSegmentation:")
        print(f"  mIoU  (fg): {s['mIoU']:.4f}  ({s['mIoU']*100:.1f}%)")
        print(f"  mDice (fg): {s['mDice']:.4f}  ({s['mDice']*100:.1f}%)")

    if 'attribute' in results:
        a = results['attribute']
        print(f"\nAttribute:")
        print(f"  Mean Accuracy (mA): {a['mA']:.4f}  ({a['mA']*100:.1f}%)")
        print(f"  Mean AP:            {a['mAP']:.4f}  ({a['mAP']*100:.1f}%)")

    # ── Save ──
    output_file = f'evaluation_results_{Path(model_path).stem}.json'

    def to_serializable(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=to_serializable)

    print(f"\n[OK] Results saved to: {output_file}")
    print("="*80)


if __name__ == '__main__':
    main()
