import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred, target):
        """二分类Focal Loss，pred为logits"""
        pred_sigmoid = pred.sigmoid()
        target = target.type_as(pred)

        # 数值稳定：避免log(0)
        pt = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)
        pt = pt.clamp(min=1e-6, max=1.0 - 1e-6)

        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight = (1 - pt) ** self.gamma
        loss = -alpha_t * focal_weight * pt.log()

        return loss


def bbox_iou(box1, box2, xywh=False, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
    """计算IoU/GIoU/DIoU/CIoU"""
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1 / 2, x1 + w1 / 2, y1 - h1 / 2, y1 + h1 / 2
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2 / 2, x2 + w2 / 2, y2 - h2 / 2, y2 + h2 / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp(0)

    union = w1 * h1 + w2 * h2 - inter + eps

    iou = inter / union

    if CIoU or DIoU or GIoU:
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)

        if CIoU or DIoU:
            c2 = cw ** 2 + ch ** 2 + eps
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4

            if CIoU:
                v = (4 / math.pi ** 2) * (torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps))) ** 2
                with torch.no_grad():
                    alpha = v / (v - iou + (1 + eps))
                return iou - (rho2 / c2 + v * alpha)
            else:  # DIoU
                return iou - rho2 / c2

        else:  # GIoU
            c_area = cw * ch + eps
            return iou - (c_area - union) / c_area

    return iou


class DetectionLoss(nn.Module):
    """
    改进的检测损失：
    1. 多尺度特征全部参与损失计算（P3/P4/P5）
    2. CIoU损失替代L1损失
    3. 多正样本匹配：中心点 + 邻域扩展
    4. Focal Loss用于分类
    """

    def __init__(
        self,
        num_classes=2,
        reg_max=16,
        gamma=2.0,
        alpha=0.25,
        box_weight=7.5,
        cls_weight=1.0,
        dfl_weight=1.5,
        strides=(8, 16, 32),
        center_radius=1.5,  # 多正样本匹配的中心半径
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.dfl_weight = dfl_weight
        self.strides = strides
        self.center_radius = center_radius

        self.focal_loss = FocalLoss(gamma=gamma, alpha=alpha)
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

    def _get_positive_masks(self, gt_bboxes, gt_labels, H, W, stride, device):
        """
        多正样本匹配：为每个GT分配多个正样本位置
        在中心点周围 center_radius 范围内的网格都作为正样本
        """
        num_gt = len(gt_bboxes)
        if num_gt == 0:
            return (torch.zeros(self.num_classes, H, W, device=device),
                    torch.zeros(num_gt, H, W, dtype=torch.bool, device=device))

        # GT中心点映射到特征图坐标
        gt_cx = ((gt_bboxes[:, 0] + gt_bboxes[:, 2]) / 2 * W).clamp(0, W - 1)
        gt_cy = ((gt_bboxes[:, 1] + gt_bboxes[:, 3]) / 2 * H).clamp(0, H - 1)

        # 根据GT大小筛选：大目标分配给低分辨率层，小目标分配给高分辨率层
        gt_w = (gt_bboxes[:, 2] - gt_bboxes[:, 0]) * W * stride  # 像素级宽度
        gt_h = (gt_bboxes[:, 3] - gt_bboxes[:, 1]) * H * stride  # 像素级高度
        gt_size = torch.sqrt(gt_w * gt_h)  # 目标尺度

        # 尺度匹配：stride=8 匹配小目标, stride=16 中目标, stride=32 大目标
        if stride == 8:
            scale_mask = gt_size < 96
        elif stride == 16:
            scale_mask = (gt_size >= 32) & (gt_size < 256)
        else:  # stride == 32
            scale_mask = gt_size >= 96

        # 如果没有目标匹配到这个尺度，放宽条件，允许所有目标
        if not scale_mask.any():
            scale_mask = torch.ones(num_gt, dtype=torch.bool, device=device)

        cls_target = torch.zeros(self.num_classes, H, W, device=device)
        gt_assignment = torch.zeros(num_gt, H, W, dtype=torch.bool, device=device)

        for obj_idx in range(num_gt):
            if not scale_mask[obj_idx]:
                continue

            label = gt_labels[obj_idx].long().item()
            cx = gt_cx[obj_idx]
            cy = gt_cy[obj_idx]

            if label < 0 or label >= self.num_classes:
                continue

            # 中心点 + 邻域扩展
            r = self.center_radius
            x_min = max(0, int(cx - r))
            x_max = min(W, int(cx + r) + 1)
            y_min = max(0, int(cy - r))
            y_max = min(H, int(cy + r) + 1)

            cls_target[label, y_min:y_max, x_min:x_max] = 1.0
            gt_assignment[obj_idx, y_min:y_max, x_min:x_max] = True

        return cls_target, gt_assignment

    def _compute_ciou_loss(self, bbox_pred, gt_bboxes, gt_assignment, H, W):
        """使用CIoU损失计算边框回归损失"""
        num_gt = gt_assignment.shape[0]
        total_ciou_loss = torch.tensor(0.0, device=bbox_pred.device, dtype=torch.float32)
        num_pos_boxes = 0

        for obj_idx in range(num_gt):
            pos_mask = gt_assignment[obj_idx]  # [H, W]
            if not pos_mask.any():
                continue

            # 获取正样本位置的预测框
            pos_pred = bbox_pred[:, pos_mask]  # [4, N_pos]
            pos_pred = pos_pred.permute(1, 0)  # [N_pos, 4]

            # GT框（归一化坐标，扩展到与pos_pred同尺寸）
            gt_box = gt_bboxes[obj_idx].unsqueeze(0)  # [1, 4]

            # 将预测框转换为归一化坐标（预测的是特征图上的坐标偏移）
            pos_ys, pos_xs = torch.where(pos_mask)
            # 预测格式：(x1, y1, x2, y2) 相对于网格点的偏移
            pred_x1 = (pos_xs.float() - pos_pred[:, 0]) / W
            pred_y1 = (pos_ys.float() - pos_pred[:, 1]) / H
            pred_x2 = (pos_xs.float() + pos_pred[:, 2]) / W
            pred_y2 = (pos_ys.float() + pos_pred[:, 3]) / H

            pred_boxes = torch.stack([pred_x1, pred_y1, pred_x2, pred_y2], dim=-1)  # [N_pos, 4]
            pred_boxes = pred_boxes.clamp(0, 1)

            gt_boxes_expanded = gt_box.expand_as(pred_boxes)  # [N_pos, 4]

            # CIoU损失
            ciou = bbox_iou(pred_boxes, gt_boxes_expanded, CIoU=True)  # [N_pos, 1]
            ciou_loss = (1.0 - ciou).mean()

            total_ciou_loss = total_ciou_loss + ciou_loss
            num_pos_boxes += 1

        if num_pos_boxes > 0:
            total_ciou_loss = total_ciou_loss / num_pos_boxes

        return total_ciou_loss

    def forward(self, preds, targets):
        """
        多尺度检测损失计算
        preds: {'det_cls': [P3_cls, P4_cls, P5_cls], 'det_bbox': [P3_bbox, P4_bbox, P5_bbox]}
        targets: list of dicts with 'bboxes' (normalized) and 'labels'
        """
        device = preds['det_bbox'][0].device
        num_levels = len(preds['det_cls'])

        if targets is None or len(targets) == 0:
            zero_loss = torch.tensor(0.0, device=device, requires_grad=True)
            return {
                'det_loss': zero_loss,
                'det_cls_loss': zero_loss,
                'det_bbox_loss': zero_loss
            }

        has_targets = any(len(t.get('bboxes', [])) > 0 for t in targets)

        if not has_targets:
            # 无目标：只计算分类损失（全负样本）
            cls_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            for i in range(num_levels):
                cls_pred = preds['det_cls'][i]
                cls_target = torch.zeros_like(cls_pred)
                cls_loss = cls_loss + self.bce_loss(cls_pred, cls_target).mean()
            cls_loss = cls_loss / num_levels

            total_loss = self.cls_weight * cls_loss
            return {
                'det_loss': total_loss,
                'det_cls_loss': cls_loss.detach(),
                'det_bbox_loss': torch.tensor(0.0, device=device)
            }

        B = preds['det_cls'][0].shape[0]
        total_cls_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        total_bbox_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        total_pos = 0

        # 遍历每个尺度
        for level_idx in range(num_levels):
            cls_pred = preds['det_cls'][level_idx]   # [B, C, H, W]
            bbox_pred = preds['det_bbox'][level_idx]  # [B, 4, H, W]
            stride = self.strides[level_idx]
            _, C, H, W = cls_pred.shape

            level_cls_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            level_bbox_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

            for batch_idx in range(B):
                target_dict = targets[batch_idx]
                gt_bboxes = target_dict.get('bboxes', torch.empty(0, 4, device=device))
                gt_labels = target_dict.get('labels', torch.empty(0, device=device, dtype=torch.long))

                if not isinstance(gt_bboxes, torch.Tensor):
                    gt_bboxes = torch.tensor(gt_bboxes, device=device, dtype=torch.float32)
                if not isinstance(gt_labels, torch.Tensor):
                    gt_labels = torch.tensor(gt_labels, device=device, dtype=torch.long)

                gt_bboxes = gt_bboxes.to(device)
                gt_labels = gt_labels.to(device)

                # 多正样本匹配
                cls_target, gt_assignment = self._get_positive_masks(
                    gt_bboxes, gt_labels, H, W, stride, device
                )

                # ---- 分类损失：Focal Loss ----
                focal = self.focal_loss(cls_pred[batch_idx], cls_target)  # [C, H, W]
                level_cls_loss = level_cls_loss + focal.mean()

                # ---- 边框回归损失：CIoU ----
                if gt_assignment.any():
                    ciou_loss = self._compute_ciou_loss(
                        bbox_pred[batch_idx], gt_bboxes, gt_assignment, H, W
                    )
                    level_bbox_loss = level_bbox_loss + ciou_loss
                    total_pos += gt_assignment.any(dim=-1).any(dim=-1).sum().item()

            # 按batch平均
            level_cls_loss = level_cls_loss / max(B, 1)
            level_bbox_loss = level_bbox_loss / max(B, 1)

            total_cls_loss = total_cls_loss + level_cls_loss
            total_bbox_loss = total_bbox_loss + level_bbox_loss

        # 按尺度平均
        total_cls_loss = total_cls_loss / num_levels
        total_bbox_loss = total_bbox_loss / max(num_levels, 1)

        total_loss = self.cls_weight * total_cls_loss + self.box_weight * total_bbox_loss

        # 安全检查
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"[WARNING] Detection Loss is NaN/Inf! cls={total_cls_loss.item():.4f}, "
                  f"bbox={total_bbox_loss.item():.4f}, num_pos={total_pos}")
            total_loss = torch.tensor(1e-4, device=device, requires_grad=True)

        return {
            'det_loss': total_loss,
            'det_cls_loss': total_cls_loss.detach() if isinstance(total_cls_loss, torch.Tensor) else torch.tensor(total_cls_loss, device=device),
            'det_bbox_loss': total_bbox_loss.detach() if isinstance(total_bbox_loss, torch.Tensor) else torch.tensor(total_bbox_loss, device=device)
        }


if __name__ == '__main__':
    det_loss_fn = DetectionLoss(num_classes=2, reg_max=16)

    preds = {
        'det_bbox': [
            torch.randn(2, 4, 80, 80),
            torch.randn(2, 4, 40, 40),
            torch.randn(2, 4, 20, 20),
        ],
        'det_cls': [
            torch.randn(2, 2, 80, 80),
            torch.randn(2, 2, 40, 40),
            torch.randn(2, 2, 20, 20),
        ],
        'det_dist': [
            torch.randn(2, 64, 80, 80),
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 64, 20, 20),
        ]
    }

    targets = [
        {
            'bboxes': torch.tensor([[0.2, 0.3, 0.5, 0.7], [0.6, 0.1, 0.8, 0.4]]),
            'labels': torch.tensor([0, 1])
        },
        {
            'bboxes': torch.tensor([[0.1, 0.2, 0.3, 0.5]]),
            'labels': torch.tensor([0])
        }
    ]

    losses = det_loss_fn(preds, targets)
    print("Detection Loss Test (Multi-Scale + CIoU):")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")

    # 测试无目标
    losses_empty = det_loss_fn(preds, None)
    print("\nEmpty targets test:")
    for k, v in losses_empty.items():
        print(f"  {k}: {v.item():.4f}")
