"""
生成PA100K数据集的检测ROI
使用训练好的检测模型提取person边界框，替换全图ROI
"""
import os
import sys
import torch
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from configs.config import cfg
from models.mtl_model import MTLModel
from data.transforms import get_val_transform
import torchvision.transforms as T


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    print(f"Loading model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = MTLModel(
        num_det_classes=cfg.DET_NUM_CLASSES,
        num_attr_classes=cfg.ATTR_NUM_CLASSES,
        num_seg_classes=cfg.SEG_NUM_CLASSES,
        backbone_pretrained=False,
        use_task_attention=getattr(cfg, 'USE_TASK_ATTENTION', False),
        attention_reduction=getattr(cfg, 'ATTENTION_REDUCTION', 16),
        use_attention_fusion=getattr(cfg, 'USE_ATTENTION_FUSION', True),
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    return model


def detect_persons(model, image_path, device, conf_threshold=0.3):
    """
    对单张图像进行检测，返回person边界框

    Returns:
        list of [x1, y1, x2, y2, conf]: person边界框列表
    """
    image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = image.size

    # 使用验证集transform
    transform = get_val_transform(image_size=cfg.IMAGE_SIZE, task='detection')
    transformed = transform(image=np.array(image))
    image_tensor = transformed['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor, task='detection')

    # 解析检测结果
    # outputs包含: det_bbox, det_cls, det_dist
    bbox_preds = outputs['det_bbox']  # [B, N, 4]
    cls_preds = outputs['det_cls']    # [B, N, num_classes]

    # 简化处理：取置信度最高的检测框
    # 这里需要根据实际的检测头输出格式调整
    # 假设cls_preds是logits，需要sigmoid
    cls_scores = torch.sigmoid(cls_preds[0])  # [N, num_classes]

    # person类别是class 0
    person_scores = cls_scores[:, 0]  # [N]

    # 筛选置信度高于阈值的检测框
    valid_mask = person_scores > conf_threshold
    valid_bboxes = bbox_preds[0][valid_mask]  # [M, 4]
    valid_scores = person_scores[valid_mask]   # [M]

    if len(valid_bboxes) == 0:
        # 没有检测到person，返回全图
        return [[0, 0, orig_w, orig_h, 0.0]]

    # 将归一化坐标转换为绝对坐标
    # 假设bbox格式是 [cx, cy, w, h] 归一化
    bboxes_abs = []
    for bbox, score in zip(valid_bboxes, valid_scores):
        cx, cy, w, h = bbox.cpu().numpy()
        x1 = max(0, (cx - w/2) * orig_w)
        y1 = max(0, (cy - h/2) * orig_h)
        x2 = min(orig_w, (cx + w/2) * orig_w)
        y2 = min(orig_h, (cy + h/2) * orig_h)
        bboxes_abs.append([float(x1), float(y1), float(x2), float(y2), float(score)])

    return bboxes_abs


def generate_rois_for_dataset(model, split, device, output_file):
    """
    为整个数据集生成检测ROI

    Args:
        split: 'train' or 'val'
        output_file: 输出JSON文件路径
    """
    from data.pa100k_dataset import PA100KDataset

    # 加载数据集（不使用transform，直接读取原图）
    dataset = PA100KDataset(split=split, transform=None, image_size=cfg.IMAGE_SIZE)

    print(f"\n{'='*80}")
    print(f"Generating Detection ROIs for PA100K {split} set")
    print(f"{'='*80}")
    print(f"Total images: {len(dataset)}")

    rois_dict = {}

    for idx in tqdm(range(len(dataset)), desc=f"Processing {split}"):
        img_name = dataset.image_names[idx]
        img_path = dataset.img_dir / img_name

        try:
            bboxes = detect_persons(model, img_path, device)
            rois_dict[img_name] = bboxes
        except Exception as e:
            print(f"\nError processing {img_name}: {e}")
            # 使用全图作为fallback
            image = Image.open(img_path)
            w, h = image.size
            rois_dict[img_name] = [[0, 0, w, h, 0.0]]

    # 保存结果
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(rois_dict, f, indent=2)

    print(f"\n✅ ROIs saved to: {output_path}")

    # 统计信息
    num_with_detection = sum(1 for bboxes in rois_dict.values() if bboxes[0][4] > 0)
    num_fallback = len(rois_dict) - num_with_detection
    avg_persons = np.mean([len(bboxes) for bboxes in rois_dict.values()])

    print(f"\nStatistics:")
    print(f"  Images with detection: {num_with_detection} ({num_with_detection/len(rois_dict)*100:.1f}%)")
    print(f"  Images using fallback: {num_fallback} ({num_fallback/len(rois_dict)*100:.1f}%)")
    print(f"  Average persons per image: {avg_persons:.2f}")


def main():
    # 使用Epoch 24的checkpoint（best.pt）
    checkpoint_path = '/root/autodl-tmp/new_task/checkpoints_stage3/best.pt'

    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载模型
    model = load_model(checkpoint_path, device)

    # 生成训练集ROI
    generate_rois_for_dataset(
        model,
        split='train',
        device=device,
        output_file='data/pa100k_detection_rois_train.json'
    )

    # 生成验证集ROI
    generate_rois_for_dataset(
        model,
        split='val',
        device=device,
        output_file='data/pa100k_detection_rois_val.json'
    )

    print(f"\n{'='*80}")
    print("✅ Detection ROI generation completed!")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
