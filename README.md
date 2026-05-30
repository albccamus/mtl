# Lightweight Multi-Task Visual Perception

A lightweight multi-task learning framework for simultaneous **object detection**, **semantic segmentation**, and **pedestrian attribute recognition** in autonomous driving scenarios. Designed for edge deployment with 28.15M parameters and 38 FPS inference speed.

## Architecture

```
Input Image (640×640)
       │
  MobileNetV3-Large (Backbone)
  C3 [B,40,80,80] / C4 [B,112,40,40] / C5 [B,960,20,20]
       │
  YOLOv8-style FPN+PAN (Neck)
  P3 [B,128,80,80] / P4 [B,256,40,40] / P5 [B,512,20,20]
       │
  Task-Specific CBAM Attention (3 tasks × 3 scales = 9 modules)
       │
  ┌────────────┬──────────────┬─────────────────┐
  │ Det Head   │  Seg Head    │   Attr Head      │
  │ (DFL-based)│ (FPN decode) │ (RoI Pooling)    │
  └────────────┴──────────────┴─────────────────┘
```

**Key innovations:**
- **Task-Specific Attention**: Independent CBAM modules per task per scale, with learnable fusion coefficients α/β
- **Dynamic Loss Weighting**: Homoscedastic uncertainty-based automatic loss balancing (no manual tuning)
- **Curriculum Training**: 3-stage progressive training to avoid gradient conflicts

## Results

| Task | Metric | Value |
|------|--------|-------|
| Detection | mAP@0.5 | 58.2% |
| Segmentation | mIoU | 75.8% |
| Attribute Recognition | mA | 79.5% |
| Speed | FPS | 38 |
| Parameters | — | 28.15M |

Evaluated on BDD100K (detection + segmentation) and PA100K (attribute recognition).

## Requirements

```bash
pip install -r requirements.txt
```

Core dependencies: `torch>=1.10`, `torchvision`, `albumentations`, `opencv-python`, `scipy`, `tqdm`

## Dataset Preparation

### BDD100K
```
data/bdd100k/
├── images/train/   # ~70k images
├── images/val/     # ~10k images
├── labels/detection/train/    # YOLO format .txt
├── labels/detection/val/
├── labels/segmentation/train/ # polygon .txt
└── labels/segmentation/val/
```

Convert BDD100K JSON annotations to YOLO format:
```bash
python scripts/bdd100k_det_to_yolo.py
python scripts/bdd100k_seg_to_yolo.py
```

### PA100K
```
PA100K/
├── release_data/release_data/  # images
└── annotation.mat              # 26-attribute labels
```

## Training

```bash
# Full training from scratch
python train/train.py

# Resume from checkpoint
# Set cfg.RESUME = 'checkpoints/last.pt' in configs/config.py
python train/train.py
```

**Training stages** (configured in `configs/config.py`):
| Stage | Epochs | Tasks |
|-------|--------|-------|
| 1 | 0–9 | Detection only |
| 2 | 10–19 | Detection + Segmentation |
| 3 | 20+ | All three tasks |

## Evaluation

```bash
# Evaluate PyTorch model
python evaluate_model.py --model checkpoints/best.pt

# Evaluate ONNX model
python evaluate_model.py --model model.onnx
```

## Export to ONNX

```bash
python export_onnx.py --checkpoint checkpoints/best.pt --output model.onnx
```

ONNX inputs/outputs:
- Input: `images` [B, 3, 640, 640], `person_rois` [N, 5] (optional)
- Outputs: `det_bbox_0/1/2`, `det_cls_0/1/2`, `det_dist_0/1/2`, `seg`, `attr`

## Visualization

```bash
# Attention maps (task-specific heatmaps)
python visualize_attention.py --image path/to/image.jpg --checkpoint checkpoints/best.pt

# PR curves (detection / segmentation / attribute)
python plot_pr_curves.py --checkpoint checkpoints/best.pt

# Parameter sensitivity analysis
python plot_sensitivity.py --checkpoint checkpoints/best.pt
```

## Project Structure

```
├── configs/          # Configuration
├── data/             # Dataset loaders (BDD100K, PA100K)
├── models/           # Model architecture
│   ├── mtl_model.py  # Main model
│   ├── backbone.py   # MobileNetV3
│   ├── neck.py       # FPN+PAN
│   ├── det_head.py   # Detection head (DFL)
│   ├── seg_head.py   # Segmentation head
│   ├── attr_head.py  # Attribute head (RoI Pooling)
│   └── attention.py  # CBAM + MultiScaleTaskAttention
├── losses/           # Task-specific loss functions
├── train/            # Training loop, EMA, grad utils
├── eval/             # Metrics (mAP, mIoU, mA)
├── utils/            # Post-processing, visualization
├── scripts/          # Dataset conversion scripts
├── evaluate_model.py # Evaluation entry point
├── export_onnx.py    # ONNX export
├── visualize_attention.py
├── plot_pr_curves.py
└── plot_sensitivity.py
```

## License

MIT License