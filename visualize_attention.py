"""
Attention Map Visualization for Multi-Task Learning Model
=========================================================
Hooks into SpatialAttention modules inside MultiScaleTaskAttention to capture
per-task, per-scale attention weights, then renders a 4-panel figure:
  [Original image | Detection attn | Segmentation attn | Attribute attn]

Usage
-----
# Single image, default checkpoint
python visualize_attention.py --image path/to/image.jpg

# Custom checkpoint & output dir
python visualize_attention.py --image path/to/image.jpg \
    --checkpoint runs/checkpoints/best.pt \
    --out_dir visualizations/attention

# Batch: process every jpg/png under a directory
python visualize_attention.py --image_dir path/to/images/ --n 8
"""

import os
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use('Agg')           # headless-safe
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent))

from configs.config import cfg
from models.mtl_model import MTLModel
from models.attention import SpatialAttention


# ─────────────────────────────────────────────────────────────
# Task metadata
# ─────────────────────────────────────────────────────────────
TASKS = [
    {'name': 'detection',     'task_id': 0, 'color': '#E74C3C', 'label': 'Detection'},
    {'name': 'attribute',     'task_id': 1, 'color': '#27AE60', 'label': 'Attribute'},
    {'name': 'segmentation',  'task_id': 2, 'color': '#2980B9', 'label': 'Segmentation'},
]

TASK_STR_MAP = {
    'detection':    'detection',
    'attribute':    'attribute',
    'segmentation': 'det+seg',    # model needs det+seg to run seg head
}


# ─────────────────────────────────────────────────────────────
# Hook manager
# ─────────────────────────────────────────────────────────────
class AttentionHookManager:
    """
    Registers forward hooks on every SpatialAttention module inside the
    model's task_attention tree.  The hook captures the sigmoid attention
    map (shape [B, 1, H, W]) produced just before multiplying x.

    Because MTLModel calls task_attention(features, task_id=k) once per
    forward pass, we capture maps from the k-th CBAM in each scale's
    TaskSpecificAttention.  We identify which task_id is active by a
    small wrapper around MultiScaleTaskAttention.forward.
    """

    def __init__(self, model: MTLModel):
        self.maps: Dict[int, List[torch.Tensor]] = {t['task_id']: [] for t in TASKS}
        self._hooks = []
        self._active_task_id: int = -1

        if model.task_attention is None:
            raise RuntimeError(
                "Model was built without task attention "
                "(use_task_attention=False). Cannot visualize."
            )

        # Patch MultiScaleTaskAttention.forward to track active task_id
        msta = model.task_attention
        _orig_forward = msta.forward

        manager = self   # closure

        def _patched_forward(features, task_id):
            manager._active_task_id = task_id
            return _orig_forward(features, task_id)

        msta.forward = _patched_forward

        # Hook every SpatialAttention inside task_attention
        for scale_attn in msta.scale_attentions:          # 3 scales
            for cbam in scale_attn.task_attentions:       # 3 tasks
                sa: SpatialAttention = cbam.spatial_attention
                hook = sa.register_forward_hook(self._make_hook())
                self._hooks.append(hook)

    def _make_hook(self):
        manager = self

        def hook(module: SpatialAttention, inp, output):
            # Recompute the attention map from the cached conv output
            # The module has already computed: attention = sigmoid(conv(pool_out))
            # We need to re-derive it.  Easiest: hook on sigmoid.
            # But SpatialAttention doesn't expose it as a sub-module.
            # Instead we replay the forward without the multiply:
            x = inp[0]   # [B, C, H, W]
            avg_out = torch.mean(x, dim=1, keepdim=True)
            max_out, _ = torch.max(x, dim=1, keepdim=True)
            pool_out = torch.cat([avg_out, max_out], dim=1)
            with torch.no_grad():
                attn_map = torch.sigmoid(module.conv(pool_out))  # [B, 1, H, W]
            tid = manager._active_task_id
            if tid >= 0:
                manager.maps[tid].append(attn_map.detach().cpu())

        return hook

    def clear(self):
        for tid in self.maps:
            self.maps[tid].clear()

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ─────────────────────────────────────────────────────────────
# Image preprocessing
# ─────────────────────────────────────────────────────────────
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(image_path: str, img_size: int = 640):
    """
    Returns
    -------
    img_rgb      : np.ndarray [H, W, 3] uint8, original size
    img_tensor   : torch.Tensor [1, 3, img_size, img_size]
    img_vis      : np.ndarray [img_size, img_size, 3] uint8, for overlay
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img_rgb, (img_size, img_size))
    img_vis = img_resized.copy()

    img_f = img_resized.astype(np.float32) / 255.0
    img_norm = (img_f - IMAGENET_MEAN) / IMAGENET_STD
    img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0)

    return img_rgb, img_tensor, img_vis


# ─────────────────────────────────────────────────────────────
# Attention map post-processing
# ─────────────────────────────────────────────────────────────
def aggregate_attention(maps: List[torch.Tensor], target_hw: Tuple[int, int]) -> np.ndarray:
    """
    Upsample all captured maps (one per scale hit) to target_hw,
    average them, and return a [H, W] float32 array in [0, 1].
    """
    if not maps:
        return np.zeros(target_hw, dtype=np.float32)

    upsampled = []
    for m in maps:
        # m: [B, 1, H, W]
        up = F.interpolate(m, size=target_hw, mode='bilinear', align_corners=False)
        upsampled.append(up[0, 0])   # [H, W]

    avg = torch.stack(upsampled, dim=0).mean(dim=0).numpy()
    # Normalize to [0, 1]
    lo, hi = avg.min(), avg.max()
    if hi - lo > 1e-6:
        avg = (avg - lo) / (hi - lo)
    return avg.astype(np.float32)


def apply_heatmap(img_vis: np.ndarray, attn: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """
    Blend a JET heatmap of *attn* onto *img_vis* (uint8 RGB).
    Returns a uint8 RGB composite.
    """
    heatmap = cv2.applyColorMap(
        (attn * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (alpha * heatmap_rgb.astype(np.float32)
               + (1 - alpha) * img_vis.astype(np.float32)).clip(0, 255).astype(np.uint8)
    return blended


# ─────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str, device: torch.device) -> MTLModel:
    model = MTLModel(
        num_det_classes=cfg.DET_NUM_CLASSES,
        num_attr_classes=cfg.ATTR_NUM_CLASSES,
        num_seg_classes=cfg.SEG_NUM_CLASSES,
        backbone_pretrained=False,          # weights come from checkpoint
        neck_depth=cfg.NECK_DEPTH,
        reg_max=cfg.REG_MAX,
        use_task_attention=cfg.USE_TASK_ATTENTION,
        attention_reduction=cfg.ATTENTION_REDUCTION,
        use_attention_fusion=cfg.USE_ATTENTION_FUSION,
    )

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    # Support EMA weights if present
    if 'ema_state_dict' in ckpt and ckpt['ema_state_dict']:
        state_dict = ckpt['ema_state_dict']
        print("[INFO] Using EMA weights from checkpoint.")
    elif 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
        epoch = ckpt.get('epoch', '?')
        print(f"[INFO] Loaded checkpoint (epoch {epoch}).")
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────
def make_figure(img_vis: np.ndarray,
                attention_panels: Dict[str, np.ndarray],
                save_path: str,
                dpi: int = 150):
    """
    4-panel figure: Original | Det | Attr | Seg
    Each panel is (img_size x img_size) RGB.
    """
    n_panels = 1 + len(TASKS)  # original + 3 tasks
    fig = plt.figure(figsize=(n_panels * 4, 4.5), dpi=dpi)
    gs = gridspec.GridSpec(1, n_panels, wspace=0.03)

    # Panel 0 – Original
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_vis)
    ax0.set_title('Input Image', fontsize=11, fontweight='bold', pad=6)
    ax0.axis('off')

    # Panels 1-3 – per-task attention overlays
    for i, task in enumerate(TASKS):
        ax = fig.add_subplot(gs[i + 1])
        panel_img = attention_panels.get(task['name'])
        if panel_img is None:
            ax.imshow(img_vis)
            ax.set_title(f"{task['label']}\n(no maps)", fontsize=11, pad=6)
        else:
            ax.imshow(panel_img)
            ax.set_title(task['label'], fontsize=11, fontweight='bold',
                         color=task['color'], pad=6)
        ax.axis('off')

    # Shared colorbar (JET scale reference)
    cax = fig.add_axes([0.92, 0.18, 0.012, 0.64])
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
    sm.set_array([])
    fig.colorbar(sm, cax=cax, label='Attention weight')

    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f"  Saved -> {save_path}")


# ─────────────────────────────────────────────────────────────
# Per-image pipeline
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def process_image(image_path: str,
                  model: MTLModel,
                  hook_mgr: AttentionHookManager,
                  out_dir: Path,
                  img_size: int = 640,
                  device: torch.device = torch.device('cpu')):
    img_rgb, img_tensor, img_vis = load_image(image_path, img_size)
    img_tensor = img_tensor.to(device)
    target_hw = (img_size, img_size)

    attention_panels = {}

    for task in TASKS:
        hook_mgr.clear()

        # Forward pass for this task
        task_str = TASK_STR_MAP[task['name']]
        model(img_tensor, person_rois=None, task=task_str)

        # Collect maps captured for this task_id
        maps = hook_mgr.maps[task['task_id']]
        attn = aggregate_attention(maps, target_hw)
        overlay = apply_heatmap(img_vis, attn, alpha=0.55)
        attention_panels[task['name']] = overlay

    # Save combined figure
    stem = Path(image_path).stem
    save_path = out_dir / f"{stem}_attention.png"
    make_figure(img_vis, attention_panels, str(save_path))

    # Also save individual heatmaps (useful for paper figures)
    for task in TASKS:
        panel = attention_panels.get(task['name'])
        if panel is not None:
            ind_path = out_dir / f"{stem}_attn_{task['name']}.png"
            cv2.imwrite(str(ind_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description='Visualize task-specific attention maps')

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--image', type=str,
                     help='Path to a single image file')
    src.add_argument('--image_dir', type=str,
                     help='Directory of images (jpg/png/bmp)')

    parser.add_argument('--checkpoint', type=str,
                        default='runs/checkpoints/best.pt',
                        help='Path to model checkpoint (.pt)')
    parser.add_argument('--out_dir', type=str,
                        default='visualizations/attention',
                        help='Output directory for saved figures')
    parser.add_argument('--img_size', type=int, default=640,
                        help='Input resolution (default: 640)')
    parser.add_argument('--n', type=int, default=None,
                        help='Max number of images to process from --image_dir')
    parser.add_argument('--device', type=str, default='',
                        help='cuda / cpu (default: auto-detect)')
    return parser.parse_args()


def main():
    args = parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")

    # Output dir
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    ckpt_path = args.checkpoint
    if not Path(ckpt_path).exists():
        # Try a few common locations
        candidates = [
            Path('runs/checkpoints/best.pt'),
            Path('runs/checkpoints/last.pt'),
        ]
        for c in candidates:
            if c.exists():
                ckpt_path = str(c)
                print(f"[INFO] Auto-found checkpoint: {ckpt_path}")
                break
        else:
            raise FileNotFoundError(
                f"Checkpoint not found: {args.checkpoint}\n"
                "Use --checkpoint to specify the path."
            )

    print(f"[INFO] Loading model from {ckpt_path} ...")
    model = load_model(ckpt_path, device)

    if not cfg.USE_TASK_ATTENTION:
        print("[WARN] Config has USE_TASK_ATTENTION=False. "
              "Attempting to visualize anyway — maps may be uninformative.")

    # Register hooks
    hook_mgr = AttentionHookManager(model)

    # Collect images
    if args.image:
        images = [args.image]
    else:
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        images = sorted(
            p for p in Path(args.image_dir).rglob('*') if p.suffix.lower() in exts
        )
        if args.n:
            images = images[:args.n]
        print(f"[INFO] Found {len(images)} images in {args.image_dir}")

    # Process
    for i, img_path in enumerate(images):
        print(f"[{i+1}/{len(images)}] {img_path}")
        try:
            process_image(
                image_path=str(img_path),
                model=model,
                hook_mgr=hook_mgr,
                out_dir=out_dir,
                img_size=args.img_size,
                device=device,
            )
        except Exception as e:
            print(f"  [ERROR] {e}")

    hook_mgr.remove()
    print(f"\n[DONE] Visualizations saved to: {out_dir.resolve()}")


if __name__ == '__main__':
    main()
