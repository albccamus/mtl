"""
多任务模型 ONNX 导出脚本
支持三种导出模式：
  1. detection_only: 仅检测头（最快，适合纯检测场景）
  2. det_seg: 检测 + 分割（适合自动驾驶场景）
  3. full: 检测 + 分割 + 属性（完整多任务，需要提供 person_rois）

用法：
  python export_onnx.py --checkpoint checkpoints/best.pt --mode det_seg --output checkpoints/model_det_seg.onnx
"""

import torch
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from models.mtl_model import MTLModel
from configs.config import cfg


class MTLModelExportWrapper(torch.nn.Module):
    """ONNX 导出包装器，简化输出格式"""

    def __init__(self, model, mode='det_seg'):
        super().__init__()
        self.model = model
        self.mode = mode

    def forward(self, images):
        """
        输入: images [B, 3, 640, 640]
        输出根据 mode 不同：
          - detection_only: (det_output,)  [B, 4+num_classes, 8400]
          - det_seg: (det_output, seg_logits)
          - full: (det_output, seg_logits, attr_logits) - 需要额外处理 person_rois
        """
        if self.mode == 'detection_only':
            outputs = self.model(images, person_rois=None, task='detection')
            # 合并检测输出为 YOLOv8 格式 [B, 4+C, 8400]
            det_output = self._merge_detection_outputs(outputs)
            return det_output

        elif self.mode == 'det_seg':
            outputs = self.model(images, person_rois=None, task='det+seg')
            det_output = self._merge_detection_outputs(outputs)
            seg_logits = outputs['seg']  # [B, num_seg_classes, H, W]
            return det_output, seg_logits

        elif self.mode == 'full':
            # 完整模式：需要在推理时动态提供 person_rois
            # 这里导出时先用 dummy rois，实际使用时需要两阶段推理
            outputs = self.model(images, person_rois=None, task='det+seg')
            det_output = self._merge_detection_outputs(outputs)
            seg_logits = outputs['seg']
            return det_output, seg_logits

    def _merge_detection_outputs(self, outputs):
        """
        将多尺度检测输出合并为单个张量
        输入:
          det_bbox: list of [B, 4, Hi, Wi]
          det_cls:  list of [B, num_classes, Hi, Wi]
          det_dist: list of [B, 4*reg_max, Hi, Wi]
        输出:
          [B, 4+num_classes, 8400] (YOLOv8 格式)
        """
        bbox_preds = outputs['det_bbox']  # list of 3 levels
        cls_preds = outputs['det_cls']

        # 合并三个尺度的输出
        merged_list = []
        for bbox, cls in zip(bbox_preds, cls_preds):
            B, _, H, W = bbox.shape
            # bbox: [B, 4, H, W], cls: [B, C, H, W]
            merged = torch.cat([bbox, cls], dim=1)  # [B, 4+C, H, W]
            merged = merged.view(B, -1, H * W)      # [B, 4+C, H*W]
            merged_list.append(merged)

        # 拼接所有尺度: [B, 4+C, 8400]
        det_output = torch.cat(merged_list, dim=2)
        return det_output


def export_onnx(checkpoint_path, output_path, mode='det_seg', opset=17, simplify=True):
    """
    导出 ONNX 模型

    Args:
        checkpoint_path: PyTorch 权重路径
        output_path: ONNX 输出路径
        mode: 导出模式 ('detection_only', 'det_seg', 'full')
        opset: ONNX opset 版本
        simplify: 是否使用 onnx-simplifier 简化模型
    """
    device = torch.device('cpu')  # ONNX 导出建议用 CPU

    print(f"\n{'='*60}")
    print(f"  多任务模型 ONNX 导出")
    print(f"{'='*60}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output:     {output_path}")
    print(f"Mode:       {mode}")
    print(f"Opset:      {opset}")

    # ── 加载模型 ──
    print("\n[1/4] 加载 PyTorch 模型...")
    ckpt = torch.load(checkpoint_path, map_location=device)

    # 自动检测模型配置
    state_keys = list(ckpt['model_state_dict'].keys())
    has_task_attention = any('task_attention' in k for k in state_keys)
    has_attention_fusion = any('attention_fusion' in k for k in state_keys)

    model = MTLModel(
        num_det_classes=cfg.DET_NUM_CLASSES,
        num_attr_classes=cfg.ATTR_NUM_CLASSES,
        num_seg_classes=cfg.SEG_NUM_CLASSES,
        backbone_pretrained=False,
        use_task_attention=has_task_attention,
        use_attention_fusion=has_attention_fusion,
    )
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.eval()

    print(f"  [OK] 模型参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    print(f"  [OK] Task Attention: {has_task_attention}")
    print(f"  [OK] Attention Fusion: {has_attention_fusion}")

    # ── 包装模型 ──
    print(f"\n[2/4] 包装模型为 {mode} 模式...")
    wrapper = MTLModelExportWrapper(model, mode=mode)
    wrapper.eval()

    # ── 准备输入 ──
    dummy_input = torch.randn(1, 3, 640, 640, device=device)

    # ── 导出 ONNX ──
    print(f"\n[3/4] 导出 ONNX (opset={opset})...")

    input_names = ['images']
    if mode == 'detection_only':
        output_names = ['output0']
    elif mode == 'det_seg':
        output_names = ['output0', 'seg_logits']
    else:  # full
        output_names = ['output0', 'seg_logits']

    dynamic_axes = {
        'images': {0: 'batch'},
        'output0': {0: 'batch'},
    }
    if mode in ['det_seg', 'full']:
        dynamic_axes['seg_logits'] = {0: 'batch'}

    torch.onnx.export(
        wrapper,
        dummy_input,
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        verbose=False,
    )
    print(f"  [OK] ONNX 已保存: {output_path}")

    # ── 简化模型（可选）──
    if simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify

            print(f"\n[4/4] 简化 ONNX 模型...")
            onnx_model = onnx.load(output_path)
            onnx_model_simplified, check = onnx_simplify(onnx_model)

            if check:
                simplified_path = str(output_path).replace('.onnx', '_simplified.onnx')
                onnx.save(onnx_model_simplified, simplified_path)
                print(f"  [OK] 简化模型已保存: {simplified_path}")
            else:
                print(f"  [WARN] 简化失败，保留原始模型")
        except ImportError:
            print(f"  [WARN] onnx-simplifier 未安装，跳过简化")
            print(f"    安装命令: pip install onnx-simplifier")

    # ── 验证导出 ──
    print(f"\n{'='*60}")
    print(f"  验证导出结果")
    print(f"{'='*60}")

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output_path, providers=['CPUExecutionProvider'])

        print("\n输入:")
        for inp in sess.get_inputs():
            print(f"  {inp.name}: {inp.shape} ({inp.type})")

        print("\n输出:")
        for out in sess.get_outputs():
            print(f"  {out.name}: {out.shape} ({out.type})")

        # 测试推理
        print("\n测试推理...")
        ort_inputs = {sess.get_inputs()[0].name: dummy_input.numpy()}
        ort_outputs = sess.run(None, ort_inputs)

        print(f"  [OK] 推理成功")
        for i, out in enumerate(ort_outputs):
            print(f"    output[{i}]: {out.shape}")

    except ImportError:
        print("\n[WARN] onnxruntime 未安装，跳过验证")
        print("  安装命令: pip install onnxruntime")

    print(f"\n{'='*60}")
    print(f"  导出完成！")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Export MTL Model to ONNX')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best.pt',
                        help='PyTorch checkpoint path')
    parser.add_argument('--output', type=str, default=None,
                        help='Output ONNX path (default: auto-generated)')
    parser.add_argument('--mode', type=str, default='det_seg',
                        choices=['detection_only', 'det_seg', 'full'],
                        help='Export mode')
    parser.add_argument('--opset', type=int, default=17,
                        help='ONNX opset version')
    parser.add_argument('--no-simplify', action='store_true',
                        help='Disable ONNX simplification')

    args = parser.parse_args()

    # 自动生成输出路径
    if args.output is None:
        ckpt_path = Path(args.checkpoint)
        args.output = str(ckpt_path.parent / f"{ckpt_path.stem}_{args.mode}.onnx")

    export_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        mode=args.mode,
        opset=args.opset,
        simplify=not args.no_simplify
    )


if __name__ == '__main__':
    main()
