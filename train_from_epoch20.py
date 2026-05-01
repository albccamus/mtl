import os
import sys
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from configs.config import cfg
from models.mtl_model import MTLModel
from losses.det_loss_ultralytics import UltralyticsDetectionLoss
from losses.attr_loss import AttributeLoss
from losses.seg_loss import SegmentationLoss
from data.bdd100k_det import BDD100KDetection, collate_fn_det
from data.pa100k_dataset import PA100KDataset, collate_fn_attr
from data.bdd100k_seg import BDD100KSegmentation, collate_fn_seg
from data.mtl_sampler import MultiTaskBatchSampler
from data.transforms import get_train_transform, get_val_transform
from train.trainer import MTLTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='Resume Training from Epoch 20')

    parser.add_argument('--checkpoint', type=str, default='checkpoints/epoch_20.pt',
                       help='Epoch 20 checkpoint path')
    parser.add_argument('--device', type=str, default='cuda', help='Training device')
    parser.add_argument('--epochs', type=int, default=50, help='Total epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')

    parser.add_argument('--stage3_lr', type=float, default=0.0001,
                       help='Learning rate for stage 3 (epoch 20-25)')
    parser.add_argument('--stage4_lr', type=float, default=0.00005,
                       help='Learning rate for stage 4 (epoch 25+)')

    parser.add_argument('--freeze_until_epoch', type=int, default=25,
                       help='Freeze det/attr heads until this epoch')

    parser.add_argument('--use_amp', action='store_true', default=True)
    parser.add_argument('--no_amp', dest='use_amp', action='store_false')
    parser.add_argument('--use_ema', action='store_true', default=True)
    parser.add_argument('--no_ema', dest='use_ema', action='store_false')

    parser.add_argument('--log_dir', type=str, default='runs_stage3')
    parser.add_argument('--save_dir', type=str, default='checkpoints_stage3')
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--val_interval', type=int, default=1)

    return parser.parse_args()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed}")


class MultiTaskDataset(torch.utils.data.Dataset):
    def __init__(self, datasets_dict):
        self.datasets = datasets_dict
        self.tasks = ['detection', 'attribute', 'segmentation']
        self.task_sizes = {task: len(datasets_dict[task]) for task in self.tasks}
        self.total_size = sum(self.task_sizes.values())
        self.index_map = []
        for task in self.tasks:
            for i in range(self.task_sizes[task]):
                self.index_map.append((task, i))

    def __len__(self):
        return self.total_size

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            task, local_idx = idx
        else:
            task, local_idx = self.index_map[idx]
        sample = self.datasets[task][local_idx]
        if isinstance(sample, dict):
            sample['task'] = task
        return task, sample


def mtl_collate_fn(batch):
    if len(batch) == 0:
        return None
    tasks = [item[0] for item in batch]
    task = tasks[0]
    if not all(t == task for t in tasks):
        raise ValueError(f"Batch contains mixed tasks: {set(tasks)}")
    samples = [item[1] for item in batch]
    if task == 'detection':
        return ('detection', collate_fn_det(samples))
    elif task == 'attribute':
        return ('attribute', collate_fn_attr(samples))
    elif task == 'segmentation':
        return ('segmentation', collate_fn_seg(samples))
    else:
        raise ValueError(f"Unknown task: {task}")


def build_dataloaders(split: str = 'train'):
    if split == 'train':
        transform_det = get_train_transform(image_size=cfg.IMAGE_SIZE, task='detection')
        transform_attr = get_train_transform(image_size=cfg.IMAGE_SIZE, task='attribute')
        transform_seg = get_train_transform(image_size=cfg.IMAGE_SIZE, task='segmentation')
    else:
        transform_det = get_val_transform(image_size=cfg.IMAGE_SIZE, task='detection')
        transform_attr = get_val_transform(image_size=cfg.IMAGE_SIZE, task='attribute')
        transform_seg = get_val_transform(image_size=cfg.IMAGE_SIZE, task='segmentation')

    datasets = {}
    datasets['detection'] = BDD100KDetection(split=split, transform=transform_det, image_size=cfg.IMAGE_SIZE)
    datasets['attribute'] = PA100KDataset(split=split, transform=transform_attr, image_size=cfg.IMAGE_SIZE)
    datasets['segmentation'] = BDD100KSegmentation(split=split, transform=transform_seg, image_size=cfg.IMAGE_SIZE)

    print(f"\n{split.upper()} Datasets:")
    for task, ds in datasets.items():
        print(f"  {task}: {len(ds)} samples")

    batch_size = cfg.BATCH_SIZE if split == 'train' else cfg.VAL_BATCH_SIZE

    if split == 'train':
        dataset_sizes = {task: len(ds) for task, ds in datasets.items()}
        mtl_dataset = MultiTaskDataset(datasets)
        batch_sampler = MultiTaskBatchSampler(
            dataset_sizes=dataset_sizes,
            batch_size=batch_size,
            task_ratios=cfg.TASK_BATCH_RATIOS,
            shuffle=True,
            seed=cfg.SEED
        )
        loader = DataLoader(
            mtl_dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
            collate_fn=mtl_collate_fn
        )
        return loader
    else:
        loaders = {}
        loaders['detection'] = DataLoader(datasets['detection'], batch_size=batch_size, shuffle=False,
                                         num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY, collate_fn=collate_fn_det)
        loaders['attribute'] = DataLoader(datasets['attribute'], batch_size=batch_size, shuffle=False,
                                         num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY, collate_fn=collate_fn_attr)
        loaders['segmentation'] = DataLoader(datasets['segmentation'], batch_size=batch_size, shuffle=False,
                                            num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY, collate_fn=collate_fn_seg)
        return loaders


def freeze_detection_and_attribute_heads(model):
    print("\n🔒 Freezing Detection and Attribute heads...")
    for param in model.det_head.parameters():
        param.requires_grad = False
    for param in model.attr_head.parameters():
        param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable_params / 1e6:.2f}M")


def unfreeze_all_layers(model):
    print("\n🔓 Unfreezing all layers...")
    for param in model.parameters():
        param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable_params / 1e6:.2f}M")


def adjust_learning_rate(optimizer, new_lr):
    print(f"\n📉 Adjusting learning rate to {new_lr}")
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr


def main():
    args = parse_args()
    set_seed(cfg.SEED)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\n" + "=" * 80)
    print("Building DataLoaders...")
    print("=" * 80)
    train_loader = build_dataloaders(split='train')
    val_loaders = build_dataloaders(split='val')

    print("\n" + "=" * 80)
    print("Loading Model from Checkpoint...")
    print("=" * 80)

    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print(f"   Please download the epoch 20 checkpoint to this location.")
        return

    checkpoint = torch.load(args.checkpoint, map_location=device)
    print(f"✅ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")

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

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params / 1e6:.2f}M")

    print("\n" + "=" * 80)
    print("Stage 3 Training Strategy (Epoch 20-25)")
    print("=" * 80)
    print("  ✓ Freeze Detection and Attribute heads")
    print("  ✓ Train only Segmentation head and shared backbone")
    print(f"  ✓ Learning rate: {args.stage3_lr}")
    print("  ✓ Focus on preventing segmentation overfitting")

    freeze_detection_and_attribute_heads(model)

    print("\n" + "=" * 80)
    print("Building Optimizer...")
    print("=" * 80)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.stage3_lr,
        weight_decay=0.001
    )
    print(f"  Optimizer: AdamW")
    print(f"  Initial LR: {args.stage3_lr}")
    print(f"  Weight decay: 0.001 (increased for regularization)")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - 20,
        eta_min=args.stage4_lr / 10
    )

    print("\n" + "=" * 80)
    print("Building Loss Functions...")
    print("=" * 80)

    attr_dataset = PA100KDataset(split='train', transform=None, image_size=cfg.IMAGE_SIZE)
    attr_pos_weight = attr_dataset.compute_pos_weight()

    loss_fns = {
        'detection': UltralyticsDetectionLoss(num_classes=cfg.DET_NUM_CLASSES, reg_max=16, device=device),
        'attribute': AttributeLoss(num_attrs=cfg.ATTR_NUM_CLASSES, pos_weight=attr_pos_weight,
                                   label_smoothing=cfg.ATTR_LABEL_SMOOTHING),
        'segmentation': SegmentationLoss(num_classes=cfg.SEG_NUM_CLASSES, ignore_index=255,
                                        use_focal_loss=cfg.SEG_USE_FOCAL_LOSS,
                                        focal_alpha=cfg.SEG_FOCAL_ALPHA,
                                        focal_gamma=cfg.SEG_FOCAL_GAMMA)
    }

    for task_name, loss_fn in loss_fns.items():
        loss_fns[task_name] = loss_fn.to(device)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("Creating Trainer...")
    print("=" * 80)
    trainer = MTLTrainer(
        model=model,
        train_loaders=train_loader,
        val_loaders=val_loaders,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fns=loss_fns,
        device=device,
        use_amp=args.use_amp,
        use_ema=args.use_ema,
        use_pcgrad=False,
        use_gradnorm=False,
        log_dir=args.log_dir,
        save_dir=args.save_dir
    )

    trainer.current_epoch = 20
    trainer.best_metric = float('inf')

    print("\n" + "=" * 80)
    print("Starting Training from Epoch 20...")
    print("=" * 80)

    for epoch in range(20, args.epochs):
        print(f"\n{'=' * 80}")
        print(f"Epoch {epoch + 1}/{args.epochs}")

        if epoch + 1 == args.freeze_until_epoch:
            print(f"\n{'=' * 80}")
            print(f"🔄 Stage 4: Unfreezing all layers (Epoch {epoch + 1})")
            print(f"{'=' * 80}")
            unfreeze_all_layers(model)
            adjust_learning_rate(optimizer, args.stage4_lr)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.stage4_lr,
                weight_decay=0.001
            )
            trainer.optimizer = optimizer

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs - epoch,
                eta_min=args.stage4_lr / 10
            )
            trainer.scheduler = scheduler

        print(f"{'=' * 80}")

        if epoch < args.freeze_until_epoch:
            print(f"  Stage 3: Training Segmentation only (Det/Attr frozen)")
        else:
            print(f"  Stage 4: Fine-tuning all tasks")

        print(f"  Learning rate: {optimizer.param_groups[0]['lr']:.6f}")

        train_losses = trainer.train_epoch(epoch)

        print(f"\nTrain Losses:")
        for task, loss in train_losses.items():
            print(f"  {task}: {loss:.4f}")

        if (epoch + 1) % args.val_interval == 0:
            print(f"\nValidating...")
            val_losses = trainer.validate(epoch)

            print(f"\nValidation Losses:")
            for task, loss in val_losses.items():
                print(f"  {task}: {loss:.4f}")

            train_seg = train_losses.get('segmentation', 0.0)
            val_seg = val_losses.get('segmentation', 0.0)
            if train_seg > 0 and val_seg > 0:
                seg_ratio = val_seg / train_seg
                print(f"\nSegmentation Overfitting Ratio: {seg_ratio:.2f}x")
                if seg_ratio > 3.0:
                    print(f"  ⚠️  WARNING: Segmentation still overfitting!")
                elif seg_ratio < 2.0:
                    print(f"  ✅ Segmentation overfitting under control")

            composite_loss = (
                val_losses.get('detection', 0.0) * cfg.LOSS_WEIGHT_DET +
                val_losses.get('attribute', 0.0) * cfg.LOSS_WEIGHT_ATTR +
                val_losses.get('segmentation', 0.0) * cfg.LOSS_WEIGHT_SEG
            )
            print(f"\nComposite Loss: {composite_loss:.4f}")

            is_best = composite_loss < trainer.best_metric
            if is_best:
                trainer.best_metric = composite_loss
                print(f"✅ New best composite loss: {composite_loss:.4f}")
        else:
            is_best = False

        if (epoch + 1) % args.save_interval == 0:
            trainer.save_checkpoint(epoch, is_best=is_best, periodic=True)
        elif is_best:
            trainer.save_checkpoint(epoch, is_best=True)

    print("\n" + "=" * 80)
    print("Training Completed!")
    print("=" * 80)
    trainer.close()


if __name__ == "__main__":
    main()
