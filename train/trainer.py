import os
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from collections import defaultdict

from configs.config import cfg
from train.ema import ModelEMA
from train.early_stopping import EarlyStopping
from train.grad_utils import PCGrad
from models.loss_weights import AutomaticWeightedLoss


class MTLTrainer:
    def __init__(
        self,
        model,
        train_loaders,
        val_loaders,
        optimizer,
        scheduler,
        loss_fns,
        device,
        use_amp=True,
        use_ema=True,
        use_pcgrad=False,
        use_gradnorm=False,
        log_dir='runs',
        save_dir='checkpoints',
    ):
        self.model = model
        self.train_loaders = train_loaders
        self.val_loaders = val_loaders
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fns = loss_fns
        self.device = device
        self.use_amp = use_amp
        self.use_pcgrad = use_pcgrad
        self.use_gradnorm = use_gradnorm

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.scaler = GradScaler() if use_amp else None
        self.current_epoch = 0
        self.best_metric = float('inf')

        # EMA
        self.ema = ModelEMA(model, decay=cfg.EMA_DECAY, device=device) if use_ema else None

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=cfg.EARLY_STOPPING_PATIENCE,
            min_delta=cfg.EARLY_STOPPING_MIN_DELTA,
            monitor=cfg.EARLY_STOPPING_MONITOR,
            mode=cfg.EARLY_STOPPING_MODE
        ) if cfg.USE_EARLY_STOPPING else None

        # AutoLoss
        self.auto_loss = None
        if getattr(cfg, 'USE_AUTO_LOSS', False):
            self.auto_loss = AutomaticWeightedLoss(num_tasks=3).to(device)
            self.optimizer.add_param_group({'params': self.auto_loss.parameters(), 'lr': cfg.LR})
            print("  ✓ AutomaticWeightedLoss enabled")

        # PCGrad
        self.pcgrad = PCGrad(num_tasks=3) if use_pcgrad else None

        # Stage training weights
        self.stage_weights = self._get_stage_weights(0)

        # Log file
        self.log_file = open(self.log_dir / 'train.log', 'a')

    def _get_stage_weights(self, epoch):
        if not getattr(cfg, 'USE_STAGE_TRAINING', False):
            return {
                'detection': cfg.LOSS_WEIGHT_DET,
                'attribute': cfg.LOSS_WEIGHT_ATTR,
                'segmentation': cfg.LOSS_WEIGHT_SEG,
            }
        if epoch < cfg.STAGE_1_EPOCHS:
            return cfg.STAGE_1_WEIGHTS
        elif epoch < cfg.STAGE_2_EPOCHS:
            return cfg.STAGE_2_WEIGHTS
        else:
            return cfg.STAGE_3_WEIGHTS

    def _log(self, msg):
        print(msg)
        self.log_file.write(msg + '\n')
        self.log_file.flush()

    def _compute_loss(self, task, outputs, targets, images):
        loss_fn = self.loss_fns[task]

        if task == 'detection':
            # UltralyticsDetectionLoss.forward() expects (preds_dict, targets_list)
            loss = loss_fn(outputs, targets)
            # Returns dict: {'det_loss': tensor, ...}
            if isinstance(loss, dict):
                return loss['det_loss']
            elif isinstance(loss, (tuple, list)):
                return loss[0]
            return loss

        elif task == 'segmentation':
            seg_logits = outputs['seg']
            masks = torch.stack([t['seg_mask'].to(self.device) for t in targets])
            loss = loss_fn(seg_logits, masks)
            if isinstance(loss, dict):
                return loss.get('seg_loss', list(loss.values())[0])
            elif isinstance(loss, (tuple, list)):
                return loss[0]
            return loss

        elif task == 'attribute':
            attr_logits = outputs['attr']
            if attr_logits is None:
                return torch.tensor(0.0, device=self.device, requires_grad=True)
            attr_labels = torch.stack([t['attributes'].to(self.device) for t in targets])
            loss = loss_fn(attr_logits, attr_labels.float())
            if isinstance(loss, dict):
                return loss.get('attr_loss', list(loss.values())[0])
            elif isinstance(loss, (tuple, list)):
                return loss[0]
            return loss

        return torch.tensor(0.0, device=self.device, requires_grad=True)

    def _get_person_rois(self, targets, batch_size):
        """从targets中提取person ROIs用于属性任务"""
        person_rois = []
        for i, target in enumerate(targets):
            if 'person_bbox' in target:
                bboxes = target['person_bbox']
                for box in bboxes:
                    roi = torch.cat([torch.tensor([i], dtype=box.dtype, device=box.device), box])
                    person_rois.append(roi)
        if len(person_rois) > 0:
            return torch.stack(person_rois).to(self.device)
        return None

    def train_epoch(self, epoch):
        self.model.train()
        self.current_epoch = epoch
        self.stage_weights = self._get_stage_weights(epoch)

        task_losses = defaultdict(float)
        task_counts = defaultdict(int)

        # Unified loader (MultiTaskBatchSampler)
        if not isinstance(self.train_loaders, dict):
            loader = self.train_loaders
            for batch_idx, batch in enumerate(loader):
                if batch is None:
                    continue

                task, data = batch
                loss = self._train_step(task, data, epoch)

                if loss is not None:
                    task_losses[task] += loss
                    task_counts[task] += 1

                if batch_idx % cfg.LOG_INTERVAL == 0:
                    self._log(f"  Epoch {epoch+1} [{batch_idx}/{len(loader)}] "
                              f"task={task} loss={loss:.4f}" if loss else
                              f"  Epoch {epoch+1} [{batch_idx}/{len(loader)}] task={task} loss=None")
        else:
            # Separate loaders per task
            for task, loader in self.train_loaders.items():
                for batch_idx, data in enumerate(loader):
                    loss = self._train_step(task, data, epoch)
                    if loss is not None:
                        task_losses[task] += loss
                        task_counts[task] += 1

        avg_losses = {
            task: task_losses[task] / max(task_counts[task], 1)
            for task in task_losses
        }

        if self.scheduler is not None:
            self.scheduler.step()

        return avg_losses

    def _train_step(self, task, data, epoch):
        images = data['images'].to(self.device)
        targets = data['targets']

        # Move targets to device
        targets = [{k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in t.items()} for t in targets]

        stage_weight = self.stage_weights.get(task, 1.0)
        if stage_weight == 0.0:
            return None

        self.optimizer.zero_grad()

        try:
            if self.use_amp and self.scaler is not None:
                with autocast():
                    if task == 'attribute':
                        person_rois = self._get_person_rois(targets, len(images))
                        outputs = self.model(images, person_rois=person_rois, task='attribute')
                    else:
                        outputs = self.model(images, task=task)

                    loss = self._compute_loss(task, outputs, targets, images)
                    loss = loss * stage_weight

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)

                if task == 'segmentation':
                    nn.utils.clip_grad_norm_(self.model.seg_head.parameters(), cfg.GRAD_CLIP_SEG)
                elif task == 'attribute':
                    nn.utils.clip_grad_norm_(self.model.attr_head.parameters(), cfg.GRAD_CLIP_ATTR)
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.GRAD_CLIP_NORM)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if task == 'attribute':
                    person_rois = self._get_person_rois(targets, len(images))
                    outputs = self.model(images, person_rois=person_rois, task='attribute')
                else:
                    outputs = self.model(images, task=task)

                loss = self._compute_loss(task, outputs, targets, images)
                loss = loss * stage_weight
                loss.backward()

                if task == 'segmentation':
                    nn.utils.clip_grad_norm_(self.model.seg_head.parameters(), cfg.GRAD_CLIP_SEG)
                elif task == 'attribute':
                    nn.utils.clip_grad_norm_(self.model.attr_head.parameters(), cfg.GRAD_CLIP_ATTR)
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.GRAD_CLIP_NORM)

                self.optimizer.step()

            if self.ema is not None:
                self.ema.update(self.model)

            return loss.item()

        except Exception as e:
            self._log(f"  [WARNING] Error in {task} step: {e}")
            # Reset scaler state on error to prevent cascading failures
            if self.scaler is not None:
                self.scaler = GradScaler()
            self.optimizer.zero_grad()
            return None

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        task_losses = defaultdict(float)
        task_counts = defaultdict(int)

        val_model = self.ema.ema if self.ema is not None else self.model

        loaders = self.val_loaders if isinstance(self.val_loaders, dict) else {'all': self.val_loaders}

        for task, loader in loaders.items():
            for data in loader:
                if data is None:
                    continue

                # Handle unified loader format
                if isinstance(data, tuple) and len(data) == 2 and isinstance(data[0], str):
                    task, data = data

                images = data['images'].to(self.device)
                targets = data['targets']

                try:
                    if task == 'attribute':
                        person_rois = self._get_person_rois(targets, len(images))
                        outputs = val_model(images, person_rois=person_rois, task='attribute')
                    else:
                        outputs = val_model(images, task=task)

                    loss = self._compute_loss(task, outputs, targets, images)
                    task_losses[task] += loss.item()
                    task_counts[task] += 1

                except Exception as e:
                    self._log(f"  [WARNING] Val error in {task}: {e}")

        avg_losses = {
            task: task_losses[task] / max(task_counts[task], 1)
            for task in task_losses
        }

        # Overfitting check
        if hasattr(self, '_last_train_losses'):
            for task in avg_losses:
                if task in self._last_train_losses and self._last_train_losses[task] > 0:
                    ratio = avg_losses[task] / self._last_train_losses[task]
                    if ratio > cfg.OVERFIT_THRESHOLD:
                        self._log(f"  ⚠️  Overfitting detected in {task}: "
                                  f"train={self._last_train_losses[task]:.4f}, "
                                  f"val={avg_losses[task]:.4f} (ratio={ratio:.1f}x)")

        return avg_losses

    def save_checkpoint(self, epoch, is_best=False, periodic=False):
        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
        }

        if self.scheduler is not None:
            state['scheduler_state_dict'] = self.scheduler.state_dict()
        if self.ema is not None:
            state['ema_state_dict'] = self.ema.state_dict()
        if self.early_stopping is not None:
            state['early_stopping_state'] = self.early_stopping.state_dict()
        if self.auto_loss is not None:
            state['auto_loss_state_dict'] = self.auto_loss.state_dict()

        # Always save last.pt
        last_path = self.save_dir / 'last.pt'
        torch.save(state, last_path)

        if is_best:
            best_path = self.save_dir / 'best.pt'
            torch.save(state, best_path)
            self._log(f"  ✅ Saved best checkpoint: {best_path}")

        if periodic:
            periodic_path = self.save_dir / f'checkpoint_epoch_{epoch+1:03d}.pt'
            torch.save(state, periodic_path)
            self._log(f"  💾 Saved periodic checkpoint: {periodic_path}")

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 手动过滤形状不匹配的层，strict=False只跳过key缺失/多余，不跳过shape mismatch
        model_state      = self.model.state_dict()
        pretrained_state = checkpoint['model_state_dict']

        compatible, skipped_shape, skipped_missing = {}, [], []
        for k, v in pretrained_state.items():
            if k not in model_state:
                skipped_missing.append(k)
            elif model_state[k].shape != v.shape:
                skipped_shape.append(f"{k}: ckpt{list(v.shape)} → model{list(model_state[k].shape)}")
            else:
                compatible[k] = v

        missing, unexpected = self.model.load_state_dict(compatible, strict=False)

        if skipped_shape:
            self._log(f"  ⚠️  形状不匹配，已跳过 {len(skipped_shape)} 个层（将使用随机初始化）:")
            for s in skipped_shape[:8]:
                self._log(f"       {s}")
            if len(skipped_shape) > 8:
                self._log(f"       ... 共 {len(skipped_shape)} 个")
        if skipped_missing:
            self._log(f"  ⚠️  Checkpoint中有 {len(skipped_missing)} 个key在当前模型中不存在（已忽略）")
        if missing:
            self._log(f"  ⚠️  当前模型有 {len(missing)} 个key未从checkpoint加载（随机初始化）")

        try:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except (ValueError, KeyError) as e:
            self._log(f"  ⚠️  Optimizer state不兼容，从头开始（原因：{e}）")
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_metric = float('inf')  # resume时重置best_metric，让新结构有机会刷新best.pt

        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            try:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            except Exception:
                self._log("  ⚠️  Scheduler state不兼容，使用新scheduler从头开始")
        if 'ema_state_dict' in checkpoint and self.ema is not None:
            try:
                self.ema.load_state_dict(checkpoint['ema_state_dict'])
            except Exception:
                self._log("  ⚠️  EMA state不兼容，重新初始化EMA")
        if 'early_stopping_state' in checkpoint and self.early_stopping is not None:
            self.early_stopping.load_state_dict(checkpoint['early_stopping_state'])
        if 'auto_loss_state_dict' in checkpoint and self.auto_loss is not None:
            self.auto_loss.load_state_dict(checkpoint['auto_loss_state_dict'])

        self._log(f"  ✅ Resumed from epoch {self.current_epoch}: {checkpoint_path}")

    def close(self):
        if self.log_file:
            self.log_file.close()
