#!/bin/bash
# 快速消融实验脚本
# 预计完成时间：2-4小时（双GPU并行）

echo "=========================================="
echo "快速消融实验 - 关键策略验证"
echo "=========================================="

# 配置
BASE_CONFIG="configs/config_fast_ablation.py"
EPOCHS=15
IMAGE_SIZE=416

# 实验1: 仅AutoLoss
echo ""
echo "[1/2] 启动 Exp-A: 仅AutoLoss"
echo "----------------------------------------"

cat > configs/config_exp_a_fast.py << 'EOF'
from configs.config_fast_ablation import FastAblationConfig

class ExpAConfig(FastAblationConfig):
    """实验A: 仅启用AutoLoss"""

    # ✅ 启用AutoLoss
    USE_AUTO_LOSS = True
    AUTO_LOSS_INIT_LOG_VARS = [0.0, 0.0, 0.0]

    # ❌ 其他保持Baseline
    USE_STAGE_TRAINING = False
    TASK_BATCH_RATIOS = {'detection': 1.5, 'attribute': 0.9, 'segmentation': 1.5}
    ATTR_DROPOUT = 0.5
    GRAD_CLIP_NORM = 20.0
    GRAD_CLIP_SEG = 20.0

cfg = ExpAConfig()
EOF

# 实验2: 仅分阶段训练
echo ""
echo "[2/2] 启动 Exp-B: 仅分阶段训练"
echo "----------------------------------------"

cat > configs/config_exp_b_fast.py << 'EOF'
from configs.config_fast_ablation import FastAblationConfig

class ExpBConfig(FastAblationConfig):
    """实验B: 仅启用分阶段训练"""

    # ✅ 启用分阶段训练
    USE_STAGE_TRAINING = True
    STAGE_1_EPOCHS = 5   # 快速版本：5 epochs per stage
    STAGE_2_EPOCHS = 10
    STAGE_1_WEIGHTS = {'detection': 1.0, 'attribute': 0.3, 'segmentation': 0.0}
    STAGE_2_WEIGHTS = {'detection': 1.0, 'attribute': 0.5, 'segmentation': 0.2}
    STAGE_3_WEIGHTS = {'detection': 1.0, 'attribute': 0.7, 'segmentation': 0.3}

    # ❌ 其他保持Baseline
    USE_AUTO_LOSS = False
    LOSS_WEIGHT_DET = 1.0
    LOSS_WEIGHT_ATTR = 0.3
    LOSS_WEIGHT_SEG = 0.3
    TASK_BATCH_RATIOS = {'detection': 1.5, 'attribute': 0.9, 'segmentation': 1.5}
    ATTR_DROPOUT = 0.5
    GRAD_CLIP_NORM = 20.0
    GRAD_CLIP_SEG = 20.0

cfg = ExpBConfig()
EOF

# 创建输出目录
mkdir -p checkpoints_exp_a_fast
mkdir -p checkpoints_exp_b_fast
mkdir -p runs/exp_a_fast
mkdir -p runs/exp_b_fast

# 并行运行两个实验（如果有2个GPU）
if [ $(nvidia-smi -L | wc -l) -ge 2 ]; then
    echo ""
    echo "检测到多GPU，并行运行实验..."

    # GPU 0: Exp-A
    CUDA_VISIBLE_DEVICES=0 python train/train.py \
        --config configs/config_exp_a_fast.py \
        --output_dir checkpoints_exp_a_fast \
        --log_dir runs/exp_a_fast \
        > runs/exp_a_fast/train.log 2>&1 &
    PID_A=$!

    # GPU 1: Exp-B
    CUDA_VISIBLE_DEVICES=1 python train/train.py \
        --config configs/config_exp_b_fast.py \
        --output_dir checkpoints_exp_b_fast \
        --log_dir runs/exp_b_fast \
        > runs/exp_b_fast/train.log 2>&1 &
    PID_B=$!

    echo "Exp-A PID: $PID_A (GPU 0)"
    echo "Exp-B PID: $PID_B (GPU 1)"
    echo ""
    echo "监控进度："
    echo "  tail -f runs/exp_a_fast/train.log"
    echo "  tail -f runs/exp_b_fast/train.log"

    # 等待两个实验完成
    wait $PID_A
    wait $PID_B

else
    echo ""
    echo "单GPU模式，串行运行实验..."

    # 串行运行
    python train/train.py \
        --config configs/config_exp_a_fast.py \
        --output_dir checkpoints_exp_a_fast \
        --log_dir runs/exp_a_fast \
        > runs/exp_a_fast/train.log 2>&1

    python train/train.py \
        --config configs/config_exp_b_fast.py \
        --output_dir checkpoints_exp_b_fast \
        --log_dir runs/exp_b_fast \
        > runs/exp_b_fast/train.log 2>&1
fi

echo ""
echo "=========================================="
echo "快速消融实验完成！"
echo "=========================================="
echo ""
echo "结果位置："
echo "  Exp-A: runs/exp_a_fast/"
echo "  Exp-B: runs/exp_b_fast/"
echo ""
echo "下一步："
echo "  python analyze_fast_ablation.py"
