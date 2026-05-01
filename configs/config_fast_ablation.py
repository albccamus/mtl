"""
快速消融实验配置
目标：在2-4小时内完成关键实验验证
"""

from configs.config import Config

class FastAblationConfig(Config):
    """快速消融实验配置"""

    # ========== 加速设置 ==========

    # 1. 降低图像分辨率（最有效，速度提升2-3倍）
    IMAGE_SIZE = 416  # 640 → 416

    # 2. 增加batch size（充分利用GPU）
    BATCH_SIZE = 32  # 24 → 32
    VAL_BATCH_SIZE = 64  # 48 → 64

    # 3. 减少训练轮数
    EPOCHS = 15  # 50 → 15（足够看出趋势）

    # 4. 使用部分数据（可选，如果想进一步加速）
    # TASK_BATCH_RATIOS = {
    #     'detection': 0.75,      # 使用75%数据
    #     'attribute': 0.75,
    #     'segmentation': 0.75
    # }

    # 5. 更激进的早停（可选）
    USE_EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 5  # 15 → 5

    # 6. 减少验证频率（可选）
    VAL_INTERVAL = 2  # 每2个epoch验证一次

    # 7. 减少checkpoint保存
    SAVE_INTERVAL = 5  # 每5个epoch保存一次
    SAVE_BEST_ONLY = True  # 只保存最佳模型

    # ========== 保持原有优化策略 ==========
    # 其他参数继承自Config类

    @classmethod
    def display(cls):
        print("=" * 80)
        print("Fast Ablation Configuration")
        print("=" * 80)
        print(f"Image Size: {cls.IMAGE_SIZE} (原: 640)")
        print(f"Batch Size: {cls.BATCH_SIZE} (原: 24)")
        print(f"Epochs: {cls.EPOCHS} (原: 50)")
        print(f"预计单个实验时间: ~2-3小时")
        print("=" * 80)


# 创建配置实例
cfg = FastAblationConfig()
