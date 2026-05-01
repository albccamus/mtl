"""
检查checkpoint文件是否可用
"""
import os
import torch

checkpoint_path = '/root/autodl-tmp/new_task/checkpoints_stage3/best.pt'

print("="*80)
print("Checking Checkpoint File")
print("="*80)

# 检查文件是否存在
if not os.path.exists(checkpoint_path):
    print(f"❌ File not found: {checkpoint_path}")
    print("\nSearching for checkpoint files...")

    # 搜索可能的位置
    search_paths = [
        '/root/autodl-tmp/new_task/checkpoints_stage3/',
        '/root/autodl-tmp/new_task/checkpoints/',
        '/root/autodl-tmp/new_task/',
        'checkpoints_stage3/',
        'checkpoints/',
    ]

    for path in search_paths:
        if os.path.exists(path):
            print(f"\n✓ Found directory: {path}")
            files = [f for f in os.listdir(path) if f.endswith('.pt')]
            if files:
                print(f"  Checkpoint files:")
                for f in files:
                    full_path = os.path.join(path, f)
                    size = os.path.getsize(full_path) / (1024*1024)  # MB
                    print(f"    - {f} ({size:.2f} MB)")
else:
    print(f"✓ File exists: {checkpoint_path}")

    # 检查文件大小
    size = os.path.getsize(checkpoint_path) / (1024*1024)  # MB
    print(f"  Size: {size:.2f} MB")

    # 尝试加载
    print("\nTrying to load checkpoint...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print("✅ Checkpoint loaded successfully!")

        # 显示checkpoint信息
        if 'epoch' in checkpoint:
            print(f"  Epoch: {checkpoint['epoch']}")
        if 'model_state_dict' in checkpoint:
            print(f"  Contains model_state_dict: ✓")

        print("\n✅ Checkpoint is valid and can be used!")

    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        print("\nThe checkpoint file may be corrupted.")

print("="*80)
