#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速消融实验结果分析
"""

import re
from pathlib import Path
import pandas as pd


def parse_log_file(log_path):
    """解析训练日志，提取关键指标"""
    if not Path(log_path).exists():
        return None

    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 提取最后一个epoch的指标
    epochs = re.findall(r'Epoch (\d+)/\d+', content)
    if not epochs:
        return None

    last_epoch = epochs[-1]

    # 提取验证Loss
    det_val_pattern = rf'Epoch {last_epoch}.*?Det Val Loss:\s*([\d.]+)'
    seg_val_pattern = rf'Epoch {last_epoch}.*?Seg Val Loss:\s*([\d.]+)'
    attr_val_pattern = rf'Epoch {last_epoch}.*?Attr Val Loss:\s*([\d.]+)'

    det_val = re.search(det_val_pattern, content, re.DOTALL)
    seg_val = re.search(seg_val_pattern, content, re.DOTALL)
    attr_val = re.search(attr_val_pattern, content, re.DOTALL)

    # 提取过拟合比率
    overfit_pattern = rf'Epoch {last_epoch}.*?Overfit.*?:\s*([\d.]+)x'
    overfit = re.search(overfit_pattern, content, re.DOTALL)

    return {
        'last_epoch': int(last_epoch),
        'det_val_loss': float(det_val.group(1)) if det_val else None,
        'seg_val_loss': float(seg_val.group(1)) if seg_val else None,
        'attr_val_loss': float(attr_val.group(1)) if attr_val else None,
        'overfit_ratio': float(overfit.group(1)) if overfit else None,
    }


def main():
    print("=" * 80)
    print("快速消融实验结果分析")
    print("=" * 80)
    print()

    # 已有的Baseline数据（来自之前的实验）
    baseline_data = {
        'Experiment': 'Baseline',
        'Det Val Loss': 9.23,
        'Seg Val Loss': 0.78,
        'Attr Val Loss': 2.18,
        'Overfit Ratio': 2.24,
        'Note': '来自历史数据 (Epoch 11)'
    }

    # 已有的Optimized数据
    optimized_data = {
        'Experiment': 'Optimized (All)',
        'Det Val Loss': 6.05,
        'Seg Val Loss': 0.56,
        'Attr Val Loss': 2.15,
        'Overfit Ratio': 2.0,
        'Note': '来自历史数据 (Epoch 11)'
    }

    results = [baseline_data, optimized_data]

    # 解析Exp-A结果
    exp_a_log = 'runs/exp_a_fast/train.log'
    exp_a_data = parse_log_file(exp_a_log)
    if exp_a_data:
        results.append({
            'Experiment': 'Exp-A (AutoLoss)',
            'Det Val Loss': exp_a_data['det_val_loss'],
            'Seg Val Loss': exp_a_data['seg_val_loss'],
            'Attr Val Loss': exp_a_data['attr_val_loss'],
            'Overfit Ratio': exp_a_data['overfit_ratio'],
            'Note': f"快速实验 (Epoch {exp_a_data['last_epoch']})"
        })
    else:
        print(f"⚠️  未找到 {exp_a_log}")

    # 解析Exp-B结果
    exp_b_log = 'runs/exp_b_fast/train.log'
    exp_b_data = parse_log_file(exp_b_log)
    if exp_b_data:
        results.append({
            'Experiment': 'Exp-B (Stage Training)',
            'Det Val Loss': exp_b_data['det_val_loss'],
            'Seg Val Loss': exp_b_data['seg_val_loss'],
            'Attr Val Loss': exp_b_data['attr_val_loss'],
            'Overfit Ratio': exp_b_data['overfit_ratio'],
            'Note': f"快速实验 (Epoch {exp_b_data['last_epoch']})"
        })
    else:
        print(f"⚠️  未找到 {exp_b_log}")

    # 创建DataFrame
    df = pd.DataFrame(results)

    # 显示结果
    print("\n📊 实验结果对比")
    print("-" * 80)
    print(df.to_string(index=False))
    print()

    # 计算改进幅度
    if len(results) > 2:
        baseline_det = baseline_data['Det Val Loss']

        print("\n📈 相对Baseline的改进幅度")
        print("-" * 80)

        for result in results[2:]:  # 跳过Baseline和Optimized
            exp_name = result['Experiment']
            det_loss = result['Det Val Loss']
            if det_loss:
                improvement = (baseline_det - det_loss) / baseline_det * 100
                print(f"{exp_name:30s}: {improvement:+6.1f}%")

        print()

        # 分析AutoLoss和Stage Training的独立贡献
        if exp_a_data and exp_b_data:
            autoloss_contrib = (baseline_det - exp_a_data['det_val_loss']) / baseline_det * 100
            stage_contrib = (baseline_det - exp_b_data['det_val_loss']) / baseline_det * 100
            combined_effect = (baseline_det - optimized_data['Det Val Loss']) / baseline_det * 100

            print("\n🔍 策略贡献分析")
            print("-" * 80)
            print(f"AutoLoss独立贡献:        {autoloss_contrib:6.1f}%")
            print(f"分阶段训练独立贡献:      {stage_contrib:6.1f}%")
            print(f"组合效果 (A+B+C+D):      {combined_effect:6.1f}%")
            print(f"协同增益:                {combined_effect - autoloss_contrib - stage_contrib:6.1f}%")
            print()

    # 保存结果
    df.to_csv('fast_ablation_results.csv', index=False)
    print("✅ 结果已保存到: fast_ablation_results.csv")
    print()

    # 结论
    print("=" * 80)
    print("📝 快速消融实验结论")
    print("=" * 80)
    print()
    print("基于快速实验（15 epochs, 416分辨率）的结果：")
    print()
    if exp_a_data and exp_b_data:
        if exp_a_data['det_val_loss'] < exp_b_data['det_val_loss']:
            print("✅ AutoLoss的贡献 > 分阶段训练")
            print("   建议：优先保留AutoLoss机制")
        else:
            print("✅ 分阶段训练的贡献 > AutoLoss")
            print("   建议：优先保留分阶段训练策略")
    print()
    print("⚠️  注意：快速实验使用了降低的分辨率和较少的训练轮数")
    print("   如需精确结果，建议使用完整配置（640分辨率，30+ epochs）")
    print()


if __name__ == '__main__':
    main()
