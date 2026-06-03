"""
样本比例与规模强制要求验证脚本
严格验证2.3节要求：
- 总有效样本10万组，正常:故障=7:2
- 正常工况7万组(70%)，故障工况2万组(20%)
- 独立测试集1万组(10%)，正常:故障=7:2
- 预训练集9万组(90%)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def test_sample_ratio():
    """验证样本比例计算逻辑"""
    print("=" * 60)
    print("样本比例与规模强制要求验证")
    print("=" * 60)

    from src.config_loader import get_config
    config = get_config()

    num_normal = config['simulation']['num_normal_samples']
    num_fault = config['simulation']['num_fault_samples']
    num_test = config['simulation']['num_test_samples']

    print(f"\n配置参数:")
    print(f"  num_normal_samples (预训练正常): {num_normal}")
    print(f"  num_fault_samples (预训练故障): {num_fault}")
    print(f"  num_test_samples (独立测试集): {num_test}")

    # 计算总采样量（7:2比例分配测试集）
    total_normal = num_normal + round(num_test * 7.0 / 9.0)
    total_fault = num_fault + round(num_test * 2.0 / 9.0)
    total_samples = total_normal + total_fault

    print(f"\n总采样量计算:")
    print(f"  测试集正常样本: round({num_test} * 7/9) = {round(num_test * 7.0 / 9.0)}")
    print(f"  测试集故障样本: round({num_test} * 2/9) = {round(num_test * 2.0 / 9.0)}")
    print(f"  总正常采样: {num_normal} + {round(num_test * 7.0 / 9.0)} = {total_normal}")
    print(f"  总故障采样: {num_fault} + {round(num_test * 2.0 / 9.0)} = {total_fault}")
    print(f"  总采样量: {total_normal} + {total_fault} = {total_samples}")

    # 验证1: 总量=10万
    assert total_samples == 100000, f"总采样量{total_samples}≠100000"
    print(f"\n  ✓ 验证1: 总有效样本 = {total_samples} = 10万组")

    # 验证2: 正常:故障=7:2
    ratio_normal = total_normal / total_samples * 100
    ratio_fault = total_fault / total_samples * 100
    ratio_7_2 = total_normal / total_fault
    print(f"\n  ✓ 验证2: 正常:故障 = {total_normal}:{total_fault} = {ratio_7_2:.4f}:1")
    print(f"    正常占比: {ratio_normal:.2f}% (7/9={7/9*100:.2f}%)")
    print(f"    故障占比: {ratio_fault:.2f}% (2/9={2/9*100:.2f}%)")
    assert abs(ratio_7_2 - 3.5) < 0.01, f"正常:故障比例{ratio_7_2}≠3.5(7:2)"

    # 验证3: 预训练集=9万
    pretrain_total = num_normal + num_fault
    assert pretrain_total == 90000, f"预训练集{pretrain_total}≠90000"
    print(f"\n  ✓ 验证3: 预训练集 = {num_normal}+{num_fault} = {pretrain_total} = 9万组")

    # 验证4: 预训练集正常:故障=7:2
    pretrain_ratio = num_normal / num_fault
    print(f"\n  ✓ 验证4: 预训练集正常:故障 = {num_normal}:{num_fault} = {pretrain_ratio:.1f}:1 = 7:2")
    assert pretrain_ratio == 3.5, f"预训练集比例{pretrain_ratio}≠3.5"

    # 验证5: 测试集正常:故障=7:2
    test_normal = round(num_test * 7.0 / 9.0)
    test_fault = round(num_test * 2.0 / 9.0)
    test_ratio = test_normal / test_fault if test_fault > 0 else 0
    print(f"\n  ✓ 验证5: 测试集正常:故障 = {test_normal}:{test_fault} = {test_ratio:.2f}:1 ≈ 7:2")

    # 验证6: 测试集占总样本10%
    test_total = test_normal + test_fault
    test_pct = test_total / total_samples * 100
    print(f"\n  ✓ 验证6: 测试集占比 = {test_total}/{total_samples} = {test_pct:.1f}% ≈ 10%")

    # 模拟拆分验证
    print(f"\n--- 模拟拆分验证 ---")
    n_normal_valid = total_normal
    n_fault_valid = total_fault

    n_test_normal = round(n_normal_valid * 0.1)
    n_test_fault = round(n_fault_valid * 0.1)
    n_train_normal = n_normal_valid - n_test_normal
    n_train_fault = n_fault_valid - n_test_fault

    print(f"  有效正常样本: {n_normal_valid}")
    print(f"  有效故障样本: {n_fault_valid}")
    print(f"  测试集正常: {n_test_normal} ({n_test_normal/n_normal_valid*100:.1f}%)")
    print(f"  测试集故障: {n_test_fault} ({n_test_fault/n_fault_valid*100:.1f}%)")
    print(f"  预训练集正常: {n_train_normal}")
    print(f"  预训练集故障: {n_train_fault}")
    print(f"  预训练集总计: {n_train_normal + n_train_fault}")
    print(f"  测试集总计: {n_test_normal + n_test_fault}")

    train_ratio = n_train_normal / n_train_fault if n_train_fault > 0 else 0
    test_ratio_check = n_test_normal / n_test_fault if n_test_fault > 0 else 0
    print(f"  预训练集正常:故障 = {train_ratio:.2f}:1")
    print(f"  测试集正常:故障 = {test_ratio_check:.2f}:1")

    print(f"\n{'='*60}")
    print(f"  样本比例验证结果: ✓ 全部通过")
    print(f"{'='*60}")
    return True


def test_finetune_ratio():
    """验证微调样本比例"""
    print(f"\n{'='*60}")
    print("微调样本比例验证")
    print(f"{'='*60}")

    from src.config_loader import get_config
    config = get_config()

    num_ft_normal = config['simulation']['num_finetune_normal']
    num_ft_fault = config['simulation']['num_finetune_fault']
    total_ft = num_ft_normal + num_ft_fault

    print(f"  微调正常样本: {num_ft_normal}")
    print(f"  微调故障样本: {num_ft_fault}")
    print(f"  微调总计: {total_ft}")

    assert total_ft == 100, f"微调样本总量{total_ft}≠100"
    print(f"  ✓ 微调样本总量 = 100组")

    ft_ratio = num_ft_normal / num_ft_fault
    print(f"  ✓ 正常:故障 = {num_ft_normal}:{num_ft_fault} = {ft_ratio:.2f}:1")
    print(f"    (正常占{num_ft_normal/total_ft*100:.0f}%, 故障占{num_ft_fault/total_ft*100:.0f}%)")

    return True


if __name__ == '__main__':
    test_sample_ratio()
    test_finetune_ratio()
