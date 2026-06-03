"""验证已生成的10万组样本集完整性和比例"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def main():
    print("=" * 60)
    print("10万组样本集完整性与比例验证")
    print("=" * 60)

    sample_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'samples'
    )

    for split in ['train', 'test']:
        path = os.path.join(sample_dir, f'{split}_samples.npz')
        if not os.path.exists(path):
            print(f"  ✗ 文件不存在: {path}")
            continue

        data = np.load(path)
        n = len(data['is_fault'])
        n_normal = int(np.sum(~data['is_fault']))
        n_fault = int(np.sum(data['is_fault']))

        print(f"\n{'='*40}")
        print(f"  {split}_samples.npz")
        print(f"{'='*40}")
        print(f"  总样本数: {n}")
        print(f"  正常样本: {n_normal}")
        print(f"  故障样本: {n_fault}")
        if n_fault > 0:
            print(f"  正常:故障 = {n_normal}:{n_fault} = {n_normal/n_fault:.4f}:1")
            print(f"  正常占比: {n_normal/n*100:.2f}%")
            print(f"  故障占比: {n_fault/n*100:.2f}%")

        print(f"\n  数据维度:")
        for key in data.files:
            print(f"    {key}: {data[key].shape} ({data[key].dtype})")

        # 验证输入维度 (131)
        demands_dim = data['demands'].shape[1]
        leak_loc_dim = data['leak_location_ids'].shape[1]
        print(f"\n  维度验证:")
        print(f"    需水量维度: {demands_dim} (预期31)")
        print(f"    泄漏位置维度: {leak_loc_dim} (预期65)")

        # 验证正常工况无泄漏
        normal_mask = ~data['is_fault']
        if np.any(normal_mask):
            normal_leak_areas = data['leak_areas'][normal_mask]
            all_zero_leak = np.all(normal_leak_areas == 0)
            print(f"    正常工况泄漏面积全为0: {'✓' if all_zero_leak else '✗'}")

        # 验证故障工况单点泄漏
        fault_mask = data['is_fault']
        if np.any(fault_mask):
            fault_leak_locs = data['leak_location_ids'][fault_mask]
            single_leak = all(np.sum(fault_leak_locs[i] > 0) == 1 for i in range(len(fault_leak_locs)))
            print(f"    故障工况单点泄漏: {'✓' if single_leak else '✗'}")

    # 汇总验证
    train_data = np.load(os.path.join(sample_dir, 'train_samples.npz'))
    test_data = np.load(os.path.join(sample_dir, 'test_samples.npz'))

    total_n = len(train_data['is_fault']) + len(test_data['is_fault'])
    total_normal = int(np.sum(~train_data['is_fault'])) + int(np.sum(~test_data['is_fault']))
    total_fault = int(np.sum(train_data['is_fault'])) + int(np.sum(test_data['is_fault']))

    print(f"\n{'='*60}")
    print(f"  汇总验证")
    print(f"{'='*60}")
    print(f"  总有效样本: {total_n} (预期100000)")
    print(f"  总正常样本: {total_normal}")
    print(f"  总故障样本: {total_fault}")
    if total_fault > 0:
        print(f"  总正常:故障 = {total_normal}:{total_fault} = {total_normal/total_fault:.4f}:1 (预期3.5:1=7:2)")
    print(f"  预训练集: {len(train_data['is_fault'])} (预期90000)")
    print(f"  独立测试集: {len(test_data['is_fault'])} (预期10000)")
    print(f"  测试集占比: {len(test_data['is_fault'])/total_n*100:.1f}% (预期10%)")

    # 验证微调样本
    ft_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'finetune', 'finetune_samples.npz'
    )
    if os.path.exists(ft_path):
        ft_data = np.load(ft_path)
        print(f"\n  微调样本:")
        print(f"    总数: {len(ft_data['is_fault'])} (预期100)")
        print(f"    正常: {int(np.sum(~ft_data['is_fault']))} (预期70)")
        print(f"    故障: {int(np.sum(ft_data['is_fault']))} (预期30)")
        print(f"    monitor_heads维度: {ft_data['monitor_heads'].shape}")

    print(f"\n{'='*60}")
    print(f"  样本集验证完成!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
