"""
全量10万组样本生成脚本
严格遵循2.3节样本比例与规模强制要求
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import time


def main():
    print("=" * 60)
    print("全量10万组样本生成")
    print("=" * 60)

    from src.simulation.batch_simulator import BatchSimulator
    from src.config_loader import get_config

    config = get_config()
    bs = BatchSimulator(config)

    num_workers = config['simulation'].get('num_workers', 1)
    print(f"并行进程数: {num_workers}")
    print(f"注意: 10万组仿真耗时较长，建议使用多进程(num_workers>=4)")

    start_time = time.time()
    train_results, test_results = bs.generate_all_samples(num_workers=num_workers)
    elapsed = time.time() - start_time

    print(f"\n总耗时: {elapsed:.1f}秒 ({elapsed/60:.1f}分钟)")

    # 验证保存的样本
    print("\n--- 验证保存的样本 ---")
    sample_dir = bs.sample_dir

    for split in ['train', 'test']:
        path = os.path.join(sample_dir, f'{split}_samples.npz')
        if os.path.exists(path):
            data = np.load(path)
            n = len(data['is_fault'])
            n_normal = int(np.sum(~data['is_fault']))
            n_fault = int(np.sum(data['is_fault']))
            print(f"\n{split}_samples.npz:")
            print(f"  总样本数: {n}")
            print(f"  正常: {n_normal}, 故障: {n_fault}")
            print(f"  正常:故障 = {n_normal}:{n_fault} = {n_normal/n_fault:.2f}:1" if n_fault > 0 else "  无故障样本")
            print(f"  node_heads维度: {data['node_heads'].shape}")
            print(f"  link_flowrates维度: {data['link_flowrates'].shape}")
            print(f"  demands维度: {data['demands'].shape}")
            print(f"  leak_location_ids维度: {data['leak_location_ids'].shape}")
            print(f"  包含字段: {list(data.files)}")
        else:
            print(f"  文件不存在: {path}")

    # 生成微调样本
    print("\n--- 生成100组微调样本 ---")
    from src.simulation.finetune_sample import FinetuneSampleGenerator
    ft_gen = FinetuneSampleGenerator(config)
    ft_results = ft_gen.generate_finetune_samples(bs.base_model_path)

    ft_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'finetune', 'finetune_samples.npz'
    )
    if os.path.exists(ft_path):
        ft_data = np.load(ft_path)
        n_ft = len(ft_data['is_fault'])
        n_ft_normal = int(np.sum(~ft_data['is_fault']))
        n_ft_fault = int(np.sum(ft_data['is_fault']))
        print(f"\nfinetune_samples.npz:")
        print(f"  总样本数: {n_ft}")
        print(f"  正常: {n_ft_normal}, 故障: {n_ft_fault}")
        print(f"  monitor_heads维度: {ft_data['monitor_heads'].shape}")
        print(f"  包含字段: {list(ft_data.files)}")

    # 保存归一化参数
    print("\n--- 保存归一化参数 ---")
    from src.simulation.preprocessor import SamplePreprocessor
    preprocessor = SamplePreprocessor(config)

    train_path = os.path.join(sample_dir, 'train_samples.npz')
    if os.path.exists(train_path):
        train_dataset = preprocessor.preprocess_train_samples(train_path)
        norm_path = os.path.join(sample_dir, 'norm_params.npz')
        preprocessor.save_norm_params(norm_path)
        print(f"  归一化参数已保存: {norm_path}")
        print(f"  训练集Dataset长度: {len(train_dataset)}")
        print(f"  输入维度: {train_dataset[0][0].shape}")
        print(f"  输出维度: {train_dataset[0][1].shape}")

    print(f"\n{'='*60}")
    print(f"全量样本生成完成!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
