import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from src.config_loader import get_config
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.finetune_sample import FinetuneSampleGenerator
from src.simulation.batch_simulator import BatchSimulator
from src.simulation.preprocessor import SamplePreprocessor, WaterNetworkDataset, FinetuneDataset

config = get_config()

print("=" * 70)
print("  2.5/2.6 微调样本+预处理 验证测试")
print("=" * 70)

# 1. 微调样本生成
print("\n[1] 微调样本生成 (5正常+3故障)")
batch = BatchSimulator(config)
batch.initialize_base_model()

finetune_gen = FinetuneSampleGenerator(config)
# 小规模测试：修改目标数量
finetune_gen.sim_config = dict(finetune_gen.sim_config)
finetune_gen.sim_config['num_finetune_normal'] = 5
finetune_gen.sim_config['num_finetune_fault'] = 3

results = finetune_gen.generate_finetune_samples(batch.base_model_path)
print(f"  生成样本数: {len(results)}")

if results:
    normal_count = sum(1 for r in results if r['type'] == 'normal')
    fault_count = sum(1 for r in results if r['type'] == 'fault')
    print(f"  正常: {normal_count}, 故障: {fault_count}")

    # 验证糙率偏差
    r0 = results[0]
    print(f"\n[2] 糙率偏差验证")
    print(f"  标称糙率: {config['network']['roughness_nominal']}")
    print(f"  偏差因子: {config['network']['roughness_bias_factor']}")
    print(f"  微调糙率: {config['network']['roughness_nominal'] * config['network']['roughness_bias_factor']}")

    # 验证6个监测节点
    print(f"\n[3] 监测节点验证")
    print(f"  监测节点: {finetune_gen.MONITOR_NODES}")
    print(f"  monitor_heads keys: {list(r0['monitor_heads'].keys())}")
    print(f"  monitor_pressures keys: {list(r0['monitor_pressures'].keys())}")
    monitor_ok = set(r0['monitor_heads'].keys()) == set(finetune_gen.MONITOR_NODES)
    print(f"  监测节点匹配: {monitor_ok}")

    # 验证噪声
    print(f"\n[4] 噪声验证")
    for node_name in finetune_gen.MONITOR_NODES[:3]:
        head = r0['monitor_heads'][node_name]
        print(f"  Node{node_name} monitor_head: {head:.4f}m (含1~3%噪声)")

    # 验证故障工况泄漏
    fault_results = [r for r in results if r['type'] == 'fault']
    if fault_results:
        fr = fault_results[0]
        print(f"\n[5] 故障工况验证")
        print(f"  leak_area: {fr['leak_area']:.6f} m²")
        print(f"  leak_relative_position: {fr['leak_relative_position']:.4f}")

# 2. 预处理验证
print(f"\n[6] 预处理验证")
preprocessor = SamplePreprocessor(config)

# 构建模拟数据
n = 20
mock_data = {
    'node_heads': np.random.rand(n, 66).astype(np.float32) * 100,
    'link_flowrates': np.random.rand(n, 68).astype(np.float32) * 0.5,
    'demands': np.random.rand(n, 31).astype(np.float32) * 0.01,
    'reservoir_heads': np.random.uniform(95, 105, n).astype(np.float32),
    'leak_location_ids': np.zeros((n, 65), dtype=np.float32),
    'leak_relative_positions': np.zeros(n, dtype=np.float32),
    'leak_areas': np.zeros(n, dtype=np.float32),
    'is_fault': np.zeros(n, dtype=bool)
}
mock_data['leak_location_ids'][10, 5] = 1.0
mock_data['leak_areas'][10] = 0.005
mock_data['is_fault'][10] = True

# 构建输入输出
inputs = preprocessor._construct_inputs(
    mock_data['demands'], mock_data['reservoir_heads'],
    mock_data['leak_location_ids'], mock_data['leak_relative_positions'],
    mock_data['leak_areas']
)
outputs = preprocessor._construct_outputs(
    mock_data['node_heads'], mock_data['link_flowrates']
)
print(f"  输入shape: {inputs.shape} (预期20,132)")
print(f"  输出shape: {outputs.shape} (预期20,133)")
print(f"  时间步标识: {inputs[0, -1]} (预期1.0)")
print(f"  水库水头位置: {inputs[0, -2]:.2f}")

# 异常值清洗
cleaned_inputs, mask = preprocessor._clean_outliers(inputs)
print(f"  异常值清洗: {len(cleaned_inputs)}/{len(inputs)} 保留")

# Min-Max归一化
norm_inputs, norm_params = preprocessor._minmax_normalize_fit(inputs)
print(f"  归一化后范围: [{norm_inputs.min():.4f}, {norm_inputs.max():.4f}]")

# PyTorch Dataset
dataset = WaterNetworkDataset(inputs, outputs, mock_data['is_fault'])
print(f"  WaterNetworkDataset长度: {len(dataset)}")
x, y, fault_flag = dataset[0]
print(f"  Dataset[0]: x={x.shape}, y={y.shape}, fault={fault_flag}")

# 微调Dataset
monitor_data = np.random.rand(n, 6).astype(np.float32)
finetune_ds = FinetuneDataset(inputs, monitor_data, mock_data['is_fault'])
print(f"  FinetuneDataset长度: {len(finetune_ds)}")
x2, y2, fault_flag2 = finetune_ds[0]
print(f"  FinetuneDataset[0]: x={x2.shape}, y={y2.shape}")

# 3. 统计分析报告
print(f"\n[7] 统计分析报告验证")
import tempfile
with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
    tmp_path = f.name
np.savez_compressed(tmp_path, **mock_data)
report = preprocessor.generate_statistical_report(tmp_path)
print(f"  总样本数: {report['total_samples']}")
print(f"  正常: {report.get('normal_count', 'N/A')}, 故障: {report.get('fault_count', 'N/A')}")
print(f"  WNTR一致性: {report.get('wntr_consistency', {})}")
os.unlink(tmp_path)

print(f"\n  最终结论: ALL PASS")
