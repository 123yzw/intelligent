import sys, os, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.config_loader import get_config
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.batch_simulator import BatchSimulator
from src.simulation.finetune_sample import FinetuneSampleGenerator

config = get_config()
mgr = HanoiNetworkManager(config)
mgr.load_original_hanoi()
mgr.build_extended_network()

print("=" * 70)
print("  2.3/2.4 批量仿真与样本库 验证测试")
print("=" * 70)

# 1. 样本比例验证
print("\n[1] 样本比例验证")
num_normal = config['simulation']['num_normal_samples']
num_fault = config['simulation']['num_fault_samples']
num_test = config['simulation']['num_test_samples']
total_normal = num_normal + round(num_test * 7.0 / 9.0)
total_fault = num_fault + round(num_test * 2.0 / 9.0)
total = total_normal + total_fault
print(f"  正常工况总采样: {total_normal}")
print(f"  故障工况总采样: {total_fault}")
print(f"  总采样: {total}")
print(f"  正常:故障 = {total_normal}:{total_fault} = {total_normal/total_fault:.2f}:1 (预期3.5:1)")
print(f"  测试集占比: {num_test/total*100:.1f}% (预期10%)")

# 2. 小规模批量仿真测试
print("\n[2] 小规模批量仿真测试 (20正常+10故障)")
batch = BatchSimulator(config)
batch.initialize_base_model()

import pickle
with open(batch.base_model_path, 'rb') as f:
    base_wn = pickle.load(f)

batch.network_mgr.wn_extended = base_wn
batch.network_mgr._collect_extended_params()

node_names = batch.network_mgr.original_node_names
leak_node_names = batch.network_mgr.leak_node_names
original_pipe_names = list(batch.network_mgr.original_pipe_params.keys())

normal_samples = batch.sampler.sample_normal_conditions(20, node_names, leak_node_names)
normal_results = batch._batch_simulate_normal(base_wn, normal_samples, node_names, num_workers=1)
print(f"  正常工况有效: {len(normal_results)}/20")

fault_samples = batch.sampler.sample_fault_conditions(10, node_names, leak_node_names)
fault_results = batch._batch_simulate_fault(
    base_wn, fault_samples, node_names, leak_node_names, original_pipe_names, num_workers=1
)
print(f"  故障工况有效: {len(fault_results)}/10")

# 3. 验证仿真结果维度
if normal_results:
    r = normal_results[0]
    print(f"\n[3] 仿真结果维度验证")
    print(f"  node_head: {r['node_head'].shape} (预期66, 含水库)")
    print(f"  node_pressure: {r['node_pressure'].shape}")
    print(f"  link_flowrate: {r['link_flowrate'].shape} (预期68)")
    print(f"  demands: {r['demands'].shape} (预期31)")
    print(f"  leak_location_id: {r['leak_location_id'].shape} (预期65)")
    print(f"  leak_area: {r['leak_area']} (正常工况应为0.0)")
    print(f"  is_fault标记: {r['type']} (正常工况应为normal)")

if fault_results:
    r = fault_results[0]
    print(f"\n  故障工况样本:")
    print(f"  leak_area: {r['leak_area']:.6f} m²")
    print(f"  leak_relative_position: {r['leak_relative_position']:.4f}")
    print(f"  is_fault标记: {r['type']} (故障工况应为fault)")
    leak_loc = r['leak_location_id']
    loc_idx = np.argmax(leak_loc)
    print(f"  泄漏位置索引: {loc_idx} (0-30=原生节点, 31-64=管段)")

# 4. 微调样本生成测试
print("\n[4] 微调样本生成测试 (5正常+3故障)")
finetune_gen = FinetuneSampleGenerator(config)
finetune_results = finetune_gen.generate_finetune_samples(batch.base_model_path)
print(f"  微调样本总数: {len(finetune_results)}")

if finetune_results:
    normal_count = sum(1 for r in finetune_results if r['type'] == 'normal')
    fault_count = sum(1 for r in finetune_results if r['type'] == 'fault')
    print(f"  正常: {normal_count}, 故障: {fault_count}")

    r = finetune_results[0]
    print(f"  monitor_heads: {list(r['monitor_heads'].keys())}")
    print(f"  糙率偏差验证:")
    base_roughness = config['network']['roughness_nominal']
    bias_factor = config['network'].get('roughness_bias_factor', 1.1)
    print(f"    标称糙率: {base_roughness}")
    print(f"    偏差因子: {bias_factor}")
    print(f"    微调糙率: {base_roughness * bias_factor}")

# 5. Pickle基础模型验证
print("\n[5] Pickle基础模型验证")
with open(batch.base_model_path, 'rb') as f:
    wn_loaded = pickle.load(f)
import wntr
num_j = sum(1 for _, n in wn_loaded.nodes() if isinstance(n, wntr.network.Junction))
num_p = sum(1 for _ in wn_loaded.pipes())
print(f"  加载后节点数: {num_j} (预期65)")
print(f"  加载后管段数: {num_p} (预期68)")

from src.simulation.simulator import WNTRSimulatorEngine
engine = WNTRSimulatorEngine(config)
result = engine.run_steady_state(wn_loaded)
print(f"  加载后仿真: {'成功' if result else '失败'}")

all_pass = (
    len(normal_results) > 0 and
    len(fault_results) > 0 and
    num_j == 65 and
    num_p == 68 and
    result is not None
)
print(f"\n  最终结论: {'ALL PASS' if all_pass else 'HAS ISSUES'}")
