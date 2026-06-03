import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.config_loader import get_config
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.lhs_sampler import LHSSampler

config = get_config()
mgr = HanoiNetworkManager(config)
mgr.load_original_hanoi()
mgr.build_extended_network()

sampler = LHSSampler(config)
node_names = mgr.original_node_names
leak_names = mgr.leak_node_names

print("=" * 70)
print("  2.2 全工况拉丁超立方采样设计 验证测试")
print("=" * 70)

# 1. 正常工况采样
print("\n[1] 正常工况采样 (700组)")
normal = sampler.sample_normal_conditions(700, node_names, leak_names)
print(f"  demands shape: {normal['demands'].shape} (预期700,31)")
print(f"  reservoir_head shape: {normal['reservoir_head'].shape} (预期700,)")
print(f"  leak_location_id shape: {normal['leak_location_id'].shape} (预期700,65)")
print(f"  leak_area全为0: {np.all(normal['leak_area'] == 0.0)}")
print(f"  leak_relative_position全为0: {np.all(normal['leak_relative_position'] == 0.0)}")
print(f"  is_fault全为False: {np.all(normal['is_fault'] == False)}")
print(f"  demands范围: [{normal['demands'].min():.6f}, {normal['demands'].max():.6f}]")
print(f"    预期: [{0.01*0.3:.6f}, {0.01*1.5:.6f}]")
print(f"  reservoir_head范围: [{normal['reservoir_head'].min():.2f}, {normal['reservoir_head'].max():.2f}]")
print(f"    预期: [95.00, 105.00]")

# 2. 故障工况采样
print("\n[2] 故障工况采样 (200组)")
fault = sampler.sample_fault_conditions(200, node_names, leak_names)
print(f"  demands shape: {fault['demands'].shape} (预期200,31)")
print(f"  leak_location_id shape: {fault['leak_location_id'].shape} (预期200,65)")
print(f"  is_fault全为True: {np.all(fault['is_fault'] == True)}")
print(f"  leak_area范围: [{fault['leak_area'][fault['leak_area']>0].min():.2e}, {fault['leak_area'].max():.2e}] m²")
print(f"    预期cm²: [0.1, 100.0]")
print(f"  k值范围(管段泄漏): [{fault['leak_relative_position'][fault['leak_relative_position']>0].min():.4f}, {fault['leak_relative_position'].max():.4f}]")
print(f"    预期: [0.05, 0.95]")

# 3. 单泄漏点约束验证
print("\n[3] 单泄漏点约束验证")
single_leak = sampler.verify_single_leak_constraint(fault)
print(f"  通过: {single_leak['passed']}")
print(f"  违反数: {single_leak['violation_count']}/{single_leak['total_samples']}")
print(f"  最大泄漏点数: {single_leak['max_leak_count']} (预期1)")

# 4. 采样可复现性验证
print("\n[4] 采样可复现性验证")
repro = sampler.verify_reproducibility(50, node_names, leak_names)
print(f"  正常工况可复现: {repro['normal_reproducible']}")
print(f"  故障工况可复现: {repro['fault_reproducible']}")
print(f"  总体可复现: {repro['overall_reproducible']}")

# 5. 均匀性验证
print("\n[5] 均匀性验证")
normal_uni = sampler.verify_uniformity(normal)
fault_uni = sampler.verify_uniformity(fault)
print(f"  正常工况均匀性分数: {normal_uni['uniformity_score']:.4f}")
print(f"  故障工况均匀性分数: {fault_uni['uniformity_score']:.4f}")

# 6. 覆盖验证
print("\n[6] 工况参数空间覆盖验证")
normal_cov = sampler.verify_coverage(normal, node_names, leak_names)
fault_cov = sampler.verify_coverage(fault, node_names, leak_names)
print(f"  正常工况:")
print(f"    需水量范围: {normal_cov['demand_range_pct'][0]:.1f}%~{normal_cov['demand_range_pct'][1]:.1f}% (预期30%~150%)")
print(f"    水库水头范围: {normal_cov['head_range_m'][0]:.2f}~{normal_cov['head_range_m'][1]:.2f}m (预期95~105m)")
print(f"  故障工况:")
print(f"    泄漏位置覆盖: {fault_cov['covered_locations']}/{fault_cov['total_locations']} ({fault_cov['location_coverage_pct']:.1f}%)")
print(f"    泄漏面积范围: {fault_cov['leak_area_range_cm2'][0]:.4f}~{fault_cov['leak_area_range_cm2'][1]:.2f}cm² (预期0.1~100)")
print(f"    k值范围: {fault_cov['k_range'][0]:.4f}~{fault_cov['k_range'][1]:.4f} (预期0.05~0.95)")

# 7. 样本比例验证
print("\n[7] 样本比例验证 (正常:故障=7:2)")
num_normal = config['simulation']['num_normal_samples']
num_fault = config['simulation']['num_fault_samples']
num_test = config['simulation']['num_test_samples']
total = num_normal + num_fault + num_test
ratio = num_normal / num_fault
print(f"  正常工况: {num_normal}组")
print(f"  故障工况: {num_fault}组")
print(f"  独立测试集: {num_test}组")
print(f"  总样本: {total}组")
print(f"  正常:故障比例: {num_normal}:{num_fault} = {ratio:.2f}:1 (预期7:2 = 3.5:1)")
print(f"  测试集占比: {num_test/total*100:.1f}% (预期10%)")

# 8. 覆盖报告
print("\n[8] 工况参数空间覆盖验证报告")
report = sampler.generate_coverage_report(700, 200, node_names, leak_names)
print(f"  overall_passed: {report['overall_passed']}")
print(f"  normal_uniformity: {report['normal_uniformity']:.4f}")
print(f"  fault_uniformity: {report['fault_uniformity']:.4f}")
print(f"  reproducibility: {report['reproducibility']}")
print(f"  single_leak_constraint: {report['single_leak_constraint']}")
print(f"  normal_leak_area_zero: {report['normal_leak_area_zero']}")

all_pass = (
    report['overall_passed'] and
    single_leak['passed'] and
    repro['overall_reproducible'] and
    abs(ratio - 3.5) < 0.01 and
    abs(num_test/total - 0.1) < 0.01
)
print(f"\n  最终结论: {'ALL PASS' if all_pass else 'HAS ISSUES'}")
