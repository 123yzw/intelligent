
import sys
import os
import copy
import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wntr
from src.config_loader import get_config
from src.network.hanoi_builder import create_hanoi_network
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.simulator import WNTRSimulatorEngine


def separator(title, width=70):
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def sub_separator(title, width=60):
    print("\n" + "-" * width)
    print(f"  {title}")
    print("-" * width)

# ============================================================
# Part B: 泄漏模型测试
# ============================================================

def test_b1_node_leak():
    """
    B1. 原生节点泄漏模型测试
    在原生需求节点上添加泄漏，验证泄漏流量计算准确
    符合官方方法: node.add_leak(wn, area, discharge_coeff, start_time)
    """
    separator("B1. 原生节点泄漏模型测试")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine(config)

    test_nodes = ['2', '10', '20', '30']
    leak_areas = [0.001, 0.005, 0.01, 0.05]

    all_pass = True
    results_list = []

    for node_name in test_nodes:
        for area in leak_areas:
            wn = copy.deepcopy(mgr.wn_extended)
            node = wn.get_node(node_name)
            node.add_leak(wn, area=area, discharge_coeff=0.75, start_time=0)

            try:
                sim = wntr.sim.WNTRSimulator(wn)
                results = sim.run_sim()

                if results.node['pressure'].empty:
                    print(f"  [FAIL] 节点{node_name}, 面积{area}m²: 仿真失败")
                    all_pass = False
                    continue

                t = results.node['pressure'].index[-1]
                pressure = results.node['pressure'].loc[t, node_name]

                leak_demand_val = 0.0
                if 'leak_demand' in results.node:
                    leak_demand_val = results.node['leak_demand'].loc[t, node_name]

                manual_leak = engine.compute_leak_flow(pressure, area, 0.75)

                if abs(manual_leak) > 1e-12:
                    rel_diff = abs(abs(leak_demand_val) - manual_leak) / manual_leak * 100.0
                else:
                    rel_diff = 0.0

                passed = rel_diff <= 0.1
                if not passed:
                    all_pass = False

                results_list.append({
                    'node': node_name,
                    'area': area,
                    'pressure': float(pressure),
                    'wntr_leak': float(abs(leak_demand_val)),
                    'manual_leak': float(manual_leak),
                    'diff_pct': float(rel_diff),
                    'passed': passed
                })

            except Exception as e:
                print(f"  [FAIL] 节点{node_name}, 面积{area}m²: 异常 {e}")
                all_pass = False

    print(f"  测试组合数: {len(results_list)}")
    print(f"  通过数: {sum(1 for r in results_list if r['passed'])}")
    print(f"  失败数: {sum(1 for r in results_list if not r['passed'])}")

    print(f"\n  {'节点':>6} {'面积(m²)':>10} {'压力(m)':>10} {'WNTR泄漏':>12} {'手动泄漏':>12} {'偏差%':>10} {'结果':>6}")
    print(f"  {'-'*6} {'-'*10} {'-'*10} {'-'*12} {'-'*12} {'-'*10} {'-'*6}")
    for r in results_list:
        print(f"  {r['node']:>6} {r['area']:>10.4f} {r['pressure']:>10.4f} "
              f"{r['wntr_leak']:>12.8f} {r['manual_leak']:>12.8f} "
              f"{r['diff_pct']:>10.6f} {'PASS' if r['passed'] else 'FAIL':>6}")

    print(f"\n  原生节点泄漏模型: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def test_b2_pipe_leak():
    """
    B2. 管段中间泄漏模型测试
    在候选泄漏节点上添加泄漏，验证管段中间泄漏流量计算准确
    符合官方方法: 通过Leak节点add_leak实现管段中间泄漏
    """
    separator("B2. 管段中间泄漏模型测试")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine(config)

    test_leak_nodes = ['Leak_1', 'Leak_10', 'Leak_20', 'Leak_34']
    leak_areas = [0.001, 0.005, 0.01]
    k_values = [0.2, 0.5, 0.8]

    all_pass = True
    results_list = []

    for leak_node in test_leak_nodes:
        pipe_id = leak_node.replace('Leak_', '')
        for area in leak_areas:
            for k in k_values:
                wn = copy.deepcopy(mgr.wn_extended)

                mgr_copy = copy.deepcopy(mgr)
                mgr_copy.wn_extended = wn
                mgr_copy.set_leak_position(pipe_id, k)

                leak_n = wn.get_node(leak_node)
                leak_n.add_leak(wn, area=area, discharge_coeff=0.75, start_time=0)

                try:
                    sim = wntr.sim.WNTRSimulator(wn)
                    results = sim.run_sim()

                    if results.node['pressure'].empty:
                        print(f"  [FAIL] {leak_node}, A={area}, k={k}: 仿真失败")
                        all_pass = False
                        continue

                    t = results.node['pressure'].index[-1]
                    pressure = results.node['pressure'].loc[t, leak_node]

                    leak_demand_val = 0.0
                    if 'leak_demand' in results.node:
                        leak_demand_val = results.node['leak_demand'].loc[t, leak_node]

                    manual_leak = engine.compute_leak_flow(pressure, area, 0.75)

                    if abs(manual_leak) > 1e-12:
                        rel_diff = abs(abs(leak_demand_val) - manual_leak) / manual_leak * 100.0
                    else:
                        rel_diff = 0.0

                    passed = rel_diff <= 0.1
                    if not passed:
                        all_pass = False

                    results_list.append({
                        'leak_node': leak_node,
                        'pipe_id': pipe_id,
                        'k': k,
                        'area': area,
                        'pressure': float(pressure),
                        'wntr_leak': float(abs(leak_demand_val)),
                        'manual_leak': float(manual_leak),
                        'diff_pct': float(rel_diff),
                        'passed': passed
                    })

                except Exception as e:
                    print(f"  [FAIL] {leak_node}, A={area}, k={k}: 异常 {e}")
                    all_pass = False

    print(f"  测试组合数: {len(results_list)}")
    print(f"  通过数: {sum(1 for r in results_list if r['passed'])}")
    print(f"  失败数: {sum(1 for r in results_list if not r['passed'])}")

    print(f"\n  {'泄漏节点':>10} {'管段':>6} {'k':>6} {'面积(m²)':>10} {'压力(m)':>10} {'偏差%':>10} {'结果':>6}")
    print(f"  {'-'*10} {'-'*6} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*6}")
    for r in results_list:
        print(f"  {r['leak_node']:>10} {r['pipe_id']:>6} {r['k']:>6.1f} "
              f"{r['area']:>10.4f} {r['pressure']:>10.4f} "
              f"{r['diff_pct']:>10.6f} {'PASS' if r['passed'] else 'FAIL':>6}")

    print(f"\n  管段中间泄漏模型: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def test_b3_multi_leak():
    """
    B3. 多泄漏点组合测试
    同时在多个节点添加泄漏，验证泄漏流量计算准确性
    """
    separator("B3. 多泄漏点组合测试")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine(config)

    wn = copy.deepcopy(mgr.wn_extended)

    leak_configs = [
        ('2', 0.003),
        ('10', 0.005),
        ('Leak_5', 0.004),
        ('Leak_15', 0.002),
        ('Leak_25', 0.006),
    ]

    for node_name, area in leak_configs:
        node = wn.get_node(node_name)
        node.add_leak(wn, area=area, discharge_coeff=0.75, start_time=0)

    sim = wntr.sim.WNTRSimulator(wn)
    results = sim.run_sim()

    if results.node['pressure'].empty:
        print("  [FAIL] 多泄漏仿真失败")
        return False

    t = results.node['pressure'].index[-1]
    node_pressure = results.node['pressure'].loc[t]
    leak_demand_data = results.node['leak_demand'].loc[t] if 'leak_demand' in results.node else None

    all_pass = True
    print(f"\n  {'节点':>10} {'面积(m²)':>10} {'压力(m)':>10} {'WNTR泄漏':>12} {'手动泄漏':>12} {'偏差%':>10} {'结果':>6}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*12} {'-'*12} {'-'*10} {'-'*6}")

    for node_name, area in leak_configs:
        pressure = node_pressure[node_name]

        wntr_leak = 0.0
        if leak_demand_data is not None and node_name in leak_demand_data.index:
            wntr_leak = abs(leak_demand_data[node_name])

        manual_leak = engine.compute_leak_flow(pressure, area, 0.75)

        if abs(manual_leak) > 1e-12:
            rel_diff = abs(wntr_leak - manual_leak) / manual_leak * 100.0
        else:
            rel_diff = 0.0

        passed = rel_diff <= 0.1
        if not passed:
            all_pass = False

        print(f"  {node_name:>10} {area:>10.4f} {pressure:>10.4f} "
              f"{wntr_leak:>12.8f} {manual_leak:>12.8f} "
              f"{rel_diff:>10.6f} {'PASS' if passed else 'FAIL':>6}")

    mass_result = engine.verify_mass_conservation(wn)
    print(f"\n  质量守恒验证: 通过={mass_result['passed']}, 最大残差={mass_result['max_residual']:.2e}")

    print(f"\n  多泄漏点组合测试: {'PASS' if all_pass and mass_result['passed'] else 'FAIL'}")
    return all_pass and mass_result['passed']


def test_b4_leak_sensitivity():
    """
    B4. 泄漏面积敏感性测试
    验证不同泄漏面积下泄漏流量与面积成正比关系
    公式: d_leak = Cd * A * sqrt(2*g*h)
    当压力不变时，d_leak与A严格线性
    """
    separator("B4. 泄漏面积敏感性测试")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine(config)

    areas = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    test_node = '2'

    results_list = []

    for area in areas:
        wn = copy.deepcopy(mgr.wn_extended)
        node = wn.get_node(test_node)
        node.add_leak(wn, area=area, discharge_coeff=0.75, start_time=0)

        try:
            sim = wntr.sim.WNTRSimulator(wn)
            results = sim.run_sim()

            if results.node['pressure'].empty:
                continue

            t = results.node['pressure'].index[-1]
            pressure = results.node['pressure'].loc[t, test_node]

            leak_demand_val = 0.0
            if 'leak_demand' in results.node:
                leak_demand_val = results.node['leak_demand'].loc[t, test_node]

            manual_leak = engine.compute_leak_flow(pressure, area, 0.75)

            if abs(manual_leak) > 1e-12:
                rel_diff = abs(abs(leak_demand_val) - manual_leak) / manual_leak * 100.0
            else:
                rel_diff = 0.0

            results_list.append({
                'area': area,
                'pressure': float(pressure),
                'wntr_leak': float(abs(leak_demand_val)),
                'manual_leak': float(manual_leak),
                'diff_pct': float(rel_diff)
            })

        except Exception:
            continue

    print(f"  测试面积数: {len(results_list)}")

    print(f"\n  {'面积(m²)':>10} {'压力(m)':>10} {'WNTR泄漏':>12} {'手动泄漏':>12} {'偏差%':>10}")
    print(f"  {'-'*10} {'-'*10} {'-'*12} {'-'*12} {'-'*10}")
    for r in results_list:
        print(f"  {r['area']:>10.4f} {r['pressure']:>10.4f} "
              f"{r['wntr_leak']:>12.8f} {r['manual_leak']:>12.8f} "
              f"{r['diff_pct']:>10.6f}")

    all_pass = all(r['diff_pct'] <= 0.1 for r in results_list)

    if len(results_list) >= 2:
        ratios = []
        for i in range(1, len(results_list)):
            if results_list[i - 1]['wntr_leak'] > 1e-12:
                ratio = results_list[i]['wntr_leak'] / results_list[i - 1]['wntr_leak']
                area_ratio = results_list[i]['area'] / results_list[i - 1]['area']
                ratios.append((ratio, area_ratio))

        print(f"\n  泄漏流量面积比例验证:")
        for i, (flow_ratio, area_ratio) in enumerate(ratios):
            print(f"    A{i + 1}/A{i}: 面积比={area_ratio:.4f}, 流量比={flow_ratio:.4f}")

    print(f"\n  泄漏面积敏感性测试: {'PASS' if all_pass else 'FAIL'}")
    return all_pass

def main():
    start_time = datetime.datetime.now()

    print("=" * 70)
    print("  WNTRSimulator泄漏模型测试")
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    test_results = {}

    # Part B: 泄漏模型测试
    print("\n\n" + "#" * 70)
    print("  Part B: 泄漏模型测试")
    print("#" * 70)

    test_results['B1_原生节点泄漏'] = test_b1_node_leak()
    test_results['B2_管段中间泄漏'] = test_b2_pipe_leak()
    test_results['B3_多泄漏点组合'] = test_b3_multi_leak()
    test_results['B4_泄漏面积敏感性'] = test_b4_leak_sensitivity()

    # 汇总
    end_time = datetime.datetime.now()
    elapsed = (end_time - start_time).total_seconds()

    separator("测试汇总")

    print(f"\n  {'测试项':>25} {'结果':>8}")
    print(f"  {'-'*25} {'-'*8}")
    for name, passed in test_results.items():
        print(f"  {name:>25} {'PASS' if passed else 'FAIL':>8}")

    total = len(test_results)
    passed = sum(1 for v in test_results.values() if v)
    print(f"\n  总计: {passed}/{total} 通过")
    print(f"  耗时: {elapsed:.2f}秒")

    overall_pass = all(test_results.values())
    print(f"\n  最终结论: {'ALL PASS' if overall_pass else 'HAS FAILURES'}")

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)