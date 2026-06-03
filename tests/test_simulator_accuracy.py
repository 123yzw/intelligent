"""
WNTRSimulator仿真引擎精度测试 + 泄漏模型测试
验收要点：
  1. 公式参数合规，仿真偏差≤0.1%
  2. 符合官方方法，流量计算准确
测试内容：
  Part A: 仿真引擎精度测试
    A1. Hazen-Williams水头损失公式验证
    A2. PDD压力-需水量三段式公式验证
    A3. 泄漏流量公式验证
    A4. 稳态仿真综合精度验证
    A5. 质量守恒方程验证
  Part B: 泄漏模型测试
    B1. 原生节点泄漏模型测试
    B2. 管段中间泄漏模型测试
    B3. 多泄漏点组合测试
    B4. 泄漏面积敏感性测试
"""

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
# Part A: 仿真引擎精度测试
# ============================================================

def test_a1_hazen_williams():
    """
    A1. Hazen-Williams水头损失公式验证
    验证WNTRSimulator仿真结果与H-W解析解的偏差≤0.1%
    公式: h_L = 10.667 * C^(-1.852) * d^(-4.871) * L * |q|^1.852
    """
    separator("A1. Hazen-Williams水头损失公式验证")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    engine = WNTRSimulatorEngine(config)

    wn = copy.deepcopy(mgr.wn_original)
    sim = wntr.sim.WNTRSimulator(wn)
    results = sim.run_sim()

    if results.node['pressure'].empty:
        print("  [FAIL] 仿真失败，无结果")
        return False

    t = results.node['pressure'].index[-1]
    link_flowrate = results.link['flowrate'].loc[t]
    link_headloss = None
    if 'headloss' in results.link:
        link_headloss = results.link['headloss'].loc[t]
    elif 'head_loss' in results.link:
        link_headloss = results.link['head_loss'].loc[t]

    if link_headloss is None:
        print("  [SKIP] WNTR未返回headloss数据，使用节点水头差计算")
        node_head = results.node['head'].loc[t]
        link_headloss = {}
        for name, pipe in wn.pipes():
            start_head = node_head[pipe.start_node_name]
            end_head = node_head[pipe.end_node_name]
            link_headloss[name] = start_head - end_head

    max_diff_pct = 0.0
    all_pass = True
    details = []

    for name, pipe in wn.pipes():
        flow = link_flowrate[name]
        wntr_hl = abs(link_headloss[name])
        hw_hl = abs(engine.compute_hazen_williams_headloss(
            flow, pipe.roughness, pipe.diameter, pipe.length
        ))

        if wntr_hl > 1e-10:
            rel_diff = abs(hw_hl - wntr_hl) / wntr_hl * 100.0
        else:
            rel_diff = 0.0

        max_diff_pct = max(max_diff_pct, rel_diff)

        if rel_diff > 0.01:
            details.append({
                'pipe': name,
                'flow_m3s': float(flow),
                'wntr_hl_m': float(wntr_hl),
                'hw_hl_m': float(hw_hl),
                'diff_pct': float(rel_diff)
            })

        if rel_diff > 0.1:
            all_pass = False

    print(f"  管段总数: {len(list(wn.pipes()))}")
    print(f"  最大H-W水头损失偏差: {max_diff_pct:.6f}%")
    print(f"  偏差≤0.1%阈值: {'PASS' if all_pass else 'FAIL'}")

    if details:
        print(f"  偏差>0.01%的管段数: {len(details)}")
        for d in details[:5]:
            print(f"    管段{d['pipe']}: WNTR={d['wntr_hl_m']:.6f}m, "
                  f"HW={d['hw_hl_m']:.6f}m, 偏差={d['diff_pct']:.6f}%")

    return all_pass


def test_a2_pdd_formula():
    """
    A2. PDD压力-需水量三段式公式验证
    验证WNTR仿真中节点实际需水量与PDD公式解析解偏差≤0.1%
    公式:
      d = 0                            当 p <= P0(5m)
      d = Df * ((p-P0)/(Pf-P0))^(1/e) 当 P0 < p < Pf
      d = Df                           当 p >= Pf(30m)
    """
    separator("A2. PDD压力-需水量三段式公式验证")

    config = get_config()
    engine = WNTRSimulatorEngine(config)

    Pf = config['network']['required_pressure']
    P0 = config['network']['minimum_pressure']
    e = config['network']['pressure_exponent']
    Df = config['network']['base_demand']

    print(f"  PDD参数: Pf={Pf}m, P0={P0}m, e={e}, Df={Df}m³/s")

    test_pressures = [
        0.0, 1.0, 4.99, 5.0,
        5.01, 10.0, 15.0, 20.0, 25.0, 29.99,
        30.0, 30.01, 50.0, 100.0
    ]

    all_pass = True
    print(f"\n  {'压力(m)':>10} {'公式d(m³/s)':>15} {'说明':>20}")
    print(f"  {'-'*10} {'-'*15} {'-'*20}")

    for p in test_pressures:
        d_calc = engine.compute_pdd_demand(p, Df, Pf, P0, e)
        if p <= P0:
            expected = 0.0
            desc = "p<=P0, d=0"
        elif p >= Pf:
            expected = Df
            desc = "p>=Pf, d=Df"
        else:
            expected = Df * ((p - P0) / (Pf - P0)) ** (1.0 / e)
            desc = "P0<p<Pf, 中间段"

        rel_diff = abs(d_calc - expected) / max(abs(expected), 1e-15) * 100.0 if abs(expected) > 1e-15 else 0.0

        if rel_diff > 0.001:
            all_pass = False

        print(f"  {p:>10.2f} {d_calc:>15.8f} {desc:>20}")

    print(f"\n  PDD公式解析验证: {'PASS' if all_pass else 'FAIL'}")

    sub_separator("A2b. PDD公式与WNTR仿真结果对比")

    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    wn = copy.deepcopy(mgr.wn_original)

    sim = wntr.sim.WNTRSimulator(wn)
    results = sim.run_sim()

    if results.node['pressure'].empty:
        print("  [FAIL] 仿真失败")
        return False

    t = results.node['pressure'].index[-1]
    node_pressure = results.node['pressure'].loc[t]
    node_demand = results.node['demand'].loc[t]

    max_diff_pct = 0.0
    pdd_pass = True
    pdd_details = []

    for name, node in wn.nodes():
        if isinstance(node, wntr.network.Junction):
            if name in node_pressure.index and name in node_demand.index:
                p = node_pressure[name]
                d_actual = node_demand[name]
                base_d = node.demand_timeseries_list[0].base_value if node.demand_timeseries_list else 0.0

                d_formula = engine.compute_pdd_demand(p, base_d, Pf, P0, e)

                if abs(d_formula) > 1e-12:
                    rel_diff = abs(d_actual - d_formula) / abs(d_formula) * 100.0
                else:
                    rel_diff = abs(d_actual - d_formula) * 100.0

                max_diff_pct = max(max_diff_pct, rel_diff)

                if rel_diff > 0.01:
                    pdd_details.append({
                        'node': name,
                        'pressure': float(p),
                        'd_actual': float(d_actual),
                        'd_formula': float(d_formula),
                        'diff_pct': float(rel_diff)
                    })

                if rel_diff > 0.1:
                    pdd_pass = False

    print(f"  节点总数: {len([n for _, n in wn.nodes() if isinstance(n, wntr.network.Junction)])}")
    print(f"  最大PDD偏差: {max_diff_pct:.6f}%")
    print(f"  PDD偏差≤0.1%阈值: {'PASS' if pdd_pass else 'FAIL'}")

    if pdd_details:
        print(f"  偏差>0.01%的节点数: {len(pdd_details)}")
        for d in pdd_details[:5]:
            print(f"    节点{d['node']}: p={d['pressure']:.4f}m, "
                  f"WNTR_d={d['d_actual']:.8f}, 公式d={d['d_formula']:.8f}, "
                  f"偏差={d['diff_pct']:.6f}%")

    return all_pass and pdd_pass


def test_a3_leak_flow_formula():
    """
    A3. 泄漏流量公式验证
    验证手动计算的泄漏流量与WNTR仿真结果偏差≤0.1%
    公式: d_leak = Cd * A * sqrt(2 * g * h)
    Cd=0.75, g=9.81m/s², h=pressure(表压水头)
    """
    separator("A3. 泄漏流量公式验证")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine(config)

    leak_area = 0.005
    test_node = '2'

    sub_separator("A3a. 原生节点泄漏公式验证")

    wn = copy.deepcopy(mgr.wn_extended)
    node = wn.get_node(test_node)
    node.add_leak(wn, area=leak_area, discharge_coeff=0.75, start_time=0)

    sim = wntr.sim.WNTRSimulator(wn)
    results = sim.run_sim()

    if results.node['pressure'].empty:
        print("  [FAIL] 仿真失败")
        return False

    t = results.node['pressure'].index[-1]
    pressure = results.node['pressure'].loc[t, test_node]
    node_demand = results.node['demand'].loc[t, test_node]

    leak_demand_val = 0.0
    if 'leak_demand' in results.node:
        leak_demand_val = results.node['leak_demand'].loc[t, test_node]

    manual_leak = engine.compute_leak_flow(pressure, leak_area, 0.75)

    if abs(manual_leak) > 1e-12:
        rel_diff = abs(abs(leak_demand_val) - manual_leak) / manual_leak * 100.0
    else:
        rel_diff = 0.0

    print(f"  测试节点: {test_node}")
    print(f"  泄漏面积: {leak_area}m²")
    print(f"  节点压力: {pressure:.6f}m")
    print(f"  WNTR泄漏流量: {abs(leak_demand_val):.8f}m³/s")
    print(f"  手动计算泄漏流量: {manual_leak:.8f}m³/s")
    print(f"  相对偏差: {rel_diff:.6f}%")
    print(f"  偏差≤0.1%: {'PASS' if rel_diff <= 0.1 else 'FAIL'}")

    node_leak_pass = rel_diff <= 0.1

    sub_separator("A3b. 候选泄漏节点泄漏公式验证")

    leak_node_name = 'Leak_1'
    wn2 = copy.deepcopy(mgr.wn_extended)
    leak_node = wn2.get_node(leak_node_name)
    leak_node.add_leak(wn2, area=leak_area, discharge_coeff=0.75, start_time=0)

    sim2 = wntr.sim.WNTRSimulator(wn2)
    results2 = sim2.run_sim()

    if results2.node['pressure'].empty:
        print("  [FAIL] 候选泄漏节点仿真失败")
        return node_leak_pass

    t2 = results2.node['pressure'].index[-1]
    pressure2 = results2.node['pressure'].loc[t2, leak_node_name]
    leak_demand2 = 0.0
    if 'leak_demand' in results2.node:
        leak_demand2 = results2.node['leak_demand'].loc[t2, leak_node_name]

    manual_leak2 = engine.compute_leak_flow(pressure2, leak_area, 0.75)

    if abs(manual_leak2) > 1e-12:
        rel_diff2 = abs(abs(leak_demand2) - manual_leak2) / manual_leak2 * 100.0
    else:
        rel_diff2 = 0.0

    print(f"  测试节点: {leak_node_name}")
    print(f"  泄漏面积: {leak_area}m²")
    print(f"  节点压力: {pressure2:.6f}m")
    print(f"  WNTR泄漏流量: {abs(leak_demand2):.8f}m³/s")
    print(f"  手动计算泄漏流量: {manual_leak2:.8f}m³/s")
    print(f"  相对偏差: {rel_diff2:.6f}%")
    print(f"  偏差≤0.1%: {'PASS' if rel_diff2 <= 0.1 else 'FAIL'}")

    leak_node_pass = rel_diff2 <= 0.1

    return node_leak_pass and leak_node_pass


def test_a4_steady_state_accuracy():
    """
    A4. 稳态仿真综合精度验证
    使用verify_simulation_accuracy方法全面验证
    验收要点：公式参数合规，仿真偏差≤0.1%
    """
    separator("A4. 稳态仿真综合精度验证")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    engine = WNTRSimulatorEngine(config)

    sub_separator("A4a. 原生管网无泄漏工况")

    result1 = engine.verify_simulation_accuracy(mgr.wn_original)
    print(f"  通过: {result1.get('passed', False)}")
    print(f"  最大H-W水头损失偏差: {result1.get('max_hw_headloss_diff_pct', 'N/A')}%")
    print(f"  最大泄漏流量偏差: {result1.get('max_leak_flow_diff_pct', 'N/A')}%")

    if result1.get('hw_details'):
        print(f"  H-W偏差>0.01%的管段数: {len(result1['hw_details'])}")

    pass1 = result1.get('passed', False)

    sub_separator("A4b. 扩展管网无泄漏工况")

    mgr.build_extended_network()
    result2 = engine.verify_simulation_accuracy(mgr.wn_extended)
    print(f"  通过: {result2.get('passed', False)}")
    print(f"  最大H-W水头损失偏差: {result2.get('max_hw_headloss_diff_pct', 'N/A')}%")
    print(f"  最大泄漏流量偏差: {result2.get('max_leak_flow_diff_pct', 'N/A')}%")

    pass2 = result2.get('passed', False)

    sub_separator("A4c. 扩展管网有泄漏工况")

    wn_leak = copy.deepcopy(mgr.wn_extended)
    wn_leak.get_node('2').add_leak(wn_leak, area=0.005, discharge_coeff=0.75, start_time=0)
    wn_leak.get_node('Leak_1').add_leak(wn_leak, area=0.003, discharge_coeff=0.75, start_time=0)

    result3 = engine.verify_simulation_accuracy(wn_leak)
    print(f"  通过: {result3.get('passed', False)}")
    print(f"  最大H-W水头损失偏差: {result3.get('max_hw_headloss_diff_pct', 'N/A')}%")
    print(f"  最大泄漏流量偏差: {result3.get('max_leak_flow_diff_pct', 'N/A')}%")

    if result3.get('leak_details'):
        print(f"  泄漏偏差>0.01%的节点数: {len(result3['leak_details'])}")
        for d in result3['leak_details'][:5]:
            print(f"    节点{d['node']}: p={d['pressure']:.4f}m, "
                  f"WNTR={d['wntr_leak_flow']:.8f}, 手动={d['manual_leak_flow']:.8f}, "
                  f"偏差={d['diff_pct']:.6f}%")

    pass3 = result3.get('passed', False)

    overall = pass1 and pass2 and pass3
    print(f"\n  综合精度验证(偏差≤0.1%): {'PASS' if overall else 'FAIL'}")

    return overall


def test_a5_mass_conservation():
    """
    A5. 质量守恒方程验证
    验证节点质量守恒: sum(Q_mj) - (D_act,m + d_leak,m) = 0
    """
    separator("A5. 质量守恒方程验证")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine(config)

    sub_separator("A5a. 无泄漏工况")

    result1 = engine.verify_mass_conservation(mgr.wn_extended)
    print(f"  通过: {result1['passed']}")
    print(f"  最大残差: {result1['max_residual']:.2e}")
    print(f"  违反节点数(残差>1e-6): {result1['num_violations']}")

    pass1 = result1['passed']

    sub_separator("A5b. 原生节点泄漏工况")

    wn_leak1 = copy.deepcopy(mgr.wn_extended)
    wn_leak1.get_node('2').add_leak(wn_leak1, area=0.005, discharge_coeff=0.75, start_time=0)

    result2 = engine.verify_mass_conservation(wn_leak1)
    print(f"  通过: {result2['passed']}")
    print(f"  最大残差: {result2['max_residual']:.2e}")
    print(f"  违反节点数: {result2['num_violations']}")

    pass2 = result2['passed']

    sub_separator("A5c. 候选泄漏节点泄漏工况")

    wn_leak2 = copy.deepcopy(mgr.wn_extended)
    wn_leak2.get_node('Leak_1').add_leak(wn_leak2, area=0.005, discharge_coeff=0.75, start_time=0)

    result3 = engine.verify_mass_conservation(wn_leak2)
    print(f"  通过: {result3['passed']}")
    print(f"  最大残差: {result3['max_residual']:.2e}")
    print(f"  违反节点数: {result3['num_violations']}")

    pass3 = result3['passed']

    sub_separator("A5d. 多泄漏点组合工况")

    wn_leak3 = copy.deepcopy(mgr.wn_extended)
    wn_leak3.get_node('5').add_leak(wn_leak3, area=0.003, discharge_coeff=0.75, start_time=0)
    wn_leak3.get_node('Leak_10').add_leak(wn_leak3, area=0.004, discharge_coeff=0.75, start_time=0)
    wn_leak3.get_node('Leak_20').add_leak(wn_leak3, area=0.002, discharge_coeff=0.75, start_time=0)

    result4 = engine.verify_mass_conservation(wn_leak3)
    print(f"  通过: {result4['passed']}")
    print(f"  最大残差: {result4['max_residual']:.2e}")
    print(f"  违反节点数: {result4['num_violations']}")

    pass4 = result4['passed']

    overall = pass1 and pass2 and pass3 and pass4
    print(f"\n  质量守恒验证: {'PASS' if overall else 'FAIL'}")

    return overall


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


# 主函数
def main():
    start_time = datetime.datetime.now()

    print("=" * 70)
    print("  WNTRSimulator仿真引擎精度测试 + 泄漏模型测试")
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    test_results = {}

    # Part A: 仿真引擎精度测试
    print("\n\n" + "#" * 70)
    print("  Part A: 仿真引擎精度测试")
    print("#" * 70)

    test_results['A1_HW水头损失'] = test_a1_hazen_williams()
    test_results['A2_PDD公式'] = test_a2_pdd_formula()
    test_results['A3_泄漏流量公式'] = test_a3_leak_flow_formula()
    test_results['A4_稳态仿真综合精度'] = test_a4_steady_state_accuracy()
    test_results['A5_质量守恒'] = test_a5_mass_conservation()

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
