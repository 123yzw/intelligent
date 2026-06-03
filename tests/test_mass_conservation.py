"""验证verify_mass_conservation修复后的正确性"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wntr
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.simulator import WNTRSimulatorEngine
from src.config_loader import get_config


def main():
    print("=" * 60)
    print("verify_mass_conservation 修复验证")
    print("=" * 60)

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine()

    # 测试1: 无泄漏工况
    print("\n[1] 无泄漏工况质量守恒验证")
    result = engine.verify_mass_conservation(mgr.wn_extended)
    print(f"  通过: {result['passed']}")
    print(f"  最大残差: {result['max_residual']:.2e}")
    print(f"  违反节点数: {result['num_violations']}")

    # 测试2: 节点泄漏工况
    print("\n[2] 节点泄漏工况质量守恒验证")
    import copy
    wn_leak = copy.deepcopy(mgr.wn_extended)
    wn_leak.get_node('2').add_leak(wn_leak, area=0.005, discharge_coeff=0.75, start_time=0)
    result2 = engine.verify_mass_conservation(wn_leak)
    print(f"  通过: {result2['passed']}")
    print(f"  最大残差: {result2['max_residual']:.2e}")
    print(f"  违反节点数: {result2['num_violations']}")

    # 手动验证泄漏节点的质量守恒
    sim = wntr.sim.WNTRSimulator(wn_leak)
    results = sim.run_sim()
    t = results.node['pressure'].index[-1]

    node2_demand = results.node['demand'].loc[t, '2']
    node2_leak = results.node['leak_demand'].loc[t, '2'] if 'leak_demand' in results.node else 0
    node2_inflow = 0.0
    for link_name, link in wn_leak.links():
        if link.end_node_name == '2':
            node2_inflow += results.link['flowrate'].loc[t, link_name]
        elif link.start_node_name == '2':
            node2_inflow -= results.link['flowrate'].loc[t, link_name]

    print(f"\n  节点2手动验证:")
    print(f"    inflow = {node2_inflow:.8f}")
    print(f"    D_act = {node2_demand:.8f}")
    print(f"    d_leak = {abs(node2_leak):.8f}")
    print(f"    D_act + d_leak = {node2_demand + abs(node2_leak):.8f}")
    print(f"    残差 = {abs(node2_inflow - (node2_demand + abs(node2_leak))):.2e}")

    # 测试3: 管段中间泄漏工况
    print("\n[3] 管段中间泄漏工况质量守恒验证")
    wn_pipe_leak = copy.deepcopy(mgr.wn_extended)
    leak_node = wn_pipe_leak.get_node('Leak_1')
    leak_node.add_leak(wn_pipe_leak, area=0.003, discharge_coeff=0.75, start_time=0)
    left_pipe = wn_pipe_leak.get_link('1_left')
    right_pipe = wn_pipe_leak.get_link('1_right')
    L_orig = left_pipe.length + right_pipe.length
    left_pipe.length = L_orig * 0.3
    right_pipe.length = L_orig * 0.7

    result3 = engine.verify_mass_conservation(wn_pipe_leak)
    print(f"  通过: {result3['passed']}")
    print(f"  最大残差: {result3['max_residual']:.2e}")
    print(f"  违反节点数: {result3['num_violations']}")

    # 手动验证Leak_1节点
    sim3 = wntr.sim.WNTRSimulator(wn_pipe_leak)
    results3 = sim3.run_sim()
    t3 = results3.node['pressure'].index[-1]

    leak1_demand = results3.node['demand'].loc[t3, 'Leak_1']
    leak1_leak = results3.node['leak_demand'].loc[t3, 'Leak_1'] if 'leak_demand' in results3.node else 0
    leak1_inflow = 0.0
    for link_name, link in wn_pipe_leak.links():
        if link.end_node_name == 'Leak_1':
            leak1_inflow += results3.link['flowrate'].loc[t3, link_name]
        elif link.start_node_name == 'Leak_1':
            leak1_inflow -= results3.link['flowrate'].loc[t3, link_name]

    print(f"\n  Leak_1手动验证:")
    print(f"    inflow = {leak1_inflow:.8f}")
    print(f"    D_act = {leak1_demand:.8f} (应为0)")
    print(f"    d_leak = {abs(leak1_leak):.8f}")
    print(f"    D_act + d_leak = {leak1_demand + abs(leak1_leak):.8f}")
    print(f"    残差 = {abs(leak1_inflow - (leak1_demand + abs(leak1_leak))):.2e}")

    all_pass = result['passed'] and result2['passed'] and result3['passed']
    print(f"\n{'='*60}")
    print(f"总体结果: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
