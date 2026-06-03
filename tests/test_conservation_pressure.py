"""
节点流量守恒 + 泄漏流量守恒 + 压力拟合 分项验证脚本
═══════════════════════════════════════════════════════════════
验证内容：
  1. 节点流量守恒：31个原生节点 + 34个候选泄漏节点 分开验证
  2. 泄漏流量守恒：WNTR仿真泄漏流量 vs Crowl-Louvar手动计算
  3. 压力拟合：原生节点 vs 候选泄漏节点 分开测试
  4. 多工况覆盖：正常工况 + 节点泄漏 + 管段泄漏(k=0.2/0.5/0.8)
"""
import sys
import os
import time
import copy
import numpy as np
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.simulator import WNTRSimulatorEngine
from src.config_loader import get_config

import wntr

PASS_COUNT = 0
FAIL_COUNT = 0
LOG_LINES = []
DETAILED_LINES = []


def log(tag, test_name, passed, detail=''):
    global PASS_COUNT, FAIL_COUNT
    status = '✓ PASS' if passed else '✗ FAIL'
    if passed:
        PASS_COUNT += 1
    else:
        FAIL_COUNT += 1
    line = f'[{tag}] {test_name}: {status} {detail}'
    print(line)
    LOG_LINES.append(line)


def detail(line):
    DETAILED_LINES.append(line)


def compute_node_inflow(wn, link_flowrate, node_name):
    """计算节点管段净流入量"""
    inflow = 0.0
    for link_name, link in wn.links():
        if link.start_node_name == node_name:
            if link_name in link_flowrate.index:
                inflow -= link_flowrate[link_name]
        elif link.end_node_name == node_name:
            if link_name in link_flowrate.index:
                inflow += link_flowrate[link_name]
    return inflow


def test_mass_conservation_normal(mgr, engine):
    """正常工况：31原生节点 + 34候选节点 流量守恒"""
    print('\n' + '=' * 70)
    print('测试1：正常工况 — 节点流量守恒（31原生 + 34候选 分开验证）')
    print('=' * 70)

    wn = copy.deepcopy(mgr.wn_extended)
    result = engine.run_steady_state(wn)
    if result is None:
        log('守恒', '正常工况仿真', False, '仿真失败')
        return

    link_flowrate = result['link_flowrate']
    node_demand = result['node_demand']
    leak_demand_data = result.get('leak_demand', None)

    original_names = mgr.original_node_names
    leak_names = mgr.leak_node_names

    # ── 1.1 原生31节点流量守恒 ──
    detail('\n' + '=' * 60)
    detail('正常工况 — 原生31节点流量守恒验证')
    detail('=' * 60)
    detail(f'{"节点":>6} {"管段流入":>12} {"用户需水":>12} {"泄漏流量":>12} {"总流出":>12} {"残差":>12} {"通过"}')
    detail('-' * 80)

    orig_max_res = 0.0
    orig_pass_count = 0
    orig_fail_count = 0
    for name in original_names:
        node = wn.get_node(name)
        if not isinstance(node, wntr.network.Junction):
            continue
        inflow = compute_node_inflow(wn, link_flowrate, name)
        d_act = float(node_demand[name]) if name in node_demand.index else 0.0
        d_leak = 0.0
        if leak_demand_data is not None and name in leak_demand_data.index:
            d_leak = float(leak_demand_data[name])
        total_outflow = d_act + d_leak
        residual = abs(inflow - total_outflow)
        orig_max_res = max(orig_max_res, residual)
        ok = residual < 1e-4
        if ok:
            orig_pass_count += 1
        else:
            orig_fail_count += 1
        detail(f'{name:>6} {inflow:>12.8f} {d_act:>12.8f} {d_leak:>12.8f} {total_outflow:>12.8f} {residual:>12.2e} {"✓" if ok else "✗"}')

    log('守恒', f'原生31节点流量守恒(残差<1e-4)',
        orig_fail_count == 0,
        f'通过={orig_pass_count}/31, 最大残差={orig_max_res:.2e}')

    # ── 1.2 候选34泄漏节点流量守恒 ──
    detail('\n' + '=' * 60)
    detail('正常工况 — 候选34泄漏节点流量守恒验证')
    detail('=' * 60)
    detail(f'{"节点":>10} {"管段流入":>12} {"用户需水":>12} {"泄漏流量":>12} {"总流出":>12} {"残差":>12} {"通过"}')
    detail('-' * 80)

    leak_max_res = 0.0
    leak_pass_count = 0
    leak_fail_count = 0
    for name in leak_names:
        node = wn.get_node(name)
        if not isinstance(node, wntr.network.Junction):
            continue
        inflow = compute_node_inflow(wn, link_flowrate, name)
        d_act = float(node_demand[name]) if name in node_demand.index else 0.0
        d_leak = 0.0
        if leak_demand_data is not None and name in leak_demand_data.index:
            d_leak = float(leak_demand_data[name])
        total_outflow = d_act + d_leak
        residual = abs(inflow - total_outflow)
        leak_max_res = max(leak_max_res, residual)
        ok = residual < 1e-4
        if ok:
            leak_pass_count += 1
        else:
            leak_fail_count += 1
        detail(f'{name:>10} {inflow:>12.8f} {d_act:>12.8f} {d_leak:>12.8f} {total_outflow:>12.8f} {residual:>12.2e} {"✓" if ok else "✗"}')

    log('守恒', f'候选34泄漏节点流量守恒(残差<1e-4)',
        leak_fail_count == 0,
        f'通过={leak_pass_count}/34, 最大残差={leak_max_res:.2e}')

    # ── 1.3 全部65节点汇总 ──
    total_max_res = max(orig_max_res, leak_max_res)
    log('守恒', '全部65节点流量守恒汇总',
        total_max_res < 1e-4,
        f'原生残差={orig_max_res:.2e}, 候选残差={leak_max_res:.2e}')


def test_mass_conservation_node_leak(mgr, engine):
    """节点泄漏工况：31原生 + 34候选 流量守恒"""
    print('\n' + '=' * 70)
    print('测试2：节点泄漏工况 — 流量守恒（原生节点泄漏）')
    print('=' * 70)

    test_nodes = ['2', '10', '20', '31']
    test_areas = [1e-4, 5e-4, 1e-3]

    for node_name in test_nodes:
        for area in test_areas:
            wn = copy.deepcopy(mgr.wn_extended)
            leak_node = wn.get_node(node_name)
            # 先移除已有泄漏控制
            if hasattr(leak_node, '_leak') and leak_node._leak:
                try:
                    leak_node.remove_leak(wn)
                except Exception:
                    if hasattr(leak_node, '_leak_start_control_name') and leak_node._leak_start_control_name:
                        try:
                            wn.remove_control(leak_node._leak_start_control_name)
                        except Exception:
                            pass
                    leak_node._leak = False
                    leak_node.leak_area = None
                    leak_node.leak_discharge_coeff = None
            leak_node.add_leak(wn, area=area, discharge_coeff=0.75, start_time=0)

            result = engine.run_steady_state(wn)
            if result is None:
                log('守恒', f'节点{node_name}泄漏A={area:.0e}', False, '仿真失败')
                continue

            link_flowrate = result['link_flowrate']
            node_demand = result['node_demand']
            leak_demand_data = result.get('leak_demand', None)
            node_pressure = result['node_pressure']

            # 验证泄漏节点流量守恒
            inflow = compute_node_inflow(wn, link_flowrate, node_name)
            d_act = float(node_demand[node_name]) if node_name in node_demand.index else 0.0
            d_leak = 0.0
            if leak_demand_data is not None and node_name in leak_demand_data.index:
                d_leak = float(leak_demand_data[node_name])
            total_outflow = d_act + d_leak
            residual = abs(inflow - total_outflow)

            # 手动计算泄漏流量
            p = float(node_pressure[node_name]) if node_name in node_pressure.index else 0.0
            manual_leak = 0.75 * area * np.sqrt(2 * 9.81 * max(p, 0))
            leak_diff = abs(abs(d_leak) - manual_leak)

            detail(f'\n节点{node_name}泄漏 A={area:.0e}:')
            detail(f'  管段流入={inflow:.8f}, D_act={d_act:.8f}, d_leak={d_leak:.8f}')
            detail(f'  守恒残差={residual:.2e}, 泄漏偏差={leak_diff:.2e}')

            log('守恒', f'节点{node_name}泄漏A={area:.0e} 守恒',
                residual < 1e-4,
                f'残差={residual:.2e}, 泄漏流量={abs(d_leak):.6f}, 手动={manual_leak:.6f}')

    # 全部65节点守恒验证（选一个典型泄漏工况）
    wn = copy.deepcopy(mgr.wn_extended)
    leak_node = wn.get_node('10')
    if hasattr(leak_node, '_leak') and leak_node._leak:
        try:
            leak_node.remove_leak(wn)
        except Exception:
            pass
    leak_node.add_leak(wn, area=5e-4, discharge_coeff=0.75, start_time=0)
    result = engine.run_steady_state(wn)
    if result is not None:
        link_flowrate = result['link_flowrate']
        node_demand = result['node_demand']
        leak_demand_data = result.get('leak_demand', None)

        max_res_orig = 0.0
        max_res_leak = 0.0
        for name in mgr.original_node_names:
            node = wn.get_node(name)
            if not isinstance(node, wntr.network.Junction):
                continue
            inflow = compute_node_inflow(wn, link_flowrate, name)
            d_act = float(node_demand[name]) if name in node_demand.index else 0.0
            d_leak = 0.0
            if leak_demand_data is not None and name in leak_demand_data.index:
                d_leak = float(leak_demand_data[name])
            residual = abs(inflow - (d_act + d_leak))
            max_res_orig = max(max_res_orig, residual)

        for name in mgr.leak_node_names:
            node = wn.get_node(name)
            if not isinstance(node, wntr.network.Junction):
                continue
            inflow = compute_node_inflow(wn, link_flowrate, name)
            d_act = float(node_demand[name]) if name in node_demand.index else 0.0
            d_leak = 0.0
            if leak_demand_data is not None and name in leak_demand_data.index:
                d_leak = float(leak_demand_data[name])
            residual = abs(inflow - (d_act + d_leak))
            max_res_leak = max(max_res_leak, residual)

        log('守恒', '节点泄漏工况 全部65节点守恒',
            max(max_res_orig, max_res_leak) < 1e-4,
            f'原生最大残差={max_res_orig:.2e}, 候选最大残差={max_res_leak:.2e}')


def test_mass_conservation_pipe_leak(mgr, engine):
    """管段泄漏工况：31原生 + 34候选 流量守恒"""
    print('\n' + '=' * 70)
    print('测试3：管段泄漏工况 — 流量守恒（管段中间泄漏）')
    print('=' * 70)

    test_cases = [
        ('1', 0.2, 5e-4),
        ('1', 0.5, 1e-4),
        ('1', 0.8, 3e-4),
        ('15', 0.5, 5e-4),
        ('31', 0.5, 1e-3),
    ]

    for pipe_id, k, area in test_cases:
        wn = copy.deepcopy(mgr.wn_extended)
        L_orig = mgr.original_pipe_params[pipe_id]['length']
        wn.get_link(f'{pipe_id}_left').length = L_orig * k
        wn.get_link(f'{pipe_id}_right').length = L_orig * (1 - k)
        leak_node_name = f'Leak_{pipe_id}'
        leak_node = wn.get_node(leak_node_name)
        leak_node.add_leak(wn, area=area, discharge_coeff=0.75, start_time=0)

        result = engine.run_steady_state(wn)
        if result is None:
            log('守恒', f'管段{pipe_id} k={k} A={area:.0e}', False, '仿真失败')
            continue

        link_flowrate = result['link_flowrate']
        node_demand = result['node_demand']
        leak_demand_data = result.get('leak_demand', None)
        node_pressure = result['node_pressure']

        # 验证泄漏节点守恒
        inflow = compute_node_inflow(wn, link_flowrate, leak_node_name)
        d_act = float(node_demand[leak_node_name]) if leak_node_name in node_demand.index else 0.0
        d_leak = 0.0
        if leak_demand_data is not None and leak_node_name in leak_demand_data.index:
            d_leak = float(leak_demand_data[leak_node_name])
        residual = abs(inflow - (d_act + d_leak))

        # 手动计算泄漏流量
        p = float(node_pressure[leak_node_name]) if leak_node_name in node_pressure.index else 0.0
        manual_leak = 0.75 * area * np.sqrt(2 * 9.81 * max(p, 0))

        detail(f'\n管段{pipe_id} k={k} A={area:.0e}:')
        detail(f'  泄漏节点{leak_node_name}: 管段流入={inflow:.8f}, d_leak={d_leak:.8f}')
        detail(f'  守恒残差={residual:.2e}, WNTR泄漏={abs(d_leak):.6f}, 手动={manual_leak:.6f}')

        log('守恒', f'管段{pipe_id} k={k} A={area:.0e} 泄漏节点守恒',
            residual < 1e-4,
            f'残差={residual:.2e}, 泄漏流量={abs(d_leak):.6f}')

        # 全部65节点守恒
        max_res_orig = 0.0
        max_res_leak = 0.0
        for name in mgr.original_node_names:
            node = wn.get_node(name)
            if not isinstance(node, wntr.network.Junction):
                continue
            inf = compute_node_inflow(wn, link_flowrate, name)
            da = float(node_demand[name]) if name in node_demand.index else 0.0
            dl = 0.0
            if leak_demand_data is not None and name in leak_demand_data.index:
                dl = float(leak_demand_data[name])
            max_res_orig = max(max_res_orig, abs(inf - (da + dl)))

        for name in mgr.leak_node_names:
            node = wn.get_node(name)
            if not isinstance(node, wntr.network.Junction):
                continue
            inf = compute_node_inflow(wn, link_flowrate, name)
            da = float(node_demand[name]) if name in node_demand.index else 0.0
            dl = 0.0
            if leak_demand_data is not None and name in leak_demand_data.index:
                dl = float(leak_demand_data[name])
            max_res_leak = max(max_res_leak, abs(inf - (da + dl)))

        log('守恒', f'管段{pipe_id} k={k} 全部65节点守恒',
            max(max_res_orig, max_res_leak) < 1e-4,
            f'原生残差={max_res_orig:.2e}, 候选残差={max_res_leak:.2e}')


def test_leak_flow_conservation(mgr, engine):
    """泄漏流量守恒：WNTR仿真值 vs Crowl-Louvar手动计算"""
    print('\n' + '=' * 70)
    print('测试4：泄漏流量守恒 — WNTR仿真 vs 手动Crowl-Louvar公式')
    print('=' * 70)

    Cd = 0.75
    g = 9.81

    detail('\n' + '=' * 60)
    detail('泄漏流量守恒验证：Q_leak = Cd * A * sqrt(2*g*P)')
    detail('=' * 60)

    # ── 4.1 原生节点泄漏 ──
    print('\n--- 4.1 原生节点泄漏流量守恒 ---')
    detail('\n--- 原生节点泄漏流量守恒 ---')
    detail(f'{"节点":>6} {"面积":>10} {"压力(m)":>10} {"WNTR流量":>12} {"手动流量":>12} {"偏差(%)":>10} {"通过"}')
    detail('-' * 80)

    node_leak_pass = 0
    node_leak_fail = 0
    for node_name in ['2', '5', '10', '15', '20', '25', '31']:
        for area in [1e-5, 1e-4, 5e-4, 1e-3]:
            wn = copy.deepcopy(mgr.wn_extended)
            leak_node = wn.get_node(node_name)
            if hasattr(leak_node, '_leak') and leak_node._leak:
                try:
                    leak_node.remove_leak(wn)
                except Exception:
                    if hasattr(leak_node, '_leak_start_control_name') and leak_node._leak_start_control_name:
                        try:
                            wn.remove_control(leak_node._leak_start_control_name)
                        except Exception:
                            pass
                    leak_node._leak = False
                    leak_node.leak_area = None
                    leak_node.leak_discharge_coeff = None
            leak_node.add_leak(wn, area=area, discharge_coeff=Cd, start_time=0)

            result = engine.run_steady_state(wn)
            if result is None:
                node_leak_fail += 1
                continue

            node_pressure = result['node_pressure']
            leak_demand_data = result.get('leak_demand', None)

            p = float(node_pressure[node_name]) if node_name in node_pressure.index else 0.0
            wntr_leak = 0.0
            if leak_demand_data is not None and node_name in leak_demand_data.index:
                wntr_leak = abs(float(leak_demand_data[node_name]))
            manual_leak = Cd * area * np.sqrt(2 * g * max(p, 0))
            rel_diff = abs(wntr_leak - manual_leak) / max(manual_leak, 1e-10) * 100
            ok = rel_diff < 0.1
            if ok:
                node_leak_pass += 1
            else:
                node_leak_fail += 1
            detail(f'{node_name:>6} {area:>10.0e} {p:>10.2f} {wntr_leak:>12.8f} {manual_leak:>12.8f} {rel_diff:>10.4f} {"✓" if ok else "✗"}')

    log('泄漏', f'原生节点泄漏流量守恒(偏差<0.1%)',
        node_leak_fail == 0,
        f'通过={node_leak_pass}, 失败={node_leak_fail}')

    # ── 4.2 管段中间泄漏 ──
    print('\n--- 4.2 管段中间泄漏流量守恒 ---')
    detail('\n--- 管段中间泄漏流量守恒 ---')
    detail(f'{"管段":>6} {"k":>6} {"面积":>10} {"压力(m)":>10} {"WNTR流量":>12} {"手动流量":>12} {"偏差(%)":>10} {"通过"}')
    detail('-' * 90)

    pipe_leak_pass = 0
    pipe_leak_fail = 0
    for pipe_id in ['1', '10', '20', '31']:
        for k in [0.2, 0.5, 0.8]:
            for area in [1e-5, 1e-4, 5e-4]:
                wn = copy.deepcopy(mgr.wn_extended)
                L_orig = mgr.original_pipe_params[pipe_id]['length']
                wn.get_link(f'{pipe_id}_left').length = L_orig * k
                wn.get_link(f'{pipe_id}_right').length = L_orig * (1 - k)
                leak_node_name = f'Leak_{pipe_id}'
                leak_node = wn.get_node(leak_node_name)
                leak_node.add_leak(wn, area=area, discharge_coeff=Cd, start_time=0)

                result = engine.run_steady_state(wn)
                if result is None:
                    pipe_leak_fail += 1
                    continue

                node_pressure = result['node_pressure']
                leak_demand_data = result.get('leak_demand', None)

                p = float(node_pressure[leak_node_name]) if leak_node_name in node_pressure.index else 0.0
                wntr_leak = 0.0
                if leak_demand_data is not None and leak_node_name in leak_demand_data.index:
                    wntr_leak = abs(float(leak_demand_data[leak_node_name]))
                manual_leak = Cd * area * np.sqrt(2 * g * max(p, 0))
                rel_diff = abs(wntr_leak - manual_leak) / max(manual_leak, 1e-10) * 100
                ok = rel_diff < 0.1
                if ok:
                    pipe_leak_pass += 1
                else:
                    pipe_leak_fail += 1
                detail(f'{pipe_id:>6} {k:>6.1f} {area:>10.0e} {p:>10.2f} {wntr_leak:>12.8f} {manual_leak:>12.8f} {rel_diff:>10.4f} {"✓" if ok else "✗"}')

    log('泄漏', f'管段中间泄漏流量守恒(偏差<0.1%)',
        pipe_leak_fail == 0,
        f'通过={pipe_leak_pass}, 失败={pipe_leak_fail}')


def test_pressure_fitting(mgr, engine):
    """压力拟合：原生节点 vs 候选泄漏节点 分开测试"""
    print('\n' + '=' * 70)
    print('测试5：压力拟合 — 原生节点 vs 候选泄漏节点 分开验证')
    print('=' * 70)

    # ── 5.1 正常工况压力拟合 ──
    print('\n--- 5.1 正常工况压力拟合 ---')
    wn_orig = copy.deepcopy(mgr.wn_original)
    wn_ext = copy.deepcopy(mgr.wn_extended)

    sim_orig = wntr.sim.WNTRSimulator(wn_orig)
    sim_ext = wntr.sim.WNTRSimulator(wn_ext)
    res_orig = sim_orig.run_sim()
    res_ext = sim_ext.run_sim()

    p_orig = res_orig.node['pressure'].iloc[-1]
    p_ext = res_ext.node['pressure'].iloc[-1]

    detail('\n--- 正常工况：原生节点压力拟合（扩展管网 vs 原生管网）---')
    detail(f'{"节点":>6} {"原生压力":>12} {"扩展压力":>12} {"偏差(%)":>10} {"通过"}')
    detail('-' * 60)

    orig_pressure_pass = 0
    orig_pressure_fail = 0
    orig_max_diff = 0.0
    for name in mgr.original_node_names:
        if name in p_orig.index and name in p_ext.index:
            p1 = float(p_orig[name])
            p2 = float(p_ext[name])
            diff_pct = abs(p1 - p2) / max(abs(p1), 1e-10) * 100
            ok = diff_pct < 0.01
            orig_max_diff = max(orig_max_diff, diff_pct)
            if ok:
                orig_pressure_pass += 1
            else:
                orig_pressure_fail += 1
            detail(f'{name:>6} {p1:>12.6f} {p2:>12.6f} {diff_pct:>10.6f} {"✓" if ok else "✗"}')

    log('压力', f'正常工况 原生31节点压力拟合(偏差<0.01%)',
        orig_pressure_fail == 0,
        f'通过={orig_pressure_pass}/31, 最大偏差={orig_max_diff:.6f}%')

    # ── 5.2 候选泄漏节点压力（正常工况应为连续分布）──
    detail('\n--- 正常工况：候选34泄漏节点压力分布 ---')
    detail(f'{"节点":>10} {"压力(m)":>12} {"左管段":>10} {"右管段":>10} {"通过"}')
    detail('-' * 60)

    leak_pressure_pass = 0
    leak_pressure_fail = 0
    for name in mgr.leak_node_names:
        if name in p_ext.index:
            p = float(p_ext[name])
            ok = p > 0
            if ok:
                leak_pressure_pass += 1
            else:
                leak_pressure_fail += 1
            pipe_id = name.replace('Leak_', '')
            detail(f'{name:>10} {p:>12.6f} {pipe_id+"_left":>10} {pipe_id+"_right":>10} {"✓" if ok else "✗"}')

    log('压力', f'正常工况 候选34泄漏节点压力(>0)',
        leak_pressure_fail == 0,
        f'通过={leak_pressure_pass}/34')

    # ── 5.3 节点泄漏工况压力拟合 ──
    print('\n--- 5.3 节点泄漏工况压力拟合 ---')
    for leak_node_name in ['2', '15', '31']:
        for area in [1e-4, 5e-4]:
            wn_ext_leak = copy.deepcopy(mgr.wn_extended)
            leak_node = wn_ext_leak.get_node(leak_node_name)
            if hasattr(leak_node, '_leak') and leak_node._leak:
                try:
                    leak_node.remove_leak(wn_ext_leak)
                except Exception:
                    if hasattr(leak_node, '_leak_start_control_name') and leak_node._leak_start_control_name:
                        try:
                            wn_ext_leak.remove_control(leak_node._leak_start_control_name)
                        except Exception:
                            pass
                    leak_node._leak = False
                    leak_node.leak_area = None
                    leak_node.leak_discharge_coeff = None
            leak_node.add_leak(wn_ext_leak, area=area, discharge_coeff=0.75, start_time=0)

            res_ext_leak = wntr.sim.WNTRSimulator(wn_ext_leak).run_sim()
            p_ext_leak = res_ext_leak.node['pressure'].iloc[-1]

            # 原生节点压力：泄漏后应普遍下降
            orig_pressures = []
            for name in mgr.original_node_names:
                if name in p_ext_leak.index:
                    orig_pressures.append(float(p_ext_leak[name]))

            # 候选泄漏节点压力
            leak_pressures = []
            for name in mgr.leak_node_names:
                if name in p_ext_leak.index:
                    leak_pressures.append(float(p_ext_leak[name]))

            all_positive = all(p > 0 for p in orig_pressures) and all(p > 0 for p in leak_pressures)
            log('压力', f'节点{leak_node_name}泄漏A={area:.0e} 压力分布',
                all_positive,
                f'原生压力范围=[{min(orig_pressures):.2f},{max(orig_pressures):.2f}], '
                f'候选压力范围=[{min(leak_pressures):.2f},{max(leak_pressures):.2f}]')

    # ── 5.4 管段泄漏工况压力拟合（不同k值）──
    print('\n--- 5.4 管段泄漏工况压力拟合（不同k值）---')
    for pipe_id in ['1', '15', '31']:
        for k in [0.2, 0.5, 0.8]:
            wn_pipe_leak = copy.deepcopy(mgr.wn_extended)
            L_orig = mgr.original_pipe_params[pipe_id]['length']
            wn_pipe_leak.get_link(f'{pipe_id}_left').length = L_orig * k
            wn_pipe_leak.get_link(f'{pipe_id}_right').length = L_orig * (1 - k)
            leak_node_name = f'Leak_{pipe_id}'
            leak_node = wn_pipe_leak.get_node(leak_node_name)
            leak_node.add_leak(wn_pipe_leak, area=5e-4, discharge_coeff=0.75, start_time=0)

            res = wntr.sim.WNTRSimulator(wn_pipe_leak).run_sim()
            p_res = res.node['pressure'].iloc[-1]

            # 原生节点压力
            orig_p = [float(p_res[n]) for n in mgr.original_node_names if n in p_res.index]
            # 候选泄漏节点压力
            leak_p = [float(p_res[n]) for n in mgr.leak_node_names if n in p_res.index]

            # 泄漏节点自身压力
            p_leak_node = float(p_res[leak_node_name]) if leak_node_name in p_res.index else 0.0

            all_positive = all(p > 0 for p in orig_p) and all(p > 0 for p in leak_p)
            log('压力', f'管段{pipe_id} k={k} 压力拟合',
                all_positive,
                f'泄漏节点压力={p_leak_node:.2f}m, '
                f'原生[{min(orig_p):.2f},{max(orig_p):.2f}], '
                f'候选[{min(leak_p):.2f},{max(leak_p):.2f}]')

    # ── 5.5 原生节点 vs 候选节点压力连续性验证 ──
    print('\n--- 5.5 压力连续性验证：候选节点压力应在两端原生节点之间 ---')
    detail('\n--- 压力连续性验证 ---')
    detail(f'{"管段":>6} {"k":>6} {"始端压力":>12} {"泄漏节点压力":>12} {"末端压力":>12} {"连续":>6}')
    detail('-' * 70)

    continuity_pass = 0
    continuity_fail = 0
    wn_test = copy.deepcopy(mgr.wn_extended)
    res_test = wntr.sim.WNTRSimulator(wn_test).run_sim()
    p_test = res_test.node['pressure'].iloc[-1]

    for pipe_id in list(mgr.original_pipe_params.keys())[:10]:
        pipe_orig = mgr.wn_original.get_link(pipe_id)
        start_name = pipe_orig.start_node_name
        end_name = pipe_orig.end_node_name
        leak_name = f'Leak_{pipe_id}'

        if start_name in p_test.index and end_name in p_test.index and leak_name in p_test.index:
            p_start = float(p_test[start_name])
            p_leak = float(p_test[leak_name])
            p_end = float(p_test[end_name])
            # 候选节点压力应在两端节点压力之间（k=0.5时）
            p_min = min(p_start, p_end)
            p_max = max(p_start, p_end)
            continuous = p_min - 0.01 <= p_leak <= p_max + 0.01
            if continuous:
                continuity_pass += 1
            else:
                continuity_fail += 1
            detail(f'{pipe_id:>6} {"0.5":>6} {p_start:>12.6f} {p_leak:>12.6f} {p_end:>12.6f} {"✓" if continuous else "✗"}')

    log('压力', f'压力连续性(候选节点在两端之间)',
        continuity_fail == 0,
        f'通过={continuity_pass}, 失败={continuity_fail}')


def main():
    print('╔══════════════════════════════════════════════════════════════╗')
    print('║  节点流量守恒 + 泄漏流量守恒 + 压力拟合 分项验证            ║')
    print('╚══════════════════════════════════════════════════════════════╝')

    start_time = time.time()

    mgr = HanoiNetworkManager()
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine()

    test_mass_conservation_normal(mgr, engine)
    test_mass_conservation_node_leak(mgr, engine)
    test_mass_conservation_pipe_leak(mgr, engine)
    test_leak_flow_conservation(mgr, engine)
    test_pressure_fitting(mgr, engine)

    elapsed = time.time() - start_time

    print('\n' + '=' * 70)
    print(f'验证完成! 耗时={elapsed:.1f}s')
    print(f'通过: {PASS_COUNT}, 失败: {FAIL_COUNT}, 总计: {PASS_COUNT + FAIL_COUNT}')
    print(f'通过率: {PASS_COUNT / (PASS_COUNT + FAIL_COUNT) * 100:.1f}%')
    print('=' * 70)

    report_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'logs', '流量守恒+泄漏守恒+压力拟合_验证报告.txt'
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Hanoi CAE+PINN 流量守恒+泄漏守恒+压力拟合 验证报告\n')
        f.write('=' * 70 + '\n')
        f.write(f'验证时间: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'耗时: {elapsed:.1f}s\n')
        f.write(f'通过: {PASS_COUNT}, 失败: {FAIL_COUNT}\n')
        f.write(f'通过率: {PASS_COUNT / (PASS_COUNT + FAIL_COUNT) * 100:.1f}%\n')
        f.write('=' * 70 + '\n\n')
        f.write('═══ 汇总结果 ═══\n')
        for line in LOG_LINES:
            f.write(line + '\n')
        f.write('\n\n═══ 详细数据 ═══\n')
        for line in DETAILED_LINES:
            f.write(line + '\n')

    print(f'\n验证报告已保存: {report_path}')

    if FAIL_COUNT > 0:
        print('\n⚠ 存在失败项，请检查上方日志!')
    else:
        print('\n✓ 所有验证项通过!')


if __name__ == '__main__':
    main()
