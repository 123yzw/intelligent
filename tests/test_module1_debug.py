"""
模块1：管网建模与管理模块 全面调试测试
根据需求文档.txt模块1内容，逐项验证功能实现

调试项目：
  1.1 原生Hanoi管网加载功能
  1.2 扩展固定拓扑管网构建功能
  1.3 管网兼容性与校验功能
  1.4 泄漏模型与仿真引擎联调
"""

import sys
import os
import copy
import datetime
import tempfile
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
# 1.1 原生Hanoi管网加载功能调试
# ============================================================

def test_1_1_original_hanoi():
    """
    1.1 原生Hanoi管网加载功能调试
    验收要点：
    - 参数与EPA官方标准100%一致
    - 无额外泵站、调节阀等部件
    - 可被WNTRSimulator正常求解
    - 全局PDD参数正确设置
    - 支持节点级压力参数自定义
    """
    separator("1.1 原生Hanoi管网加载功能调试")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    issues = []

    # ---- 1.1a. 管网核心属性验证 ----
    sub_separator("1.1a. 管网核心属性验证")

    wn = mgr.load_original_hanoi()

    num_junctions = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
    num_reservoirs = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Reservoir))
    num_pipes = sum(1 for _ in wn.pipes())
    num_pumps = sum(1 for _ in wn.pumps())
    num_valves = sum(1 for _ in wn.valves())

    print(f"  水库节点数: {num_reservoirs} (预期1)")
    print(f"  需求节点数: {num_junctions} (预期31)")
    print(f"  管段数: {num_pipes} (预期34)")
    print(f"  泵站数: {num_pumps} (预期0)")
    print(f"  阀门数: {num_valves} (预期0)")

    if num_reservoirs != 1:
        issues.append(f"水库节点数={num_reservoirs}，预期1")
    if num_junctions != 31:
        issues.append(f"需求节点数={num_junctions}，预期31")
    if num_pipes != 34:
        issues.append(f"管段数={num_pipes}，预期34")
    if num_pumps != 0:
        issues.append(f"存在泵站{num_pumps}个，预期0")
    if num_valves != 0:
        issues.append(f"存在阀门{num_valves}个，预期0")

    # ---- 1.1b. 水库参数验证 ----
    sub_separator("1.1b. 水库参数验证")

    for name, node in wn.nodes():
        if isinstance(node, wntr.network.Reservoir):
            print(f"  水库名称: {name}")
            print(f"  水库水头: {node.base_head}m (预期100m)")
            if abs(node.base_head - 100.0) > 1e-6:
                issues.append(f"水库水头={node.base_head}，预期100.0")

    # ---- 1.1c. 需求节点参数验证 ----
    sub_separator("1.1c. 需求节点参数验证")

    expected_demand = 0.01
    expected_elevation = 0.0
    demand_errors = []
    elevation_errors = []

    for name, node in wn.nodes():
        if isinstance(node, wntr.network.Junction):
            bd = node.demand_timeseries_list[0].base_value if node.demand_timeseries_list else 0
            if abs(bd - expected_demand) > 1e-10:
                demand_errors.append(f"节点{name}需水量={bd}，预期{expected_demand}")
            if abs(node.elevation - expected_elevation) > 1e-6:
                elevation_errors.append(f"节点{name}高程={node.elevation}，预期{expected_elevation}")

    print(f"  需水量验证: {'PASS' if not demand_errors else 'FAIL'}")
    if demand_errors:
        for e in demand_errors[:3]:
            print(f"    {e}")
        issues.extend(demand_errors)

    print(f"  高程验证: {'PASS' if not elevation_errors else 'FAIL'}")
    if elevation_errors:
        for e in elevation_errors[:3]:
            print(f"    {e}")
        issues.extend(elevation_errors)

    # ---- 1.1d. 管段参数验证 ----
    sub_separator("1.1d. 管段参数验证")

    expected_roughness = 130
    roughness_errors = []
    minor_loss_errors = []

    for name, pipe in wn.pipes():
        if abs(pipe.roughness - expected_roughness) > 1e-6:
            roughness_errors.append(f"管段{name}糙率={pipe.roughness}，预期{expected_roughness}")
        if abs(pipe.minor_loss - 0.0) > 1e-10:
            minor_loss_errors.append(f"管段{name}局部损失={pipe.minor_loss}，预期0")

    print(f"  糙率系数验证: {'PASS' if not roughness_errors else 'FAIL'}")
    if roughness_errors:
        for e in roughness_errors[:3]:
            print(f"    {e}")
        issues.extend(roughness_errors)

    print(f"  局部损失验证: {'PASS' if not minor_loss_errors else 'FAIL'}")
    if minor_loss_errors:
        for e in minor_loss_errors[:3]:
            print(f"    {e}")
        issues.extend(minor_loss_errors)

    # ---- 1.1e. PDD全局参数验证 ----
    sub_separator("1.1e. PDD全局参数验证")

    Pf = wn.options.hydraulic.required_pressure
    P0 = wn.options.hydraulic.minimum_pressure
    e = wn.options.hydraulic.pressure_exponent
    dm = wn.options.hydraulic.demand_model

    print(f"  需求模型: {dm} (预期PDA/PDD)")
    print(f"  额定服务压力: {Pf}m (预期30m)")
    print(f"  最低压力阈值: {P0}m (预期5m)")
    print(f"  压力指数: {e} (预期0.5)")

    if dm not in ('PDD', 'PDA'):
        issues.append(f"需求模型={dm}，预期PDD或PDA")
    if abs(Pf - 30.0) > 1e-6:
        issues.append(f"required_pressure={Pf}，预期30.0")
    if abs(P0 - 5.0) > 1e-6:
        issues.append(f"minimum_pressure={P0}，预期5.0")
    if abs(e - 0.5) > 1e-6:
        issues.append(f"pressure_exponent={e}，预期0.5")

    # ---- 1.1f. WNTRSimulator求解验证 ----
    sub_separator("1.1f. WNTRSimulator求解验证")

    engine = WNTRSimulatorEngine(config)
    result = engine.run_steady_state(wn)

    if result is None:
        print("  [FAIL] 原生管网仿真失败")
        issues.append("原生管网WNTRSimulator仿真失败")
    else:
        print(f"  仿真成功: 节点压力数={len(result['node_pressure'])}, 管段流量数={len(result['link_flowrate'])}")
        min_p = result['node_pressure'].drop(
            labels=[n for n, nd in wn.nodes() if isinstance(nd, wntr.network.Reservoir)],
            errors='ignore'
        ).min()
        print(f"  最小节点压力: {min_p:.4f}m")
        if min_p < config['network']['minimum_pressure']:
            issues.append(f"最小节点压力{min_p:.4f}m低于minimum_pressure={config['network']['minimum_pressure']}m")

    # ---- 1.1g. 节点级PDD参数自定义验证 ----
    sub_separator("1.1g. 节点级PDD参数自定义验证")

    mgr.set_node_pressure_params('2', required_pressure=35.0, minimum_pressure=3.0)
    node2 = mgr.wn_original.get_node('2')
    print(f"  节点2 required_pressure: {node2.required_pressure} (预期35.0)")
    print(f"  节点2 minimum_pressure: {node2.minimum_pressure} (预期3.0)")
    if abs(node2.required_pressure - 35.0) > 1e-6:
        issues.append(f"节点2 required_pressure={node2.required_pressure}，预期35.0")

    mgr.reset_node_pressure_params('2')
    node2 = mgr.wn_original.get_node('2')
    print(f"  重置后节点2 required_pressure: {node2.required_pressure} (预期None)")
    if node2.required_pressure is not None:
        issues.append(f"重置后节点2 required_pressure={node2.required_pressure}，预期None")

    passed = len(issues) == 0
    print(f"\n  1.1 原生Hanoi管网加载: {'PASS' if passed else 'FAIL'}")
    if issues:
        print(f"  问题数: {len(issues)}")
        for i in issues[:5]:
            print(f"    - {i}")
    return passed, issues


# ============================================================
# 1.2 扩展固定拓扑管网构建功能调试
# ============================================================

def test_1_2_extended_network():
    """
    1.2 扩展固定拓扑管网构建功能调试
    验收要点：
    - 单管单候选泄漏节点
    - 总节点数65个、总管段数68条
    - 拓扑结构永久固定
    - 候选泄漏节点base_demand=0
    - 无泄漏工况水力偏差≤0.01%
    """
    separator("1.2 扩展固定拓扑管网构建功能调试")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    issues = []

    # ---- 1.2a. 扩展管网拓扑验证 ----
    sub_separator("1.2a. 扩展管网拓扑验证")

    mgr.build_extended_network()
    wn = mgr.wn_extended

    num_junctions = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
    num_reservoirs = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Reservoir))
    num_pipes = sum(1 for _ in wn.pipes())
    num_leak_nodes = len(mgr.leak_node_names)
    num_ext_pipes = len(mgr.extended_pipe_names)

    print(f"  总Junction节点数: {num_junctions} (预期65)")
    print(f"  水库节点数: {num_reservoirs} (预期1)")
    print(f"  总管段数: {num_pipes} (预期68)")
    print(f"  候选泄漏节点数: {num_leak_nodes} (预期34)")
    print(f"  扩展管段数: {num_ext_pipes} (预期68)")

    if num_junctions != 65:
        issues.append(f"Junction节点数={num_junctions}，预期65")
    if num_pipes != 68:
        issues.append(f"管段数={num_pipes}，预期68")
    if num_leak_nodes != 34:
        issues.append(f"候选泄漏节点数={num_leak_nodes}，预期34")

    # ---- 1.2b. 候选泄漏节点参数验证 ----
    sub_separator("1.2b. 候选泄漏节点参数验证")

    leak_demand_errors = []
    leak_elevation_errors = []

    for name, node in wn.nodes():
        if isinstance(node, wntr.network.Junction) and name.startswith('Leak_'):
            bd = node.demand_timeseries_list[0].base_value if node.demand_timeseries_list else 0
            if abs(bd) > 1e-10:
                leak_demand_errors.append(f"节点{name} base_demand={bd}，预期0")
            if abs(node.elevation - 0.0) > 1e-6:
                leak_elevation_errors.append(f"节点{name} 高程={node.elevation}，预期0")

    print(f"  候选泄漏节点base_demand=0验证: {'PASS' if not leak_demand_errors else 'FAIL'}")
    if leak_demand_errors:
        for e in leak_demand_errors[:3]:
            print(f"    {e}")
        issues.extend(leak_demand_errors)

    print(f"  候选泄漏节点高程=0验证: {'PASS' if not leak_elevation_errors else 'FAIL'}")
    if leak_elevation_errors:
        for e in leak_elevation_errors[:3]:
            print(f"    {e}")
        issues.extend(leak_elevation_errors)

    # ---- 1.2c. 拆分管段参数验证 ----
    sub_separator("1.2c. 拆分管段参数验证")

    pipe_param_errors = []

    for pipe_id in mgr.original_pipe_params:
        orig = mgr.original_pipe_params[pipe_id]
        left_id = f'{pipe_id}_left'
        right_id = f'{pipe_id}_right'

        try:
            left_pipe = wn.get_link(left_id)
            right_pipe = wn.get_link(right_id)

            if abs(left_pipe.diameter - orig['diameter']) > 1e-10:
                pipe_param_errors.append(f"{left_id}管径={left_pipe.diameter}，预期{orig['diameter']}")
            if abs(right_pipe.diameter - orig['diameter']) > 1e-10:
                pipe_param_errors.append(f"{right_id}管径={right_pipe.diameter}，预期{orig['diameter']}")
            if abs(left_pipe.roughness - orig['roughness']) > 1e-10:
                pipe_param_errors.append(f"{left_id}糙率={left_pipe.roughness}，预期{orig['roughness']}")
            if abs(right_pipe.roughness - orig['roughness']) > 1e-10:
                pipe_param_errors.append(f"{right_id}糙率={right_pipe.roughness}，预期{orig['roughness']}")

            L_total = left_pipe.length + right_pipe.length
            if abs(L_total - orig['length']) > 1e-6:
                pipe_param_errors.append(f"管段{pipe_id}拆分后总长={L_total}，预期{orig['length']}")
        except Exception as e:
            pipe_param_errors.append(f"管段{pipe_id}拆分子管段不存在: {e}")

    print(f"  拆分管段参数验证: {'PASS' if not pipe_param_errors else 'FAIL'}")
    if pipe_param_errors:
        for e in pipe_param_errors[:5]:
            print(f"    {e}")
        issues.extend(pipe_param_errors)

    # ---- 1.2d. 拓扑连接关系验证 ----
    sub_separator("1.2d. 拓扑连接关系验证")

    topology_errors = []

    for pipe_id in mgr.original_pipe_params:
        orig = mgr.original_pipe_params[pipe_id]
        start_node = orig['start_node']
        end_node = orig['end_node']
        leak_node = f'Leak_{pipe_id}'
        left_id = f'{pipe_id}_left'
        right_id = f'{pipe_id}_right'

        try:
            left_pipe = wn.get_link(left_id)
            right_pipe = wn.get_link(right_id)

            if left_pipe.start_node_name != start_node:
                topology_errors.append(f"{left_id}起始节点={left_pipe.start_node_name}，预期{start_node}")
            if left_pipe.end_node_name != leak_node:
                topology_errors.append(f"{left_id}终止节点={left_pipe.end_node_name}，预期{leak_node}")
            if right_pipe.start_node_name != leak_node:
                topology_errors.append(f"{right_id}起始节点={right_pipe.start_node_name}，预期{leak_node}")
            if right_pipe.end_node_name != end_node:
                topology_errors.append(f"{right_id}终止节点={right_pipe.end_node_name}，预期{end_node}")
        except Exception as e:
            topology_errors.append(f"管段{pipe_id}拓扑验证异常: {e}")

    print(f"  拓扑连接关系验证: {'PASS' if not topology_errors else 'FAIL'}")
    if topology_errors:
        for e in topology_errors[:5]:
            print(f"    {e}")
        issues.extend(topology_errors)

    # ---- 1.2e. 水力保真验证 ----
    sub_separator("1.2e. 水力保真验证(≤0.01%)")

    result = mgr.verify_hydraulic_consistency()
    print(f"  水力一致性通过: {result.get('passed', False)}")

    if 'results_by_k' in result:
        for r in result['results_by_k']:
            k = r.get('k', 'N/A')
            passed_k = r.get('passed', False)
            max_p = r.get('max_pressure_diff_pct', 'N/A')
            max_f = r.get('max_flow_diff_pct', 'N/A')
            print(f"    k={k}: 通过={passed_k}, 最大压力偏差={max_p:.6f}%, 最大流量偏差={max_f:.6f}%")

    if not result.get('passed', False):
        issues.append(f"水力保真验证未通过")

    # ---- 1.2f. set_leak_position功能验证 ----
    sub_separator("1.2f. set_leak_position功能验证")

    for pipe_id in ['1', '10', '34']:
        for k in [0.2, 0.5, 0.8]:
            mgr.set_leak_position(pipe_id, k)
            left_pipe = mgr.wn_extended.get_link(f'{pipe_id}_left')
            right_pipe = mgr.wn_extended.get_link(f'{pipe_id}_right')
            L_orig = mgr.original_pipe_params[pipe_id]['length']
            L_left_expected = L_orig * k
            L_right_expected = L_orig * (1 - k)

            left_ok = abs(left_pipe.length - L_left_expected) < 1e-6
            right_ok = abs(right_pipe.length - L_right_expected) < 1e-6
            total_ok = abs(left_pipe.length + right_pipe.length - L_orig) < 1e-6

            if not (left_ok and right_ok and total_ok):
                issues.append(f"set_leak_position({pipe_id}, {k})长度计算错误")

    mgr.reset_pipe_lengths()
    print(f"  set_leak_position功能验证: PASS (无报错即通过)")

    passed = len(issues) == 0
    print(f"\n  1.2 扩展固定拓扑管网构建: {'PASS' if passed else 'FAIL'}")
    if issues:
        print(f"  问题数: {len(issues)}")
        for i in issues[:5]:
            print(f"    - {i}")
    return passed, issues


# ============================================================
# 1.3 管网兼容性与校验功能调试
# ============================================================

def test_1_3_compatibility():
    """
    1.3 管网兼容性与校验功能调试
    验收要点：
    - INP文件导入导出
    - Pickle序列化保存/加载
    - 拓扑校验功能正确识别错误
    """
    separator("1.3 管网兼容性与校验功能调试")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    issues = []

    # ---- 1.3a. INP文件导出/导入验证 ----
    sub_separator("1.3a. INP文件导出/导入验证")

    with tempfile.TemporaryDirectory() as tmpdir:
        inp_path = os.path.join(tmpdir, 'hanoi_extended.inp')

        try:
            mgr.export_to_inp(inp_path)
            print(f"  INP导出成功: {inp_path}")
            print(f"  文件大小: {os.path.getsize(inp_path)} bytes")
        except Exception as e:
            issues.append(f"INP导出失败: {e}")
            print(f"  [FAIL] INP导出失败: {e}")

        try:
            wn_loaded = mgr.import_from_inp(inp_path)
            num_j = sum(1 for _, n in wn_loaded.nodes() if isinstance(n, wntr.network.Junction))
            num_p = sum(1 for _ in wn_loaded.pipes())
            print(f"  INP导入成功: Junction={num_j}, Pipe={num_p}")

            engine = WNTRSimulatorEngine(config)
            result = engine.run_steady_state(wn_loaded)
            if result is not None:
                print(f"  导入后仿真成功")
            else:
                issues.append("INP导入后仿真失败")
                print(f"  [FAIL] INP导入后仿真失败")
        except Exception as e:
            issues.append(f"INP导入失败: {e}")
            print(f"  [FAIL] INP导入失败: {e}")

    # ---- 1.3b. Pickle序列化保存/加载验证 ----
    sub_separator("1.3b. Pickle序列化保存/加载验证")

    with tempfile.TemporaryDirectory() as tmpdir:
        pkl_path = os.path.join(tmpdir, 'hanoi_extended.pkl')

        try:
            mgr.save_model(pkl_path)
            print(f"  Pickle保存成功: {pkl_path}")
        except Exception as e:
            issues.append(f"Pickle保存失败: {e}")
            print(f"  [FAIL] Pickle保存失败: {e}")

        try:
            wn_loaded = mgr.load_model(pkl_path)
            num_j = sum(1 for _, n in wn_loaded.nodes() if isinstance(n, wntr.network.Junction))
            num_p = sum(1 for _ in wn_loaded.pipes())
            print(f"  Pickle加载成功: Junction={num_j}, Pipe={num_p}")

            engine = WNTRSimulatorEngine(config)
            result = engine.run_steady_state(wn_loaded)
            if result is not None:
                print(f"  加载后仿真成功")
            else:
                issues.append("Pickle加载后仿真失败")
                print(f"  [FAIL] Pickle加载后仿真失败")
        except Exception as e:
            issues.append(f"Pickle加载失败: {e}")
            print(f"  [FAIL] Pickle加载失败: {e}")

    # ---- 1.3c. 拓扑校验功能验证 ----
    sub_separator("1.3c. 拓扑校验功能验证(正常管网)")

    validation = mgr.validate_topology()
    print(f"  错误数: {len(validation['errors'])}")
    print(f"  警告数: {len(validation['warnings'])}")

    if validation['errors']:
        for e in validation['errors']:
            print(f"    错误: {e}")
        issues.append(f"正常管网拓扑校验发现{len(validation['errors'])}个错误")

    # ---- 1.3d. 拓扑校验功能验证(人为制造错误) ----
    sub_separator("1.3d. 拓扑校验功能验证(人为错误检测)")

    wn_bad = copy.deepcopy(mgr.wn_extended)

    leak_node = wn_bad.get_node('Leak_1')
    leak_node.demand_timeseries_list[0].base_value = 0.01

    mgr_bad = HanoiNetworkManager(config)
    mgr_bad.wn_extended = wn_bad
    mgr_bad.wn_original = mgr.wn_original
    mgr_bad.original_pipe_params = mgr.original_pipe_params
    mgr_bad.original_node_names = mgr.original_node_names
    mgr_bad.leak_node_names = mgr.leak_node_names
    mgr_bad.reservoir_name = mgr.reservoir_name

    validation_bad = mgr_bad.validate_topology()
    print(f"  人为错误管网 - 错误数: {len(validation_bad['errors'])}")

    found_demand_error = any('base_demand' in e and 'Leak_1' in e for e in validation_bad['errors'])
    print(f"  检测到base_demand非0错误: {'PASS' if found_demand_error else 'FAIL'}")

    if not found_demand_error:
        issues.append("拓扑校验未能检测到候选泄漏节点base_demand非0错误")

    # 恢复
    leak_node.demand_timeseries_list[0].base_value = 0.0

    passed = len(issues) == 0
    print(f"\n  1.3 管网兼容性与校验功能: {'PASS' if passed else 'FAIL'}")
    if issues:
        print(f"  问题数: {len(issues)}")
        for i in issues[:5]:
            print(f"    - {i}")
    return passed, issues


# ============================================================
# 1.4 泄漏模型与仿真引擎联调
# ============================================================

def test_1_4_leak_simulation():
    """
    1.4 泄漏模型与仿真引擎联调
    验收要点：
    - add_leak严格遵循官方方法
    - remove_all_leaks功能正常
    - set_leak_position动态调整正常
    - 所有模型操作完全兼容WNTRSimulator
    - 仿真无报错
    """
    separator("1.4 泄漏模型与仿真引擎联调")

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    engine = WNTRSimulatorEngine(config)
    issues = []

    # ---- 1.4a. 原生节点add_leak验证 ----
    sub_separator("1.4a. 原生节点add_leak验证")

    wn = copy.deepcopy(mgr.wn_extended)
    node = wn.get_node('2')
    node.add_leak(wn, area=0.005, discharge_coeff=0.75, start_time=0)

    print(f"  节点2 _leak: {node._leak} (预期True)")
    print(f"  节点2 leak_area: {node.leak_area} (预期0.005)")

    if not node._leak:
        issues.append("节点2 add_leak后_leak不为True")
    if abs(node.leak_area - 0.005) > 1e-10:
        issues.append(f"节点2 leak_area={node.leak_area}，预期0.005")

    result = engine.run_steady_state(wn)
    if result is None:
        issues.append("原生节点泄漏仿真失败")
        print(f"  [FAIL] 原生节点泄漏仿真失败")
    else:
        print(f"  原生节点泄漏仿真成功")

    # ---- 1.4b. 候选泄漏节点add_leak验证 ----
    sub_separator("1.4b. 候选泄漏节点add_leak验证")

    wn2 = copy.deepcopy(mgr.wn_extended)
    leak_node = wn2.get_node('Leak_1')
    leak_node.add_leak(wn2, area=0.005, discharge_coeff=0.75, start_time=0)

    print(f"  Leak_1 _leak: {leak_node._leak} (预期True)")
    print(f"  Leak_1 leak_area: {leak_node.leak_area} (预期0.005)")

    result2 = engine.run_steady_state(wn2)
    if result2 is None:
        issues.append("候选泄漏节点泄漏仿真失败")
        print(f"  [FAIL] 候选泄漏节点泄漏仿真失败")
    else:
        print(f"  候选泄漏节点泄漏仿真成功")

    # ---- 1.4c. set_leak_position + add_leak组合验证 ----
    sub_separator("1.4c. set_leak_position + add_leak组合验证")

    test_cases = [
        ('1', 0.3, 0.005),
        ('10', 0.7, 0.003),
        ('20', 0.5, 0.008),
        ('34', 0.2, 0.001),
    ]

    for pipe_id, k, area in test_cases:
        wn_test = copy.deepcopy(mgr.wn_extended)
        mgr_test = copy.deepcopy(mgr)
        mgr_test.wn_extended = wn_test

        mgr_test.set_leak_position(pipe_id, k)
        leak_node_name = f'Leak_{pipe_id}'
        wn_test.get_node(leak_node_name).add_leak(wn_test, area=area, discharge_coeff=0.75, start_time=0)

        result = engine.run_steady_state(wn_test)
        if result is None:
            issues.append(f"管段{pipe_id} k={k} A={area} 仿真失败")
            print(f"  [FAIL] 管段{pipe_id} k={k} A={area} 仿真失败")
        else:
            pressure = result['node_pressure'].get(leak_node_name, 0)
            print(f"  管段{pipe_id} k={k} A={area}m²: 仿真成功, Leak压力={pressure:.4f}m")

    # ---- 1.4d. remove_all_leaks验证 ----
    sub_separator("1.4d. remove_all_leaks验证")

    wn3 = copy.deepcopy(mgr.wn_extended)
    wn3.get_node('2').add_leak(wn3, area=0.005, discharge_coeff=0.75, start_time=0)
    wn3.get_node('Leak_1').add_leak(wn3, area=0.003, discharge_coeff=0.75, start_time=0)

    mgr3 = copy.deepcopy(mgr)
    mgr3.wn_extended = wn3
    mgr3.remove_all_leaks()

    leak_count = 0
    for name, node in wn3.nodes():
        if isinstance(node, wntr.network.Junction):
            if hasattr(node, '_leak') and node._leak:
                leak_count += 1

    print(f"  remove_all_leaks后泄漏节点数: {leak_count} (预期0)")

    if leak_count > 0:
        issues.append(f"remove_all_leaks后仍有{leak_count}个泄漏节点")

    result3 = engine.run_steady_state(wn3)
    if result3 is None:
        issues.append("remove_all_leaks后仿真失败")
        print(f"  [FAIL] remove_all_leaks后仿真失败")
    else:
        print(f"  remove_all_leaks后仿真成功")

    # ---- 1.4e. 质量守恒验证 ----
    sub_separator("1.4e. 质量守恒验证")

    wn4 = copy.deepcopy(mgr.wn_extended)
    wn4.get_node('5').add_leak(wn4, area=0.005, discharge_coeff=0.75, start_time=0)
    wn4.get_node('Leak_10').add_leak(wn4, area=0.003, discharge_coeff=0.75, start_time=0)

    mass_result = engine.verify_mass_conservation(wn4)
    print(f"  质量守恒通过: {mass_result['passed']}")
    print(f"  最大残差: {mass_result['max_residual']:.2e}")
    print(f"  违反节点数: {mass_result['num_violations']}")

    if not mass_result['passed']:
        issues.append(f"质量守恒验证未通过，最大残差={mass_result['max_residual']:.2e}")

    # ---- 1.4f. 仿真精度验证 ----
    sub_separator("1.4f. 仿真精度验证(≤0.1%)")

    wn5 = copy.deepcopy(mgr.wn_extended)
    accuracy_result = engine.verify_simulation_accuracy(wn5)
    print(f"  无泄漏精度通过: {accuracy_result.get('passed', False)}")
    print(f"  最大H-W偏差: {accuracy_result.get('max_hw_headloss_diff_pct', 'N/A')}%")

    wn6 = copy.deepcopy(mgr.wn_extended)
    wn6.get_node('2').add_leak(wn6, area=0.005, discharge_coeff=0.75, start_time=0)
    accuracy_result2 = engine.verify_simulation_accuracy(wn6)
    print(f"  有泄漏精度通过: {accuracy_result2.get('passed', False)}")
    print(f"  最大H-W偏差: {accuracy_result2.get('max_hw_headloss_diff_pct', 'N/A')}%")
    print(f"  最大泄漏偏差: {accuracy_result2.get('max_leak_flow_diff_pct', 'N/A')}%")

    if not accuracy_result.get('passed', False):
        issues.append("无泄漏仿真精度未通过≤0.1%")
    if not accuracy_result2.get('passed', False):
        issues.append("有泄漏仿真精度未通过≤0.1%")

    passed = len(issues) == 0
    print(f"\n  1.4 泄漏模型与仿真引擎联调: {'PASS' if passed else 'FAIL'}")
    if issues:
        print(f"  问题数: {len(issues)}")
        for i in issues[:5]:
            print(f"    - {i}")
    return passed, issues


# ============================================================
# 主函数
# ============================================================

def main():
    start_time = datetime.datetime.now()

    print("=" * 70)
    print("  模块1：管网建模与管理模块 全面调试测试")
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    all_issues = {}
    all_results = {}

    r1, i1 = test_1_1_original_hanoi()
    all_results['1.1_原生Hanoi管网加载'] = r1
    if i1:
        all_issues['1.1'] = i1

    r2, i2 = test_1_2_extended_network()
    all_results['1.2_扩展固定拓扑管网构建'] = r2
    if i2:
        all_issues['1.2'] = i2

    r3, i3 = test_1_3_compatibility()
    all_results['1.3_管网兼容性与校验'] = r3
    if i3:
        all_issues['1.3'] = i3

    r4, i4 = test_1_4_leak_simulation()
    all_results['1.4_泄漏模型与仿真引擎联调'] = r4
    if i4:
        all_issues['1.4'] = i4

    # 汇总
    end_time = datetime.datetime.now()
    elapsed = (end_time - start_time).total_seconds()

    separator("调试汇总")

    print(f"\n  {'调试项':>30} {'结果':>8}")
    print(f"  {'-'*30} {'-'*8}")
    for name, passed in all_results.items():
        print(f"  {name:>30} {'PASS' if passed else 'FAIL':>8}")

    total = len(all_results)
    passed_count = sum(1 for v in all_results.values() if v)
    print(f"\n  总计: {passed_count}/{total} 通过")
    print(f"  耗时: {elapsed:.2f}秒")

    if all_issues:
        print(f"\n  发现问题汇总:")
        for section, issue_list in all_issues.items():
            print(f"    [{section}] {len(issue_list)}个问题:")
            for i in issue_list[:3]:
                print(f"      - {i}")
            if len(issue_list) > 3:
                print(f"      ... 还有{len(issue_list)-3}个问题")

    overall_pass = all(all_results.values())
    print(f"\n  最终结论: {'ALL PASS' if overall_pass else 'HAS ISSUES'}")

    # 写入完成日志
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'module1_debug_log.txt')
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("  模块1：管网建模与管理模块 调试完成日志\n")
        f.write(f"  生成时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"  总耗时: {elapsed:.2f}秒\n")
        f.write("=" * 70 + "\n\n")

        f.write("一、调试概述\n")
        f.write("-" * 50 + "\n")
        f.write("根据需求文档.txt模块1内容，逐项验证功能实现：\n")
        f.write("  1.1 原生Hanoi管网加载功能\n")
        f.write("  1.2 扩展固定拓扑管网构建功能\n")
        f.write("  1.3 管网兼容性与校验功能\n")
        f.write("  1.4 泄漏模型与仿真引擎联调\n\n")

        f.write("二、调试结果汇总\n")
        f.write("-" * 50 + "\n")
        for name, passed in all_results.items():
            f.write(f"  {name}: {'PASS' if passed else 'FAIL'}\n")
        f.write(f"\n  总计: {passed_count}/{total} 通过\n")
        f.write(f"  最终结论: {'ALL PASS' if overall_pass else 'HAS ISSUES'}\n\n")

        f.write("三、验收要点对照\n")
        f.write("-" * 50 + "\n")
        f.write("  验收1: 一键加载纯原生Hanoi标准管网，参数与EPA官方100%一致\n")
        f.write(f"    结果: {'PASS' if all_results.get('1.1_原生Hanoi管网加载') else 'FAIL'}\n\n")

        f.write("  验收2: 扩展固定拓扑管网：65节点/68管段，水力偏差≤0.01%\n")
        f.write(f"    结果: {'PASS' if all_results.get('1.2_扩展固定拓扑管网构建') else 'FAIL'}\n\n")

        f.write("  验收3: add_leak遵循官方方法，管段长度动态调整正常\n")
        f.write(f"    结果: {'PASS' if all_results.get('1.4_泄漏模型与仿真引擎联调') else 'FAIL'}\n\n")

        f.write("  验收4: INP导入导出、Pickle序列化、拓扑校验功能正常\n")
        f.write(f"    结果: {'PASS' if all_results.get('1.3_管网兼容性与校验') else 'FAIL'}\n\n")

        if all_issues:
            f.write("四、发现的问题及修复建议\n")
            f.write("-" * 50 + "\n")
            for section, issue_list in all_issues.items():
                f.write(f"  [{section}]\n")
                for i in issue_list:
                    f.write(f"    - {i}\n")
                f.write("\n")
        else:
            f.write("四、无问题发现，所有功能正常\n")
            f.write("-" * 50 + "\n\n")

        f.write("五、结论\n")
        f.write("-" * 50 + "\n")
        if overall_pass:
            f.write("  模块1所有功能调试通过！\n")
            f.write("  - 原生Hanoi管网参数与EPA官方标准100%一致\n")
            f.write("  - 扩展固定拓扑管网：65节点/68管段，水力保真≤0.01%\n")
            f.write("  - 泄漏模型严格遵循WNTR官方add_leak方法\n")
            f.write("  - INP/Pickle导入导出、拓扑校验功能正常\n")
            f.write("  - 仿真引擎精度≤0.1%，质量守恒满足\n")
        else:
            f.write("  存在未通过的调试项，请检查具体问题列表。\n")
        f.write("\n" + "=" * 70 + "\n")

    print(f"\n  调试日志已写入: {log_path}")
    return overall_pass


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
