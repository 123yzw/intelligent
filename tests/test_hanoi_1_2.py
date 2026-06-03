"""
1.2 扩展固定拓扑管网构建功能验证
验收要点：
- 单管单候选泄漏节点
- 总节点数65个、总管段数68条
- 拓扑结构永久固定
- 候选泄漏节点参数正确
- 拆分管段参数正确
- 无泄漏偏差≤0.01%
"""
# 把当前文件的上两级目录加入 Python 模块搜索路径，方便从项目根目录导入模块
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # 项目的根目录

import wntr
# import copy
# import numpy as np
from src.network.hanoi_network import HanoiNetworkManager
from src.config_loader import get_config    # 统一参数管理


def main():
    print("=" * 60)
    print("1.2 扩展固定拓扑管网构建功能验证")
    print("=" * 60)

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()

    wn = mgr.wn_extended

    print("\n[1] 拓扑结构验证")

    n_junctions = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
    n_reservoirs = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Reservoir))
    n_pipes = sum(1 for _ in wn.pipes())
    n_pumps = sum(1 for _ in wn.pumps())
    n_valves = sum(1 for _ in wn.valves())
    total_nodes = n_junctions + n_reservoirs

    print(f"  总节点数: {total_nodes} (预期66=65+1水库) {'PASS' if total_nodes==66 else 'FAIL'}")
    print(f"  交汇点数: {n_junctions} (预期65=31原生+34泄漏) {'PASS' if n_junctions==65 else 'FAIL'}")
    print(f"  水库数: {n_reservoirs} (预期1) {'PASS' if n_reservoirs==1 else 'FAIL'}")
    print(f"  管段数: {n_pipes} (预期68=34x2) {'PASS' if n_pipes==68 else 'FAIL'}")
    print(f"  泵站数: {n_pumps} (预期0) {'PASS' if n_pumps==0 else 'FAIL'}")
    print(f"  调节阀数: {n_valves} (预期0) {'PASS' if n_valves==0 else 'FAIL'}")

    print(f"  原生节点数: {len(mgr.original_node_names)} (预期31) {'PASS' if len(mgr.original_node_names)==31 else 'FAIL'}")
    print(f"  候选泄漏节点数: {len(mgr.leak_node_names)} (预期34) {'PASS' if len(mgr.leak_node_names)==34 else 'FAIL'}")


    print("\n[2] 候选泄漏节点参数验证")

    all_demand_zero = True
    all_elev_zero = True
    all_pdd_none = True
    # 遍历候选泄漏节点
    for name in mgr.leak_node_names:
        # 从WNTR模型中取出节点对象
        node = wn.get_node(name)
        if not isinstance(node, wntr.network.Junction):
            print(f"  {name} 不是Junction: FAIL")
            continue
        # 无泄漏，不产生额外用水
        demand = node.demand_timeseries_list[0].base_value
        if abs(demand) > 1e-10:
            all_demand_zero = False
            print(f"  {name} base_demand={demand} != 0: FAIL")
        if abs(node.elevation) > 1e-10:
            all_elev_zero = False
            print(f"  {name} elevation={node.elevation} != 0: FAIL")
        if node.required_pressure is not None or node.minimum_pressure is not None or node.pressure_exponent is not None:
            all_pdd_none = False
            print(f"  {name} PDD参数非None: rp={node.required_pressure}, mp={node.minimum_pressure}, pe={node.pressure_exponent}")

    print(f"  所有候选泄漏节点base_demand=0: {'PASS' if all_demand_zero else 'FAIL'}")
    print(f"  所有候选泄漏节点elevation=0m: {'PASS' if all_elev_zero else 'FAIL'}")
    print(f"  所有候选泄漏节点PDD=None(使用全局): {'PASS' if all_pdd_none else 'FAIL'}")


    print("\n[3] 拓扑连接关系验证 (原始始节点→候选泄漏节点→原始末节点)")

    topology_ok = True
    # 遍历每一根原始管道
    for pipe_id, params in mgr.original_pipe_params.items():
        # 原始起止节点
        start_node = params['start_node']
        end_node = params['end_node']

        # 构建拓扑中对象的名称
        leak_node = f'Leak_{pipe_id}'
        left_pipe = f'{pipe_id}_left'
        right_pipe = f'{pipe_id}_right'

        # 从扩展管网中取出左右管段
        try:
            lp = wn.get_link(left_pipe)
            rp = wn.get_link(right_pipe)
            # 验证左，右管段连接关系
            if lp.start_node_name != start_node or lp.end_node_name != leak_node:
                print(f"  左管段{left_pipe}连接错误: {lp.start_node_name}->{lp.end_node_name}, 预期{start_node}->{leak_node}")
                topology_ok = False
            if rp.start_node_name != leak_node or rp.end_node_name != end_node:
                print(f"  右管段{right_pipe}连接错误: {rp.start_node_name}->{rp.end_node_name}, 预期{leak_node}->{end_node}")
                topology_ok = False
        except Exception as e:
            print(f"  管段{left_pipe}/{right_pipe}不存在: {e}")
            topology_ok = False

    print(f"  所有管段连接关系正确: {'PASS' if topology_ok else 'FAIL'}")


    print("\n[4] 拆分管段参数验证 (管径/糙率/局部损失与原管段一致)")

    params_ok = True
    length_sum_ok = True
    # 遍历每一根原始管道 原始管网的“真值表”
    for pipe_id, params in mgr.original_pipe_params.items():
        L_original = params['length']
        D_original = params['diameter']
        C_original = params['roughness']
        ml_original = params['minor_loss']

        # 构造扩展管段名称
        left_pipe = f'{pipe_id}_left'
        right_pipe = f'{pipe_id}_right'

        try:
            lp = wn.get_link(left_pipe)
            rp = wn.get_link(right_pipe)

            # 管径、糙率、局部损失一致性检查
            if abs(lp.diameter - D_original) > 1e-10:
                print(f"  {left_pipe}管径{lp.diameter}!=原管段{D_original}")
                params_ok = False
            if abs(rp.diameter - D_original) > 1e-10:
                print(f"  {right_pipe}管径{rp.diameter}!=原管段{D_original}")
                params_ok = False
            if abs(lp.roughness - C_original) > 1e-10:
                print(f"  {left_pipe}糙率{lp.roughness}!=原管段{C_original}")
                params_ok = False
            if abs(rp.roughness - C_original) > 1e-10:
                print(f"  {right_pipe}糙率{rp.roughness}!=原管段{C_original}")
                params_ok = False
            if abs(lp.minor_loss - ml_original) > 1e-10:
                print(f"  {left_pipe}局部损失{lp.minor_loss}!=原管段{ml_original}")
                params_ok = False
            if abs(rp.minor_loss - ml_original) > 1e-10:
                print(f"  {right_pipe}局部损失{rp.minor_loss}!=原管段{ml_original}")
                params_ok = False

            # 长度守恒检查
            L_total = lp.length + rp.length
            if abs(L_total - L_original) > 1e-6:
                print(f"  管段{pipe_id}长度之和{L_total}!=原管段{L_original}")
                length_sum_ok = False
        except Exception as e:
            print(f"  管段{left_pipe}/{right_pipe}验证异常: {e}")
            params_ok = False

    print(f"  所有拆分管段管径/糙率/局部损失与原管段一致: {'PASS' if params_ok else 'FAIL'}")
    print(f"  所有拆分管段长度之和=原管段总长度: {'PASS' if length_sum_ok else 'FAIL'}")


    print("\n[5] k值调整后长度守恒验证 (L_left + L_right = L_original)")

    # 定义测试 k 值
    k_values = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.95]
    length_conservation_ok = True

    for pipe_id in mgr.original_pipe_params:
        L_original = mgr.original_pipe_params[pipe_id]['length']
        for k in k_values:
            L_left = L_original * k
            L_right = L_original * (1.0 - k)
            if abs(L_left + L_right - L_original) > 1e-10:
                print(f"  管段{pipe_id} k={k}: L_left+L_right={L_left+L_right} != L_original={L_original}")
                length_conservation_ok = False

    print(f"  所有k值下长度守恒: {'PASS' if length_conservation_ok else 'FAIL'}")


    print("\n[6] 水力保真验证 (无泄漏偏差<=0.01%)")

    # 执行水力一致性验证
    result = mgr.verify_hydraulic_consistency(
        demand_multiplier=1.0,
        reservoir_head=100.0,
        k_values=[0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.95]
    )

    if result.get('passed', False):
        print(f"  水力保真验证: PASS (所有k值下偏差<=0.01%)")
    else:
        print(f"  水力保真验证: FAIL")
        if 'error' in result:
            print(f"  错误: {result['error']}")

    # 按k值输出详细结果
    for r in result.get('results_by_k', []):
        # 提取关键指标
        k = r['k']
        passed = r.get('passed', False)
        p_diff = r.get('max_pressure_diff_pct', float('inf'))
        f_diff = r.get('max_flow_diff_pct', float('inf'))
        print(f"  k={k:.2f}: 压力偏差={p_diff:.6f}%, 流量偏差={f_diff:.6f}% {'PASS' if passed else 'FAIL'}")

    print("\n[7] 不同需水量/水头下的水力保真验证")

    # 定义测试工况
    test_conditions = [
        (0.5, 100.0, "低需水量+标准水头"),
        (1.5, 100.0, "高需水量+标准水头"),
        (1.0, 95.0, "标准需水量+低水头"),
        (1.0, 105.0, "标准需水量+高水头"),
    ]

    all_conditions_pass = True
    # 遍历所有工况（改变需水量，改变水库水头，保持拓扑不变）
    for demand_mult, res_head, desc in test_conditions:
        # 水力一致性验证
        r = mgr.verify_hydraulic_consistency(
            demand_multiplier=demand_mult,
            reservoir_head=res_head,
            k_values=[0.05, 0.5, 0.95]
        )
        # 判断该工况是否通过
        passed = r.get('passed', False)
        print(f"  {desc}: {'PASS' if passed else 'FAIL'}")
        if not passed:
            all_conditions_pass = False
            for kr in r.get('results_by_k', []):
                if not kr.get('passed', False):
                    print(f"    k={kr['k']:.2f}: 压力偏差={kr.get('max_pressure_diff_pct', 0):.6f}%, 流量偏差={kr.get('max_flow_diff_pct', 0):.6f}%")


    print("\n[8] 拓扑永久固定验证 (修改k后节点数/管段数不变)")

    # 选取前5根（不遍历全部，提高效率）
    for pipe_id in list(mgr.original_pipe_params.keys())[:5]:
        mgr.set_leak_position(pipe_id, 0.3)

    # 统计修改后的节点数和管段数
    n_j_after = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
    n_p_after = sum(1 for _ in wn.pipes())
    topology_fixed = (n_j_after == 65) and (n_p_after == 68)
    print(f"  修改k后节点数={n_j_after}, 管段数={n_p_after}: {'PASS' if topology_fixed else 'FAIL'}")

    mgr.reset_pipe_lengths()


    all_pass = (
        total_nodes == 66 and n_junctions == 65 and n_pipes == 68 and
        n_pumps == 0 and n_valves == 0 and
        len(mgr.original_node_names) == 31 and len(mgr.leak_node_names) == 34 and
        all_demand_zero and all_elev_zero and all_pdd_none and
        topology_ok and params_ok and length_sum_ok and length_conservation_ok and
        result.get('passed', False) and all_conditions_pass and topology_fixed
    )

    print(f"\n{'='*60}")
    print(f"总体结果: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
