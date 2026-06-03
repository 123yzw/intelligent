"""1.1 纯原生Hanoi标准管网加载功能验证"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wntr
import networkx as nx
from src.network.hanoi_builder import create_hanoi_network
from src.network.hanoi_network import HanoiNetworkManager
from src.config_loader import get_config


def main():
    print("=" * 60)
    print("1.1 纯原生Hanoi标准管网加载功能验证")
    print("=" * 60)

    wn = create_hanoi_network()
    print("\n[1] 一键加载纯原生Hanoi标准管网")

    n_junctions = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
    n_reservoirs = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Reservoir))
    n_pipes = sum(1 for _ in wn.pipes())
    n_pumps = sum(1 for _ in wn.pumps())
    n_valves = sum(1 for _ in wn.valves())

    checks = []
    checks.append(("交汇点数=31", n_junctions == 31))
    checks.append(("水库数=1", n_reservoirs == 1))
    checks.append(("管段数=34", n_pipes == 34))
    checks.append(("无泵站", n_pumps == 0))
    checks.append(("无调节阀", n_valves == 0))

    for desc, ok in checks:
        print(f"  {desc}: {'PASS' if ok else 'FAIL'}")

    for name, node in wn.nodes():
        if isinstance(node, wntr.network.Reservoir):
            ok = node.base_head == 100.0
            print(f"  水库水头=100m: {'PASS' if ok else 'FAIL'} (实际{node.base_head})")
    # 检查所有节点高程和节点需水量
    all_elev_ok = all(node.elevation == 0.0 for _, node in wn.nodes() if isinstance(node, wntr.network.Junction))
    all_demand_ok = all(node.demand_timeseries_list[0].base_value == 0.01 for _, node in wn.nodes() if isinstance(node, wntr.network.Junction))
    print(f"  所有节点高程=0m: {'PASS' if all_elev_ok else 'FAIL'}")
    print(f"  所有节点需水量=0.01m3/s: {'PASS' if all_demand_ok else 'FAIL'}")

    # 检查所有管道糙率参数和管道局部损失是否为0
    all_roughness_ok = all(pipe.roughness == 130 for _, pipe in wn.pipes())
    all_minor_loss_ok = all(pipe.minor_loss == 0.0 for _, pipe in wn.pipes())
    print(f"  所有管段糙率=130: {'PASS' if all_roughness_ok else 'FAIL'}")
    print(f"  所有管段局部损失=0: {'PASS' if all_minor_loss_ok else 'FAIL'}")

    # 将管径信息整理成一个从小到大、无重复的列表
    diameters = sorted(set(round(pipe.diameter * 1000, 1) for _, pipe in wn.pipes()))
    print(f"  管径档位(mm): {diameters}")

    # 把供水管网模型转换成一个无向图，找出环路
    G = wn.to_graph()  # 把管网转换成有向图
    G_undirected = nx.Graph(G)   # 有向图转成无向图
    cycles = list(nx.cycle_basis(G_undirected))  # 计算基本环基 最小闭合回路
    print(f"  闭合水力环路数=3: {'PASS' if len(cycles) == 3 else 'FAIL'} (实际{len(cycles)})")

    wn.options.hydraulic.demand_model = 'PDA'       # ‘PDA’ 压力不足是，实际用水量减少
    wn.options.hydraulic.required_pressure = 30.0   # 所需压力，单位m，当节点压力>=30m 需求100%满足
    wn.options.hydraulic.minimum_pressure = 5.0     # 最低允许压力，压力<=5m,实际流量为0；在5~30m之间，按比例减少
    wn.options.hydraulic.pressure_exponent = 0.5    # 压力指数（指数越大对低压越敏感）
    sim = wntr.sim.WNTRSimulator(wn)                # 水力仿真WNTR原生求解器
    results = sim.run_sim()
    last_time = results.node['pressure'].index[-1]  # 取最后一个时间点
    pressures = results.node['pressure'].loc[last_time]     # 获取该时刻所有节点压力
    # 只统计用水节点Junction
    junction_pressures = [pressures[n] for n, nd in wn.nodes() if isinstance(nd, wntr.network.Junction)]
    print(f"  WNTRSimulator求解: PASS")
    print(f"  节点压力范围: [{min(junction_pressures):.2f}, {max(junction_pressures):.2f}]m")

    os.makedirs('../data', exist_ok=True)       # 根目录创建data文件夹
    wntr.network.write_inpfile(wn, '../data/hanoi_export_test.inp', version=2.2)
    wn_loaded = wntr.network.WaterNetworkModel('../data/hanoi_export_test.inp')

    # 统计重新导入后的节点
    n_j2 = sum(1 for _, n in wn_loaded.nodes() if isinstance(n, wntr.network.Junction))
    n_p2 = sum(1 for _ in wn_loaded.pipes())
    inp_ok = n_j2 == 31 and n_p2 == 34
    print(f"  INP导出/导入: {'PASS' if inp_ok else 'FAIL'} (交汇点={n_j2}, 管段={n_p2})")

    print("\n[2] 节点级PDD参数自定义验证")
    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()

    node2 = mgr.wn_original.get_node('2')
    p1 = node2.required_pressure is None
    p2 = node2.minimum_pressure is None
    p3 = node2.pressure_exponent is None
    print(f"  节点2默认PDD=None(使用全局): rp={'PASS' if p1 else 'FAIL'}, mp={'PASS' if p2 else 'FAIL'}, pe={'PASS' if p3 else 'FAIL'}")

    # 重置节点2
    mgr.set_node_pressure_params('2', required_pressure=25.0, minimum_pressure=3.0, pressure_exponent=0.6)
    node2 = mgr.wn_original.get_node('2')
    p4 = node2.required_pressure == 25.0
    p5 = node2.minimum_pressure == 3.0
    p6 = node2.pressure_exponent == 0.6
    print(f"  节点2设置后: rp={'PASS' if p4 else 'FAIL'}({node2.required_pressure}), mp={'PASS' if p5 else 'FAIL'}({node2.minimum_pressure}), pe={'PASS' if p6 else 'FAIL'}({node2.pressure_exponent})")

    node3 = mgr.wn_original.get_node('3')
    p7 = node3.required_pressure is None
    print(f"  节点3未设置(仍为None): {'PASS' if p7 else 'FAIL'}")

    mgr.reset_node_pressure_params('2')
    node2 = mgr.wn_original.get_node('2')
    p8 = node2.required_pressure is None
    print(f"  节点2重置后(恢复None): {'PASS' if p8 else 'FAIL'}")

    print("\n[3] 全局PDD参数验证")
    rp_ok = wn.options.hydraulic.required_pressure == 30.0
    mp_ok = wn.options.hydraulic.minimum_pressure == 5.0
    pe_ok = wn.options.hydraulic.pressure_exponent == 0.5
    print(f"  required_pressure=30.0: {'PASS' if rp_ok else 'FAIL'}")
    print(f"  minimum_pressure=5.0: {'PASS' if mp_ok else 'FAIL'}")
    print(f"  pressure_exponent=0.5: {'PASS' if pe_ok else 'FAIL'}")

    all_pass = all(ok for _, ok in checks) and all_elev_ok and all_demand_ok and all_roughness_ok and all_minor_loss_ok and len(cycles) == 3 and inp_ok and p1 and p2 and p3 and p4 and p5 and p6 and p7 and p8 and rp_ok and mp_ok and pe_ok
    print(f"\n{'='*60}")
    print(f"总体结果: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
