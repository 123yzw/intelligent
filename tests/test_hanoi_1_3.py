"""
1.3 管网兼容性与校验功能验证
验收要点：
- 支持INP文件导入导出
- 支持Pickle序列化保存/加载
- 拓扑校验功能可正确识别并提示模型错误
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wntr
import pickle
import copy
import tempfile     # 创建临时文件
from src.network.hanoi_network import HanoiNetworkManager
from src.config_loader import get_config


def main():
    print("=" * 60)
    print("1.3 管网兼容性与校验功能验证")
    print("=" * 60)

    config = get_config()
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()

    # ========== 1. INP导出验证 ==========
    print("\n[1] INP文件导出验证")

    # 创建一个临时文件测试导出 （获取系统临时路径）
    inp_path = os.path.join(tempfile.gettempdir(), 'hanoi_test_export.inp')
    mgr.export_to_inp(inp_path)
    inp_export_ok = os.path.exists(inp_path)
    print(f"  INP文件导出: {'PASS' if inp_export_ok else 'FAIL'}")

    # ========== 2. INP导入验证 ==========
    print("\n[2] INP文件导入验证")

    wn_imported = mgr.import_from_inp(inp_path)
    inp_import_ok = wn_imported is not None
    print(f"  INP文件导入: {'PASS' if inp_import_ok else 'FAIL'}")

    # 验证导入后的管网基本属性统计节点总数
    n_j = sum(1 for _, n in wn_imported.nodes() if isinstance(n, wntr.network.Junction))
    n_r = sum(1 for _, n in wn_imported.nodes() if isinstance(n, wntr.network.Reservoir))
    n_p = sum(1 for _ in wn_imported.pipes())
    print(f"  导入后节点数: {n_j + n_r} (预期66)")
    print(f"  导入后管段数: {n_p} (预期68)")

    # 验证导入后可被WNTRSimulator求解
    wn_imported.options.hydraulic.demand_model = 'PDA'
    wn_imported.options.hydraulic.required_pressure = 30.0
    wn_imported.options.hydraulic.minimum_pressure = 5.0
    wn_imported.options.hydraulic.pressure_exponent = 0.5
    try:
        sim = wntr.sim.WNTRSimulator(wn_imported)
        results = sim.run_sim()
        inp_sim_ok = not results.node['pressure'].empty
        print(f"  导入后WNTRSimulator求解: {'PASS' if inp_sim_ok else 'FAIL'}")
    except Exception as e:
        inp_sim_ok = False
        print(f"  导入后WNTRSimulator求解: FAIL ({e})")

    # 重新构建扩展管网（因为import_from_inp替换了wn_extended）
    mgr.load_original_hanoi()
    mgr.build_extended_network()

    # ========== 3. Pickle序列化保存/加载验证 ==========
    print("\n[3] Pickle序列化保存/加载验证")

    pickle_path = os.path.join(tempfile.gettempdir(), 'hanoi_test_pickle.pickle')
    mgr.save_model(pickle_path)
    pickle_save_ok = os.path.exists(pickle_path)
    print(f"  Pickle保存: {'PASS' if pickle_save_ok else 'FAIL'}")

    wn_loaded = mgr.load_model(pickle_path)
    pickle_load_ok = wn_loaded is not None
    print(f"  Pickle加载: {'PASS' if pickle_load_ok else 'FAIL'}")

    # 验证加载后的管网属性
    n_j2 = sum(1 for _, n in wn_loaded.nodes() if isinstance(n, wntr.network.Junction))
    n_p2 = sum(1 for _ in wn_loaded.pipes())
    pickle_attr_ok = (n_j2 == 65) and (n_p2 == 68)
    print(f"  加载后节点数={n_j2}, 管段数={n_p2}: {'PASS' if pickle_attr_ok else 'FAIL'}")

    # 验证加载后可被WNTRSimulator求解
    try:
        sim2 = wntr.sim.WNTRSimulator(wn_loaded)
        results2 = sim2.run_sim()
        pickle_sim_ok = not results2.node['pressure'].empty
        print(f"  加载后WNTRSimulator求解: {'PASS' if pickle_sim_ok else 'FAIL'}")
    except Exception as e:
        pickle_sim_ok = False
        print(f"  加载后WNTRSimulator求解: FAIL ({e})")

    # 验证加载后参数收集正确
    params_ok = len(mgr.original_node_names) == 31 and len(mgr.leak_node_names) == 34
    print(f"  加载后参数收集: 原生节点={len(mgr.original_node_names)}, 泄漏节点={len(mgr.leak_node_names)}: {'PASS' if params_ok else 'FAIL'}")

    # ========== 4. 拓扑校验功能 - 正常模型 ==========
    print("\n[4] 拓扑校验功能 - 正常模型")

    # 调用管理器validate_topology()方法检查
    validation = mgr.validate_topology()
    normal_no_errors = len(validation['errors']) == 0
    print(f"  正常模型校验: errors={len(validation['errors'])}, warnings={len(validation['warnings'])}")
    if validation['errors']:
        for e in validation['errors']:
            print(f"    ERROR: {e}")
    if validation['warnings']:
        for w in validation['warnings']:
            print(f"    WARNING: {w}")
    print(f"  正常模型无错误: {'PASS' if normal_no_errors else 'FAIL'}")

    # ========== 5. 拓扑校验功能 - 无水源管网 ==========
    print("\n[5] 拓扑校验功能 - 无水源管网")

    # 手动创建一个中有两个节点、一根管道，没有添加任何Reservoir的管道模型
    wn_no_reservoir = wntr.network.WaterNetworkModel()
    wn_no_reservoir.add_junction('J1', base_demand=0.01, elevation=0.0)
    wn_no_reservoir.add_junction('J2', base_demand=0.01, elevation=0.0)
    wn_no_reservoir.add_pipe('P1', 'J1', 'J2', length=100, diameter=0.3, roughness=130)

    mgr_test = HanoiNetworkManager(config)
    mgr_test.wn_extended = wn_no_reservoir

    # 手动调用（正常情况下由build_extend_network调用）收集节点、管道参数供校验逻辑使用
    mgr_test._collect_extended_params()
    # 无水源 拓扑校验
    val_no_res = mgr_test.validate_topology()
    no_res_detected = any('无水源' in e for e in val_no_res['errors'])
    print(f"  无水源检测: {'PASS' if no_res_detected else 'FAIL'}")
    if no_res_detected:
        for e in val_no_res['errors']:
            if '无水源' in e:
                print(f"    检测到: {e}")

    # ========== 6. 拓扑校验功能 - 孤立节点 ==========
    print("\n[6] 拓扑校验功能 - 孤立节点")

    # 深拷贝正常扩展的管网，然后添加一个没有任何管道的节点
    wn_isolated = copy.deepcopy(mgr.wn_extended)
    wn_isolated.add_junction('Isolated_Node', base_demand=0.01, elevation=0.0)

    # 新建管理器对象，赋值为含孤立节点的模型
    mgr_test2 = HanoiNetworkManager(config)
    mgr_test2.wn_extended = wn_isolated
    mgr_test2._collect_extended_params()
    val_isolated = mgr_test2.validate_topology()
    isolated_detected = any(
        '孤立节点' in e and 'Isolated_Node' in e
        for e in val_isolated['errors']
    )
    print(f"  孤立节点检测: {'PASS' if isolated_detected else 'FAIL'}")
    if isolated_detected:
        for e in val_isolated['errors']:
            if 'Isolated_Node' in e:
                print(f"    检测到: {e}")

    # ========== 7. 拓扑校验功能 - 管径为0 ==========
    print("\n[7] 拓扑校验功能 - 管径为0")

    # WNTR不允许设置管径为0，因此直接构造一个手动修改的模型
    # 通过修改内部属性绕过WNTR的参数检查
    wn_zero_d = copy.deepcopy(mgr.wn_extended)

    # 选择一根真实存在的管做“破坏性测试”
    first_pipe_name = list(wn_zero_d.pipe_name_list)[0]
    first_pipe = wn_zero_d.get_link(first_pipe_name)
    first_pipe._diameter = 0.0  # 绕过WNTR参数检查

    mgr_test3 = HanoiNetworkManager(config)
    mgr_test3.wn_extended = wn_zero_d
    mgr_test3._collect_extended_params()
    val_zero_d = mgr_test3.validate_topology()
    zero_d_detected = any(
        '管径为0' in e or '管径为0或负值' in e
        for e in val_zero_d['errors']
    )
    print(f"  管径为0检测: {'PASS' if zero_d_detected else 'FAIL'}")
    if zero_d_detected:
        for e in val_zero_d['errors']:
            if '管径' in e:
                print(f"    检测到: {e}")

    # ========== 8. 拓扑校验功能 - 长度为0 ==========
    print("\n[8] 拓扑校验功能 - 长度为0")

    wn_zero_l = copy.deepcopy(mgr.wn_extended)
    first_pipe2 = wn_zero_l.get_link(first_pipe_name)
    first_pipe2._length = 0.0  # 绕过WNTR参数检查

    mgr_test4 = HanoiNetworkManager(config)
    mgr_test4.wn_extended = wn_zero_l
    mgr_test4._collect_extended_params()
    val_zero_l = mgr_test4.validate_topology()
    zero_l_detected = any('长度为0' in e or '长度为0或负值' in e for e in val_zero_l['errors'])
    print(f"  长度为0检测: {'PASS' if zero_l_detected else 'FAIL'}")
    if zero_l_detected:
        for e in val_zero_l['errors']:
            if '长度' in e:
                print(f"    检测到: {e}")

    # ========== 9. 拓扑校验功能 - 管段总长度不符 ==========
    print("\n[9] 拓扑校验功能 - 管段总长度不符")

    wn_bad_length = copy.deepcopy(mgr.wn_extended)
    left_pipe = wn_bad_length.get_link('1_left')
    left_pipe._length = left_pipe._length + 100.0  # 故意增加长度

    mgr_test5 = HanoiNetworkManager(config)
    mgr_test5.wn_extended = wn_bad_length

    # 手动设置original_pipe_params，模拟长度不一致的场景
    mgr_test5._collect_extended_params()

    # 手动还原“真实原始长度”
    mgr_test5.original_pipe_params['1'] = mgr.original_pipe_params['1'].copy()
    val_bad_length = mgr_test5.validate_topology()
    bad_length_detected = any(
        '总长度' in e and '不符' in e
        for e in val_bad_length['errors']
    )
    print(f"  总长度不符检测: {'PASS' if bad_length_detected else 'FAIL'}")
    if bad_length_detected:
        for e in val_bad_length['errors']:
            if '总长度' in e:
                print(f"    检测到: {e}")

    # ========== 10. 拓扑校验功能 - base_demand非0 ==========
    print("\n[10] 拓扑校验功能 - 候选泄漏节点base_demand非0")

    wn_bad_demand = copy.deepcopy(mgr.wn_extended)
    # 管道1的候选泄漏节点 人为构造的节点，不是原始管网节点
    leak_node = wn_bad_demand.get_node('Leak_1')
    leak_node.demand_timeseries_list[0].base_value = 0.005

    mgr_test6 = HanoiNetworkManager(config)
    mgr_test6.wn_extended = wn_bad_demand
    mgr_test6._collect_extended_params()
    val_bad_demand = mgr_test6.validate_topology()
    bad_demand_detected = any(
        'base_demand' in e and '不为0' in e
        for e in val_bad_demand['errors']
    )
    print(f"  base_demand非0检测: {'PASS' if bad_demand_detected else 'FAIL'}")
    if bad_demand_detected:
        for e in val_bad_demand['errors']:
            if 'base_demand' in e:
                print(f"    检测到: {e}")

    # ========== 汇总 ==========
    all_pass = (
        inp_export_ok and inp_import_ok and inp_sim_ok and
        pickle_save_ok and pickle_load_ok and pickle_attr_ok and pickle_sim_ok and params_ok and
        normal_no_errors and no_res_detected and isolated_detected and
        zero_d_detected and zero_l_detected and bad_length_detected and bad_demand_detected
    )

    print(f"\n{'='*60}")
    print(f"总体结果: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
