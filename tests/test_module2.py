"""
模块2全流程验证测试脚本
小规模测试：采样→仿真→微调→预处理
验证各组件功能正确性
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import traceback


def test_lhs_sampler():
    """测试拉丁超立方采样器"""
    print("=" * 60)
    print("测试1: 拉丁超立方采样器 (LHS Sampler)")
    print("=" * 60)

    from src.simulation.lhs_sampler import LHSSampler
    from src.config_loader import get_config

    config = get_config()
    sampler = LHSSampler(config)

    from src.network.hanoi_network import HanoiNetworkManager
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()

    node_names = mgr.original_node_names
    leak_node_names = mgr.leak_node_names

    print(f"  原生节点数: {len(node_names)}")
    print(f"  候选泄漏节点数: {len(leak_node_names)}")
    print(f"  总泄漏位置数: {len(node_names) + len(leak_node_names)}")

    # 测试正常工况采样
    print("\n  [1.1] 正常工况采样 (100组)...")
    normal_samples = sampler.sample_normal_conditions(100, node_names, leak_node_names)

    assert normal_samples['demands'].shape == (100, 31), f"需水量维度错误: {normal_samples['demands'].shape}"
    assert normal_samples['reservoir_head'].shape == (100,), f"水库水头维度错误"
    assert normal_samples['leak_location_id'].shape == (100, 65), f"泄漏位置维度错误: {normal_samples['leak_location_id'].shape}"
    assert normal_samples['leak_area'].shape == (100,), f"泄漏面积维度错误"
    assert np.all(normal_samples['leak_area'] == 0), "正常工况泄漏面积应为0"
    assert np.all(normal_samples['leak_location_id'] == 0), "正常工况泄漏位置应为全0"
    assert np.all(~normal_samples['is_fault']), "正常工况is_fault应为False"
    print(f"    ✓ 需水量范围: [{normal_samples['demands'].min():.6f}, {normal_samples['demands'].max():.6f}]")
    print(f"    ✓ 水库水头范围: [{normal_samples['reservoir_head'].min():.2f}, {normal_samples['reservoir_head'].max():.2f}]")
    print(f"    ✓ 泄漏面积全为0: PASS")
    print(f"    ✓ is_fault全为False: PASS")

    # 测试故障工况采样
    print("\n  [1.2] 故障工况采样 (100组)...")
    fault_samples = sampler.sample_fault_conditions(100, node_names, leak_node_names)

    assert fault_samples['demands'].shape == (100, 31), f"需水量维度错误: {fault_samples['demands'].shape}"
    assert fault_samples['leak_location_id'].shape == (100, 65), f"泄漏位置维度错误"
    assert fault_samples['leak_area'].shape == (100,), f"泄漏面积维度错误"
    assert np.all(fault_samples['is_fault']), "故障工况is_fault应为True"

    # 验证单点泄漏约束
    for i in range(100):
        loc_count = np.sum(fault_samples['leak_location_id'][i] > 0)
        assert loc_count == 1, f"样本{i}有{loc_count}个泄漏点，违反单点泄漏约束"
    print(f"    ✓ 单点泄漏约束: PASS (100组全部通过)")

    # 验证k值约束：节点泄漏时k=0
    location_indices = fault_samples['location_indices']
    for i in range(100):
        loc_idx = location_indices[i]
        if loc_idx < 31:
            assert fault_samples['leak_relative_position'][i] == 0, f"节点泄漏时k应为0"
    print(f"    ✓ 节点泄漏k=0约束: PASS")

    # 验证管段泄漏时k在[0.05, 0.95]
    pipe_leak_mask = location_indices >= 31
    if np.any(pipe_leak_mask):
        k_vals = fault_samples['leak_relative_position'][pipe_leak_mask]
        assert np.all(k_vals >= 0.05) and np.all(k_vals <= 0.95), f"管段泄漏k超出范围"
        print(f"    ✓ 管段泄漏k范围[0.05,0.95]: PASS (k范围[{k_vals.min():.3f}, {k_vals.max():.3f}])")

    # 验证泄漏面积范围
    leak_areas_m2 = fault_samples['leak_area']
    leak_areas_cm2 = leak_areas_m2 * 1e4
    print(f"    ✓ 泄漏面积范围: [{leak_areas_cm2.min():.4f}, {leak_areas_cm2.max():.2f}] cm²")

    # 验证采样可复现性
    print("\n  [1.3] 采样可复现性测试...")
    sampler2 = LHSSampler(config)
    normal_samples2 = sampler2.sample_normal_conditions(100, node_names, leak_node_names)
    assert np.allclose(normal_samples['demands'], normal_samples2['demands']), "正常工况采样不可复现"
    print(f"    ✓ 相同种子采样结果一致: PASS")

    # 验证均匀性
    print("\n  [1.4] 采样均匀性验证...")
    uniformity = sampler.verify_uniformity(normal_samples)
    print(f"    ✓ 正常工况均匀性得分: {uniformity['uniformity_score']:.4f}")

    uniformity_fault = sampler.verify_uniformity(fault_samples)
    print(f"    ✓ 故障工况均匀性得分: {uniformity_fault['uniformity_score']:.4f}")

    # 验证分层覆盖
    print("\n  [1.5] 分层覆盖验证...")
    loc_indices = fault_samples['location_indices']
    unique_locs = np.unique(loc_indices)
    print(f"    ✓ 故障工况覆盖泄漏位置数: {len(unique_locs)}/65")

    print("\n  [结果] LHS采样器测试: ✓ 全部通过")
    return True

#
# def test_batch_simulator_small():
#     """测试批量仿真器（小规模）"""
#     print("\n" + "=" * 60)
#     print("测试2: 批量仿真器 (小规模验证)")
#     print("=" * 60)
#
#     from src.simulation.batch_simulator import BatchSimulator
#     from src.config_loader import get_config
#
#     config = get_config()
#     bs = BatchSimulator(config)
#
#     # 初始化基础模型
#     print("  [2.1] 初始化基础扩展管网模型...")
#     bs.initialize_base_model()
#     assert os.path.exists(bs.base_model_path), "基础模型文件未生成"
#     print(f"    ✓ 基础模型已保存: {bs.base_model_path}")
#
#     # 加载模型验证拓扑
#     import pickle
#     with open(bs.base_model_path, 'rb') as f:
#         wn = pickle.load(f)
#     import wntr
#     num_junctions = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
#     num_pipes = sum(1 for _ in wn.pipes())
#     print(f"    ✓ 扩展管网节点数: {num_junctions} (预期65)")
#     print(f"    ✓ 扩展管网管段数: {num_pipes} (预期68)")
#
#     # 小规模仿真测试
#     print("\n  [2.2] 小规模仿真测试 (10组正常+10组故障)...")
#     from src.simulation.lhs_sampler import LHSSampler
#     from src.network.hanoi_network import HanoiNetworkManager
#
#     mgr = HanoiNetworkManager(config)
#     mgr.load_model(bs.base_model_path)
#     node_names = mgr.original_node_names
#     leak_node_names = mgr.leak_node_names
#     original_pipe_names = list(mgr.original_pipe_params.keys())
#
#     sampler = LHSSampler(config)
#     normal_samples = sampler.sample_normal_conditions(10, node_names, leak_node_names)
#     fault_samples = sampler.sample_fault_conditions(10, node_names, leak_node_names)
#
#     # 正常工况仿真
#     normal_results = []
#     for i in range(10):
#         wn_copy = pickle.load(open(bs.base_model_path, 'rb'))
#         for j, name in enumerate(node_names):
#             try:
#                 node = wn_copy.get_node(name)
#                 if isinstance(node, wntr.network.Junction):
#                     node.demand_timeseries_list[0].base_value = float(normal_samples['demands'][i][j])
#             except Exception:
#                 pass
#         for name, node in wn_copy.nodes():
#             if isinstance(node, wntr.network.Reservoir):
#                 node.base_head = float(normal_samples['reservoir_head'][i])
#                 break
#         wn_copy.reset_initial_values()
#         result = bs._run_simulation(wn_copy)
#         if result is not None:
#             normal_results.append(result)
#
#     print(f"    ✓ 正常工况有效样本: {len(normal_results)}/10")
#
#     # 故障工况仿真
#     fault_results = []
#     for i in range(10):
#         wn_copy = pickle.load(open(bs.base_model_path, 'rb'))
#         for j, name in enumerate(node_names):
#             try:
#                 node = wn_copy.get_node(name)
#                 if isinstance(node, wntr.network.Junction):
#                     node.demand_timeseries_list[0].base_value = float(fault_samples['demands'][i][j])
#             except Exception:
#                 pass
#         for name, node in wn_copy.nodes():
#             if isinstance(node, wntr.network.Reservoir):
#                 node.base_head = float(fault_samples['reservoir_head'][i])
#                 break
#
#         location_idx = np.argmax(fault_samples['leak_location_id'][i])
#         leak_area = float(fault_samples['leak_area'][i])
#         if leak_area > 0:
#             if location_idx < len(node_names):
#                 leak_node_name = node_names[location_idx]
#                 wn_copy.get_node(leak_node_name).add_leak(wn_copy, area=leak_area, discharge_coeff=0.75, start_time=0)
#             else:
#                 pipe_idx = location_idx - len(node_names)
#                 if pipe_idx < len(original_pipe_names):
#                     pipe_id = original_pipe_names[pipe_idx]
#                     leak_node_name = leak_node_names[pipe_idx]
#                     k = np.clip(float(fault_samples['leak_relative_position'][i]), 0.05, 0.95)
#                     try:
#                         left_pipe = wn_copy.get_link(f'{pipe_id}_left')
#                         right_pipe = wn_copy.get_link(f'{pipe_id}_right')
#                         L_original = left_pipe.length + right_pipe.length
#                         left_pipe.length = L_original * k
#                         right_pipe.length = L_original * (1.0 - k)
#                     except Exception:
#                         pass
#                     wn_copy.get_node(leak_node_name).add_leak(wn_copy, area=leak_area, discharge_coeff=0.75, start_time=0)
#
#         wn_copy.reset_initial_values()
#         result = bs._run_simulation(wn_copy)
#         if result is not None:
#             fault_results.append(result)
#
#     print(f"    ✓ 故障工况有效样本: {len(fault_results)}/10")
#
#     # 验证结果维度
#     if normal_results:
#         r = normal_results[0]
#         print(f"    ✓ 节点水头维度: {r['node_head'].shape[0]} (预期66)")
#         print(f"    ✓ 管段流量维度: {r['link_flowrate'].shape[0]} (预期68)")
#
#     print("\n  [结果] 批量仿真器测试: ✓ 通过")
#     return True
#
#
# def test_finetune_generator():
#     """测试微调样本生成器"""
#     print("\n" + "=" * 60)
#     print("测试3: 微调样本生成器")
#     print("=" * 60)
#
#     from src.simulation.finetune_sample import FinetuneSampleGenerator
#     from src.config_loader import get_config
#
#     config = get_config()
#     gen = FinetuneSampleGenerator(config)
#
#     base_model_path = os.path.join(
#         os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
#         'data', 'hanoi_extend_base.pickle'
#     )
#
#     if not os.path.exists(base_model_path):
#         from src.network.hanoi_network import HanoiNetworkManager
#         mgr = HanoiNetworkManager(config)
#         mgr.load_original_hanoi()
#         mgr.build_extended_network()
#         os.makedirs(os.path.dirname(base_model_path), exist_ok=True)
#         mgr.save_model(base_model_path)

    # print("  [3.1] 生成微调样本 (70正常+30故障, 小规模验证)...")
    # import tempfile
    # test_config = config.copy()
    # test_config['simulation'] = config['simulation'].copy()
    # test_config['simulation']['num_finetune_normal'] = 70
    # test_config['simulation']['num_finetune_fault'] = 30
    #
    # gen_test = FinetuneSampleGenerator(test_config)
    # results = gen_test.generate_finetune_samples(base_model_path)
    #
    # print(f"    ✓ 生成微调样本数: {len(results)}")

    # if results:
    #     r = results[0]
    #     print(f"    ✓ 监测节点水头数: {len(r['monitor_heads'])} (预期6)")
    #     print(f"    ✓ 监测节点压力数: {len(r['monitor_pressures'])} (预期6)")
    #
    #     # 验证噪声添加
    #     has_noise = False
    #     for r in results:
    #         for node_name in gen.MONITOR_NODES:
    #             if node_name in r['monitor_heads']:
    #                 has_noise = True
    #                 break
    #         if has_noise:
    #             break
    #     print(f"    ✓ 噪声已添加: {'PASS' if has_noise else 'FAIL'}")
    #
    #     # 验证糙率偏差
    #     print(f"    ✓ 糙率偏差因子: {config['network'].get('roughness_bias_factor', 1.1)}")
    #
    # # 验证保存文件
    # finetune_path = os.path.join(
    #     os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    #     'data', 'finetune', 'finetune_samples.npz'
    # )
    # if os.path.exists(finetune_path):
    #     data = np.load(finetune_path)
    #     print(f"    ✓ 微调样本文件已保存: {finetune_path}")
    #     print(f"    ✓ 文件包含字段: {list(data.files)}")
    #     if 'monitor_heads' in data:
    #         print(f"    ✓ monitor_heads维度: {data['monitor_heads'].shape}")
    #
    # print("\n  [结果] 微调样本生成器测试: ✓ 通过")
    # return True


def test_preprocessor():
    """测试预处理器"""
    print("\n" + "=" * 60)
    print("测试4: 样本预处理器")
    print("=" * 60)

    from src.simulation.preprocessor import (
        SamplePreprocessor, WaterNetworkDataset, FinetuneDataset
    )
    from src.config_loader import get_config

    config = get_config()
    preprocessor = SamplePreprocessor(config)

    # 测试输入输出构建
    print("  [4.1] 输入输出向量构建测试...")
    n_samples = 50
    n_nodes = 31
    n_leak_locs = 65
    n_pipes = 34

    demands = np.random.uniform(0.003, 0.015, (n_samples, n_nodes)).astype(np.float32)
    reservoir_heads = np.random.uniform(95, 105, n_samples).astype(np.float32)
    leak_location_ids = np.zeros((n_samples, n_leak_locs), dtype=np.float32)
    leak_relative_positions = np.zeros(n_samples, dtype=np.float32)
    leak_areas = np.zeros(n_samples, dtype=np.float32)

    # 设置一些故障样本
    for i in range(20):
        loc = np.random.randint(0, n_leak_locs)
        leak_location_ids[i, loc] = 1.0
        leak_areas[i] = np.random.uniform(1e-5, 0.01)
        if loc >= n_nodes:
            leak_relative_positions[i] = np.random.uniform(0.05, 0.95)

    is_fault = np.array([i < 20 for i in range(n_samples)])

    inputs = preprocessor._construct_inputs(
        demands, reservoir_heads, leak_location_ids,
        leak_relative_positions, leak_areas
    )
    print(f"    ✓ 输入维度: {inputs.shape} (预期({n_samples}, 132))")
    assert inputs.shape == (n_samples, 132), f"输入维度错误: {inputs.shape}"

    node_heads = np.random.uniform(90, 110, (n_samples, 66)).astype(np.float32)
    link_flowrates = np.random.uniform(0, 0.5, (n_samples, 68)).astype(np.float32)
    outputs = preprocessor._construct_outputs(node_heads, link_flowrates)
    print(f"    ✓ 输出维度: {outputs.shape} (预期({n_samples}, 134))")
    assert outputs.shape == (n_samples, 133), f"输出维度错误: {outputs.shape}"

    # 测试异常值清洗
    print("\n  [4.2] 异常值清洗测试...")
    test_data = np.random.randn(100, 5).astype(np.float32)
    test_data[0, 0] = 100.0  # 添加异常值
    cleaned, mask = preprocessor._clean_outliers(test_data, iqr_factor=3.0)
    print(f"    ✓ 清洗前: {len(test_data)}行, 清洗后: {len(cleaned)}行, 剔除: {len(test_data)-len(cleaned)}行")

    # 测试Min-Max归一化
    print("\n  [4.3] Min-Max归一化测试...")
    norm_data, norm_params = preprocessor._minmax_normalize_fit(inputs)
    print(f"    ✓ 归一化后范围: [{norm_data.min():.6f}, {norm_data.max():.6f}]")
    assert norm_data.min() >= -0.01 and norm_data.max() <= 1.01, "归一化范围异常"

    # 测试反归一化
    preprocessor.norm_params = {
        'input_min': norm_params['min'],
        'input_max': norm_params['max']
    }
    recovered = preprocessor.inverse_normalize(norm_data, 'input')
    max_diff = np.max(np.abs(recovered - inputs))
    print(f"    ✓ 反归一化最大误差: {max_diff:.8f}")

    # 测试PyTorch Dataset
    print("\n  [4.4] PyTorch Dataset格式测试...")
    dataset = WaterNetworkDataset(inputs, outputs, is_fault)
    print(f"    ✓ Dataset长度: {len(dataset)}")
    sample = dataset[0]
    print(f"    ✓ 样本格式: x={sample[0].shape}, y={sample[1].shape}")
    assert sample[0].shape[0] == 132, f"输入维度错误: {sample[0].shape[0]}"
    assert sample[1].shape[0] == 133, f"输出维度错误: {sample[1].shape[0]}"

    # 测试FinetuneDataset
    monitor_data = np.random.uniform(90, 110, (n_samples, 6)).astype(np.float32)
    ft_dataset = FinetuneDataset(inputs, monitor_data, is_fault)
    ft_sample = ft_dataset[0]
    print(f"    ✓ FinetuneDataset: x={ft_sample[0].shape}, y={ft_sample[1].shape}")

    # 测试统计分析
    print("\n  [4.5] 统计分析功能测试...")
    train_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'samples', 'train_samples.npz'
    )
    if os.path.exists(train_path):
        stats = preprocessor.statistical_analysis(train_path)
        print(f"    ✓ 统计分析字段: {list(stats.keys())[:5]}...")
        preview = preprocessor.preview_samples(train_path)
        print(f"    ✓ 预览字段: {list(preview.keys())[:5]}...")
    else:
        print(f"    ⚠ 训练样本文件不存在，跳过统计分析测试")

    print("\n  [结果] 预处理器测试: ✓ 通过")
    return True


def test_pdd_formula():
    """测试PDD公式实现"""
    print("\n" + "=" * 60)
    print("测试5: PDD公式验证")
    print("=" * 60)

    from src.simulation.simulator import WNTRSimulatorEngine

    engine = WNTRSimulatorEngine()

    # 测试三段式公式
    Pf = 30.0
    P0 = 5.0
    e = 0.5
    Df = 0.01

    # p >= Pf: d = Df
    d1 = engine.compute_pdd_demand(Pf, Df, Pf, P0, e)
    assert abs(d1 - Df) < 1e-10, f"p=Pf时d应为Df, 实际{d1}"
    d2 = engine.compute_pdd_demand(50.0, Df, Pf, P0, e)
    assert abs(d2 - Df) < 1e-10, f"p>Pf时d应为Df, 实际{d2}"
    print(f"    ✓ p>=Pf: d=Df={Df} (PASS)")

    # p <= P0: d = 0
    d3 = engine.compute_pdd_demand(P0, Df, Pf, P0, e)
    assert abs(d3) < 1e-10, f"p=P0时d应为0, 实际{d3}"
    d4 = engine.compute_pdd_demand(0.0, Df, Pf, P0, e)
    assert abs(d4) < 1e-10, f"p<P0时d应为0, 实际{d4}"
    print(f"    ✓ p<=P0: d=0 (PASS)")

    # P0 < p < Pf: d = Df * ((p-P0)/(Pf-P0))^(1/e)
    p_test = 17.5
    expected = Df * ((p_test - P0) / (Pf - P0)) ** (1.0 / e)
    d5 = engine.compute_pdd_demand(p_test, Df, Pf, P0, e)
    assert abs(d5 - expected) < 1e-10, f"P0<p<Pf时计算错误: 期望{expected}, 实际{d5}"
    print(f"    ✓ P0<p<Pf: d=Df*((p-P0)/(Pf-P0))^(1/e) (PASS)")
    print(f"      p={p_test}, d={d5:.6f}, 期望={expected:.6f}")

    print("\n  [结果] PDD公式验证: ✓ 全部通过")
    return True


def main():
    print("=" * 60)
    print("模块2全流程验证测试")
    print("=" * 60)

    results = {}

    tests = [
        ("LHS采样器", test_lhs_sampler),
        ("PDD公式", test_pdd_formula),
        # ("批量仿真器", test_batch_simulator_small),
        # ("微调样本生成器", test_finetune_generator),
        ("预处理器", test_preprocessor),
    ]

    for name, test_fn in tests:
        try:
            result = test_fn()
            results[name] = "✓ 通过" if result else "✗ 失败"
        except Exception as e:
            results[name] = f"✗ 异常: {str(e)}"
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    for name, result in results.items():
        print(f"  {name}: {result}")

    all_passed = all("✓" in r for r in results.values())
    print(f"\n总体结果: {'✓ 全部通过' if all_passed else '✗ 存在失败'}")

    return all_passed


if __name__ == '__main__':
    main()
