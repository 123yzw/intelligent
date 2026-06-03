"""
Hanoi CAE+PINN 供水管网数字孪生系统 V3.0
主入口程序 - 全流程联调
实现「仿真-训练-推理-定位-可视化」全流程技术闭环
"""
import os
import sys
import argparse
import numpy as np
import wntr

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.config_loader import load_config
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.simulator import WNTRSimulatorEngine
from src.simulation.lhs_sampler import LHSSampler
from src.simulation.batch_simulator import BatchSimulator
from src.simulation.finetune_sample import FinetuneSampleGenerator
from tests.delivery import run_module3_delivery


def step1_network_modeling(config):
    """里程碑1：管网建模与仿真引擎开发"""
    print("=" * 60)
    print("步骤1：管网建模与仿真引擎")
    print("=" * 60)

    mgr = HanoiNetworkManager(config)
    wn_original = mgr.load_original_hanoi()
    num_junctions = sum(1 for _, n in wn_original.nodes() if isinstance(n, wntr.network.Junction))
    num_reservoirs = sum(1 for _, n in wn_original.nodes() if isinstance(n, wntr.network.Reservoir))
    num_pipes = sum(1 for _ in wn_original.pipes())
    print(f"原生Hanoi管网加载完成: {num_reservoirs}个水库 + {num_junctions}个需求节点 + {num_pipes}条管段")

    wn_extended = mgr.build_extended_network()
    ext_junctions = sum(1 for _, n in wn_extended.nodes() if isinstance(n, wntr.network.Junction))
    ext_reservoirs = sum(1 for _, n in wn_extended.nodes() if isinstance(n, wntr.network.Reservoir))
    ext_pipes = sum(1 for _ in wn_extended.pipes())
    print(f"扩展固定拓扑管网构建完成: {ext_reservoirs}个水库 + {ext_junctions}个节点(含{len(mgr.leak_node_names)}个Leak) + {ext_pipes}条管段")

    validation = mgr.validate_topology()
    print(f"拓扑校验: 错误={len(validation['errors'])}, 警告={len(validation['warnings'])}")
    for err in validation['errors']:
        print(f"  错误: {err}")
    for warn in validation['warnings']:
        print(f"  警告: {warn}")

    print("\n--- 水力一致性验证(验收: 偏差≤0.01%) ---")
    hydraulic_result = mgr.verify_hydraulic_consistency()
    if hydraulic_result.get('passed', False):
        print(f"  ✓ 水力一致性验证通过!")
        for r in hydraulic_result.get('results_by_k', []):
            print(f"  k={r['k']:.2f}: 最大压力偏差={r.get('max_pressure_diff_pct', 0):.6f}%, "
                  f"最大流量偏差={r.get('max_flow_diff_pct', 0):.6f}%")
    else:
        print(f"  ✗ 水力一致性验证失败!")
        if 'error' in hydraulic_result:
            print(f"  错误: {hydraulic_result['error']}")
        for r in hydraulic_result.get('results_by_k', []):
            if not r.get('passed', False):
                print(f"  k={r.get('k', '?')}: {r.get('error', '偏差超标')}")

    base_model_path = os.path.join(PROJECT_ROOT, 'data', 'hanoi_extend_base.pickle')
    os.makedirs(os.path.dirname(base_model_path), exist_ok=True)
    mgr.save_model(base_model_path)
    print(f"\n基础模型已保存: {base_model_path}")

    inp_path = os.path.join(PROJECT_ROOT, 'data', 'hanoi_extended.inp')
    mgr.export_to_inp(inp_path)
    print(f"INP文件已导出: {inp_path}")

    simulator = WNTRSimulatorEngine(config)
    result = simulator.run_steady_state(wn_extended)
    if result is not None:
        print(f"\n稳态仿真验证通过: 平均压力={result['node_pressure'].mean():.2f}m")
    else:
        print("\n稳态仿真验证失败")

    print("\n--- 仿真引擎精度验证(验收: 偏差≤0.1%) ---")
    accuracy_result = simulator.verify_simulation_accuracy(wn_extended)
    if accuracy_result.get('passed', False):
        print(f"  ✓ 仿真精度验证通过!")
        print(f"  H-W水头损失最大偏差: {accuracy_result.get('max_hw_headloss_diff_pct', 0):.6f}%")
        print(f"  泄漏流量最大偏差: {accuracy_result.get('max_leak_flow_diff_pct', 0):.6f}%")
    else:
        print(f"  ✗ 仿真精度验证失败!")
        if 'error' in accuracy_result:
            print(f"  错误: {accuracy_result['error']}")

    info = mgr.get_network_info()
    print(f"\n管网信息: {info['num_junctions']}个交汇点, {info['num_pipes']}条管段")

    return mgr, base_model_path


def step2_sample_generation(config, base_model_path, num_samples=1000):
    """里程碑2：拉丁超立方采样与全样本库生成"""
    print("\n" + "=" * 60)
    print("步骤2：拉丁超立方采样与样本库生成")
    print("=" * 60)

    batch_sim = BatchSimulator(config)
    mgr = batch_sim.initialize_base_model()

    batch_sim.initialize_base_model()

    with open(batch_sim.base_model_path, 'rb') as f:
        import pickle
        base_wn = pickle.load(f)

    node_names = batch_sim.network_mgr.original_node_names
    leak_node_names = batch_sim.network_mgr.leak_node_names

    sampler = LHSSampler(config)

    num_normal = min(700, int(num_samples * 0.7))
    num_fault = min(300, int(num_samples * 0.3))

    print(f"采样正常工况: {num_normal}组")
    normal_samples = sampler.sample_normal_conditions(num_normal, node_names, leak_node_names)
    print(f"采样故障工况: {num_fault}组")
    fault_samples = sampler.sample_fault_conditions(num_fault, node_names, leak_node_names)

    print("开始批量仿真（正常工况）...")
    normal_results = batch_sim._batch_simulate_normal(base_wn, normal_samples, node_names)
    print(f"正常工况有效样本: {len(normal_results)}组")

    original_pipe_names = list(batch_sim.network_mgr.original_pipe_params.keys())
    print("开始批量仿真（故障工况）...")
    fault_results = batch_sim._batch_simulate_fault(
        base_wn, fault_samples, node_names, leak_node_names, original_pipe_names
    )
    print(f"故障工况有效样本: {len(fault_results)}组")

    all_results = normal_results + fault_results
    np.random.shuffle(all_results)

    n_test = max(1, int(len(all_results) * 0.1))
    test_results = all_results[:n_test]
    train_results = all_results[n_test:]

    batch_sim._save_samples(train_results, 'train')
    batch_sim._save_samples(test_results, 'test')
    print(f"训练集: {len(train_results)}组, 测试集: {len(test_results)}组")

    print("生成微调样本...")
    finetune_gen = FinetuneSampleGenerator(config)
    finetune_results = finetune_gen.generate_finetune_samples(base_model_path)
    print(f"微调样本: {len(finetune_results)}组")

    return train_results, test_results

def step3_pinn_training(config, quick_mode=False):
    """里程碑3：PINN模型构建与两阶段训练 + 交付物导出"""
    print("\n" + "=" * 60)
    print("步骤3：PINN模型构建与两阶段训练")
    print("=" * 60)

    result = run_module3_delivery(
        config=config,
        train_npz_path=os.path.join(PROJECT_ROOT, 'data', 'samples', 'train_samples.npz'),
        finetune_npz_path=os.path.join(PROJECT_ROOT, 'data', 'finetune', 'finetune_samples.npz'),
        quick_mode=quick_mode,
    )
    return result


# def step4_inference_verification(config):
#     """里程碑4：正向推理与反问题求解开发"""
#     print("\n" + "=" * 60)
#     print("步骤4：正向推理与精度验证")
#     print("=" * 60)
#
#     test_data_path = os.path.join(PROJECT_ROOT, 'data', 'samples', 'test_samples.npz')
#
#     if not os.path.exists(test_data_path):
#         print("测试数据集不存在，跳过验证步骤")
#         return
#
#     verifier = AccuracyVerifier(config)
#
#     if os.path.exists(os.path.join(PROJECT_ROOT, 'models', 'pretrain_best.pt')):
#         print("验证预训练模型...")
#         pretrain_report = verifier.verify_pretrain_model(test_data_path, 'pretrain_best')
#         print(f"预训练模型验证结果:")
#         print(f"  正常工况 - 水头MAPE: {pretrain_report['normal']['head_mape']:.2f}%, "
#               f"流量MAPE: {pretrain_report['normal']['flow_mape']:.2f}%")
#         print(f"  故障工况 - 水头MAPE: {pretrain_report['fault']['head_mape']:.2f}%, "
#               f"流量MAPE: {pretrain_report['fault']['flow_mape']:.2f}%")
#
#     if os.path.exists(os.path.join(PROJECT_ROOT, 'models', 'finetune_best.pt')):
#         print("验证微调模型...")
#         finetune_report = verifier.verify_finetune_model(test_data_path, 'finetune_best')
#         print(f"微调模型验证结果:")
#         print(f"  监测节点MAPE: {finetune_report['monitor_nodes']['mape']:.2f}%")
#         print(f"  非监测节点MAPE: {finetune_report['non_monitor_nodes']['mape']:.2f}%")
#         print(f"  管段流量MAPE: {finetune_report['flow']['mape']:.2f}%")
#
#
# def step5_inverse_problem(config):
#     """里程碑5：反问题求解验证"""
#     print("\n" + "=" * 60)
#     print("步骤5：反问题求解（漏损定位）验证")
#     print("=" * 60)
#
#     test_data_path = os.path.join(PROJECT_ROOT, 'data', 'samples', 'test_samples.npz')
#     if not os.path.exists(test_data_path):
#         print("测试数据集不存在，跳过反问题验证")
#         return
#
#     localizer = LeakLocalizer(config)
#
#     model_name = 'finetune_best'
#     if not os.path.exists(os.path.join(PROJECT_ROOT, 'models', f'{model_name}.pt')):
#         model_name = 'pretrain_best'
#     if not os.path.exists(os.path.join(PROJECT_ROOT, 'models', f'{model_name}.pt')):
#         print("模型权重不存在，跳过反问题验证")
#         return
#
#     print(f"执行批量漏损定位验证（使用{model_name}模型）...")
#     report = localizer.batch_verify(test_data_path, model_name)
#     print(f"漏损定位验证结果:")
#     print(f"  验证样本数: {report.get('num_verified', 0)}")
#     print(f"  位置级定位准确率: {report.get('location_accuracy', 0):.1f}%")
#     print(f"  管段泄漏位置平均误差: {report.get('mean_k_error', 0):.4f}")
#     print(f"  泄漏面积预测误差: {report.get('mean_area_error_pct', 0):.2f}%")
#     print(f"  平均反演耗时: {report.get('mean_inference_time_ms', 0):.1f}ms")
#
#
# def step6_visualization(config):
#     """里程碑6：启动三维可视化服务"""
#     print("\n" + "=" * 60)
#     print("步骤6：启动三维可视化服务")
#     print("=" * 60)
#
#     from src.module6_visualization.api_server import run_server
#     vis_config = config.get('visualization', {})
#     host = vis_config.get('host', '0.0.0.0')
#     port = vis_config.get('port', 5000)
#     print(f"可视化服务启动: http://{host}:{port}")
#     run_server(host=host, port=port, debug=False)


def run_quick_demo(config):
    """快速演示流程（小规模样本）"""
    print("=" * 60)
    print("Hanoi CAE+PINN 供水管网数字孪生系统 V3.0 - 快速演示")
    print("=" * 60)

    mgr, base_model_path = step1_network_modeling(config)

    train_results, test_results = step2_sample_generation(config, base_model_path, num_samples=200)

    # trainer = step3_pinn_training(config)
    #
    # step4_inference_verification(config)
    #
    # step5_inverse_problem(config)

    print("\n" + "=" * 60)
    print("快速演示完成！")
    print("运行 'python main.py --visualize' 启动可视化服务")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Hanoi CAE+PINN 供水管网数字孪生系统 V3.0')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--step', type=str, choices=['network', 'sample', 'train', 'verify', 'inverse', 'visualize', 'demo', 'all'],
                        default='demo', help='执行步骤')
    parser.add_argument('--num-samples', type=int, default=200, help='演示模式样本数量')
    parser.add_argument('--num-workers', type=int, default=1, help='并行仿真进程数')
    parser.add_argument('--visualize', action='store_true', help='启动可视化服务')
    parser.add_argument('--quick-train', action='store_true',
                        help='模块3训练使用快速验收模式（缩短轮次，仅验证流程）')

    args = parser.parse_args()

    config = load_config(args.config)

    if args.visualize or args.step == 'visualize':
        step6_visualization(config)
        return

    if args.step == 'network':
        step1_network_modeling(config)
    elif args.step == 'sample':
        mgr, base_model_path = step1_network_modeling(config)
        step2_sample_generation(config, base_model_path, args.num_samples)
    elif args.step == 'train':
        step3_pinn_training(config, quick_mode=args.quick_train)
    elif args.step == 'verify':
        step4_inference_verification(config)
    elif args.step == 'inverse':
        step5_inverse_problem(config)
    elif args.step == 'demo':
        run_quick_demo(config)
    elif args.step == 'all':
        mgr, base_model_path = step1_network_modeling(config)
        train_results, test_results = step2_sample_generation(config, base_model_path, args.num_samples)
        step3_pinn_training(config, quick_mode=args.quick_train)
        step4_inference_verification(config)
        step5_inverse_problem(config)
        print("\n全流程执行完成！")


if __name__ == '__main__':
    main()
