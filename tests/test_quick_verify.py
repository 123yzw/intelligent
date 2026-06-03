"""
快速功能验证测试（缩减epoch，验证流程正确性）
═══════════════════════════════════════════════════════════════
本脚本使用少量epoch快速验证训练流程的正确性，
完整验收测试请使用 test_full_training_acceptance.py
═══════════════════════════════════════════════════════════════
"""
import sys
import os
import time
import json
import numpy as np
import torch
import copy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import get_config
from src.pinn.pinn_model import PINNModel, build_hanoi_topology
from src.pinn.loss_function import PINNLossFunction
from src.pinn.trainer import PINNTrainer
from src.pinn.model_manager import ModelManager
from src.simulation.preprocessor import SamplePreprocessor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
TRAIN_NPZ = os.path.join(PROJECT_ROOT, 'data', 'samples', 'train_samples.npz')
TEST_NPZ = os.path.join(PROJECT_ROOT, 'data', 'samples', 'test_samples.npz')
FINETUNE_NPZ = os.path.join(PROJECT_ROOT, 'data', 'finetune', 'finetune_samples.npz')


def check_pass(condition, desc, detail=""):
    status = "✅ PASS" if condition else "❌ FAIL"
    msg = f"  {status} | {desc}"
    if detail:
        msg += f" ({detail})"
    print(msg)
    return condition


def quick_verify():
    """快速功能验证（5 epoch预训练 + 5 epoch微调）"""
    total_start = time.time()
    all_pass = True

    print("╔" + "═" * 68 + "╗")
    print("║  PINN快速功能验证测试（缩减epoch）                                ║")
    print("╚" + "═" * 68 + "╝")

    # ═══════════════════════════════════════════════════════════
    # 1. 模型架构验证
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  1. 模型架构验证")
    print(f"{'='*70}")

    config = get_config()
    model = PINNModel(config)
    dummy = torch.randn(4, 132)
    with torch.no_grad():
        out = model(dummy)
    all_pass &= check_pass(out.shape == (4, 133), "前向传播(4,132)→(4,133)")
    all_pass &= check_pass(config['pinn']['input_dim'] == 132, "input_dim=132")
    all_pass &= check_pass(config['pinn']['output_dim'] == 133, "output_dim=133")
    all_pass &= check_pass(config['pinn']['hidden_dims'] == [512, 256, 128, 64, 32], "hidden_dims=[512,256,128,64,32]")

    # 残差连接
    has_res = hasattr(model, 'residual_projections') and any(p is not None for p in model.residual_projections)
    all_pass &= check_pass(has_res, "残差连接已实现")

    # 冻结层
    model.freeze_layers(3)
    frozen = sum(1 for p in model.parameters() if not p.requires_grad)
    model.unfreeze_all()
    all_pass &= check_pass(frozen > 0, f"freeze_layers(3)冻结{frozen}个参数")

    # 拓扑
    topo = build_hanoi_topology()
    all_pass &= check_pass(len(topo.get('node_names', [])) == 65, "拓扑节点数=65")
    all_pass &= check_pass(topo['incidence_matrix'].shape[1] == 68, "拓扑管段数=68")

    # ═══════════════════════════════════════════════════════════
    # 2. 损失函数验证
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  2. 损失函数验证")
    print(f"{'='*70}")

    loss_fn = PINNLossFunction(config, mode='pretrain')
    all_pass &= check_pass(loss_fn.lambda_data == 0.5, "预训练λ_data=0.5")
    all_pass &= check_pass(loss_fn.lambda_pde == 0.3, "预训练λ_pde=0.3")
    all_pass &= check_pass(loss_fn.lambda_bc == 0.15, "预训练λ_bc=0.15")

    loss_fn.set_mode('finetune')
    all_pass &= check_pass(loss_fn.lambda_data == 0.7, "微调λ_data=0.7")
    all_pass &= check_pass(loss_fn.lambda_pde == 0.2, "微调λ_pde=0.2")
    all_pass &= check_pass(loss_fn.lambda_bc == 0.1, "微调λ_bc=0.1")

    # 梯度传播
    loss_fn.set_mode('pretrain')
    pred = torch.randn(4, 133, requires_grad=True)
    tgt = torch.randn(4, 133)
    inp = torch.randn(4, 132)
    inp[:, 96:130] = 0.3
    inp[:, 31:65] = 0.001
    loss, metrics = loss_fn(pred, tgt, inp)
    loss.backward()
    all_pass &= check_pass(pred.grad.norm().item() > 0, "梯度传播正常")

    # k=0修复
    inp_n = inp.clone()
    inp_n[:, 96:130] = 0.0
    pred2 = torch.randn(4, 133, requires_grad=True)
    Le = loss_fn._compute_energy_conservation_residual(pred2, inp_n)
    all_pass &= check_pass(Le.item() > 0, "k=0时能量守恒残差非零")

    # alpha_flow
    all_pass &= check_pass(loss_fn.pinn_config.get('alpha_flow', 5.0) == 5.0, "alpha_flow=5.0")

    # ═══════════════════════════════════════════════════════════
    # 3. 数据可用性验证
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  3. 数据可用性验证")
    print(f"{'='*70}")

    all_pass &= check_pass(os.path.exists(TRAIN_NPZ), "预训练样本存在")
    all_pass &= check_pass(os.path.exists(TEST_NPZ), "测试集样本存在")
    all_pass &= check_pass(os.path.exists(FINETUNE_NPZ), "微调样本存在")

    if os.path.exists(TRAIN_NPZ):
        d = np.load(TRAIN_NPZ, allow_pickle=True)
        n = len(d['is_fault'])
        all_pass &= check_pass(n == 90000, f"预训练样本数={n}")
        d.close()

    if os.path.exists(FINETUNE_NPZ):
        d = np.load(FINETUNE_NPZ, allow_pickle=True)
        n = len(d['is_fault'])
        all_pass &= check_pass(n == 100, f"微调样本数={n}")
        d.close()

    # ═══════════════════════════════════════════════════════════
    # 4. 预训练流程验证（5 epoch快速测试）
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  4. 预训练流程验证（5 epoch快速测试）")
    print(f"{'='*70}")

    # 修改配置为快速测试
    config_quick = copy.deepcopy(config)
    config_quick['training']['pretrain']['epochs'] = 5
    config_quick['training']['pretrain']['early_stop_patience'] = 100

    preprocessor = SamplePreprocessor(config_quick)
    train_dataset = preprocessor.preprocess_train_samples(TRAIN_NPZ)
    all_pass &= check_pass(len(train_dataset) == 90000, f"预处理后样本数={len(train_dataset)}")
    all_pass &= check_pass(train_dataset.inputs.shape[1] == 132, f"输入维度={train_dataset.inputs.shape[1]}")
    all_pass &= check_pass(train_dataset.outputs.shape[1] == 133, f"输出维度={train_dataset.outputs.shape[1]}")
    all_pass &= check_pass(train_dataset.output_min is not None, "包含output_min归一化参数")

    trainer = PINNTrainer(config_quick)
    print("  执行5 epoch预训练...")
    t0 = time.time()
    trainer.pretrain(train_dataset, val_ratio=0.1)
    pt_time = time.time() - t0
    print(f"  预训练5 epoch耗时: {pt_time:.1f}s")

    # 验证训练历史
    all_pass &= check_pass(len(trainer.train_history['pretrain']) > 0, "训练历史非空")
    all_pass &= check_pass('pretrain' in trainer.accuracy_report, "精度报告已生成")

    # 验证精度报告结构
    pt_report = trainer.accuracy_report.get('pretrain', {})
    expected_keys = ['head_rmse_m', 'flow_rmse_Ls', 'r2', 'head_mape_pct',
                     'flow_mape_pct', 'monitor_mape_pct', 'non_monitor_mape_pct',
                     'normal_metrics', 'fault_metrics', 'used_physical_denorm']
    for key in expected_keys:
        all_pass &= check_pass(key in pt_report, f"精度报告包含'{key}'")

    denorm_ok = pt_report.get('used_physical_denorm', False)
    all_pass &= check_pass(denorm_ok, "精度报告已反归一化(物理单位)")

    if denorm_ok:
        print(f"  Head RMSE: {pt_report['head_rmse_m']:.4f}m")
        print(f"  Flow RMSE: {pt_report['flow_rmse_Ls']:.4f}L/s")
        print(f"  R²: {pt_report['r2']:.6f}")

    # ═══════════════════════════════════════════════════════════
    # 5. 微调流程验证（5 epoch快速测试）
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  5. 微调流程验证（5 epoch快速测试）")
    print(f"{'='*70}")

    config_quick['training']['finetune']['epochs'] = 5
    config_quick['training']['finetune']['early_stop_patience'] = 100

    finetune_dataset = preprocessor.preprocess_finetune_samples(FINETUNE_NPZ)
    all_pass &= check_pass(len(finetune_dataset) == 100, f"微调样本数={len(finetune_dataset)}")

    print("  执行5 epoch微调...")
    t0 = time.time()
    trainer.finetune(finetune_dataset, val_ratio=0.2)
    ft_time = time.time() - t0
    print(f"  微调5 epoch耗时: {ft_time:.1f}s")

    all_pass &= check_pass(len(trainer.train_history['finetune']) > 0, "微调历史非空")
    all_pass &= check_pass('finetune' in trainer.accuracy_report, "微调精度报告已生成")

    ft_report = trainer.accuracy_report.get('finetune', {})
    ft_expected = ['monitor_mape_pct', 'non_monitor_mape_pct', 'flow_mape_pct']
    for key in ft_expected:
        all_pass &= check_pass(key in ft_report, f"微调报告包含'{key}'")

    print(f"  监测节点MAPE: {ft_report.get('monitor_mape_pct', 'N/A')}")
    print(f"  非监测节点MAPE: {ft_report.get('non_monitor_mape_pct', 'N/A')}")
    print(f"  管段流量MAPE: {ft_report.get('flow_mape_pct', 'N/A')}")

    # ═══════════════════════════════════════════════════════════
    # 6. 模型管理验证
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  6. 模型管理验证")
    print(f"{'='*70}")

    mm = ModelManager(config)

    # 保存
    save_path = mm.save_model(trainer.model, 'quick_test', epoch=5, val_loss=0.1)
    all_pass &= check_pass(os.path.exists(save_path), f"模型保存: {save_path}")

    # 加载(weights_only=True)
    model_new = PINNModel(config)
    model_new = mm.load_model(model_new, 'quick_test')
    p1 = dict(trainer.model.named_parameters())
    p2 = dict(model_new.named_parameters())
    match = all(torch.equal(p1[k].detach(), p2[k].detach()) for k in p1 if k in p2)
    all_pass &= check_pass(match, "模型加载(weights_only=True)权重一致")

    # 元数据
    meta = mm.load_metadata('quick_test')
    all_pass &= check_pass('config' in meta, "元数据JSON包含config")
    all_pass &= check_pass('epoch' in meta, "元数据JSON包含epoch")

    # 版本管理
    for i in range(12):
        mm.save_model(trainer.model, 'test_ver_limit', epoch=i)
    vers = [v for v in mm.version_index['versions'] if v['name'] == 'test_ver_limit']
    all_pass &= check_pass(len(vers) <= 10, f"版本限制≤10(实际={len(vers)})")

    # ONNX导出
    try:
        import onnx
        import onnxruntime as ort
        onnx_path = mm.export_onnx(trainer.model, 'quick_test')
        if onnx_path:
            all_pass &= check_pass(os.path.exists(onnx_path), f"ONNX导出: {onnx_path}")
            sess = ort.InferenceSession(onnx_path)
            dummy_np = np.random.randn(1, 132).astype(np.float32)
            ort_out = sess.run(None, {'input': dummy_np})[0]
            with torch.no_grad():
                torch_out = trainer.model(torch.FloatTensor(dummy_np)).numpy()
            max_diff = abs(ort_out - torch_out).max()
            all_pass &= check_pass(max_diff < 1e-3, f"ONNX推理一致(max_diff={max_diff:.6f})")
    except ImportError:
        print("  ⚠ ONNX未安装，跳过")

    # 损失曲线
    try:
        trainer.plot_training_curves()
        curve_path = os.path.join(MODELS_DIR, 'pretrain_loss_curves.png')
        all_pass &= check_pass(os.path.exists(curve_path), "损失曲线可视化")
    except Exception as e:
        print(f"  ⚠ 可视化异常: {e}")

    # ═══════════════════════════════════════════════════════════
    # 7. 独立测试集验证
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  7. 独立测试集验证")
    print(f"{'='*70}")

    if os.path.exists(TEST_NPZ):
        test_dataset = preprocessor.preprocess_train_samples(TEST_NPZ)
        from torch.utils.data import DataLoader
        test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
        acc = trainer._compute_pretrain_accuracy(test_loader)

        denorm = acc.get('used_physical_denorm', False)
        if denorm:
            print(f"  Head RMSE: {acc['head_rmse']:.4f}m, MAPE: {acc['head_mape']:.2f}%")
            print(f"  Flow RMSE: {acc['flow_rmse_Ls']:.4f}L/s, MAPE: {acc['flow_mape']:.2f}%")
        else:
            print(f"  Head RMSE: {acc['head_rmse']:.4f}(归一化), MAPE: {acc['head_mape']:.2f}%")
        print(f"  R²: {acc['r2']:.6f}")

        nm = acc.get('normal_metrics', {})
        fm = acc.get('fault_metrics', {})
        if nm:
            print(f"  正常工况({nm.get('count',0)}组): Head MAPE={nm.get('head_mape',0):.2f}%")
        if fm:
            print(f"  故障工况({fm.get('count',0)}组): Head MAPE={fm.get('head_mape',0):.2f}%")

        all_pass &= check_pass('head_rmse' in acc, "测试集精度计算正常")
    else:
        all_pass &= check_pass(False, "独立测试集不存在")

    # ═══════════════════════════════════════════════════════════
    # 最终报告
    # ═══════════════════════════════════════════════════════════
    total_time = time.time() - total_start
    print(f"\n{'='*70}")
    print("  快速功能验证总结")
    print(f"{'='*70}")
    print(f"  总耗时: {total_time:.1f}s")
    print(f"  功能流程: {'✅ 全部通过' if all_pass else '❌ 存在问题'}")
    print(f"\n  注意：5 epoch不足以达到收敛指标，仅验证流程正确性")
    print(f"  完整验收测试请运行: python tests/test_full_training_acceptance.py")

    return all_pass


if __name__ == '__main__':
    quick_verify()
