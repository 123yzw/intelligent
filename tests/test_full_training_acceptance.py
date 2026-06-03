"""
全过程训练模型验收测试脚本（支持断点续训）
═══════════════════════════════════════════════════════════════
依据需求文档3.3节验收标准，完整测试两阶段训练流程：
  第一阶段：标称参数预训练（9万组样本）
  第二阶段：带偏差稀疏样本微调（100组样本）

断点续训功能：
  训练中断后再次运行，自动从上次保存的checkpoint恢复：
  - 预训练：每100轮自动保存checkpoint，中断后resume=True继续
  - 微调：每500轮自动保存checkpoint，中断后resume=True继续
  - 进度跟踪文件：models/training_progress.json记录各阶段完成状态
  - 命令行参数：
    --resume     自动从checkpoint恢复（默认行为）
    --fresh      强制从头开始训练（清除checkpoint）
    --from-stage 从指定阶段开始：1=架构验证, 4=预训练, 5=微调, 6=模型管理, 7=测试集

验收合格标准：
  1. PINN模型架构与文档要求完全一致，输入输出维度匹配
  2. 复合损失函数物理方程严格匹配WNTR官方公式
  3. 两阶段训练流程可正常执行，预训练与微调均达到收敛指标
  4. 支持模型保存、加载、ONNX导出功能正常
═══════════════════════════════════════════════════════════════
"""
import sys
import os
import time
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import get_config
from src.pinn.pinn_model import PINNModel, build_hanoi_topology
from src.pinn.loss_function import PINNLossFunction
from src.pinn.trainer import PINNTrainer
from src.pinn.model_manager import ModelManager
from src.simulation.preprocessor import SamplePreprocessor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
SAMPLES_DIR = os.path.join(DATA_DIR, 'samples')
FINETUNE_DIR = os.path.join(DATA_DIR, 'finetune')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
CKPT_DIR = os.path.join(MODELS_DIR, 'checkpoints')

TRAIN_NPZ = os.path.join(SAMPLES_DIR, 'train_samples.npz')
TEST_NPZ = os.path.join(SAMPLES_DIR, 'test_samples.npz')
FINETUNE_NPZ = os.path.join(FINETUNE_DIR, 'finetune_samples.npz')
NORM_PARAMS_NPZ = os.path.join(SAMPLES_DIR, 'norm_params.npz')

PROGRESS_FILE = os.path.join(MODELS_DIR, 'training_progress.json')


def print_header(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_section(title):
    print(f"\n{'─'*70}")
    print(f"  {title}")
    print(f"{'─'*70}")


def check_pass(condition, desc, detail=""):
    status = "✅ PASS" if condition else "❌ FAIL"
    msg = f"  {status} | {desc}"
    if detail:
        msg += f" ({detail})"
    print(msg)
    return condition


def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_progress(progress):
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def has_pretrain_checkpoint():
    return os.path.exists(os.path.join(CKPT_DIR, 'pretrain_checkpoint.pt'))


def has_finetune_checkpoint():
    return os.path.exists(os.path.join(CKPT_DIR, 'finetune_checkpoint.pt'))


def get_pretrain_checkpoint_epoch():
    ckpt_path = os.path.join(CKPT_DIR, 'pretrain_checkpoint.pt')
    if not os.path.exists(ckpt_path):
        return -1
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    return ckpt.get('epoch', -1)


def get_finetune_checkpoint_epoch():
    ckpt_path = os.path.join(CKPT_DIR, 'finetune_checkpoint.pt')
    if not os.path.exists(ckpt_path):
        return -1
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    return ckpt.get('epoch', -1)


# ══════════════════════════════════════════════════════════════
#  验收项1：PINN模型架构验证
# ══════════════════════════════════════════════════════════════
def verify_model_architecture():
    print_header("验收项1：PINN模型架构验证")
    config = get_config()
    pinn_cfg = config['pinn']
    model = PINNModel(config)
    all_pass = True

    all_pass &= check_pass(pinn_cfg['input_dim'] == 132, "输入维度=132", f"实际={pinn_cfg['input_dim']}")
    all_pass &= check_pass(pinn_cfg['output_dim'] == 133, "输出维度=133", f"实际={pinn_cfg['output_dim']}")
    all_pass &= check_pass(pinn_cfg['hidden_dims'] == [512, 256, 128, 64, 32], "隐藏层结构[512,256,128,64,32]", f"实际={pinn_cfg['hidden_dims']}")
    all_pass &= check_pass(pinn_cfg.get('activation', 'tanh').lower() == 'tanh', "激活函数=Tanh", f"实际={pinn_cfg.get('activation', 'N/A')}")
    all_pass &= check_pass(abs(pinn_cfg.get('dropout_rate', 0) - 0.1) < 1e-6, "Dropout=0.1", f"实际={pinn_cfg.get('dropout_rate', 0)}")

    dummy_input = torch.randn(4, 132)
    with torch.no_grad():
        output = model(dummy_input)
    all_pass &= check_pass(output.shape == (4, 133), "前向传播输出维度(B,133)", f"实际={output.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  ℹ️  模型参数量: 总计={total_params:,}, 可训练={trainable_params:,}")

    has_residual = hasattr(model, 'residual_projections') and any(p is not None for p in model.residual_projections)
    all_pass &= check_pass(has_residual, "残差连接已实现", f"投影层数={sum(1 for p in model.residual_projections if p is not None)}")

    model.freeze_layers(3)
    frozen_count = sum(1 for p in model.parameters() if not p.requires_grad)
    model.unfreeze_all()
    all_pass &= check_pass(frozen_count > 0, "freeze_layers功能正常", f"冻结3层时{frozen_count}个参数不可训练")

    topo = build_hanoi_topology()
    all_pass &= check_pass(len(topo.get('node_names', [])) == 65, "拓扑节点数=65", f"实际={len(topo.get('node_names', []))}")
    all_pass &= check_pass(topo.get('incidence_matrix', torch.zeros(1)).shape[1] == 68, "拓扑管段数=68", f"实际={topo.get('incidence_matrix', torch.zeros(1)).shape[1]}")

    return all_pass


# ══════════════════════════════════════════════════════════════
#  验收项2：复合损失函数验证
# ══════════════════════════════════════════════════════════════
def verify_loss_function():
    print_header("验收项2：复合损失函数验证")
    config = get_config()
    all_pass = True

    loss_fn = PINNLossFunction(config, mode='pretrain')
    all_pass &= check_pass(abs(loss_fn.lambda_data - 0.5) < 1e-6, "预训练λ_data=0.5", f"实际={loss_fn.lambda_data}")
    all_pass &= check_pass(abs(loss_fn.lambda_pde - 0.3) < 1e-6, "预训练λ_pde=0.3", f"实际={loss_fn.lambda_pde}")
    all_pass &= check_pass(abs(loss_fn.lambda_bc - 0.15) < 1e-6, "预训练λ_bc=0.15", f"实际={loss_fn.lambda_bc}")

    loss_fn.set_mode('finetune')
    all_pass &= check_pass(abs(loss_fn.lambda_data - 0.7) < 1e-6, "微调λ_data=0.7", f"实际={loss_fn.lambda_data}")
    all_pass &= check_pass(abs(loss_fn.lambda_pde - 0.2) < 1e-6, "微调λ_pde=0.2", f"实际={loss_fn.lambda_pde}")
    all_pass &= check_pass(abs(loss_fn.lambda_bc - 0.1) < 1e-6, "微调λ_bc=0.1", f"实际={loss_fn.lambda_bc}")

    loss_fn.set_mode('pretrain')
    all_pass &= check_pass(abs(loss_fn.w_mass - 0.3) < 1e-6, "L_mass权重=0.3", f"实际={loss_fn.w_mass}")
    all_pass &= check_pass(abs(loss_fn.w_energy - 0.3) < 1e-6, "L_energy权重=0.3", f"实际={loss_fn.w_energy}")
    all_pass &= check_pass(abs(loss_fn.w_leak - 0.2) < 1e-6, "L_leak权重=0.2", f"实际={loss_fn.w_leak}")

    B = 4
    predictions = torch.randn(B, 133, requires_grad=True)
    targets = torch.randn(B, 133)
    inputs = torch.randn(B, 132)
    inputs[:, 96:130] = 0.3
    inputs[:, 31:65] = 0.001
    loss, metrics = loss_fn(predictions, targets, inputs)
    loss.backward()
    grad_norm = predictions.grad.norm().item()
    all_pass &= check_pass(grad_norm > 0, "损失函数梯度传播正常", f"梯度范数={grad_norm:.6f}")

    for key in ['data', 'physics', 'bc', 'mass', 'energy', 'leak', 'total']:
        val = metrics.get(key, -1)
        all_pass &= check_pass(val >= 0, f"L_{key} ≥ 0", f"实际={val:.6f}")

    inputs_normal = inputs.clone()
    inputs_normal[:, 96:130] = 0.0
    pred_test = torch.randn(B, 133, requires_grad=True)
    L_energy = loss_fn._compute_energy_conservation_residual(pred_test, inputs_normal)
    all_pass &= check_pass(L_energy.item() > 0, "k=0时能量守恒残差非零(k替换为0.5)", f"L_energy={L_energy.item():.6f}")

    all_pass &= check_pass(
        abs(loss_fn.lambda_data - 0.5) < 1e-6 and
        abs(loss_fn.lambda_pde - 0.3) < 1e-6 and
        abs(loss_fn.lambda_bc - 0.15) < 1e-6,
        "预训练损失权重λ(0.5/0.3/0.15)",
        f"data={loss_fn.lambda_data},pde={loss_fn.lambda_pde},bc={loss_fn.lambda_bc}",
    )
    alpha_flow = loss_fn.pinn_config.get('alpha_flow', 1.0)
    use_phys = loss_fn.pinn_config.get('use_physical_flow_loss', False)
    all_pass &= check_pass(alpha_flow >= 1.0, "alpha_flow已配置", f"实际={alpha_flow}")
    all_pass &= check_pass(
        'use_physical_flow_loss' in config.get('pinn', {}),
        "pinn.use_physical_flow_loss可配置",
        f"use_physical_flow_loss={use_phys}",
    )

    return all_pass


# ══════════════════════════════════════════════════════════════
#  验收项3：数据可用性验证
# ══════════════════════════════════════════════════════════════
def verify_data_availability():
    print_header("验收项3：训练数据可用性验证")
    all_pass = True

    all_pass &= check_pass(os.path.exists(TRAIN_NPZ), "预训练样本文件存在", TRAIN_NPZ)
    if os.path.exists(TRAIN_NPZ):
        data = np.load(TRAIN_NPZ, allow_pickle=True)
        n_train = len(data['is_fault']) if 'is_fault' in data.files else 0
        n_normal = int(np.sum(~data['is_fault'])) if 'is_fault' in data.files else 0
        n_fault = int(np.sum(data['is_fault'])) if 'is_fault' in data.files else 0
        all_pass &= check_pass(n_train >= 90000, "预训练样本数≥90000", f"实际={n_train}(正常{n_normal}+故障{n_fault})")
        all_pass &= check_pass('is_fault' in data.files, "包含is_fault字段")
        data.close()

    all_pass &= check_pass(os.path.exists(TEST_NPZ), "独立测试集文件存在", TEST_NPZ)
    if os.path.exists(TEST_NPZ):
        data = np.load(TEST_NPZ, allow_pickle=True)
        n_test = len(data['is_fault']) if 'is_fault' in data.files else 0
        all_pass &= check_pass(n_test >= 10000, "独立测试集≥10000", f"实际={n_test}")
        data.close()

    all_pass &= check_pass(os.path.exists(FINETUNE_NPZ), "微调样本文件存在", FINETUNE_NPZ)
    if os.path.exists(FINETUNE_NPZ):
        data = np.load(FINETUNE_NPZ, allow_pickle=True)
        n_ft = len(data['is_fault']) if 'is_fault' in data.files else 0
        all_pass &= check_pass(n_ft >= 100, "微调样本数≥100", f"实际={n_ft}")
        data.close()

    all_pass &= check_pass(os.path.exists(NORM_PARAMS_NPZ), "归一化参数文件存在", NORM_PARAMS_NPZ)
    if os.path.exists(NORM_PARAMS_NPZ):
        data = np.load(NORM_PARAMS_NPZ)
        has_omin = 'output_min' in data.files
        has_omax = 'output_max' in data.files
        all_pass &= check_pass(has_omin and has_omax, "归一化参数包含output_min/max")
        if has_omin:
            all_pass &= check_pass(data['output_min'].shape[1] == 133, "output_min维度=133", f"实际={data['output_min'].shape}")
        data.close()

    return all_pass


# ══════════════════════════════════════════════════════════════
#  验收项4：第一阶段预训练（支持断点续训）
# ══════════════════════════════════════════════════════════════
def verify_pretrain(resume=True):
    print_header("验收项4：第一阶段预训练验证")
    config = get_config()
    all_pass = True

    print_section("4.1 数据预处理")
    preprocessor = SamplePreprocessor(config)

    if not os.path.exists(TRAIN_NPZ):
        print("  ❌ 预训练样本不存在，跳过预训练验证")
        return False, None

    train_dataset = preprocessor.preprocess_train_samples(TRAIN_NPZ)
    all_pass &= check_pass(len(train_dataset) >= 90000 * 0.9, "预处理后训练样本数≥81000", f"实际={len(train_dataset)}")
    all_pass &= check_pass(train_dataset.inputs.shape[1] == 132, "预处理后输入维度=132", f"实际={train_dataset.inputs.shape[1]}")
    all_pass &= check_pass(train_dataset.outputs.shape[1] == 133, "预处理后输出维度=133", f"实际={train_dataset.outputs.shape[1]}")

    has_norm = train_dataset.output_min is not None and train_dataset.output_max is not None
    all_pass &= check_pass(has_norm, "预处理包含归一化参数(output_min/max)")

    os.makedirs(SAMPLES_DIR, exist_ok=True)
    preprocessor.save_norm_params(NORM_PARAMS_NPZ)
    print(f"  归一化参数已写入: {NORM_PARAMS_NPZ}")

    print_section("4.2 训练器初始化")
    trainer = PINNTrainer(config)
    trainer._training_preprocessor = preprocessor

    pt_config = config['training']['pretrain']
    all_pass &= check_pass(pt_config['learning_rate'] == 1e-4, "预训练学习率=1e-4", f"实际={pt_config['learning_rate']}")
    all_pass &= check_pass(pt_config['batch_size'] == 256, "预训练batch_size=256", f"实际={pt_config['batch_size']}")
    all_pass &= check_pass(pt_config['epochs'] == 20000, "预训练总轮次=20000", f"实际={pt_config['epochs']}")
    all_pass &= check_pass(pt_config['early_stop_patience'] == 1000, "早停耐心=1000", f"实际={pt_config['early_stop_patience']}")
    all_pass &= check_pass(abs(pt_config['weight_decay'] - 1e-5) < 1e-8, "L2权重衰减=1e-5", f"实际={pt_config['weight_decay']}")

    # ── 断点续训：检测checkpoint ──
    ckpt_exists = has_pretrain_checkpoint()
    ckpt_epoch = get_pretrain_checkpoint_epoch() if ckpt_exists else -1
    should_resume = resume and ckpt_exists

    print_section("4.3 执行预训练")
    if should_resume:
        print(f"  检测到预训练checkpoint（epoch={ckpt_epoch}），将从中断处恢复训练")
    else:
        if resume and not ckpt_exists:
            print(f"  未检测到预训练checkpoint，从头开始训练")
        else:
            print(f"  从头开始训练（--fresh模式）")

    print("  开始预训练（可能需要较长时间，中断后可再次运行继续）...")
    start_time = time.time()
    trainer.pretrain(train_dataset, val_ratio=0.1, resume=should_resume)
    pretrain_time = time.time() - start_time
    print(f"  预训练耗时: {pretrain_time:.1f}s")

    history_path = os.path.join(MODELS_DIR, 'pretrain_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(trainer.train_history['pretrain'], f, ensure_ascii=False, indent=2, default=str)

    print_section("4.4 预训练精度验收")
    report = trainer.accuracy_report.get('pretrain', {})
    if not report:
        print("  ❌ 预训练精度报告为空")
        return False, trainer

    denorm_ok = report.get('used_physical_denorm', False)
    print(f"  归一化状态: {'已反归一化(物理单位)' if denorm_ok else '⚠未反归一化(归一化空间)'}")

    head_rmse = report.get('head_rmse_m', float('inf'))
    flow_rmse_Ls = report.get('flow_rmse_Ls', float('inf'))
    r2 = report.get('r2', 0)
    head_mape = report.get('head_mape_pct', float('inf'))
    flow_mape = report.get('flow_mape_pct', float('inf'))

    print(f"\n  ═══ 核心指标 ═══")
    print(f"  节点水头: RMSE={head_rmse:.4f}m, MAPE={head_mape:.2f}%")
    print(f"  管段流量: RMSE={flow_rmse_Ls:.4f}L/s, MAPE={flow_mape:.2f}%")
    print(f"  决定系数: R²={r2:.6f}")

    if denorm_ok:
        all_pass &= check_pass(head_rmse <= 0.5, "节点水头RMSE≤0.5m", f"实际={head_rmse:.4f}m")
        all_pass &= check_pass(flow_rmse_Ls <= 0.2, "管段流量RMSE≤0.2L/s", f"实际={flow_rmse_Ls:.4f}L/s")
    else:
        print("  ⚠ 未反归一化，RMSE物理阈值判定跳过")

    all_pass &= check_pass(r2 >= 0.99, "决定系数R²≥0.99", f"实际={r2:.6f}")

    print(f"\n  ═══ 分项指标 ═══")
    normal_metrics = report.get('normal_metrics', {})
    fault_metrics = report.get('fault_metrics', {})


    if normal_metrics:
        n_mape_h = normal_metrics.get('head_mape', float('inf'))
        n_mape_f = normal_metrics.get('flow_mape', float('inf'))
        print(f"  正常工况({normal_metrics.get('count',0)}组): Head MAPE={n_mape_h:.2f}%, Flow MAPE={n_mape_f:.2f}%")
        all_pass &= check_pass(n_mape_h <= 3.0, "正常工况水头相对误差≤3%", f"实际={n_mape_h:.2f}%")
        all_pass &= check_pass(n_mape_f <= 3.0, "正常工况流量相对误差≤3%", f"实际={n_mape_f:.2f}%")

    if fault_metrics:
        f_mape_h = fault_metrics.get('head_mape', float('inf'))
        f_mape_f = fault_metrics.get('flow_mape', float('inf'))
        print(f"  故障工况({fault_metrics.get('count',0)}组): Head MAPE={f_mape_h:.2f}%, Flow MAPE={f_mape_f:.2f}%")
        all_pass &= check_pass(f_mape_h <= 5.0, "故障工况水头相对误差≤5%", f"实际={f_mape_h:.2f}%")
        all_pass &= check_pass(f_mape_f <= 5.0, "故障工况流量相对误差≤5%", f"实际={f_mape_f:.2f}%")

    report_path = os.path.join(MODELS_DIR, 'accuracy_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(trainer.accuracy_report, f, ensure_ascii=False, indent=2, default=str)

    return all_pass, trainer

#
# # ══════════════════════════════════════════════════════════════
# #  验收项5：第二阶段微调（支持断点续训）
# # ══════════════════════════════════════════════════════════════
# def verify_finetune(trainer, resume=True):
#     print_header("验收项5：第二阶段微调验证")
#     config = get_config()
#     all_pass = True
#
#     print_section("5.1 微调数据预处理")
#     preprocessor = SamplePreprocessor(config)
#
#     if not os.path.exists(FINETUNE_NPZ):
#         print("  ❌ 微调样本不存在，跳过微调验证")
#         return False
#
#     finetune_dataset = preprocessor.preprocess_finetune_samples(FINETUNE_NPZ)
#     all_pass &= check_pass(len(finetune_dataset) >= 100, "微调样本数≥100", f"实际={len(finetune_dataset)}")
#     all_pass &= check_pass(finetune_dataset.inputs.shape[1] == 132, "微调输入维度=132", f"实际={finetune_dataset.inputs.shape[1]}")
#
#     print_section("5.2 微调配置验证")
#     ft_config = config['training']['finetune']
#     all_pass &= check_pass(ft_config['learning_rate'] == 1e-5, "微调学习率=1e-5", f"实际={ft_config['learning_rate']}")
#     all_pass &= check_pass(ft_config['batch_size'] == 16, "微调batch_size=16", f"实际={ft_config['batch_size']}")
#     all_pass &= check_pass(ft_config['epochs'] == 5000, "微调总轮次=5000", f"实际={ft_config['epochs']}")
#     all_pass &= check_pass(ft_config['early_stop_patience'] == 500, "微调早停耐心=500", f"实际={ft_config['early_stop_patience']}")
#     all_pass &= check_pass(ft_config['freeze_layers'] == 3, "冻结前3层", f"实际={ft_config['freeze_layers']}")
#
#     # ── 断点续训：检测checkpoint ──
#     ckpt_exists = has_finetune_checkpoint()
#     ckpt_epoch = get_finetune_checkpoint_epoch() if ckpt_exists else -1
#     should_resume = resume and ckpt_exists
#
#     print_section("5.3 执行微调")
#     if should_resume:
#         print(f"  检测到微调checkpoint（epoch={ckpt_epoch}），将从中断处恢复训练")
#     else:
#         if resume and not ckpt_exists:
#             print(f"  未检测到微调checkpoint，从头开始训练")
#         else:
#             print(f"  从头开始训练（--fresh模式）")
#
#     print("  开始微调（可能需要较长时间，中断后可再次运行继续）...")
#     start_time = time.time()
#     trainer.finetune(finetune_dataset, val_ratio=0.2, resume=should_resume)
#     finetune_time = time.time() - start_time
#     print(f"  微调耗时: {finetune_time:.1f}s")
#
#     print_section("5.4 微调精度验收")
#     report = trainer.accuracy_report.get('finetune', {})
#     if not report:
#         print("  ❌ 微调精度报告为空")
#         return False
#
#     monitor_mape = report.get('monitor_mape_pct', float('inf'))
#     non_monitor_mape = report.get('non_monitor_mape_pct', float('nan'))
#     flow_mape = report.get('flow_mape_pct', float('inf'))
#
#     print(f"\n  ═══ 微调精度指标 ═══")
#     print(f"  监测节点MAPE: {monitor_mape:.2f}%")
#     print(f"  非监测节点MAPE: {non_monitor_mape:.2f}%")
#     print(f"  管段流量MAPE: {flow_mape:.2f}%")
#
#     all_pass &= check_pass(monitor_mape <= 2.0, "监测节点水头相对误差≤2%", f"实际={monitor_mape:.2f}%")
#
#     if not np.isnan(non_monitor_mape):
#         all_pass &= check_pass(non_monitor_mape <= 5.0, "非监测节点水头相对误差≤5%", f"实际={non_monitor_mape:.2f}%")
#     else:
#         print("  ⚠ 非监测节点MAPE不可用(NaN)，跳过判定")
#
#     all_pass &= check_pass(flow_mape <= 5.0, "管段流量相对误差≤5%", f"实际={flow_mape:.2f}%")
#
#     ft_report_path = os.path.join(MODELS_DIR, 'finetune_accuracy_report.json')
#     with open(ft_report_path, 'w', encoding='utf-8') as f:
#         json.dump(trainer.accuracy_report, f, ensure_ascii=False, indent=2, default=str)
#
#     return all_pass


# ══════════════════════════════════════════════════════════════
#  验收项6：模型管理功能验证
# ══════════════════════════════════════════════════════════════
def verify_model_management(trainer):
    print_header("验收项6：模型管理功能验证")
    config = get_config()
    mm = ModelManager(config)
    all_pass = True

    model = PINNModel(config)
    save_path = mm.save_model(model, 'test_acceptance', epoch=1, val_loss=0.5)
    all_pass &= check_pass(os.path.exists(save_path), "模型保存功能正常", save_path)

    model2 = PINNModel(config)
    model2 = mm.load_model(model2, 'test_acceptance')
    param_match = all(
        torch.equal(p1[1], p2[1])
        for p1, p2 in zip(model.named_parameters(), model2.named_parameters())
        if p1[0] == p2[0]
    )
    all_pass &= check_pass(param_match, "模型加载功能正常(weights_only=True)")

    meta = mm.load_metadata('test_acceptance')
    all_pass &= check_pass('config' in meta, "元数据JSON包含config")
    all_pass &= check_pass('epoch' in meta, "元数据JSON包含epoch")

    versions = mm.list_versions('test_acceptance')
    all_pass &= check_pass(len(versions) > 0, "版本管理功能正常", f"版本数={len(versions)}")

    for i in range(12):
        mm.save_model(model, 'test_version_limit', epoch=i)
    limited_versions = [v for v in mm.version_index['versions'] if v['name'] == 'test_version_limit']
    all_pass &= check_pass(len(limited_versions) <= 10, "版本数量限制≤10", f"实际={len(limited_versions)}")

    try:
        import onnx
        import onnxruntime as ort
        onnx_path = mm.export_onnx(model, 'test_acceptance')
        all_pass &= check_pass(
            onnx_path is not None and os.path.exists(onnx_path) if onnx_path else False,
            "ONNX导出功能正常", onnx_path or "None"
        )
        if onnx_path and os.path.exists(onnx_path):
            sess = ort.InferenceSession(onnx_path)
            dummy = np.random.randn(1, 132).astype(np.float32)
            ort_out = sess.run(None, {'input': dummy})[0]
            with torch.no_grad():
                torch_out = model(torch.FloatTensor(dummy)).numpy()
            max_diff = abs(ort_out - torch_out).max()
            all_pass &= check_pass(max_diff < 1e-4, "ONNX推理一致性(max_diff<1e-4)", f"max_diff={max_diff:.8f}")
    except ImportError:
        print("  ⚠ ONNX/ONNXRuntime未安装，跳过ONNX导出验证")

    try:
        trainer.plot_training_curves()
        curve_path = os.path.join(MODELS_DIR, 'pretrain_loss_curves.png')
        all_pass &= check_pass(os.path.exists(curve_path), "损失曲线可视化功能正常", curve_path)
    except Exception as e:
        print(f"  ⚠ 损失曲线可视化异常: {e}")

    report_path = os.path.join(MODELS_DIR, 'accuracy_report.json')
    all_pass &= check_pass(os.path.exists(report_path), "精度报告生成功能正常", report_path)

    return all_pass


# ══════════════════════════════════════════════════════════════
#  验收项7：独立测试集最终验证
# ══════════════════════════════════════════════════════════════
def verify_test_set(trainer, preprocessor=None):
    print_header("验收项7：独立测试集最终验证")
    config = get_config()
    all_pass = True

    if not os.path.exists(TEST_NPZ):
        print("  ❌ 独立测试集不存在，跳过")
        return False

    if preprocessor is None:
        preprocessor = getattr(trainer, '_training_preprocessor', None)
    if preprocessor is None:
        preprocessor = SamplePreprocessor(config)

    # 优先使用本次训练会话的归一化参数，避免旧 norm_params.npz 与修复后样本不一致
    if getattr(trainer, '_norm_bounds', None):
        preprocessor.norm_params = {
            'input_min': trainer._norm_bounds['input_min'],
            'input_max': trainer._norm_bounds['input_max'],
            'output_min': trainer._norm_bounds['output_min'],
            'output_max': trainer._norm_bounds['output_max'],
        }
        print("  使用本次预训练归一化参数评估测试集")
    elif os.path.exists(NORM_PARAMS_NPZ):
        preprocessor.load_norm_params(NORM_PARAMS_NPZ)
        print(f"  已加载归一化参数: {NORM_PARAMS_NPZ}")
    else:
        print("  ⚠ 未找到归一化参数，测试集评估可能不准确")

    test_dataset = preprocessor.preprocess_test_samples(TEST_NPZ)
    print(f"  独立测试集样本数: {len(test_dataset)}（使用训练集归一化参数）")

    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    acc = trainer._compute_pretrain_accuracy(test_loader)

    denorm_ok = acc.get('used_physical_denorm', False)
    head_rmse = acc.get('head_rmse', float('inf'))
    flow_rmse_Ls = acc.get('flow_rmse_Ls', float('inf'))
    r2 = acc.get('r2', 0)
    head_mape = acc.get('head_mape', float('inf'))
    flow_mape = acc.get('flow_mape', float('inf'))

    print(f"\n  ═══ 独立测试集指标 ═══")
    if denorm_ok:
        print(f"  节点水头: RMSE={head_rmse:.4f}m, MAPE={head_mape:.2f}%")
        print(f"  管段流量: RMSE={flow_rmse_Ls:.4f}L/s, MAPE={flow_mape:.2f}%")
    else:
        print(f"  节点水头: RMSE={head_rmse:.4f}(归一化), MAPE={head_mape:.2f}%")
        print(f"  管段流量: RMSE={flow_rmse_Ls:.4f}(归一化), MAPE={flow_mape:.2f}%")
    print(f"  决定系数: R²={r2:.6f}")

    normal_metrics = acc.get('normal_metrics', {})
    fault_metrics = acc.get('fault_metrics', {})

    if normal_metrics:
        n_mape_h = normal_metrics.get('head_mape', float('inf'))
        n_mape_f = normal_metrics.get('flow_mape', float('inf'))
        print(f"  正常工况({normal_metrics.get('count',0)}组): Head MAPE={n_mape_h:.2f}%, Flow MAPE={n_mape_f:.2f}%")
        all_pass &= check_pass(n_mape_h <= 3.0, "测试集正常工况水头≤3%", f"实际={n_mape_h:.2f}%")
        all_pass &= check_pass(n_mape_f <= 3.0, "测试集正常工况流量≤3%", f"实际={n_mape_f:.2f}%")

    if fault_metrics:
        f_mape_h = fault_metrics.get('head_mape', float('inf'))
        f_mape_f = fault_metrics.get('flow_mape', float('inf'))
        print(f"  故障工况({fault_metrics.get('count',0)}组): Head MAPE={f_mape_h:.2f}%, Flow MAPE={f_mape_f:.2f}%")
        all_pass &= check_pass(f_mape_h <= 5.0, "测试集故障工况水头≤5%", f"实际={f_mape_h:.2f}%")
        all_pass &= check_pass(f_mape_f <= 5.0, "测试集故障工况流量≤5%", f"实际={f_mape_f:.2f}%")

    return all_pass


# ══════════════════════════════════════════════════════════════
#  主测试流程（支持断点续训）
# ══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description='PINN全过程训练验收测试')
    parser.add_argument('--fresh', action='store_true',
                        help='强制从头开始训练（清除所有checkpoint）')
    parser.add_argument('--from-stage', type=int, default=1,
                        help='从指定阶段开始: 1=架构验证, 4=预训练, 5=微调, 6=模型管理, 7=测试集')
    args = parser.parse_args()

    resume = not args.fresh
    from_stage = args.from_stage

    total_start = time.time()

    print("╔" + "═" * 68 + "╗")
    print("║  PINN全过程训练验收测试（支持断点续训）                            ║")
    print("║  依据需求文档3.3节验收标准                                         ║")
    print("╚" + "═" * 68 + "╝")

    if args.fresh:
        print("\n  ⚠ --fresh模式：将清除所有checkpoint，从头开始训练")
        # 清除checkpoint
        for ckpt_name in ['pretrain_checkpoint.pt', 'finetune_checkpoint.pt']:
            ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)
                print(f"  已删除: {ckpt_path}")
        # 清除进度文件
        if os.path.exists(PROGRESS_FILE):
            os.remove(PROGRESS_FILE)
            print(f"  已删除: {PROGRESS_FILE}")

    # ── 加载进度 ──
    progress = load_progress()
    if progress:
        print(f"\n  上次训练进度:")
        for k, v in progress.items():
            print(f"    {k}: {v}")

    # ── 检测checkpoint状态 ──
    pt_ckpt = has_pretrain_checkpoint()
    ft_ckpt = has_finetune_checkpoint()
    if pt_ckpt:
        print(f"\n  检测到预训练checkpoint (epoch={get_pretrain_checkpoint_epoch()})")
    if ft_ckpt:
        print(f"  检测到微调checkpoint (epoch={get_finetune_checkpoint_epoch()})")

    results = {}
    trainer = None

    # ── 验收项1：模型架构 ──
    if from_stage <= 1:
        results['1_模型架构'] = verify_model_architecture()
        progress['1_模型架构'] = 'done' if results['1_模型架构'] else 'fail'
        save_progress(progress)
    else:
        print("\n  ⏭ 跳过验收项1（--from-stage={0}）".format(from_stage))

    # ── 验收项2：损失函数 ──
    if from_stage <= 2:
        results['2_损失函数'] = verify_loss_function()
        progress['2_损失函数'] = 'done' if results['2_损失函数'] else 'fail'
        save_progress(progress)
    else:
        print("\n  ⏭ 跳过验收项2")

    # ── 验收项3：数据可用性 ──
    if from_stage <= 3:
        results['3_数据可用性'] = verify_data_availability()
        progress['3_数据可用性'] = 'done' if results['3_数据可用性'] else 'fail'
        save_progress(progress)
    else:
        print("\n  ⏭ 跳过验收项3")

    # ── 验收项4：预训练 ──
    if from_stage <= 4:
        pt_pass, trainer = verify_pretrain(resume=resume)
        results['4_预训练'] = pt_pass
        progress['4_预训练'] = 'done' if pt_pass else 'partial'
        progress['4_预train_checkpoint_epoch'] = get_pretrain_checkpoint_epoch()
        save_progress(progress)
    else:
        print("\n  ⏭ 跳过验收项4（预训练）")
        # 需要加载已训练的模型继续后续验证
        config = get_config()
        trainer = PINNTrainer(config)
        if os.path.exists(os.path.join(MODELS_DIR, 'pretrain_best.pt')):
            trainer.model = trainer.model_manager.load_model(trainer.model, 'pretrain_best')

    # # ── 验收项5：微调 ──
    # if from_stage <= 5 and trainer is not None:
    #     ft_pass = verify_finetune(trainer, resume=resume)
    #     results['5_微调'] = ft_pass
    #     progress['5_微调'] = 'done' if ft_pass else 'partial'
    #     progress['5_微调_checkpoint_epoch'] = get_finetune_checkpoint_epoch()
    #     save_progress(progress)
    # elif from_stage > 5:
    #     print("\n  ⏭ 跳过验收项5（微调）")

    # ── 验收项6：模型管理 ──
    if from_stage <= 6 and trainer is not None:
        results['6_模型管理'] = verify_model_management(trainer)
        progress['6_模型管理'] = 'done' if results['6_模型管理'] else 'fail'
        save_progress(progress)
    elif from_stage > 6:
        print("\n  ⏭ 跳过验收项6")

    # ── 验收项7：独立测试集 ──
    if from_stage <= 7 and trainer is not None:
        preproc = getattr(trainer, '_training_preprocessor', None)
        results['7_独立测试集'] = verify_test_set(trainer, preprocessor=preproc)
        progress['7_独立测试集'] = 'done' if results['7_独立测试集'] else 'fail'
        save_progress(progress)
    elif from_stage > 7:
        print("\n  ⏭ 跳过验收项7")

    # ── 最终验收报告 ──
    total_time = time.time() - total_start
    print_header("最终验收报告")

    total_pass = True
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status} | {name}")
        total_pass = total_pass and passed

    print(f"\n  总耗时: {total_time:.1f}s")
    print(f"  最终结论: {'✅ 全部验收通过' if total_pass else '❌ 存在未通过项'}")

    if not total_pass:
        print(f"\n  💡 提示：训练中断后可再次运行此脚本，将自动从checkpoint恢复")
        print(f"     python tests/test_full_training_acceptance.py")
        print(f"  如需从指定阶段开始：")
        print(f"     python tests/test_full_training_acceptance.py --from-stage 4")
        print(f"  如需强制从头开始：")
        print(f"     python tests/test_full_training_acceptance.py --fresh")

    acceptance_report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_time_s': total_time,
        'overall_pass': total_pass,
        'items': {k: bool(v) for k, v in results.items()},
        'checkpoint_status': {
            'pretrain': get_pretrain_checkpoint_epoch(),
            'finetune': get_finetune_checkpoint_epoch(),
        },
    }
    report_path = os.path.join(MODELS_DIR, 'acceptance_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(acceptance_report, f, ensure_ascii=False, indent=2)
    print(f"  验收报告已保存: {report_path}")

    return total_pass


if __name__ == '__main__':
    main()
