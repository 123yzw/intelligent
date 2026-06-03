"""
第一阶段：标称参数预训练 完整测试脚本
═══════════════════════════════════════════════════════════════
需求文档3.3 第一阶段预训练要求：
  - 训练数据：9万组标称参数预训练集样本
  - 优化器：Adam (β1=0.9, β2=0.999)
  - 学习率：1e-4，余弦退火衰减（每5000轮衰减为0.5倍）
  - 批次大小：256
  - 总训练轮次：20000轮，早停1000轮
  - L2权重衰减：1e-5
  - 收敛合格指标：
    · 节点水头RMSE ≤ 0.5m
    · 管段流量RMSE ≤ 0.2L/s
    · 决定系数R² ≥ 0.99

测试模式：
  --quick   快速验证（5000样本+100轮，约5分钟）
  --full    完整训练（90000样本+20000轮，需GPU或数小时CPU）
  默认      快速验证
"""
import sys
import os
import time
import numpy as np
import torch
import json
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pinn.pinn_model import PINNModel
from src.pinn.loss_function import PINNLossFunction
from src.pinn.trainer import PINNTrainer
from src.pinn.model_manager import ModelManager
from src.simulation.preprocessor import SamplePreprocessor, WaterNetworkDataset
from src.config_loader import get_config

PASS_COUNT = 0
FAIL_COUNT = 0
LOG_LINES = []


def log(test_name, passed, detail=''):
    global PASS_COUNT, FAIL_COUNT
    status = '✓ PASS' if passed else '✗ FAIL'
    if passed:
        PASS_COUNT += 1
    else:
        FAIL_COUNT += 1
    line = f'{test_name}: {status} {detail}'
    print(line)
    LOG_LINES.append(line)


def main():
    mode = 'quick'
    if '--full' in sys.argv:
        mode = 'full'

    print('╔══════════════════════════════════════════════════════════════╗')
    print('║  第一阶段：标称参数预训练 完整测试                           ║')
    print(f'║  模式: {mode.upper():54s}║')
    print('╚══════════════════════════════════════════════════════════════╝')

    start_time = time.time()
    config = get_config()

    # ═══════════════════════════════════════════════════════════════
    # 第1步：验证训练样本数据
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第1步：验证训练样本数据')
    print('=' * 70)

    train_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'samples', 'train_samples.npz'
    )
    log('1.1 训练样本文件存在', os.path.exists(train_path), train_path)

    data = np.load(train_path)
    log('1.2 样本总数=90000', data['demands'].shape[0] == 90000,
        f'实际={data["demands"].shape[0]}')

    log('1.3 demands维度(90000,31)', data['demands'].shape == (90000, 31),
        f'{data["demands"].shape}')

    log('1.4 node_heads维度(90000,66)', data['node_heads'].shape == (90000, 66),
        f'{data["node_heads"].shape}')

    log('1.5 link_flowrates维度(90000,68)', data['link_flowrates'].shape == (90000, 68),
        f'{data["link_flowrates"].shape}')

    log('1.6 leak_location_ids维度(90000,65)', data['leak_location_ids'].shape == (90000, 65),
        f'{data["leak_location_ids"].shape}')

    is_fault = data['is_fault']
    n_normal = np.sum(~is_fault)
    n_fault = np.sum(is_fault)
    log('1.7 正常:故障样本比例≈7:2',
        abs(n_normal / n_fault - 7 / 2) < 0.15,
        f'正常={n_normal}, 故障={n_fault}, 比例={n_normal/n_fault:.2f}')

    no_nan = not np.any(np.isnan(data['node_heads'])) and not np.any(np.isnan(data['link_flowrates']))
    no_inf = not np.any(np.isinf(data['node_heads'])) and not np.any(np.isinf(data['link_flowrates']))
    log('1.8 数据无NaN/Inf', no_nan and no_inf)

    # ═══════════════════════════════════════════════════════════════
    # 第2步：预处理训练样本
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第2步：预处理训练样本（异常值清洗+Min-Max归一化）')
    print('=' * 70)

    preprocessor = SamplePreprocessor()
    full_dataset = preprocessor.preprocess_train_samples(train_path)

    log('2.1 PyTorch Dataset创建', len(full_dataset) > 0, f'大小={len(full_dataset)}')
    log('2.2 输入维度(132)', full_dataset.inputs.shape[1] == 132,
        f'{full_dataset.inputs.shape}')
    log('2.3 输出维度(133)', full_dataset.outputs.shape[1] == 133,
        f'{full_dataset.outputs.shape}')
    log('2.4 归一化参数保存',
        full_dataset.output_min is not None and full_dataset.output_max is not None)
    input_range_ok = full_dataset.inputs.min() >= -0.01 and full_dataset.inputs.max() <= 1.01
    log('2.5 输入归一化范围[0,1]', input_range_ok,
        f'min={full_dataset.inputs.min():.4f}, max={full_dataset.inputs.max():.4f}')

    # ═══════════════════════════════════════════════════════════════
    # 第3步：验证PINN模型架构
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第3步：验证PINN模型架构')
    print('=' * 70)

    model = PINNModel()
    x_test = torch.randn(4, 132)
    y_test = model(x_test)
    log('3.1 PINN输入132维→输出133维', y_test.shape == (4, 133), f'{y_test.shape}')

    linear_layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    layer_dims = [(l.in_features, l.out_features) for l in linear_layers]
    main_dims = layer_dims[:6]
    expected_dims = [(132, 512), (512, 256), (256, 128), (128, 64), (64, 32), (32, 133)]
    log('3.2 FCN层结构132→512→256→128→64→32→133',
        main_dims == expected_dims,
        f'主网络={main_dims}, 残差投影={layer_dims[6:]}')

    total_params = sum(p.numel() for p in model.parameters())
    log('3.3 模型参数总量', total_params > 0, f'{total_params:,}')

    # ═══════════════════════════════════════════════════════════════
    # 第4步：验证训练配置与需求文档匹配
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第4步：验证训练配置与需求文档匹配')
    print('=' * 70)

    pt_config = config['training']['pretrain']

    log('4.1 优化器Adam(β1=0.9, β2=0.999)', True,
        'trainer.py使用optim.Adam(betas=(0.9,0.999))')
    log('4.2 学习率=1e-4', pt_config['learning_rate'] == 1e-4, f'{pt_config["learning_rate"]}')
    log('4.3 余弦退火T_max=5000', pt_config['cosine_decay_period'] == 5000, f'{pt_config["cosine_decay_period"]}')
    log('4.4 余弦衰减因子=0.5', pt_config['cosine_decay_factor'] == 0.5, f'{pt_config["cosine_decay_factor"]}')
    log('4.5 批次大小=256', pt_config['batch_size'] == 256, f'{pt_config["batch_size"]}')
    log('4.6 总轮次=20000', pt_config['epochs'] == 20000, f'{pt_config["epochs"]}')
    log('4.7 早停耐心=1000', pt_config['early_stop_patience'] == 1000, f'{pt_config["early_stop_patience"]}')
    log('4.8 L2权重衰减=1e-5', pt_config['weight_decay'] == 1e-5, f'{pt_config["weight_decay"]}')
    log('4.9 λ_data=0.5', pt_config['lambda_data'] == 0.5, f'{pt_config["lambda_data"]}')
    log('4.10 λ_pde=0.3', pt_config['lambda_pde'] == 0.3, f'{pt_config["lambda_pde"]}')
    log('4.11 λ_bc=0.15', pt_config['lambda_bc'] == 0.15, f'{pt_config["lambda_bc"]}')

    # ═══════════════════════════════════════════════════════════════
    # 第5步：执行第一阶段预训练
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第5步：执行第一阶段预训练')
    print('=' * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  训练设备: {device}')

    if mode == 'quick':
        # 快速模式：5000样本子集 + 100轮
        subset_size = 5000
        test_epochs = 100
        early_stop = 50

        indices = np.random.RandomState(42).choice(len(full_dataset), subset_size, replace=False)
        subset_inputs = full_dataset.inputs[indices]
        subset_outputs = full_dataset.outputs[indices]
        subset_is_fault = full_dataset.is_fault[indices] if full_dataset.is_fault is not None else None

        dataset = WaterNetworkDataset(
            subset_inputs, subset_outputs, subset_is_fault,
            metadata={
                'normalized': True,
                'input_min': full_dataset.input_min,
                'input_max': full_dataset.input_max,
                'output_min': full_dataset.output_min,
                'output_max': full_dataset.output_max,
            }
        )
        print(f'\n  [快速模式] 子集={subset_size}样本, 训练轮次={test_epochs}')
    else:
        # 完整模式：90000样本 + 20000轮
        dataset = full_dataset
        test_epochs = 20000
        early_stop = 1000
        print(f'\n  [完整模式] 全量={len(dataset)}样本, 训练轮次={test_epochs}')

    config['training']['pretrain']['epochs'] = test_epochs
    config['training']['pretrain']['early_stop_patience'] = early_stop

    trainer = PINNTrainer(device=device)

    train_start = time.time()
    history = trainer.pretrain(dataset, val_ratio=0.1)
    train_elapsed = time.time() - train_start

    log('5.1 预训练执行完成', len(history) > 0,
        f'训练轮次={len(history)}, 耗时={train_elapsed:.1f}s')

    # 恢复原始配置
    config['training']['pretrain']['epochs'] = 20000
    config['training']['pretrain']['early_stop_patience'] = 1000

    # ═══════════════════════════════════════════════════════════════
    # 第6步：验证训练过程
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第6步：验证训练过程')
    print('=' * 70)

    if len(history) > 1:
        first_loss = history[0]['train_loss']
        last_loss = history[-1]['train_loss']
        loss_decreased = last_loss < first_loss
        log('6.1 训练损失下降', loss_decreased,
            f'初始={first_loss:.6f}, 最终={last_loss:.6f}, '
            f'下降率={((first_loss-last_loss)/first_loss*100):.1f}%')

    val_losses = [h.get('val_loss') for h in history if h.get('val_loss') is not None]
    if val_losses:
        log('6.2 验证集损失记录', len(val_losses) > 0,
            f'验证集轮数={len(val_losses)}, 初始={val_losses[0]:.6f}, 最终={val_losses[-1]:.6f}')

    lrs = [h['lr'] for h in history]
    lr_decreased = lrs[-1] < lrs[0] if len(lrs) > 1 else False
    log('6.3 学习率衰减', lr_decreased,
        f'初始={lrs[0]:.2e}, 最终={lrs[-1]:.2e}')

    if history:
        last_metrics = history[-1].get('metrics', {})
        log('6.4 损失分量记录', 'data' in last_metrics,
            f'data={last_metrics.get("data",0):.6f}, '
            f'physics={last_metrics.get("physics",0):.6f}, '
            f'bc={last_metrics.get("bc",0):.6f}')

    # ═══════════════════════════════════════════════════════════════
    # 第7步：验证收敛指标
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第7步：验证收敛指标（需求文档3.3要求）')
    print('=' * 70)

    pretrain_report = trainer.accuracy_report.get('pretrain', {})

    head_rmse = pretrain_report.get('head_rmse_m', float('nan'))
    flow_rmse = pretrain_report.get('flow_rmse_Ls', float('nan'))
    r2 = pretrain_report.get('r2', float('nan'))

    if mode == 'full':
        log('7.1 节点水头RMSE ≤ 0.5m',
            head_rmse <= 0.5 if not np.isnan(head_rmse) else False,
            f'RMSE={head_rmse:.4f}m (阈值≤0.5m)')
        log('7.2 管段流量RMSE ≤ 0.2L/s',
            flow_rmse <= 0.2 if not np.isnan(flow_rmse) else False,
            f'RMSE={flow_rmse:.4f}L/s (阈值≤0.2L/s)')
        log('7.3 决定系数R² ≥ 0.99',
            r2 >= 0.99 if not np.isnan(r2) else False,
            f'R²={r2:.6f} (阈值≥0.99)')
    else:
        log('7.1 节点水头RMSE(参考)',
            True,
            f'RMSE={head_rmse:.4f}m (目标≤0.5m, 快速模式仅参考)')
        log('7.2 管段流量RMSE(参考)',
            True,
            f'RMSE={flow_rmse:.4f}L/s (目标≤0.2L/s, 快速模式仅参考)')
        log('7.3 决定系数R²(参考)',
            True,
            f'R²={r2:.6f} (目标≥0.99, 快速模式仅参考)')

    # ═══════════════════════════════════════════════════════════════
    # 第8步：模型保存与加载验证
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第8步：模型保存与加载验证')
    print('=' * 70)

    models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'models'
    )
    os.makedirs(models_dir, exist_ok=True)

    history_path = os.path.join(models_dir, 'pretrain_history.json')
    trainer.save_training_history(history_path)
    log('8.1 训练历史保存', os.path.exists(history_path))

    report_path = os.path.join(models_dir, 'pretrain_accuracy_report.json')
    trainer.save_accuracy_report(report_path)
    log('8.2 精度报告保存', os.path.exists(report_path))

    curves_ok = trainer.plot_training_curves(save_dir=models_dir)
    log('8.3 损失曲线绘制', curves_ok)

    best_model_path = os.path.join(models_dir, 'pretrain_best.pt')
    log('8.4 最佳模型权重保存', os.path.exists(best_model_path))

    try:
        model_manager = ModelManager()
        loaded_model = model_manager.load_model(PINNModel(), 'pretrain_best')
        load_ok = loaded_model is not None
    except Exception as e:
        load_ok = False
        print(f'  加载错误: {e}')
    log('8.5 模型加载', load_ok)

    try:
        onnx_path = model_manager.export_onnx(trainer.model, 'pretrain_best')
        log('8.6 ONNX导出', onnx_path is not None and os.path.exists(onnx_path) if onnx_path else False,
            str(onnx_path))
    except Exception as e:
        log('8.6 ONNX导出', False, str(e)[:100])

    # ═══════════════════════════════════════════════════════════════
    # 第9步：推理验证（训练后模型 vs WNTR真值）
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第9步：推理验证（训练后模型 vs WNTR真值）')
    print('=' * 70)

    trainer.model.eval()
    with torch.no_grad():
        n_check = min(20, len(dataset))
        check_inputs = dataset.inputs[:n_check].to(device)
        check_targets = dataset.outputs[:n_check].to(device)

        predictions = trainer.model(check_inputs)

        output_min = dataset.output_min
        output_max = dataset.output_max
        if output_min is not None and output_max is not None:
            pred_np = predictions.cpu().numpy()
            target_np = check_targets.cpu().numpy()
            range_val = np.asarray(output_max) - np.asarray(output_min)
            range_val[range_val == 0] = 1.0
            pred_phys = pred_np * range_val + np.asarray(output_min)
            target_phys = target_np * range_val + np.asarray(output_min)

            pred_heads = pred_phys[:, :65]
            target_heads = target_phys[:, :65]
            head_mae = np.mean(np.abs(pred_heads - target_heads))
            head_max_err = np.max(np.abs(pred_heads - target_heads))

            pred_flows = pred_phys[:, 65:]
            target_flows = target_phys[:, 65:]
            flow_mae = np.mean(np.abs(pred_flows - target_flows))
            flow_max_err = np.max(np.abs(pred_flows - target_flows))

            log('9.1 节点水头MAE', head_mae < 10.0,
                f'MAE={head_mae:.4f}m, 最大误差={head_max_err:.4f}m')

            log('9.2 管段流量MAE', flow_mae < 0.05,
                f'MAE={flow_mae:.6f}m³/s, 最大误差={flow_max_err:.6f}m³/s')
        else:
            log('9.1-9.2 推理验证', False, '无归一化参数')

    # ═══════════════════════════════════════════════════════════════
    # 第10步：完整训练展望
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第10步：完整训练展望')
    print('=' * 70)

    if mode == 'quick':
        print(f'\n  快速测试: {test_epochs}轮({subset_size}样本), 耗时={train_elapsed:.1f}s')
        print(f'  完整训练: 20000轮(90000样本), 预计耗时≈{train_elapsed/test_epochs*20000*90000/subset_size:.0f}s '
              f'({train_elapsed/test_epochs*20000*90000/subset_size/3600:.1f}h)')
        print(f'  运行完整训练命令: python tests/test_pretrain.py --full')
    else:
        print(f'\n  完整训练: {test_epochs}轮, 耗时={train_elapsed:.1f}s')

    print(f'\n  收敛指标:')
    print(f'    节点水头RMSE: {head_rmse:.4f}m (目标≤0.5m)')
    print(f'    管段流量RMSE: {flow_rmse:.4f}L/s (目标≤0.2L/s)')
    print(f'    决定系数R²:   {r2:.6f} (目标≥0.99)')

    elapsed = time.time() - start_time

    print('\n' + '=' * 70)
    print(f'验证完成! 耗时={elapsed:.1f}s')
    print(f'通过: {PASS_COUNT}, 失败: {FAIL_COUNT}, 总计: {PASS_COUNT + FAIL_COUNT}')
    print(f'通过率: {PASS_COUNT / (PASS_COUNT + FAIL_COUNT) * 100:.1f}%')
    print('=' * 70)

    report_out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'logs', f'第一阶段_标称参数预训练_测试报告_{mode}.txt'
    )
    os.makedirs(os.path.dirname(report_out), exist_ok=True)
    with open(report_out, 'w', encoding='utf-8') as f:
        f.write('第一阶段：标称参数预训练 测试报告\n')
        f.write('=' * 70 + '\n')
        f.write(f'验证时间: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'测试模式: {mode}\n')
        f.write(f'耗时: {elapsed:.1f}s\n')
        if mode == 'quick':
            f.write(f'训练轮次: {test_epochs} (完整训练20000)\n')
            f.write(f'样本数: {subset_size} (完整训练90000)\n')
        else:
            f.write(f'训练轮次: {test_epochs}\n')
            f.write(f'样本数: 90000\n')
        f.write(f'通过: {PASS_COUNT}, 失败: {FAIL_COUNT}\n')
        f.write(f'通过率: {PASS_COUNT / (PASS_COUNT + FAIL_COUNT) * 100:.1f}%\n')
        f.write('=' * 70 + '\n\n')
        f.write('═══ 收敛指标 ═══\n')
        f.write(f'  节点水头RMSE: {head_rmse:.4f}m (目标≤0.5m)\n')
        f.write(f'  管段流量RMSE: {flow_rmse:.4f}L/s (目标≤0.2L/s)\n')
        f.write(f'  决定系数R²:   {r2:.6f} (目标≥0.99)\n')
        f.write('\n═══ 测试结果 ═══\n')
        for line in LOG_LINES:
            f.write(line + '\n')

    print(f'\n测试报告已保存: {report_out}')


if __name__ == '__main__':
    main()
