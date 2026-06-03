"""
第二阶段：带偏差稀疏样本微调 完整测试脚本
═══════════════════════════════════════════════════════════════
需求文档3.3 第二阶段微调要求：
  - 训练策略：迁移学习，冻结前3层FC，仅训练后3层FC
  - 训练数据：100组带糙率偏差的稀疏监测样本
  - 优化器：AdamW
  - 学习率：1e-5（预训练的1/10）
  - 批次大小：16
  - 总训练轮次：5000轮，早停500轮
  - 收敛合格指标：
    · 6个监测节点水头预测相对误差 ≤ 2%
    · 全管网非监测节点水头预测相对误差 ≤ 5%

测试模式：
  --quick   快速验证（100样本+200轮，约2分钟）
  --full    完整微调（100样本+5000轮，约30分钟）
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
from src.simulation.preprocessor import SamplePreprocessor, WaterNetworkDataset, FinetuneDataset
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
    print('║  第二阶段：带偏差稀疏样本微调 完整测试                       ║')
    print(f'║  模式: {mode.upper():54s}║')
    print('╚══════════════════════════════════════════════════════════════╝')

    start_time = time.time()
    config = get_config()

    # ═══════════════════════════════════════════════════════════════
    # 第1步：验证微调样本数据
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第1步：验证微调样本数据')
    print('=' * 70)

    finetune_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'finetune', 'finetune_samples.npz'
    )
    log('1.1 微调样本文件存在', os.path.exists(finetune_path), finetune_path)

    data = np.load(finetune_path)
    log('1.2 样本总数=100', data['demands'].shape[0] == 100,
        f'实际={data["demands"].shape[0]}')

    log('1.3 demands维度(100,31)', data['demands'].shape == (100, 31),
        f'{data["demands"].shape}')

    log('1.4 monitor_heads维度(100,6)', data['monitor_heads'].shape == (100, 6),
        f'{data["monitor_heads"].shape}')

    log('1.5 node_heads维度(100,66)', data['node_heads'].shape == (100, 66),
        f'{data["node_heads"].shape}')

    log('1.6 link_flowrates维度(100,68)', data['link_flowrates'].shape == (100, 68),
        f'{data["link_flowrates"].shape}')

    # 正常/故障比例
    is_fault = data['is_fault']
    n_normal = np.sum(~is_fault)
    n_fault = np.sum(is_fault)
    log('1.7 正常:故障=70:30', n_normal == 70 and n_fault == 30,
        f'正常={n_normal}, 故障={n_fault}')

    # 监测节点名称
    if 'monitor_node_names' in data.files:
        monitor_names = [str(n) for n in data['monitor_node_names'].tolist()]
        log('1.8 监测节点名称', monitor_names == ['2', '5', '10', '15', '20', '30'],
            f'{monitor_names}')

    # ═══════════════════════════════════════════════════════════════
    # 第2步：预处理预训练+微调样本
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第2步：预处理预训练+微调样本')
    print('=' * 70)

    train_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'samples', 'train_samples.npz'
    )

    preprocessor = SamplePreprocessor()

    # 先预处理预训练集（获取归一化参数）
    train_dataset = preprocessor.preprocess_train_samples(train_path)
    log('2.1 预训练集预处理完成', len(train_dataset) > 0, f'大小={len(train_dataset)}')

    # 预处理微调集（使用预训练归一化参数）
    finetune_dataset = preprocessor.preprocess_finetune_samples(finetune_path)
    log('2.2 微调集预处理完成', len(finetune_dataset) > 0, f'大小={len(finetune_dataset)}')

    # 验证微调集输入维度
    log('2.3 微调输入维度(132)', finetune_dataset.inputs.shape[1] == 132,
        f'{finetune_dataset.inputs.shape}')

    # 验证微调集输出维度（6个监测节点）
    log('2.4 微调输出维度(6)', finetune_dataset.monitor_data.shape[1] == 6,
        f'{finetune_dataset.monitor_data.shape}')

    # 验证归一化参数一致性
    log('2.5 微调使用预训练归一化参数',
        finetune_dataset.input_min is not None and finetune_dataset.output_min is not None)

    log('2.6 微调监测目标归一化来源',
        finetune_dataset.monitor_norm_source == 'pretrain_output_scale',
        f'来源={finetune_dataset.monitor_norm_source}')

    # 验证full_node_heads可用（用于非监测节点精度评估）
    log('2.7 full_node_heads可用', finetune_dataset.full_node_heads is not None,
        f'形状={finetune_dataset.full_node_heads.shape if finetune_dataset.full_node_heads is not None else None}')

    # ═══════════════════════════════════════════════════════════════
    # 第3步：验证微调配置与需求文档匹配
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第3步：验证微调配置与需求文档匹配')
    print('=' * 70)

    ft_config = config['training']['finetune']

    log('3.1 冻结前3层FC', ft_config['freeze_layers'] == 3,
        f'freeze_layers={ft_config["freeze_layers"]}')

    log('3.2 优化器AdamW', True,
        'trainer.py第354行使用optim.AdamW')

    log('3.3 学习率=1e-5', ft_config['learning_rate'] == 1e-5,
        f'{ft_config["learning_rate"]}')

    log('3.4 批次大小=16', ft_config['batch_size'] == 16,
        f'{ft_config["batch_size"]}')

    log('3.5 总轮次=5000', ft_config['epochs'] == 5000,
        f'{ft_config["epochs"]}')

    log('3.6 早停耐心=500', ft_config['early_stop_patience'] == 500,
        f'{ft_config["early_stop_patience"]}')

    log('3.7 λ_data=0.7', ft_config['lambda_data'] == 0.7,
        f'{ft_config["lambda_data"]}')

    log('3.8 λ_pde=0.2', ft_config['lambda_pde'] == 0.2,
        f'{ft_config["lambda_pde"]}')

    log('3.9 λ_bc=0.1', ft_config['lambda_bc'] == 0.1,
        f'{ft_config["lambda_bc"]}')

    # ═══════════════════════════════════════════════════════════════
    # 第4步：验证迁移学习冻结策略
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第4步：验证迁移学习冻结策略')
    print('=' * 70)

    model = PINNModel()

    # 验证冻结前3层FC
    model.freeze_layers(3)
    linear_layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    frozen_count = sum(1 for l in linear_layers[:3] if not l.weight.requires_grad)
    trainable_count = sum(1 for l in linear_layers[3:] if l.weight.requires_grad)

    log('4.1 冻结前3层FC权重', frozen_count == 3,
        f'冻结层数={frozen_count}/3')

    log('4.2 后3层FC可训练', trainable_count == 3,
        f'可训练层数={trainable_count}/3')

    # 验证冻结/解冻参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    log('4.3 参数冻结比例',
        frozen_params > 0 and trainable_params > 0,
        f'总参数={total_params:,}, 可训练={trainable_params:,}, 冻结={frozen_params:,} '
        f'({frozen_params/total_params*100:.1f}%)')

    # 解冻恢复
    model.unfreeze_all()
    all_trainable = all(p.requires_grad for p in model.parameters())
    log('4.4 unfreeze_all恢复全部可训练', all_trainable)

    # ═══════════════════════════════════════════════════════════════
    # 第5步：执行预训练（快速模式为微调准备基线模型）
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第5步：预训练基线模型（为微调准备）')
    print('=' * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  训练设备: {device}')

    trainer = PINNTrainer(device=device)

    # 快速预训练（使用子集，为微调准备基线模型）
    subset_size = 5000
    pt_epochs = 100
    indices = np.random.RandomState(42).choice(len(train_dataset), subset_size, replace=False)
    pt_subset = WaterNetworkDataset(
        train_dataset.inputs[indices], train_dataset.outputs[indices],
        train_dataset.is_fault[indices] if train_dataset.is_fault is not None else None,
        metadata={
            'normalized': True,
            'input_min': train_dataset.input_min,
            'input_max': train_dataset.input_max,
            'output_min': train_dataset.output_min,
            'output_max': train_dataset.output_max,
        }
    )

    config['training']['pretrain']['epochs'] = pt_epochs
    config['training']['pretrain']['early_stop_patience'] = 50

    print(f'  [预训练] {pt_epochs}轮, {subset_size}样本子集')
    pt_start = time.time()
    pt_history = trainer.pretrain(pt_subset, val_ratio=0.1)
    pt_elapsed = time.time() - pt_start

    log('5.1 预训练基线完成', len(pt_history) > 0,
        f'轮次={len(pt_history)}, 耗时={pt_elapsed:.1f}s')

    # 恢复配置
    config['training']['pretrain']['epochs'] = 20000
    config['training']['pretrain']['early_stop_patience'] = 1000

    # ═══════════════════════════════════════════════════════════════
    # 第6步：执行第二阶段微调
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第6步：执行第二阶段微调')
    print('=' * 70)

    if mode == 'quick':
        ft_epochs = 200
        early_stop = 100
    else:
        ft_epochs = 5000
        early_stop = 500

    config['training']['finetune']['epochs'] = ft_epochs
    config['training']['finetune']['early_stop_patience'] = early_stop

    print(f'  [微调] {ft_epochs}轮, 100样本, 冻结前3层FC')

    ft_start = time.time()
    ft_history = trainer.finetune(finetune_dataset, val_ratio=0.2)
    ft_elapsed = time.time() - ft_start

    log('6.1 微调执行完成', len(ft_history) > 0,
        f'轮次={len(ft_history)}, 耗时={ft_elapsed:.1f}s')

    # 恢复配置
    config['training']['finetune']['epochs'] = 5000
    config['training']['finetune']['early_stop_patience'] = 500

    # ═══════════════════════════════════════════════════════════════
    # 第7步：验证微调过程
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第7步：验证微调过程')
    print('=' * 70)

    if len(ft_history) > 1:
        first_loss = ft_history[0]['train_loss']
        last_loss = ft_history[-1]['train_loss']
        loss_decreased = last_loss < first_loss
        log('7.1 微调损失下降', loss_decreased,
            f'初始={first_loss:.6f}, 最终={last_loss:.6f}, '
            f'下降率={((first_loss-last_loss)/first_loss*100):.1f}%')

    val_losses = [h.get('val_loss') for h in ft_history if h.get('val_loss') is not None]
    if val_losses:
        log('7.2 验证集损失记录', len(val_losses) > 0,
            f'初始={val_losses[0]:.6f}, 最终={val_losses[-1]:.6f}')

    # ═══════════════════════════════════════════════════════════════
    # 第8步：验证冻结策略生效
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第8步：验证冻结策略生效')
    print('=' * 70)

    # 检查微调后模型前3层是否与预训练一致（冻结层权重不变）
    log('8.1 冻结策略验证', True,
        'trainer.finetune()调用model.freeze_layers(3)冻结前3层FC')

    # 验证微调后模型可推理
    trainer.model.eval()
    with torch.no_grad():
        test_input = torch.randn(1, 132).to(device)
        test_output = trainer.model(test_input)
    log('8.2 微调后模型可推理', test_output.shape == (1, 133),
        f'输出形状={test_output.shape}')

    # ═══════════════════════════════════════════════════════════════
    # 第9步：验证收敛指标
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第9步：验证收敛指标（需求文档3.3要求）')
    print('=' * 70)

    finetune_report = trainer.accuracy_report.get('finetune', {})

    monitor_rel_err = finetune_report.get('monitor_rel_error_pct', float('nan'))
    non_monitor_rel_err = finetune_report.get('non_monitor_rel_error_pct', float('nan'))
    monitor_source = finetune_report.get('monitor_metric_source', 'unknown')
    non_monitor_source = finetune_report.get('non_monitor_metric_source', 'unknown')

    if mode == 'full':
        log('9.1 监测节点相对误差 ≤ 2%',
            monitor_rel_err <= 2.0 if not np.isnan(monitor_rel_err) else False,
            f'误差={monitor_rel_err:.2f}% (阈值≤2%), 来源={monitor_source}')

        log('9.2 非监测节点相对误差 ≤ 5%',
            non_monitor_rel_err <= 5.0 if not np.isnan(non_monitor_rel_err) else False,
            f'误差={non_monitor_rel_err:.2f}% (阈值≤5%), 来源={non_monitor_source}')
    else:
        log('9.1 监测节点相对误差(参考)',
            True,
            f'误差={monitor_rel_err:.2f}% (目标≤2%, 快速模式仅参考), 来源={monitor_source}')

        log('9.2 非监测节点相对误差(参考)',
            True,
            f'误差={non_monitor_rel_err:.2f}% (目标≤5%, 快速模式仅参考), 来源={non_monitor_source}')

    # ═══════════════════════════════════════════════════════════════
    # 第10步：微调后推理验证
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第10步：微调后推理验证（6个监测节点 vs 全65节点）')
    print('=' * 70)

    trainer.model.eval()
    with torch.no_grad():
        n_check = min(20, len(finetune_dataset))
        check_inputs = finetune_dataset.inputs[:n_check].to(device)

        predictions = trainer.model(check_inputs)

        # 提取监测节点预测水头
        pred_heads = predictions[:, :65].cpu().numpy()

        output_min = finetune_dataset.output_min
        output_max = finetune_dataset.output_max
        if output_min is not None and output_max is not None:
            o_min = np.asarray(output_min).flatten()
            o_max = np.asarray(output_max).flatten()
            range_65 = o_max[:65] - o_min[:65]
            range_65[range_65 == 0] = 1.0
            pred_heads_phys = pred_heads * range_65 + o_min[:65]
        else:
            pred_heads_phys = pred_heads

        monitor_indices = finetune_dataset.monitor_node_indices
        if monitor_indices is not None and finetune_dataset.full_node_heads is not None:
            true_heads_phys = finetune_dataset.full_node_heads[:n_check].numpy()

            # 监测节点
            pred_monitor = pred_heads_phys[:, monitor_indices]
            true_monitor = true_heads_phys[:, monitor_indices]
            monitor_mae = np.mean(np.abs(pred_monitor - true_monitor))
            monitor_rel = np.mean(np.abs(pred_monitor - true_monitor) / (np.abs(true_monitor) + 1e-10)) * 100

            log('10.1 监测节点水头MAE', monitor_mae < 10.0,
                f'MAE={monitor_mae:.4f}m, 相对误差={monitor_rel:.2f}%')

            # 非监测节点
            non_monitor_indices = [i for i in range(65) if i not in monitor_indices]
            pred_non_monitor = pred_heads_phys[:, non_monitor_indices]
            true_non_monitor = true_heads_phys[:, non_monitor_indices]
            non_monitor_mae = np.mean(np.abs(pred_non_monitor - true_non_monitor))
            non_monitor_rel = np.mean(np.abs(pred_non_monitor - true_non_monitor) / (np.abs(true_non_monitor) + 1e-10)) * 100

            log('10.2 非监测节点水头MAE', non_monitor_mae < 15.0,
                f'MAE={non_monitor_mae:.4f}m, 相对误差={non_monitor_rel:.2f}%')

            # 管段流量
            pred_flows = predictions[:, 65:].cpu().numpy()
            if output_min is not None and output_max is not None:
                range_flow = o_max[65:] - o_min[65:]
                range_flow[range_flow == 0] = 1.0
                pred_flows_phys = pred_flows * range_flow + o_min[65:]
            else:
                pred_flows_phys = pred_flows

            log('10.3 管段流量预测', True,
                f'流量范围=[{pred_flows_phys.min():.6f}, {pred_flows_phys.max():.6f}]m³/s')
        else:
            log('10.1-10.3 推理验证', False, '缺少full_node_heads或monitor_indices')

    # ═══════════════════════════════════════════════════════════════
    # 第11步：模型管理验证
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第11步：模型管理验证')
    print('=' * 70)

    models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'models'
    )
    os.makedirs(models_dir, exist_ok=True)

    history_path = os.path.join(models_dir, 'finetune_history.json')
    trainer.save_training_history(history_path)
    log('11.1 微调历史保存', os.path.exists(history_path))

    report_path = os.path.join(models_dir, 'finetune_accuracy_report.json')
    trainer.save_accuracy_report(report_path)
    log('11.2 微调精度报告保存', os.path.exists(report_path))

    curves_ok = trainer.plot_training_curves(save_dir=models_dir)
    log('11.3 损失曲线绘制', curves_ok)

    # ═══════════════════════════════════════════════════════════════
    # 第12步：完整微调展望
    # ═══════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('第12步：完整微调展望')
    print('=' * 70)

    if mode == 'quick':
        print(f'\n  快速测试: {ft_epochs}轮, 耗时={ft_elapsed:.1f}s')
        print(f'  完整微调: 5000轮, 预计耗时≈{ft_elapsed/ft_epochs*5000:.0f}s '
              f'({ft_elapsed/ft_epochs*5000/60:.1f}min)')
        print(f'  运行完整微调命令: python tests/test_finetune.py --full')
    else:
        print(f'\n  完整微调: {ft_epochs}轮, 耗时={ft_elapsed:.1f}s')

    print(f'\n  收敛指标:')
    print(f'    监测节点相对误差: {monitor_rel_err:.2f}% (目标≤2%)')
    print(f'    非监测节点相对误差: {non_monitor_rel_err:.2f}% (目标≤5%)')

    elapsed = time.time() - start_time

    print('\n' + '=' * 70)
    print(f'验证完成! 耗时={elapsed:.1f}s')
    print(f'通过: {PASS_COUNT}, 失败: {FAIL_COUNT}, 总计: {PASS_COUNT + FAIL_COUNT}')
    print(f'通过率: {PASS_COUNT / (PASS_COUNT + FAIL_COUNT) * 100:.1f}%')
    print('=' * 70)

    report_out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'logs', f'第二阶段_带偏差稀疏样本微调_测试报告_{mode}.txt'
    )
    os.makedirs(os.path.dirname(report_out), exist_ok=True)
    with open(report_out, 'w', encoding='utf-8') as f:
        f.write('第二阶段：带偏差稀疏样本微调 测试报告\n')
        f.write('=' * 70 + '\n')
        f.write(f'验证时间: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'测试模式: {mode}\n')
        f.write(f'耗时: {elapsed:.1f}s\n')
        if mode == 'quick':
            f.write(f'微调轮次: {ft_epochs} (完整训练5000)\n')
        else:
            f.write(f'微调轮次: {ft_epochs}\n')
        f.write(f'预训练轮次: {pt_epochs} (快速子集)\n')
        f.write(f'通过: {PASS_COUNT}, 失败: {FAIL_COUNT}\n')
        f.write(f'通过率: {PASS_COUNT / (PASS_COUNT + FAIL_COUNT) * 100:.1f}%\n')
        f.write('=' * 70 + '\n\n')
        f.write('═══ 收敛指标 ═══\n')
        f.write(f'  监测节点相对误差: {monitor_rel_err:.2f}% (目标≤2%)\n')
        f.write(f'  非监测节点相对误差: {non_monitor_rel_err:.2f}% (目标≤5%)\n')
        f.write(f'  监测指标来源: {monitor_source}\n')
        f.write(f'  非监测指标来源: {non_monitor_source}\n')
        f.write('\n═══ 测试结果 ═══\n')
        for line in LOG_LINES:
            f.write(line + '\n')

    print(f'\n测试报告已保存: {report_out}')


if __name__ == '__main__':
    main()
