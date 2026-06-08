import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import os
import time
import json
import signal
from src.pinn.pinn_model import PINNModel
from src.pinn.loss_function import PINNLossFunction
from src.pinn.model_manager import ModelManager
from src.config_loader import get_config


class PINNTrainer:
    """
    PINN两阶段训练器
    ══════════════════════════════════════════════════════════════════════════
    【两阶段模型训练功能】

    第一阶段：标称参数预训练（9万组样本）
      - 优化器：Adam (β1=0.9, β2=0.999)
      - 学习率：1e-4，余弦退火衰减（每5000轮衰减为0.5倍）
      - 批次大小：256，总轮次：20000，早停1000轮
      - L2权重衰减：1e-5
      - 收敛合格指标：
        · 节点水头RMSE ≤ 0.5m
        · 管段流量RMSE ≤ 0.2L/s
        · 决定系数R² ≥ 0.99

    第二阶段：带偏差稀疏样本微调（100组样本）
      - 迁移学习：冻结前3层，仅训练后3层
      - 优化器：AdamW
      - 学习率：1e-5（预训练的1/10）
      - 批次大小：16，总轮次：5000，早停500轮
      - 收敛合格指标：
        · 6个监测节点水头预测相对误差 ≤ 2%
        · 全管网非监测节点水头预测相对误差 ≤ 5%

    【模型管理功能】
      - 模型权重保存/加载（带版本管理）
      - 导出为ONNX格式
      - 训练过程损失曲线可视化
      - 精度指标实时展示与报告生成
    ══════════════════════════════════════════════════════════════════════════
    """

    def __init__(self, config=None, device=None):
        self.config = config or get_config()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.device.type == 'cuda':
            print(f"  GPU训练: {torch.cuda.get_device_name(0)}")
            gpu_mem = torch.cuda.get_device_properties(0).total_memory
            print(f"  GPU显存: {gpu_mem / 1024**3:.1f}GB")
        else:
            print(f"  CPU训练（安装CUDA版PyTorch可加速训练）")

        self.model = PINNModel(self.config).to(self.device)

        self.loss_fn = PINNLossFunction(self.config, mode='pretrain').to(self.device)

        self.model_manager = ModelManager(self.config)

        # ── 管网维度参数 ──
        pinn_cfg = self.config['pinn']
        self.num_total_nodes = pinn_cfg.get('num_total_nodes', 65)
        self.num_pipes = pinn_cfg.get('num_pipes', 68)
        self.num_original_nodes = pinn_cfg.get('num_original_nodes', 31)

        # ── 监测节点索引 ──
        # 不再使用int(name)-2的硬编码算术，
        # 而是从拓扑信息中通过节点名查找索引，确保与实际节点顺序一致
        monitor_node_names = self.config['network'].get('monitor_nodes',
                                                         ['2', '5', '10', '15', '20', '30'])
        from src.pinn.pinn_model import build_hanoi_topology
        topo = build_hanoi_topology()
        node_names = topo.get('node_names', [])
        if len(node_names) == self.num_total_nodes:
            self.monitor_node_indices = [node_names.index(name) for name in monitor_node_names
                                          if name in node_names]
        else:
            self.monitor_node_indices = [int(name) - 2 for name in monitor_node_names]

        # ── 训练历史记录 ──
        self.train_history = {'pretrain': [], 'finetune': []}

        # ── 精度报告 ──
        self.accuracy_report = {'pretrain': {}, 'finetune': {}}

    def _pass_norm_params_to_loss_fn(self, dataset):
        """从数据集中提取归一化参数并传递给损失函数"""
        output_min = self._get_dataset_attr(dataset, 'output_min')
        output_max = self._get_dataset_attr(dataset, 'output_max')
        input_min = self._get_dataset_attr(dataset, 'input_min')
        input_max = self._get_dataset_attr(dataset, 'input_max')
        if output_min is not None and output_max is not None:
            self.loss_fn.set_norm_params(output_min, output_max, input_min, input_max)
            self._norm_bounds = {
                'output_min': np.asarray(output_min),
                'output_max': np.asarray(output_max),
                'input_min': np.asarray(input_min) if input_min is not None else None,
                'input_max': np.asarray(input_max) if input_max is not None else None,
            }
            return True
        return False

    def persist_norm_params(self, filepath=None):
        """将当前训练用归一化参数写入 NPZ，供推理/测试集与训练保持一致。"""
        if not getattr(self, '_norm_bounds', None):
            return None
        filepath = filepath or self.config.get('training', {}).get('pretrain', {}).get(
            'norm_params_path', 'data/samples/norm_params.npz')
        if not os.path.isabs(filepath):
            filepath = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), filepath)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        payload = {}
        for key in ('input_min', 'input_max', 'output_min', 'output_max'):
            val = self._norm_bounds.get(key)
            if val is not None:
                payload[key] = np.asarray(val)
        if not payload:
            return None
        np.savez(filepath, **payload)
        self.norm_params_path = filepath
        return filepath

    def _get_norm_params_dict(self, dataset):
        """从数据集 metadata 提取归一化参数字典（用于随模型保存）"""
        output_min = self._get_dataset_attr(dataset, 'output_min')
        output_max = self._get_dataset_attr(dataset, 'output_max')
        input_min = self._get_dataset_attr(dataset, 'input_min')
        input_max = self._get_dataset_attr(dataset, 'input_max')
        if output_min is None or output_max is None:
            return None
        params = {
            'output_min': np.asarray(output_min),
            'output_max': np.asarray(output_max),
        }
        if input_min is not None:
            params['input_min'] = np.asarray(input_min)
        if input_max is not None:
            params['input_max'] = np.asarray(input_max)
        return params

    @staticmethod
    def _unwrap_dataset(dataset):
        """从Subset中递归取出基础数据集对象"""
        base = dataset
        while hasattr(base, 'dataset'):
            base = base.dataset
        return base

    def _get_dataset_attr(self, dataset, attr_name, default=None):
        """安全读取数据集属性（兼容Subset包装）"""
        base = self._unwrap_dataset(dataset)
        return getattr(base, attr_name, default)

    def _split_dataset(self, dataset, val_ratio):
        """
        按比例划分训练/验证集
        返回：(train_dataset, val_dataset_or_none)
        """
        n_total = len(dataset)
        if n_total <= 0:
            raise ValueError('数据集为空，无法训练')

        if n_total < 2 or val_ratio <= 0:
            return dataset, None

        n_val = max(1, int(round(n_total * val_ratio)))
        n_val = min(n_val, n_total - 1)
        n_train = n_total - n_val

        seed = self.config.get('simulation', {}).get('random_seed', 42)
        generator = torch.Generator().manual_seed(seed)
        train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=generator)
        return train_ds, val_ds

    @staticmethod
    def _denormalize_array(data, data_min, data_max):
        """将Min-Max归一化数据反归一化"""
        if data_min is None or data_max is None:
            return data
        data_min = np.asarray(data_min)
        data_max = np.asarray(data_max)
        range_val = data_max - data_min
        range_val[range_val == 0] = 1.0
        return data * range_val + data_min

    @staticmethod
    def _is_compatible_state_dict(state_dict):
        """判断 checkpoint 是否与当前双输出头架构兼容"""
        return ('head_output.weight' in state_dict
                and 'flow_output.weight' in state_dict)

    def _get_pretrain_targets(self):
        """需求文档 3.3.1 预训练收敛阈值"""
        pt = self.config['training']['pretrain']
        return {
            'head_rmse_m': float(pt.get('head_rmse_target_m', 0.5)),
            'flow_rmse_Ls': float(pt.get('flow_rmse_target_Ls', 0.2)),
            'r2': float(pt.get('r2_target', 0.99)),
        }

    def _get_finetune_targets(self):
        """需求文档 3.3.2 微调收敛阈值"""
        ft = self.config['training']['finetune']
        return {
            'monitor_mape_pct': float(ft.get('monitor_mape_target_pct', 2.0)),
            'non_monitor_mape_pct': float(ft.get('non_monitor_mape_target_pct', 5.0)),
        }

    @staticmethod
    def _r2_score(pred, target):
        ss_res = np.sum((pred - target) ** 2)
        ss_tot = np.sum((target - np.mean(target, axis=0, keepdims=True)) ** 2)
        return float(1.0 - ss_res / max(ss_tot, 1e-10))

    def _pretrain_converged(self, acc):
        """是否达到预训练验收指标"""
        if not acc.get('used_physical_denorm'):
            return False
        t = self._get_pretrain_targets()
        return (
            acc.get('head_rmse', float('inf')) <= t['head_rmse_m']
            and acc.get('flow_rmse_Ls', float('inf')) <= t['flow_rmse_Ls']
            and acc.get('head_r2', 0.0) >= t['r2']
            and acc.get('flow_r2', 0.0) >= t['r2']
        )

    def _flow_metric_score(self, acc):
        if not acc.get('used_physical_denorm'):
            return float('inf')
        pt = self.config['training']['pretrain']
        w_n = float(pt.get('flow_score_normal_weight', 0.35))
        w_f = float(pt.get('flow_score_fault_weight', 0.65))
        nm = acc.get('normal_metrics') or {}
        fm = acc.get('fault_metrics') or {}
        nf = nm.get('flow_rmse_Ls', acc.get('flow_rmse_Ls', float('inf')))
        ff = fm.get('flow_rmse_Ls', acc.get('flow_rmse_Ls', float('inf')))
        return w_n * float(nf) + w_f * float(ff)

    def _build_pretrain_optimizer(self, pt_config, flow_boost=False, lr=None):
        base_lr = float(lr if lr is not None else pt_config['learning_rate'])
        backbone, head, flow = self.model.get_pretrain_param_groups()
        if flow_boost:
            scales = pt_config.get('flow_boost_lr_scales', {'backbone': 0.15, 'head': 0.4, 'flow': 3.0})
        else:
            scales = pt_config.get('pretrain_lr_scales', {'backbone': 1.0, 'head': 1.0, 'flow': 1.5})
        groups = []
        if backbone:
            groups.append({'params': backbone, 'lr': base_lr * float(scales.get('backbone', 1.0))})
        if head:
            groups.append({'params': head, 'lr': base_lr * float(scales.get('head', 1.0))})
        if flow:
            groups.append({'params': flow, 'lr': base_lr * float(scales.get('flow', 1.0))})
        return optim.Adam(groups, lr=base_lr, betas=(0.9, 0.999), weight_decay=pt_config['weight_decay'])

    def _init_ema_teacher(self, decay=0.995):
        import copy
        self._ema_teacher = copy.deepcopy(self.model)
        self._ema_teacher.to(self.device)
        for p in self._ema_teacher.parameters():
            p.requires_grad = False
        self._ema_teacher.eval()
        self._ema_decay = float(decay)

    def _update_ema_teacher(self):
        teacher = getattr(self, '_ema_teacher', None)
        if teacher is None:
            return
        d = getattr(self, '_ema_decay', 0.995)
        with torch.no_grad():
            for ema_p, model_p in zip(teacher.parameters(), self.model.parameters()):
                ema_p.data.mul_(d).add_(model_p.data, alpha=1.0 - d)

    def _safe_load_optimizer_scheduler(self, optimizer, scheduler, ckpt):
        if ckpt is None:
            return
        if 'optimizer_state_dict' in ckpt:
            try:
                ckpt_groups = ckpt['optimizer_state_dict'].get('param_groups', [])
                if len(ckpt_groups) != len(optimizer.param_groups):
                    raise ValueError('param_groups count mismatch')
                for cg, og in zip(ckpt_groups, optimizer.param_groups):
                    if len(cg.get('params', [])) != len(og.get('params', [])):
                        raise ValueError('trainable param count mismatch')
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            except (ValueError, KeyError) as e:
                print(f'  [WARN] 优化器状态未恢复: {e}')
        if scheduler is not None and 'scheduler_state_dict' in ckpt:
            try:
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            except Exception as e:
                print(f'  [WARN] 调度器状态未恢复: {e}')

    def _activate_flow_boost(self, pt_config, acc):
        self._init_ema_teacher(float(pt_config.get('head_ema_decay', 0.995)))
        self.loss_fn.set_head_teacher(self._ema_teacher)
        self.loss_fn.set_flow_boost(
            True,
            alpha_flow_scale=float(pt_config.get('flow_boost_alpha_flow_scale', 2.0)),
            head_guard_weight=float(pt_config.get('flow_boost_head_guard_weight', 0.5)),
        )
        pde_scale = float(pt_config.get('flow_boost_lambda_pde_scale', 0.15))
        self.loss_fn.set_loss_weight_scales(lambda_pde_scale=pde_scale, lambda_bc_scale=pde_scale)
        lr = float(pt_config.get('flow_boost_learning_rate', pt_config['learning_rate'] * 0.5))
        optimizer = self._build_pretrain_optimizer(pt_config, flow_boost=True, lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=pt_config['cosine_decay_period'],
            eta_min=lr * pt_config['cosine_decay_factor'],
        )
        print(
            f'  [FLOW-BOOST] Head RMSE={acc.get("head_rmse", 0):.4f}m, '
            f'alpha_flow x{pt_config.get("flow_boost_alpha_flow_scale", 2.0)}, '
            f'head_guard={pt_config.get("flow_boost_head_guard_weight", 0.5)}, lr={lr:.2e}'
        )
        return optimizer, scheduler

    def _finetune_converged(self, acc):
        """是否达到微调验收指标"""
        t = self._get_finetune_targets()
        monitor_ok = acc.get('monitor_mape_pct', float('inf')) <= t['monitor_mape_pct']
        non_monitor = acc.get('non_monitor_mape_pct', float('nan'))
        if np.isnan(non_monitor):
            return monitor_ok
        return monitor_ok and non_monitor <= t['non_monitor_mape_pct']

    def _ensure_pretrain_weights_for_finetune(self, resume=False):
        """
        微调前加载预训练权重；resume 时校验 checkpoint 架构，不兼容则回退 pretrain_best
        """
        if resume:
            ckpt = self.load_checkpoint('finetune')
            if ckpt is not None and self._is_compatible_state_dict(ckpt['model_state_dict']):
                self.model.load_state_dict(ckpt['model_state_dict'])
                print('  微调：从兼容的 finetune checkpoint 恢复')
                return ckpt
            if ckpt is not None:
                print('  微调 checkpoint 架构不兼容（旧版单输出层），将加载 pretrain_best 重新微调')

        if self.model_manager.get_latest_version('pretrain_best') is not None:
            self.model = self.model_manager.load_model(self.model, 'pretrain_best')
            print('  微调：已加载 pretrain_best 作为初始权重')
        else:
            print('  警告：未找到 pretrain_best，微调从当前随机/未完成权重开始')
        return None

    # ══════════════════════════════════════════════════════════════
    #  3.3.1 第一阶段：标称参数预训练
    # ══════════════════════════════════════════════════════════════

    def pretrain(self, train_dataset, val_ratio=0.1, resume=False):
        """
        第一阶段：标称参数预训练
        ══════════════════════════════════════════════════════════════
        【预训练配置】
          训练数据：9万组标称参数预训练集样本
          优化器：Adam (β1=0.9, β2=0.999)
          学习率：1e-4，余弦退火衰减（每5000轮衰减为0.5倍）
          批次大小：256
          总训练轮次：20000轮
          早停机制：验证集损失连续1000轮无下降则终止
          正则化：L2权重衰减系数1e-5
          收敛合格指标：
            - 节点水头RMSE ≤ 0.5m
            - 管段流量RMSE ≤ 0.2L/s
            - 决定系数R² ≥ 0.99

        【断点续训】
          resume=True时，从上次保存的checkpoint继续训练
          checkpoint包含：模型权重、优化器状态、调度器状态、epoch、
          最佳验证损失、早停计数器、训练历史
        ══════════════════════════════════════════════════════════════
        """
        pt_config = self.config['training']['pretrain']
        self.loss_fn.set_mode('pretrain')
        self.model.unfreeze_all()

        if self._pass_norm_params_to_loss_fn(train_dataset):
            print(f"  归一化参数已传递给损失函数")
            norm_path = self.persist_norm_params()
            if norm_path:
                print(f"  归一化参数已保存: {norm_path}")
        else:
            print(f"  ⚠ 数据集缺少归一化参数，物理损失将在归一化空间计算（可能导致训练不收敛）")

        # ── 数据集划分：训练集 + 验证集（小数据集自动容错）──
        train_ds, val_ds = self._split_dataset(train_dataset, val_ratio=val_ratio)
        n_train = len(train_ds)
        n_val = len(val_ds) if val_ds is not None else 0

        train_loader = DataLoader(
            train_ds, batch_size=pt_config['batch_size'],
            shuffle=True, num_workers=0, drop_last=False,
        )
        if hasattr(train_ds, 'dataset') and hasattr(train_ds.dataset, 'is_fault'):
            base_ds = train_ds.dataset
            if getattr(base_ds, 'is_fault', None) is not None:
                is_fault_full = base_ds.is_fault.numpy() if torch.is_tensor(base_ds.is_fault) else base_ds.is_fault
                subset_indices = train_ds.indices if hasattr(train_ds, 'indices') else list(range(len(train_ds)))
                is_fault_arr = is_fault_full[subset_indices]
                normal_count = int((~is_fault_arr).sum())
                fault_count = int(is_fault_arr.sum())
                target_ratio = pt_config.get('fault_oversample_ratio', 0.5)
                if fault_count > 0 and normal_count > 0:
                    weight_normal = 1.0 / normal_count
                    weight_fault = (target_ratio / (1.0 - target_ratio)) * (1.0 / fault_count)
                    sample_weights = np.where(is_fault_arr, weight_fault, weight_normal).astype(np.float64)
                    sampler = torch.utils.data.WeightedRandomSampler(
                        weights=torch.from_numpy(sample_weights),
                        num_samples=len(sample_weights),
                        replacement=True,
                    )
                    train_loader = DataLoader(
                        train_ds, batch_size=pt_config['batch_size'],
                        sampler=sampler, num_workers=0, drop_last=False,
                    )
                    actual_fault_ratio = float(fault_count * weight_fault) / (
                        normal_count * weight_normal + fault_count * weight_fault)
                    print(f"  故障过采样: 正常{normal_count}组, 故障{fault_count}组, 批次内≈{actual_fault_ratio*100:.1f}%")
        val_loader = None
        if val_ds is not None:
            val_loader = DataLoader(val_ds, batch_size=pt_config['batch_size'],
                                    shuffle=False, num_workers=0)

        self._ema_teacher = None
        flow_boost_active = False
        best_flow_score = float('inf')

        optimizer = self._build_pretrain_optimizer(pt_config, flow_boost=False)

        # ── 学习率调度：余弦退火（每5000轮衰减为0.5倍）──
        # 需求：初始lr=1e-4，每5000轮衰减为0.5倍
        # CosineAnnealingLR: T_max=5000, eta_min=1e-4*0.5=5e-5
        # 每个epoch末尾调用scheduler.step()，5000轮后lr从1e-4余弦降至5e-5
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=pt_config['cosine_decay_period'],
            eta_min=pt_config['learning_rate'] * pt_config['cosine_decay_factor']
        )

        best_eval_loss = float('inf')
        patience_counter = 0
        start_epoch = 0
        start_time = time.time()
        eval_split_name = 'val' if val_loader is not None else 'train'
        metric_interval = int(pt_config.get('metric_eval_interval', 100))
        acc_loader = val_loader if val_loader is not None else DataLoader(
            train_dataset,
            batch_size=pt_config['batch_size'],
            shuffle=False,
            num_workers=0,
        )

        # ── 断点续训：加载checkpoint ──
        if resume:
            ckpt = self.load_checkpoint('pretrain')
            if ckpt is not None:
                self.model.load_state_dict(ckpt['model_state_dict'])
                start_epoch = ckpt['epoch'] + 1
                flow_boost_active = bool(ckpt.get('flow_boost_active', False))
                best_flow_score = ckpt.get('best_flow_score', float('inf'))
                if flow_boost_active:
                    lr = float(pt_config.get('flow_boost_learning_rate', pt_config['learning_rate'] * 0.5))
                    optimizer = self._build_pretrain_optimizer(pt_config, flow_boost=True, lr=lr)
                    scheduler = optim.lr_scheduler.CosineAnnealingLR(
                        optimizer,
                        T_max=pt_config['cosine_decay_period'],
                        eta_min=lr * pt_config['cosine_decay_factor'],
                    )
                    self._init_ema_teacher(float(pt_config.get('head_ema_decay', 0.995)))
                    self._ema_teacher.load_state_dict(self.model.state_dict())
                    self.loss_fn.set_head_teacher(self._ema_teacher)
                    self.loss_fn.set_flow_boost(
                        True,
                        alpha_flow_scale=float(pt_config.get('flow_boost_alpha_flow_scale', 2.0)),
                        head_guard_weight=float(pt_config.get('flow_boost_head_guard_weight', 0.5)),
                    )
                    pde_scale = float(pt_config.get('flow_boost_lambda_pde_scale', 0.15))
                    self.loss_fn.set_loss_weight_scales(lambda_pde_scale=pde_scale, lambda_bc_scale=pde_scale)
                else:
                    optimizer = self._build_pretrain_optimizer(pt_config, flow_boost=False)
                    scheduler = optim.lr_scheduler.CosineAnnealingLR(
                        optimizer,
                        T_max=pt_config['cosine_decay_period'],
                        eta_min=pt_config['learning_rate'] * pt_config['cosine_decay_factor'],
                    )
                self._safe_load_optimizer_scheduler(optimizer, scheduler, ckpt)
                if (not flow_boost_active
                        and pt_config.get('balanced_flow_enabled', True)
                        and pt_config.get('flow_boost_force_if_head_ready', True)):
                    acc_boot = self._compute_pretrain_accuracy(acc_loader)
                    trigger_m = float(pt_config.get('flow_boost_trigger_head_rmse_m', 0.35))
                    if (acc_boot.get('used_physical_denorm')
                            and acc_boot.get('head_rmse', 999) <= trigger_m):
                        optimizer, scheduler = self._activate_flow_boost(pt_config, acc_boot)
                        flow_boost_active = True
                        best_flow_score = float('inf')
                # 从checkpoint恢复best_eval_loss，但需验证有效性
                ckpt_best = ckpt.get('best_eval_loss', float('inf'))
                if ckpt_best <= 0 or ckpt_best == float('inf'):
                    best_eval_loss = float('inf')
                    patience_counter = 0
                    print(f"  ⚠ checkpoint中best_eval_loss无效({ckpt_best})，已重置")
                else:
                    best_eval_loss = ckpt_best
                    patience_counter = ckpt.get('patience_counter', 0)
                self.train_history['pretrain'] = ckpt.get('train_history', [])
                print(f"  从epoch {start_epoch}恢复预训练（最佳{eval_split_name}损失: {best_eval_loss:.6f}, "
                      f"patience: {patience_counter}）")
                self._reset_stale_best_eval_on_resume = True
            else:
                print("  未找到预训练checkpoint，从头开始训练")

        print(f"{'='*70}")
        print(f"开始预训练（第一阶段）")
        print(f"  设备：{self.device}")
        print(f"  训练集：{n_train}，验证集：{n_val}")
        print(f"  优化器：Adam (lr={pt_config['learning_rate']}, weight_decay={pt_config['weight_decay']})")
        print(f"  学习率调度：余弦退火 (T_max={pt_config['cosine_decay_period']}, eta_min={pt_config['learning_rate']*pt_config['cosine_decay_factor']})")
        print(f"  批次大小：{pt_config['batch_size']}，总轮次：{pt_config['epochs']}")
        print(f"  起始轮次：{start_epoch}，早停耐心：{pt_config['early_stop_patience']}轮（基于{eval_split_name}_loss）")
        pinn_cfg = self.config.get('pinn', {})
        print(f"  损失权重: λ_data={pt_config['lambda_data']}, λ_pde={pt_config['lambda_pde']}, "
              f"λ_bc={pt_config['lambda_bc']} | α_head={pinn_cfg.get('alpha_head', 1)}, "
              f"α_flow={pinn_cfg.get('alpha_flow', 1)}, Huber流量={pinn_cfg.get('use_huber_flow_loss', False)}, "
              f"log物理流量={pinn_cfg.get('use_flow_log_physical_loss', False)}, "
              f"物理流量损失={pinn_cfg.get('use_physical_flow_loss', False)}")
        if pt_config.get('balanced_flow_enabled', True):
            print(
                f'  平衡流量: epoch>={pt_config.get("flow_boost_min_epoch", 5000)} 且 '
                f'Head<={pt_config.get("flow_boost_trigger_head_rmse_m", 0.35)}m 时强化流量'
            )
        tgt = self._get_pretrain_targets()
        print(f"  验收目标：水头RMSE≤{tgt['head_rmse_m']}m, 流量RMSE≤{tgt['flow_rmse_Ls']}L/s, R²≥{tgt['r2']}")
        print(f"  断点续训：{'是' if resume and start_epoch > 0 else '否'}")
        print(f"{'='*70}")

        last_epoch = start_epoch - 1
        _interrupted = False

        def _signal_handler(signum, frame):
            nonlocal _interrupted
            _interrupted = True
            print(f"\n收到中断信号，正在保存checkpoint...")

        original_handler = signal.signal(signal.SIGINT, _signal_handler)
        reset_stale_best = getattr(self, '_reset_stale_best_eval_on_resume', False)
        flow_metric_interval = int(pt_config.get('flow_metric_eval_interval', metric_interval))

        def _pretrain_ckpt_extra():
            return {'flow_boost_active': flow_boost_active, 'best_flow_score': best_flow_score}

        for epoch in range(start_epoch, pt_config['epochs']):
            self.loss_fn.set_train_epoch(epoch)
            self.model.train()
            epoch_loss = 0.0
            epoch_metrics = {'data': 0.0, 'physics': 0.0, 'bc': 0.0,
                             'mass': 0.0, 'energy': 0.0, 'leak': 0.0}
            num_batches = 0

            for batch_idx, batch_data in enumerate(train_loader):
                if len(batch_data) == 3:
                    inputs, targets, _ = batch_data
                else:
                    inputs, targets = batch_data

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                predictions = self.model(inputs)
                loss, metrics = self.loss_fn(predictions, targets, inputs)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += metrics['total']
                for key in epoch_metrics:
                    if key in metrics:
                        epoch_metrics[key] += metrics[key]
                num_batches += 1

            avg_loss = epoch_loss / max(num_batches, 1)
            for key in epoch_metrics:
                epoch_metrics[key] /= max(num_batches, 1)

            scheduler.step()
            if flow_boost_active:
                self._update_ema_teacher()

            # ── 评估集评估（优先验证集）──
            if val_loader is not None:
                eval_loss, eval_metrics = self._validate_with_metrics(val_loader)
            else:
                eval_loss = avg_loss
                eval_metrics = dict(epoch_metrics)
                eval_metrics['total'] = avg_loss

            # ── 记录训练历史 ──
            self.train_history['pretrain'].append({
                'epoch': epoch,
                'train_loss': avg_loss,
                'val_loss': eval_loss if val_loader is not None else None,
                'metrics': epoch_metrics,
                'lr': optimizer.param_groups[0]['lr']
            })

            # 损失函数/权重变更后续训时，首轮 val_loss 往往远大于历史 best_eval_loss
            if reset_stale_best and eval_loss > best_eval_loss * 1.5:
                print(
                    f"  ⚠ 当前{eval_split_name}_loss({eval_loss:.4f}) 与 checkpoint 中旧损失({best_eval_loss:.6f}) "
                    f"不可比（损失公式/权重已变更），已重置 best_eval_loss / patience"
                )
                if eval_loss > 100.0:
                    print(
                        f"     提示: 若 val_loss 仍>100，多为物理流量项在流量 RMSE≈5L/s 时偏大；"
                        f"请关注 [精度] 中的 Flow RMSE(L/s)，勿与旧版 0.02 量级的 val_loss 对比"
                    )
                best_eval_loss = float('inf')
                patience_counter = 0
                reset_stale_best = False

            # ── 保存最佳模型（验证集损失下降时）──
            if best_eval_loss == float('inf'):
                min_delta = 0.0
            else:
                min_delta = best_eval_loss * 0.0001
            if eval_loss < best_eval_loss - min_delta:
                best_eval_loss = eval_loss
                patience_counter = 0
                acc_snapshot = self._compute_pretrain_accuracy(acc_loader)
                norm_params = self._get_norm_params_dict(train_dataset)
                metrics_save = dict(eval_metrics)
                metrics_save['head_rmse_m'] = acc_snapshot.get('head_rmse')
                metrics_save['flow_rmse_Ls'] = acc_snapshot.get('flow_rmse_Ls')
                metrics_save['head_r2'] = acc_snapshot.get('head_r2')
                metrics_save['flow_r2'] = acc_snapshot.get('flow_r2')
                metrics_save['converged'] = self._pretrain_converged(acc_snapshot)
                self.model_manager.save_model(
                    self.model, 'pretrain_best',
                    epoch=epoch, val_loss=eval_loss,
                    metrics=metrics_save, norm_params=norm_params,
                )
                if metrics_save.get('converged'):
                    print(f"  ★ 预训练验收指标已达标（epoch {epoch+1}），已保存 pretrain_best")
            else:
                patience_counter += 1

            if (pt_config.get('balanced_flow_enabled', True)
                    and not flow_boost_active
                    and (epoch + 1) >= int(pt_config.get('flow_boost_min_epoch', 5000))
                    and (epoch + 1) % 200 == 0):
                acc_trigger = self._compute_pretrain_accuracy(acc_loader)
                trigger_m = float(pt_config.get('flow_boost_trigger_head_rmse_m', 0.35))
                if (acc_trigger.get('used_physical_denorm')
                        and acc_trigger.get('head_rmse', 999) <= trigger_m):
                    optimizer, scheduler = self._activate_flow_boost(pt_config, acc_trigger)
                    flow_boost_active = True
                    best_flow_score = float('inf')

            if (pt_config.get('save_best_flow_model', False)
                    and (epoch + 1) % flow_metric_interval == 0):
                flow_acc = self._compute_pretrain_accuracy(acc_loader)
                flow_score = self._flow_metric_score(flow_acc)
                if flow_score < best_flow_score:
                    best_flow_score = flow_score
                    norm_params = self._get_norm_params_dict(train_dataset)
                    self.model_manager.save_model(
                        self.model, 'pretrain_best_flow',
                        epoch=epoch, val_loss=eval_loss,
                        metrics={
                            'flow_score': flow_score,
                            'flow_rmse_Ls': flow_acc.get('flow_rmse_Ls'),
                            'head_rmse_m': flow_acc.get('head_rmse'),
                        },
                        norm_params=norm_params,
                    )
                    print(
                        f'  [FLOW-BEST] epoch {epoch + 1}: score={flow_score:.4f} L/s, '
                        f'Flow={flow_acc.get("flow_rmse_Ls", 0):.4f}, '
                        f'Head={flow_acc.get("head_rmse", 0):.4f}m'
                    )

            # ── 定期打印训练进度 ──
            if (epoch + 1) % metric_interval == 0:
                elapsed = time.time() - start_time
                phase = '流量强化' if flow_boost_active else '联合'
                print(f"Epoch {epoch+1}/{pt_config['epochs']} [{phase}] | "
                      f"Train: {avg_loss:.6f} | {eval_split_name.capitalize()}: {eval_loss:.6f} | "
                      f"Data: {epoch_metrics['data']:.4f} | PDE: {epoch_metrics['physics']:.4f} | "
                      f"BC: {epoch_metrics['bc']:.4f} | "
                      f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                      f"Time: {elapsed:.1f}s")

            # ── 定期计算精度指标（需求文档验收 RMSE / R²）──
            if (epoch + 1) % 200 == 0:
                acc = self._compute_pretrain_accuracy(acc_loader)
                conv = self._pretrain_converged(acc)
                print(f"  [精度] Head RMSE: {acc['head_rmse']:.4f}m | Flow RMSE: {acc['flow_rmse_Ls']:.4f}L/s")
                print(f"         Head R²: {acc.get('head_r2', 0):.6f} | Flow R²: {acc.get('flow_r2', 0):.6f} | 综合R²: {acc['r2']:.6f}")
                print(f"         验收: {'达标' if conv else '未达标'} | Val_loss: {eval_loss:.6f}")
                if acc['normal_metrics']:
                    nm = acc['normal_metrics']
                    print(f"         正常工况({nm.get('count',0)}组): Head RMSE={nm['head_rmse']:.4f}m, Flow RMSE={nm['flow_rmse_Ls']:.4f}L/s")
                if acc['fault_metrics']:
                    fm = acc['fault_metrics']
                    print(f"         故障工况({fm.get('count',0)}组): Head RMSE={fm['head_rmse']:.4f}m, Flow RMSE={fm['flow_rmse_Ls']:.4f}L/s")

            # ── 早停：验证集损失连续 early_stop_patience 轮无下降则终止 ──
            if patience_counter >= pt_config['early_stop_patience']:
                print(f"早停触发：{eval_split_name}损失连续{pt_config['early_stop_patience']}轮无下降")
                self.save_checkpoint(
                    'pretrain', epoch, optimizer, scheduler,
                    best_eval_loss, patience_counter, extra_state=_pretrain_ckpt_extra(),
                )
                break

            if _interrupted:
                print(f"训练被中断，保存checkpoint并退出...")
                self.save_checkpoint(
                    'pretrain', epoch, optimizer, scheduler,
                    best_eval_loss, patience_counter, extra_state=_pretrain_ckpt_extra(),
                )
                break

            # ── 定期保存checkpoint（每200轮）──
            if (epoch + 1) % 200 == 0:
                self.save_checkpoint(
                    'pretrain', epoch, optimizer, scheduler,
                    best_eval_loss, patience_counter, extra_state=_pretrain_ckpt_extra(),
                )

            last_epoch = epoch

        signal.signal(signal.SIGINT, original_handler)

        # ── 加载最佳模型（若已保存）──
        if self.model_manager.get_latest_version('pretrain_best') is not None:
            self.model = self.model_manager.load_model(self.model, 'pretrain_best')
        if self.model_manager.get_latest_version('pretrain_best_flow') is not None:
            print('  提示: 流量最优权重见 pretrain_best_flow，漏损推理可优先加载')

        self.persist_norm_params()

        # ── 生成预训练精度报告 ──
        final_loader = val_loader if val_loader is not None else train_loader
        final_acc = self._compute_pretrain_accuracy(final_loader)

        # 未反归一化时阈值判定无效
        denorm_ok = final_acc.get('used_physical_denorm', False)
        tgt = self._get_pretrain_targets()
        head_rmse_pass = final_acc['head_rmse'] <= tgt['head_rmse_m'] if denorm_ok else None
        flow_rmse_pass = final_acc['flow_rmse_Ls'] <= tgt['flow_rmse_Ls'] if denorm_ok else None
        r2_pass = (
            final_acc.get('head_r2', 0) >= tgt['r2']
            and final_acc.get('flow_r2', 0) >= tgt['r2']
        ) if denorm_ok else None
        converged = self._pretrain_converged(final_acc)

        self.accuracy_report['pretrain'] = {
            'best_eval_loss': best_eval_loss,
            'best_val_loss': best_eval_loss,
            'eval_split': eval_split_name,
            'head_rmse_m': final_acc['head_rmse'],
            'head_mae_m': final_acc['head_mae'],
            'head_mape_pct': final_acc['head_mape'],
            'flow_rmse_Ls': final_acc['flow_rmse_Ls'],
            'flow_mae_Ls': final_acc['flow_mae'] * 1000.0,
            'flow_mape_pct': final_acc['flow_mape'],
            'flow_mape_unfiltered_pct': final_acc['flow_mape_pct'],
            'r2': final_acc['r2'],
            'head_rmse_pass': head_rmse_pass,
            'flow_rmse_pass': flow_rmse_pass,
            'r2_pass': r2_pass,
            'head_r2': final_acc.get('head_r2'),
            'flow_r2': final_acc.get('flow_r2'),
            'converged': converged,
            'used_physical_denorm': denorm_ok,
            'monitor_mape_pct': final_acc['monitor_mape'],
            'non_monitor_mape_pct': final_acc['non_monitor_mape'],
            'normal_metrics': final_acc['normal_metrics'],
            'fault_metrics': final_acc['fault_metrics'],
            'total_epochs': last_epoch + 1,
            'total_time_s': time.time() - start_time,
        }

        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        if start_epoch >= pt_config['epochs']:
            print(f"预训练已从checkpoint完成（epoch {start_epoch} ≥ {pt_config['epochs']}），无需继续训练")
        else:
            print(f"预训练完成")
        print(f"  总耗时：{total_time:.1f}s，最佳{eval_split_name}损失：{best_eval_loss:.6f}")
        print(f"  ═══ 核心指标 ═══")
        if denorm_ok:
            print(f"  节点水头: RMSE={final_acc['head_rmse']:.4f}m | MAE={final_acc['head_mae']:.4f}m | MAPE={final_acc['head_mape']:.2f}% (≤0.5m: {'PASS' if head_rmse_pass else 'FAIL'})")
            print(f"  管段流量: RMSE={final_acc['flow_rmse_Ls']:.4f}L/s | MAE={final_acc['flow_mae']*1000:.4f}L/s | MAPE={final_acc['flow_mape']:.2f}% (≤0.2L/s: {'PASS' if flow_rmse_pass else 'FAIL'})")
        else:
            print(f"  节点水头: RMSE={final_acc['head_rmse']:.4f}(归一化) | MAE={final_acc['head_mae']:.4f} | MAPE={final_acc['head_mape']:.2f}% (⚠未反归一化，物理阈值判定无效)")
            print(f"  管段流量: RMSE={final_acc['flow_rmse_Ls']:.4f}(归一化) | MAE={final_acc['flow_mae']*1000:.4f} | MAPE={final_acc['flow_mape']:.2f}% (⚠未反归一化，物理阈值判定无效)")
        print(f"  决定系数 R²(综合): {final_acc['r2']:.6f} | Head R²: {final_acc.get('head_r2', 0):.6f} | Flow R²: {final_acc.get('flow_r2', 0):.6f}")
        print(f"  验收总评: {'达标' if converged else '未达标'} (R²: {'PASS' if r2_pass else 'FAIL'})")
        print(f"  ═══ 分项指标 ═══")
        print(f"  监测节点MAPE: {final_acc['monitor_mape']:.2f}% | 非监测节点MAPE: {final_acc['non_monitor_mape']:.2f}% | 管段流量MAPE: {final_acc['flow_mape_pct']:.2f}%")
        if final_acc['normal_metrics']:
            nm = final_acc['normal_metrics']
            print(f"  正常工况({nm.get('count',0)}组): Head RMSE={nm['head_rmse']:.4f}m, Flow RMSE={nm['flow_rmse_Ls']:.4f}L/s, R²={nm['r2']:.6f}")
        if final_acc['fault_metrics']:
            fm = final_acc['fault_metrics']
            print(f"  故障工况({fm.get('count',0)}组): Head RMSE={fm['head_rmse']:.4f}m, Flow RMSE={fm['flow_rmse_Ls']:.4f}L/s, R²={fm['r2']:.6f}")
        print(f"{'='*70}")

        return self.train_history['pretrain']

    # ══════════════════════════════════════════════════════════════
    #  3.3.2 第二阶段：带偏差稀疏样本微调
    # ══════════════════════════════════════════════════════════════

    def finetune(self, finetune_dataset, val_ratio=0.2, resume=False, require_pretrain_converged=True):
        """
        第二阶段：带偏差稀疏样本微调
        ══════════════════════════════════════════════════════════════
        【微调配置】
          训练策略：迁移学习，冻结前3层，仅训练后3层
          训练数据：100组带糙率偏差的稀疏监测样本
          优化器：AdamW
          学习率：1e-5（预训练的1/10）
          批次大小：16
          总训练轮次：5000轮
          早停机制：验证集损失连续500轮无下降则终止
          收敛合格指标：
            - 6个监测节点水头预测相对误差 ≤ 2%
            - 全管网非监测节点水头预测相对误差 ≤ 5%

        【断点续训】
          resume=True时，从上次保存的checkpoint继续训练
        ══════════════════════════════════════════════════════════════
        """
        if require_pretrain_converged:
            self._ensure_pretrain_weights_for_finetune(resume=False)
            probe_loader = DataLoader(
                finetune_dataset,
                batch_size=min(32, len(finetune_dataset)),
                shuffle=False,
            )
            pre_acc = self._compute_pretrain_accuracy(probe_loader)
            if not self._pretrain_converged(pre_acc):
                print(f"\n{'!'*70}")
                print("  预训练尚未达到验收指标，已跳过微调。")
                print(f"  当前 Head RMSE={pre_acc['head_rmse']:.4f}m, "
                      f"Flow RMSE={pre_acc['flow_rmse_Ls']:.4f}L/s")
                print("  请先完成预训练；勿使用旧 finetune checkpoint（监测 MAPE≈99% 为无效状态）。")
                print(f"{'!'*70}\n")
                return []

        ft_config = self.config['training']['finetune']
        self.loss_fn.set_mode('finetune')

        norm_ok = self._pass_norm_params_to_loss_fn(finetune_dataset)
        if not norm_ok:
            norm_path = os.path.join(self.config.get('model_dir', 'models'), '..', 'data', 'samples', 'norm_params.npz')
            alt_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'samples', 'norm_params.npz')
            for p in [norm_path, alt_path]:
                if os.path.exists(p):
                    d = np.load(p)
                    if 'output_min' in d.files:
                        imin = d['input_min'] if 'input_min' in d.files else None
                        imax = d['input_max'] if 'input_max' in d.files else None
                        self.loss_fn.set_norm_params(d['output_min'], d['output_max'], imin, imax)
                        norm_ok = True
                        print(f"  从{p}加载归一化参数给损失函数")
                        break

        if norm_ok:
            print(f"  归一化参数已传递给损失函数（物理损失将在物理单位空间计算）")
        else:
            print(f"  ⚠ 数据集缺少归一化参数，物理损失将在归一化空间计算（可能导致训练不收敛）")

        # 微调前必须基于 pretrain_best（或兼容 checkpoint）
        finetune_ckpt = self._ensure_pretrain_weights_for_finetune(resume=resume)

        self.model.unfreeze_all()
        self.model.freeze_layers(ft_config['freeze_layers'])

        train_ds, val_ds = self._split_dataset(finetune_dataset, val_ratio=val_ratio)
        n_train = len(train_ds)
        n_val = len(val_ds) if val_ds is not None else 0

        train_loader = DataLoader(
            train_ds, batch_size=ft_config['batch_size'],
            shuffle=True, num_workers=0, drop_last=False,
        )
        if hasattr(train_ds, 'dataset') and hasattr(train_ds.dataset, 'is_fault'):
            base_ds = train_ds.dataset
            if getattr(base_ds, 'is_fault', None) is not None:
                is_fault_full = base_ds.is_fault.numpy() if torch.is_tensor(base_ds.is_fault) else base_ds.is_fault
                subset_indices = train_ds.indices if hasattr(train_ds, 'indices') else list(range(len(train_ds)))
                is_fault_arr = is_fault_full[subset_indices]
                normal_count = int((~is_fault_arr).sum())
                fault_count = int(is_fault_arr.sum())
                target_ratio = ft_config.get('fault_oversample_ratio', 0.7)
                if fault_count > 0 and normal_count > 0:
                    weight_normal = 1.0 / normal_count
                    weight_fault = (target_ratio / (1.0 - target_ratio)) * (1.0 / fault_count)
                    sample_weights = np.where(is_fault_arr, weight_fault, weight_normal).astype(np.float64)
                    sampler = torch.utils.data.WeightedRandomSampler(
                        weights=torch.from_numpy(sample_weights),
                        num_samples=len(sample_weights),
                        replacement=True,
                    )
                    train_loader = DataLoader(
                        train_ds, batch_size=ft_config['batch_size'],
                        sampler=sampler, num_workers=0, drop_last=False,
                    )
        val_loader = None
        if val_ds is not None:
            val_loader = DataLoader(val_ds, batch_size=ft_config['batch_size'],
                                    shuffle=False, num_workers=0)

        # ── 优化器：AdamW ──
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(trainable_params, lr=ft_config['learning_rate'])

        best_eval_loss = float('inf')
        patience_counter = 0
        start_epoch = 0
        start_time = time.time()
        eval_split_name = 'val' if val_loader is not None else 'train'
        ft_metric_interval = int(ft_config.get('metric_eval_interval', 50))

        # ── 断点续训：加载 optimizer 状态（权重已在 _ensure_pretrain_weights_for_finetune 中处理）──
        if resume and finetune_ckpt is not None:
            ckpt = finetune_ckpt
            if 'optimizer_state_dict' in ckpt:
                try:
                    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                except Exception as e:
                    print(f"  ⚠ 无法恢复微调优化器状态（{e}），使用新优化器")
            start_epoch = ckpt['epoch'] + 1
            ckpt_best = ckpt.get('best_eval_loss', float('inf'))
            if ckpt_best <= 0 or ckpt_best == float('inf'):
                best_eval_loss = float('inf')
                patience_counter = 0
            else:
                best_eval_loss = ckpt_best
                patience_counter = ckpt.get('patience_counter', 0)
            self.train_history['finetune'] = ckpt.get('train_history', [])
            print(f"  从 epoch {start_epoch} 恢复微调（最佳{eval_split_name}损失: {best_eval_loss:.6f}）")

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_count = sum(p.numel() for p in trainable_params)
        frozen_count = total_params - trainable_count

        print(f"\n{'='*70}")
        print(f"开始微调（第二阶段）")
        print(f"  优化器：AdamW (lr={ft_config['learning_rate']})")
        print(f"  冻结层数：{ft_config['freeze_layers']}，可训练参数：{trainable_count}/{total_params} (冻结{frozen_count})")
        print(f"  训练集：{n_train}，验证集：{n_val}")
        print(f"  批次大小：{ft_config['batch_size']}，总轮次：{ft_config['epochs']}")
        ft_tgt = self._get_finetune_targets()
        print(f"  起始轮次：{start_epoch}，早停耐心：{ft_config['early_stop_patience']}轮")
        print(f"  验收目标：监测MAPE≤{ft_tgt['monitor_mape_pct']}%, 非监测MAPE≤{ft_tgt['non_monitor_mape_pct']}%")
        print(f"  断点续训：{'是' if resume and start_epoch > 0 else '否'}")
        print(f"{'='*70}")

        last_epoch = start_epoch - 1
        _interrupted = False

        def _signal_handler(signum, frame):
            nonlocal _interrupted
            _interrupted = True
            print(f"\n收到中断信号，正在保存checkpoint...")

        original_handler = signal.signal(signal.SIGINT, _signal_handler)
        for epoch in range(start_epoch, ft_config['epochs']):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch_data in train_loader:
                if len(batch_data) == 3:
                    inputs, targets, _ = batch_data
                else:
                    inputs, targets = batch_data

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                predictions = self.model(inputs)
                loss, metrics = self.loss_fn(predictions, targets, inputs)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += metrics['total']
                num_batches += 1

            avg_loss = epoch_loss / max(num_batches, 1)

            if val_loader is not None:
                eval_loss = self._validate(val_loader)
            else:
                eval_loss = avg_loss

            self.train_history['finetune'].append({
                'epoch': epoch,
                'train_loss': avg_loss,
                'val_loss': eval_loss if val_loader is not None else None
            })

            if best_eval_loss == float('inf'):
                min_delta = 0.0
            else:
                min_delta = best_eval_loss * 0.0001
            if eval_loss < best_eval_loss - min_delta:
                best_eval_loss = eval_loss
                patience_counter = 0
                acc_ft = self._compute_finetune_accuracy(finetune_dataset)
                norm_params = self._get_norm_params_dict(finetune_dataset)
                self.model_manager.save_model(
                    self.model, 'finetune_best',
                    epoch=epoch, val_loss=eval_loss,
                    metrics={
                        'monitor_mape_pct': acc_ft['monitor_mape_pct'],
                        'non_monitor_mape_pct': acc_ft['non_monitor_mape_pct'],
                        'converged': self._finetune_converged(acc_ft),
                    },
                    norm_params=norm_params,
                )
                if self._finetune_converged(acc_ft):
                    print(f"  ★ 微调验收指标已达标（epoch {epoch+1}），已保存 finetune_best")
            else:
                patience_counter += 1

            if (epoch + 1) % ft_metric_interval == 0:
                elapsed = time.time() - start_time
                acc_ft = self._compute_finetune_accuracy(finetune_dataset)
                print(f"Finetune Epoch {epoch+1}/{ft_config['epochs']} | "
                      f"Train: {avg_loss:.6f} | {eval_split_name.capitalize()}: {eval_loss:.6f} | "
                      f"监测MAPE: {acc_ft['monitor_mape_pct']:.2f}% | "
                      f"验收: {'达标' if self._finetune_converged(acc_ft) else '未达标'} | "
                      f"Time: {elapsed:.1f}s")

            # 需求文档 3.3.1：验证集损失连续 500 轮无下降则终止
            if patience_counter >= ft_config['early_stop_patience']:
                print(f"微调早停触发：{eval_split_name}损失连续{ft_config['early_stop_patience']}轮无下降")
                self.save_checkpoint('finetune', epoch, optimizer, None,
                                     best_eval_loss, patience_counter)
                break

            if _interrupted:
                print(f"训练被中断，保存checkpoint并退出...")
                self.save_checkpoint('finetune', epoch, optimizer, None,
                                     best_eval_loss, patience_counter)
                break

            # ── 定期保存checkpoint（每500轮）──
            if (epoch + 1) % 500 == 0:
                self.save_checkpoint('finetune', epoch, optimizer, None,
                                     best_eval_loss, patience_counter)

            last_epoch = epoch

        signal.signal(signal.SIGINT, original_handler)

        if self.model_manager.get_latest_version('finetune_best') is not None:
            self.model = self.model_manager.load_model(self.model, 'finetune_best')

        # ── 生成微调精度报告 ──
        final_acc = self._compute_finetune_accuracy(finetune_dataset)
        self.accuracy_report['finetune'] = {
            'best_eval_loss': best_eval_loss,
            'best_loss': best_eval_loss,
            'eval_split': eval_split_name,
            'monitor_rel_error_pct': final_acc['monitor_mape_pct'],
            'non_monitor_rel_error_pct': final_acc['non_monitor_mape_pct'],
            'monitor_mape_pct': final_acc['monitor_mape_pct'],
            'monitor_mae_m': final_acc['monitor_mae_m'],
            'monitor_rmse_m': final_acc['monitor_rmse_m'],
            'non_monitor_mape_pct': final_acc['non_monitor_mape_pct'],
            'non_monitor_mae_m': final_acc['non_monitor_mae_m'],
            'non_monitor_rmse_m': final_acc['non_monitor_rmse_m'],
            'flow_mape_pct': final_acc['flow_mape_pct'],
            'flow_mae_m3s': final_acc['flow_mae_m3s'],
            'flow_rmse_m3s': final_acc['flow_rmse_m3s'],
            'head_rmse_m': final_acc.get('head_rmse_m', float('nan')),
            'flow_rmse_Ls': final_acc.get('flow_rmse_m3s', float('nan')) * 1000.0,
            'r2': final_acc.get('r2', float('nan')),
            'monitor_metric_source': final_acc.get('monitor_metric_source', 'unknown'),
            'non_monitor_metric_source': final_acc.get('non_monitor_metric_source', 'unknown'),
            'monitor_pass': final_acc['monitor_mape_pct'] <= ft_tgt['monitor_mape_pct'],
            'non_monitor_pass': (
                np.isnan(final_acc['non_monitor_mape_pct'])
                or final_acc['non_monitor_mape_pct'] <= ft_tgt['non_monitor_mape_pct']
            ),
            'converged': self._finetune_converged(final_acc),
            'normal_metrics': final_acc.get('normal_metrics', {}),
            'fault_metrics': final_acc.get('fault_metrics', {}),
            'total_epochs': last_epoch + 1,
            'total_time_s': time.time() - start_time,
        }

        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        if start_epoch >= ft_config['epochs']:
            print(f"微调已从checkpoint完成（epoch {start_epoch} ≥ {ft_config['epochs']}），无需继续训练")
        else:
            print(f"微调完成")
        print(f"  总耗时：{total_time:.1f}s，最佳{eval_split_name}损失：{best_eval_loss:.6f}")
        print(f"  ═══ 核心指标 ═══")
        print(f"  监测节点: MAPE={final_acc['monitor_mape_pct']:.2f}% (≤2%: {'PASS' if final_acc['monitor_mape_pct'] <= 2.0 else 'FAIL'}) | MAE={final_acc['monitor_mae_m']:.4f}m | RMSE={final_acc['monitor_rmse_m']:.4f}m")
        print(f"  非监测节点: MAPE={final_acc['non_monitor_mape_pct']:.2f}% (≤5%: {'PASS' if final_acc['non_monitor_mape_pct'] <= 5.0 else 'FAIL'}) | MAE={final_acc['non_monitor_mae_m']:.4f}m | RMSE={final_acc['non_monitor_rmse_m']:.4f}m")
        print(f"  管段流量: MAPE={final_acc['flow_mape_pct']:.2f}% | MAE={final_acc['flow_mae_m3s']*1000:.4f}L/s | RMSE={final_acc['flow_rmse_m3s']*1000:.4f}L/s")
        print(f"  ═══ 分项指标 ═══")
        if final_acc.get('normal_metrics'):
            nm = final_acc['normal_metrics']
            print(f"  正常工况({nm.get('count',0)}组): Head RMSE={nm.get('head_rmse',0):.4f}m, R²={nm.get('r2',0):.6f}")
        if final_acc.get('fault_metrics'):
            fm = final_acc['fault_metrics']
            print(f"  故障工况({fm.get('count',0)}组): Head RMSE={fm.get('head_rmse',0):.4f}m, R²={fm.get('r2',0):.6f}")
        print(f"{'='*70}")

        return self.train_history['finetune']

    # ══════════════════════════════════════════════════════════════
    #  精度指标计算方法
    # ══════════════════════════════════════════════════════════════

    def _compute_pretrain_accuracy(self, val_loader):
        """
        计算预训练收敛指标（核心指标+分项指标）
        ══════════════════════════════════════════════════════════════
        【3.3.1 收敛合格指标】
          核心指标：
            - MAE：平均绝对误差
            - RMSE：均方根误差
            - MAPE：平均相对误差(%)
            - R²：决定系数
          分项指标：
            - 正常工况精度：正常样本的Head RMSE / Flow RMSE / R²
            - 故障工况精度：故障样本的Head RMSE / Flow RMSE / R²
            - 监测节点精度：6个监测节点水头MAPE
            - 非监测节点精度：其余59个节点水头MAPE
            - 管段流量精度：68条管段流量MAPE
        ══════════════════════════════════════════════════════════════
        """
        if val_loader is None:
            return self._empty_accuracy()

        self.model.eval()
        all_pred_outputs = []
        all_target_outputs = []
        all_is_fault = []

        with torch.no_grad():
            for batch_data in val_loader:
                if len(batch_data) == 3:
                    inputs, targets, is_fault = batch_data
                    all_is_fault.append(is_fault.cpu().numpy())
                else:
                    inputs, targets = batch_data

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                predictions = self.model(inputs)
                all_pred_outputs.append(predictions.cpu())
                all_target_outputs.append(targets.cpu())

        if not all_pred_outputs:
            return self._empty_accuracy()

        pred_outputs = torch.cat(all_pred_outputs, dim=0).numpy()
        target_outputs = torch.cat(all_target_outputs, dim=0).numpy()

        output_min = self._get_dataset_attr(val_loader.dataset, 'output_min')
        output_max = self._get_dataset_attr(val_loader.dataset, 'output_max')
        if output_min is None or output_max is None:
            bounds = getattr(self, '_norm_bounds', None)
            if bounds is not None:
                output_min = bounds.get('output_min')
                output_max = bounds.get('output_max')
        used_physical_denorm = output_min is not None and output_max is not None
        if used_physical_denorm:
            pred_outputs = self._denormalize_array(pred_outputs, output_min, output_max)
            target_outputs = self._denormalize_array(target_outputs, output_min, output_max)

        # 【关键修复】未反归一化时，RMSE在归一化空间(0~1)，
        # 与物理阈值(0.5m/0.2L/s)不可比，阈值判定必须标记为无效
        if not used_physical_denorm:
            import warnings
            warnings.warn(
                '输出数据未反归一化，RMSE在归一化空间[0,1]中，'
                '与物理阈值(0.5m/0.2L/s)不可比，head_rmse_pass/flow_rmse_pass判定无效',
                UserWarning
            )

        pred_heads = pred_outputs[:, :self.num_total_nodes]
        target_heads = target_outputs[:, :self.num_total_nodes]
        pred_flows = pred_outputs[:, self.num_total_nodes:]
        target_flows = target_outputs[:, self.num_total_nodes:]

        # ═══ 核心指标 ═══
        head_mae = float(np.mean(np.abs(pred_heads - target_heads)))
        head_rmse = float(np.sqrt(np.mean((pred_heads - target_heads) ** 2)))
        head_mape = float(np.mean(np.abs(pred_heads - target_heads) /
                                   (np.abs(target_heads) + 1e-10)) * 100.0)

        flow_mae = float(np.mean(np.abs(pred_flows - target_flows)))
        flow_rmse = float(np.sqrt(np.mean((pred_flows - target_flows) ** 2)))
        flow_rmse_Ls = flow_rmse * 1000.0

        # 流量MAPE：排除近零流量避免除零爆炸
        # Hanoi管网流量范围约0.001~0.05 m³/s，阈值0.0005 m³/s(0.5 L/s)
        # 近零流量的相对误差无物理意义，排除后MAPE才能反映真实精度
        flow_abs_target = np.abs(target_flows)
        flow_mape_threshold = 0.0005  # m³/s
        flow_valid_mask = flow_abs_target > flow_mape_threshold
        if flow_valid_mask.any():
            flow_mape = float(np.mean(
                np.abs(pred_flows[flow_valid_mask] - target_flows[flow_valid_mask]) /
                flow_abs_target[flow_valid_mask]
            ) * 100.0)
        else:
            flow_mape = float('nan')

        ss_res = np.sum((pred_outputs - target_outputs) ** 2)
        ss_tot = np.sum((target_outputs - np.mean(target_outputs, axis=0, keepdims=True)) ** 2)
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-10))
        head_r2 = self._r2_score(pred_heads, target_heads)
        flow_r2 = self._r2_score(pred_flows, target_flows)

        # ═══ 分项指标 ═══
        monitor_idx = self.monitor_node_indices
        non_monitor_idx = [i for i in range(self.num_total_nodes) if i not in monitor_idx]

        # 监测节点精度
        pred_monitor = pred_heads[:, monitor_idx]
        target_monitor = target_heads[:, monitor_idx]
        monitor_mae = float(np.mean(np.abs(pred_monitor - target_monitor)))
        monitor_rmse = float(np.sqrt(np.mean((pred_monitor - target_monitor) ** 2)))
        monitor_mape = float(np.mean(np.abs(pred_monitor - target_monitor) /
                                     (np.abs(target_monitor) + 1e-10)) * 100.0)

        # 非监测节点精度
        pred_non_monitor = pred_heads[:, non_monitor_idx]
        target_non_monitor = target_heads[:, non_monitor_idx]
        non_monitor_mae = float(np.mean(np.abs(pred_non_monitor - target_non_monitor)))
        non_monitor_rmse = float(np.sqrt(np.mean((pred_non_monitor - target_non_monitor) ** 2)))
        non_monitor_mape = float(np.mean(np.abs(pred_non_monitor - target_non_monitor) /
                                         (np.abs(target_non_monitor) + 1e-10)) * 100.0)

        # 管段流量精度
        flow_mae_val = float(np.mean(np.abs(pred_flows - target_flows)))
        flow_rmse_val = float(np.sqrt(np.mean((pred_flows - target_flows) ** 2)))
        flow_mape_val = float(np.mean(np.abs(pred_flows - target_flows) /
                                      (np.abs(target_flows) + 1e-10)) * 100.0)

        # 正常/故障工况分项精度
        normal_metrics = {}
        fault_metrics = {}
        if len(all_is_fault) > 0:
            is_fault_arr = np.concatenate(all_is_fault, axis=0).astype(bool)
            if np.any(~is_fault_arr):
                n_pred_h = pred_heads[~is_fault_arr]
                n_targ_h = target_heads[~is_fault_arr]
                n_pred_f = pred_flows[~is_fault_arr]
                n_targ_f = target_flows[~is_fault_arr]
                n_pred_all = pred_outputs[~is_fault_arr]
                n_targ_all = target_outputs[~is_fault_arr]
                n_flow_abs = np.abs(n_targ_f)
                n_flow_valid = n_flow_abs > 0.0005
                n_flow_mape = float(np.mean(
                    np.abs(n_pred_f[n_flow_valid] - n_targ_f[n_flow_valid]) /
                    n_flow_abs[n_flow_valid]
                ) * 100.0) if n_flow_valid.any() else float('nan')
                normal_metrics = {
                    'head_rmse': float(np.sqrt(np.mean((n_pred_h - n_targ_h) ** 2))),
                    'head_mape': float(np.mean(np.abs(n_pred_h - n_targ_h) /
                                              (np.abs(n_targ_h) + 1e-10)) * 100.0),
                    'flow_rmse_Ls': float(np.sqrt(np.mean((n_pred_f - n_targ_f) ** 2)) * 1000.0),
                    'flow_mape': n_flow_mape,
                    'r2': float(1.0 - np.sum((n_pred_all - n_targ_all) ** 2) /
                                max(np.sum((n_targ_all - np.mean(n_targ_all, axis=0, keepdims=True)) ** 2), 1e-10)),
                    'count': int(np.sum(~is_fault_arr)),
                }
            if np.any(is_fault_arr):
                f_pred_h = pred_heads[is_fault_arr]
                f_targ_h = target_heads[is_fault_arr]
                f_pred_f = pred_flows[is_fault_arr]
                f_targ_f = target_flows[is_fault_arr]
                f_pred_all = pred_outputs[is_fault_arr]
                f_targ_all = target_outputs[is_fault_arr]
                f_flow_abs = np.abs(f_targ_f)
                f_flow_valid = f_flow_abs > 0.0005
                f_flow_mape = float(np.mean(
                    np.abs(f_pred_f[f_flow_valid] - f_targ_f[f_flow_valid]) /
                    f_flow_abs[f_flow_valid]
                ) * 100.0) if f_flow_valid.any() else float('nan')
                fault_metrics = {
                    'head_rmse': float(np.sqrt(np.mean((f_pred_h - f_targ_h) ** 2))),
                    'head_mape': float(np.mean(np.abs(f_pred_h - f_targ_h) /
                                              (np.abs(f_targ_h) + 1e-10)) * 100.0),
                    'flow_rmse_Ls': float(np.sqrt(np.mean((f_pred_f - f_targ_f) ** 2)) * 1000.0),
                    'flow_mape': f_flow_mape,
                    'r2': float(1.0 - np.sum((f_pred_all - f_targ_all) ** 2) /
                                max(np.sum((f_targ_all - np.mean(f_targ_all, axis=0, keepdims=True)) ** 2), 1e-10)),
                    'count': int(np.sum(is_fault_arr)),
                }

        return {
            'head_rmse': head_rmse,
            'head_mae': head_mae,
            'head_mape': head_mape,
            'head_r2': head_r2,
            'flow_rmse': flow_rmse,
            'flow_rmse_Ls': flow_rmse_Ls,
            'flow_mae': flow_mae,
            'flow_mape': flow_mape,
            'flow_r2': flow_r2,
            'r2': r2,
            'used_physical_denorm': used_physical_denorm,
            'monitor_mae': monitor_mae,
            'monitor_rmse': monitor_rmse,
            'monitor_mape': monitor_mape,
            'non_monitor_mae': non_monitor_mae,
            'non_monitor_rmse': non_monitor_rmse,
            'non_monitor_mape': non_monitor_mape,
            'flow_mae_m3s': flow_mae_val,
            'flow_rmse_m3s': flow_rmse_val,
            'flow_mape_pct': flow_mape_val,
            'normal_metrics': normal_metrics,
            'fault_metrics': fault_metrics,
        }

    @staticmethod
    def _empty_accuracy():
        return {
            'head_rmse': float('nan'), 'head_mae': float('nan'), 'head_mape': float('nan'),
            'flow_rmse': float('nan'), 'flow_rmse_Ls': float('nan'),
            'flow_mae': float('nan'), 'flow_mape': float('nan'),
            'r2': float('nan'), 'used_physical_denorm': False,
            'monitor_mae': float('nan'), 'monitor_rmse': float('nan'), 'monitor_mape': float('nan'),
            'non_monitor_mae': float('nan'), 'non_monitor_rmse': float('nan'), 'non_monitor_mape': float('nan'),
            'flow_mae_m3s': float('nan'), 'flow_rmse_m3s': float('nan'), 'flow_mape_pct': float('nan'),
            'normal_metrics': {}, 'fault_metrics': {},
        }

    def _compute_finetune_accuracy(self, finetune_dataset):
        """
        计算微调收敛指标（核心指标+分项指标）
        ══════════════════════════════════════════════════════════════
        【3.3.2 收敛合格指标】
          核心指标：
            - 监测节点：MAE / RMSE / MAPE
            - 非监测节点：MAE / RMSE / MAPE
            - 管段流量：MAE / RMSE / MAPE
          分项指标：
            - 正常工况精度
            - 故障工况精度
        ══════════════════════════════════════════════════════════════
        """
        self.model.eval()
        loader = DataLoader(finetune_dataset, batch_size=64, shuffle=False)

        all_pred_outputs = []
        all_targets = []
        all_is_fault = []

        with torch.no_grad():
            for batch_data in loader:
                if len(batch_data) == 3:
                    inputs, targets, is_fault = batch_data
                    all_is_fault.append(is_fault.cpu().numpy())
                else:
                    inputs, targets = batch_data

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                predictions = self.model(inputs)
                all_pred_outputs.append(predictions.cpu())
                all_targets.append(targets.cpu())

        if not all_pred_outputs:
            return self._empty_finetune_accuracy()

        pred_outputs = torch.cat(all_pred_outputs, dim=0).numpy()
        target_tensor = torch.cat(all_targets, dim=0).numpy()

        output_min = self._get_dataset_attr(finetune_dataset, 'output_min')
        output_max = self._get_dataset_attr(finetune_dataset, 'output_max')
        if output_min is not None and output_max is not None:
            o_min = np.asarray(output_min).flatten()
            o_max = np.asarray(output_max).flatten()
            range_val = o_max - o_min
            range_val[range_val == 0] = 1.0
            pred_outputs = pred_outputs * range_val + o_min

        pred_heads = pred_outputs[:, :self.num_total_nodes]
        pred_flows = pred_outputs[:, self.num_total_nodes:]

        monitor_idx = self._get_dataset_attr(finetune_dataset, 'monitor_node_indices', None)
        if monitor_idx is None:
            monitor_idx = self.monitor_node_indices
        non_monitor_idx = [i for i in range(self.num_total_nodes) if i not in monitor_idx]

        monitor_metric_source = 'full_targets_from_batch'
        non_monitor_metric_source = 'full_targets_from_batch'

        # 提取目标水头（反归一化）
        if target_tensor.shape[1] == self.num_total_nodes + self.num_pipes:
            target_heads = target_tensor[:, :self.num_total_nodes]
            target_flows = target_tensor[:, self.num_total_nodes:]
            if output_min is not None and output_max is not None:
                target_outputs_denorm = target_tensor * range_val + o_min
                target_heads = target_outputs_denorm[:, :self.num_total_nodes]
                target_flows = target_outputs_denorm[:, self.num_total_nodes:]
        elif target_tensor.shape[1] == self.num_total_nodes:
            target_heads = target_tensor
            target_flows = None
            if output_min is not None and output_max is not None:
                target_heads = target_tensor * range_val[:self.num_total_nodes] + o_min[:self.num_total_nodes]
        else:
            monitor_targets = target_tensor
            monitor_min = self._get_dataset_attr(finetune_dataset, 'monitor_target_min')
            monitor_max = self._get_dataset_attr(finetune_dataset, 'monitor_target_max')
            if monitor_min is not None and monitor_max is not None:
                monitor_targets = self._denormalize_array(monitor_targets, monitor_min, monitor_max)
            elif output_min is not None and output_max is not None:
                m_range = np.asarray(output_max).flatten()[monitor_idx] - np.asarray(output_min).flatten()[monitor_idx]
                m_range[m_range == 0] = 1.0
                monitor_targets = monitor_targets * m_range + np.asarray(output_min).flatten()[monitor_idx]

            pred_monitor = pred_heads[:, monitor_idx]
            monitor_mape = float(np.mean(np.abs(pred_monitor - monitor_targets) /
                                         (np.abs(monitor_targets) + 1e-10)) * 100.0)
            monitor_mae = float(np.mean(np.abs(pred_monitor - monitor_targets)))
            monitor_rmse = float(np.sqrt(np.mean((pred_monitor - monitor_targets) ** 2)))
            monitor_metric_source = 'monitor_targets'

            full_node_heads = self._get_dataset_attr(finetune_dataset, 'full_node_heads')
            if full_node_heads is not None:
                if torch.is_tensor(full_node_heads):
                    full_node_heads = full_node_heads.cpu().numpy()
                else:
                    full_node_heads = np.asarray(full_node_heads)
                target_non_monitor = full_node_heads[:, non_monitor_idx]
                pred_non_monitor = pred_heads[:, non_monitor_idx]
                non_monitor_mape = float(np.mean(np.abs(pred_non_monitor - target_non_monitor) /
                                                  (np.abs(target_non_monitor) + 1e-10)) * 100.0)
                non_monitor_mae = float(np.mean(np.abs(pred_non_monitor - target_non_monitor)))
                non_monitor_rmse = float(np.sqrt(np.mean((pred_non_monitor - target_non_monitor) ** 2)))
                non_monitor_metric_source = 'full_node_heads_metadata'
            else:
                # 【关键修复】full_node_heads不可用时，非监测节点无真实值参考
                # 不应使用np.mean(np.abs(pred_non_monitor))*100伪造成MAPE
                # 正确做法：标记为NaN，明确告知用户该指标不可用
                pred_non_monitor = pred_heads[:, non_monitor_idx]
                non_monitor_mape = float('nan')
                non_monitor_mae = float('nan')
                non_monitor_rmse = float('nan')
                non_monitor_metric_source = 'unavailable_no_ground_truth'

            flow_mape = float('nan')
            flow_mae = float('nan')
            flow_rmse = float('nan')
            head_rmse = float('nan')
            r2 = float('nan')
            normal_metrics = {}
            fault_metrics = {}

            return {
                'monitor_mape_pct': monitor_mape,
                'monitor_mae_m': monitor_mae,
                'monitor_rmse_m': monitor_rmse,
                'non_monitor_mape_pct': non_monitor_mape,
                'non_monitor_mae_m': non_monitor_mae,
                'non_monitor_rmse_m': non_monitor_rmse,
                'flow_mape_pct': flow_mape,
                'flow_mae_m3s': flow_mae,
                'flow_rmse_m3s': flow_rmse,
                'head_rmse_m': head_rmse,
                'r2': r2,
                'monitor_metric_source': monitor_metric_source,
                'non_monitor_metric_source': non_monitor_metric_source,
                'normal_metrics': normal_metrics,
                'fault_metrics': fault_metrics,
            }

        # 全节点目标可用
        target_monitor = target_heads[:, monitor_idx]
        target_non_monitor = target_heads[:, non_monitor_idx]
        pred_monitor = pred_heads[:, monitor_idx]
        pred_non_monitor = pred_heads[:, non_monitor_idx]

        monitor_mape = float(np.mean(np.abs(pred_monitor - target_monitor) /
                                     (np.abs(target_monitor) + 1e-10)) * 100.0)
        monitor_mae = float(np.mean(np.abs(pred_monitor - target_monitor)))
        monitor_rmse = float(np.sqrt(np.mean((pred_monitor - target_monitor) ** 2)))

        non_monitor_mape = float(np.mean(np.abs(pred_non_monitor - target_non_monitor) /
                                          (np.abs(target_non_monitor) + 1e-10)) * 100.0)
        non_monitor_mae = float(np.mean(np.abs(pred_non_monitor - target_non_monitor)))
        non_monitor_rmse = float(np.sqrt(np.mean((pred_non_monitor - target_non_monitor) ** 2)))

        head_rmse = float(np.sqrt(np.mean((pred_heads - target_heads) ** 2)))

        if target_flows is not None:
            flow_abs_target = np.abs(target_flows)
            flow_valid_mask = flow_abs_target > 0.0005
            if flow_valid_mask.any():
                flow_mape = float(np.mean(
                    np.abs(pred_flows[flow_valid_mask] - target_flows[flow_valid_mask]) /
                    flow_abs_target[flow_valid_mask]
                ) * 100.0)
            else:
                flow_mape = float('nan')
            flow_mae = float(np.mean(np.abs(pred_flows - target_flows)))
            flow_rmse = float(np.sqrt(np.mean((pred_flows - target_flows) ** 2)))
        else:
            flow_mape = float('nan')
            flow_mae = float('nan')
            flow_rmse = float('nan')

        ss_res = np.sum((pred_outputs - np.concatenate([target_heads, target_flows if target_flows is not None else pred_flows], axis=1)) ** 2)
        ss_tot = np.sum((np.concatenate([target_heads, target_flows if target_flows is not None else pred_flows], axis=1) -
                         np.mean(np.concatenate([target_heads, target_flows if target_flows is not None else pred_flows], axis=1), axis=0, keepdims=True)) ** 2)
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-10))

        # 正常/故障分项
        normal_metrics = {}
        fault_metrics = {}
        if len(all_is_fault) > 0:
            is_fault_arr = np.concatenate(all_is_fault, axis=0).astype(bool)
            if np.any(~is_fault_arr):
                n_ph = pred_heads[~is_fault_arr]
                n_th = target_heads[~is_fault_arr]
                normal_metrics = {
                    'head_rmse': float(np.sqrt(np.mean((n_ph - n_th) ** 2))),
                    'head_mape': float(np.mean(np.abs(n_ph - n_th) / (np.abs(n_th) + 1e-10)) * 100.0),
                    'r2': float(1.0 - np.sum((n_ph - n_th) ** 2) / max(np.sum((n_th - np.mean(n_th, axis=0, keepdims=True)) ** 2), 1e-10)),
                    'count': int(np.sum(~is_fault_arr)),
                }
            if np.any(is_fault_arr):
                f_ph = pred_heads[is_fault_arr]
                f_th = target_heads[is_fault_arr]
                fault_metrics = {
                    'head_rmse': float(np.sqrt(np.mean((f_ph - f_th) ** 2))),
                    'head_mape': float(np.mean(np.abs(f_ph - f_th) / (np.abs(f_th) + 1e-10)) * 100.0),
                    'r2': float(1.0 - np.sum((f_ph - f_th) ** 2) / max(np.sum((f_th - np.mean(f_th, axis=0, keepdims=True)) ** 2), 1e-10)),
                    'count': int(np.sum(is_fault_arr)),
                }

        return {
            'monitor_mape_pct': monitor_mape,
            'monitor_mae_m': monitor_mae,
            'monitor_rmse_m': monitor_rmse,
            'non_monitor_mape_pct': non_monitor_mape,
            'non_monitor_mae_m': non_monitor_mae,
            'non_monitor_rmse_m': non_monitor_rmse,
            'flow_mape_pct': flow_mape,
            'flow_mae_m3s': flow_mae,
            'flow_rmse_m3s': flow_rmse,
            'head_rmse_m': head_rmse,
            'r2': r2,
            'monitor_metric_source': monitor_metric_source,
            'non_monitor_metric_source': non_monitor_metric_source,
            'normal_metrics': normal_metrics,
            'fault_metrics': fault_metrics,
        }

    @staticmethod
    def _empty_finetune_accuracy():
        return {
            'monitor_mape_pct': float('nan'), 'monitor_mae_m': float('nan'), 'monitor_rmse_m': float('nan'),
            'non_monitor_mape_pct': float('nan'), 'non_monitor_mae_m': float('nan'), 'non_monitor_rmse_m': float('nan'),
            'flow_mape_pct': float('nan'), 'flow_mae_m3s': float('nan'), 'flow_rmse_m3s': float('nan'),
            'head_rmse_m': float('nan'), 'r2': float('nan'),
            'monitor_metric_source': 'no_data', 'non_monitor_metric_source': 'no_data',
            'normal_metrics': {}, 'fault_metrics': {},
        }

    # ══════════════════════════════════════════════════════════════
    #  验证与评估方法
    # ══════════════════════════════════════════════════════════════

    def _validate(self, val_loader):
        """验证集评估（仅返回损失值）"""
        if val_loader is None:
            return float('nan')

        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        self.loss_fn.set_validation_mode(True)
        try:
            with torch.no_grad():
                for batch_data in val_loader:
                    if len(batch_data) == 3:
                        inputs, targets, _ = batch_data
                    else:
                        inputs, targets = batch_data

                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)

                    predictions = self.model(inputs)
                    loss, _ = self.loss_fn(predictions, targets, inputs)
                    total_loss += loss.item()
                    num_batches += 1
        finally:
            self.loss_fn.set_validation_mode(False)

        return total_loss / max(num_batches, 1)

    def _validate_with_metrics(self, val_loader):
        """验证集评估（返回损失值和各分量指标）"""
        if val_loader is None:
            return float('nan'), {}

        self.model.eval()
        total_loss = 0.0
        total_metrics = {}
        num_batches = 0
        self.loss_fn.set_validation_mode(True)
        try:
            with torch.no_grad():
                for batch_data in val_loader:
                    if len(batch_data) == 3:
                        inputs, targets, _ = batch_data
                    else:
                        inputs, targets = batch_data

                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)

                    predictions = self.model(inputs)
                    loss, metrics = self.loss_fn(predictions, targets, inputs)
                    total_loss += loss.item()
                    for k, v in metrics.items():
                        total_metrics[k] = total_metrics.get(k, 0.0) + v
                    num_batches += 1
        finally:
            self.loss_fn.set_validation_mode(False)

        avg_loss = total_loss / max(num_batches, 1)
        avg_metrics = {k: v / max(num_batches, 1) for k, v in total_metrics.items()}
        return avg_loss, avg_metrics

    # ══════════════════════════════════════════════════════════════
    #  3.3.3 模型管理功能
    # ══════════════════════════════════════════════════════════════

    def save_checkpoint(self, stage, epoch, optimizer, scheduler,
                        best_eval_loss, patience_counter, extra_state=None):
        """
        保存训练断点checkpoint

        保存内容：
          - model_state_dict：模型权重
          - optimizer_state_dict：优化器状态（动量等）
          - scheduler_state_dict：学习率调度器状态
          - epoch：当前轮次
          - best_eval_loss：最佳验证损失
          - patience_counter：早停计数器
          - train_history：训练历史记录

        参数：
          stage: 'pretrain' 或 'finetune'
          epoch: 当前epoch
          optimizer: 优化器实例
          scheduler: 学习率调度器实例（微调阶段可为None）
          best_eval_loss: 最佳验证损失
          patience_counter: 早停计数器
        """
        ckpt_dir = os.path.join(self.model_manager.models_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'{stage}_checkpoint.pt')

        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'best_eval_loss': best_eval_loss,
            'patience_counter': patience_counter,
            'stage': stage,
            'train_history': self.train_history.get(stage, []),
        }
        if optimizer is not None:
            ckpt['optimizer_state_dict'] = optimizer.state_dict()
        if scheduler is not None:
            ckpt['scheduler_state_dict'] = scheduler.state_dict()
        if extra_state:
            ckpt.update(extra_state)

        torch.save(ckpt, ckpt_path)
        print(f"  Checkpoint已保存: {ckpt_path} (epoch={epoch})")

    def load_checkpoint(self, stage):
        """
        加载训练断点checkpoint

        参数：
          stage: 'pretrain' 或 'finetune'

        返回：
          checkpoint字典，若不存在返回None
        """
        ckpt_path = os.path.join(self.model_manager.models_dir, 'checkpoints', f'{stage}_checkpoint.pt')
        if not os.path.exists(ckpt_path):
            return None

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        print(f"  Checkpoint已加载: {ckpt_path} (epoch={ckpt.get('epoch', '?')})")
        return ckpt

    def save_training_history(self, filepath):
        """保存训练历史为JSON格式"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.train_history, f, ensure_ascii=False, indent=2)

    def save_accuracy_report(self, filepath):
        """
        保存训练精度报告为JSON格式
        包含预训练和微调的收敛指标及合格判定
        """
        report = {
            'project': self.config['project']['name'],
            'pretrain': self.accuracy_report['pretrain'],
            'finetune': self.accuracy_report['finetune'],
            'convergence_criteria': {
                'pretrain': {
                    'head_rmse_threshold_m': 0.5,
                    'flow_rmse_threshold_Ls': 0.2,
                    'r2_threshold': 0.99
                },
                'finetune': {
                    'monitor_rel_error_threshold_pct': 2.0,
                    'non_monitor_rel_error_threshold_pct': 5.0
                }
            }
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return report

    def plot_training_curves(self, save_dir=None):
        """
        【3.3.3】绘制训练过程损失曲线
        生成预训练和微调阶段的损失曲线图

        参数：
          save_dir: 图片保存目录，None则保存到models目录
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            if save_dir is None:
                save_dir = self.model_manager.models_dir
            os.makedirs(save_dir, exist_ok=True)

            # ── 预训练损失曲线 ──
            if self.train_history['pretrain']:
                history = self.train_history['pretrain']
                epochs = [h['epoch'] for h in history]
                train_losses = [h['train_loss'] for h in history]
                val_losses = [h.get('val_loss') for h in history]
                has_val = any(v is not None for v in val_losses)

                fig, axes = plt.subplots(1, 2, figsize=(14, 5))

                # 总损失曲线
                axes[0].plot(epochs, train_losses, label='Train Loss', alpha=0.8)
                if has_val:
                    val_curve = [v if v is not None else np.nan for v in val_losses]
                    axes[0].plot(epochs, val_curve, label='Val Loss', alpha=0.8)
                axes[0].set_xlabel('Epoch')
                axes[0].set_ylabel('Loss')
                axes[0].set_title('Pretrain: Total Loss')
                axes[0].legend()
                axes[0].set_yscale('log')
                axes[0].grid(True, alpha=0.3)

                # 各分量损失曲线
                data_losses = [h['metrics'].get('data', 0) for h in history]
                pde_losses = [h['metrics'].get('physics', 0) for h in history]
                bc_losses = [h['metrics'].get('bc', 0) for h in history]
                axes[1].plot(epochs, data_losses, label='Data Loss', alpha=0.8)
                axes[1].plot(epochs, pde_losses, label='PDE Loss', alpha=0.8)
                axes[1].plot(epochs, bc_losses, label='BC Loss', alpha=0.8)
                axes[1].set_xlabel('Epoch')
                axes[1].set_ylabel('Loss')
                axes[1].set_title('Pretrain: Loss Components')
                axes[1].legend()
                axes[1].set_yscale('log')
                axes[1].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, 'pretrain_loss_curves.png'), dpi=150)
                plt.close()

            # ── 微调损失曲线 ──
            if self.train_history['finetune']:
                history = self.train_history['finetune']
                epochs = [h['epoch'] for h in history]
                losses = [h['train_loss'] for h in history]
                val_losses = [h.get('val_loss') for h in history]
                has_val = any(v is not None for v in val_losses)

                fig, ax = plt.subplots(figsize=(8, 5))
                ax.plot(epochs, losses, label='Finetune Train Loss', alpha=0.8, color='orange')
                if has_val:
                    val_curve = [v if v is not None else np.nan for v in val_losses]
                    ax.plot(epochs, val_curve, label='Finetune Val Loss', alpha=0.8, color='teal')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Loss')
                ax.set_title('Finetune: Loss Curve')
                ax.legend()
                ax.set_yscale('log')
                ax.grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, 'finetune_loss_curves.png'), dpi=150)
                plt.close()

            return True
        except ImportError:
            print("matplotlib未安装，跳过损失曲线绘制")
            return False

    def export_final_model(self):
        """
        【3.3.3】导出最终模型
        保存模型权重 + 导出ONNX格式 + 生成精度报告 + 绘制损失曲线
        """
        # 保存模型权重
        self.model_manager.save_model(self.model, 'pinn_final')

        # 导出ONNX格式
        onnx_path = self.model_manager.export_onnx(self.model, 'pinn_final')

        # 生成精度报告
        report_path = os.path.join(self.model_manager.models_dir, 'accuracy_report.json')
        self.save_accuracy_report(report_path)

        # 绘制损失曲线
        self.plot_training_curves()

        return {
            'model_path': os.path.join(self.model_manager.models_dir, 'pinn_final.pt'),
            'onnx_path': onnx_path,
            'report_path': report_path,
        }
