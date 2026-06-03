import torch
import numpy as np
import time
import os
import json
from src.pinn.pinn_model import PINNModel, build_hanoi_topology
from src.module4_inference.inference import PINNInference
from src.config_loader import get_config


class LeakLocalizer:
    """
    漏损定位反演器
    基于 L-BFGS 二阶优化器，固定 PINN 模型权重
    优化：泄漏位置（离散枚举）+ 管段相对位置 k + 泄漏孔口面积 A
  目标：最小化 6 个监测点水头残差 + 稀疏正则 +（管段泄漏时）k 正则
    """

    def __init__(self, config=None, device=None):
        self.config = config or get_config()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.inv_config = self.config['inverse']
        self.inference = PINNInference(self.config, device)
        self.G = 9.81

        monitor_names = self.config['network'].get('monitor_nodes', ['2', '5', '10', '15', '20', '30'])
        topo = build_hanoi_topology()
        node_names = topo.get('node_names', [])
        if len(node_names) == 65:
            self.monitor_node_indices = [node_names.index(n) for n in monitor_names if n in node_names]
        else:
            self.monitor_node_indices = [int(n) - 2 for n in monitor_names]

    def load_model(self, model_name='finetune_best'):
        """加载微调后的 PINN 模型及归一化参数"""
        self.inference.load_model(model_name)

    def localize(self, measured_heads, boundary_conditions):
        """
        单泄漏点精准定位
        measured_heads: 6 个监测节点总水头 (m)，物理单位
        boundary_conditions: {demands, reservoir_head}
        """
        demands = np.asarray(boundary_conditions['demands'], dtype=np.float32).flatten()
        reservoir_head = float(boundary_conditions['reservoir_head'])
        measured = np.asarray(measured_heads, dtype=np.float32).flatten()

        num_original_nodes = 31
        num_total_locations = num_original_nodes + 34

        candidate_losses = self._fast_screen_locations(
            measured, demands, reservoir_head, num_original_nodes, num_total_locations
        )

        top_k = min(5, num_total_locations)
        top_indices = np.argsort(candidate_losses)[:top_k]

        best_result = None
        best_loss = float('inf')

        for loc_idx in top_indices:
            result = self._optimize_for_location(
                int(loc_idx), measured, demands, reservoir_head, num_original_nodes
            )
            if result is not None and result['loss'] < best_loss:
                best_loss = result['loss']
                best_result = result

        if best_result is None:
            return {'success': False, 'message': '定位失败'}

        loc_idx = best_result['location_index']
        leak_type = 'node' if loc_idx < num_original_nodes else 'pipe'
        topo = build_hanoi_topology()
        node_names = topo.get('node_names', [])

        localization_result = {
            'success': True,
            'leak_type': leak_type,
            'location_index': int(loc_idx),
            'leak_area_m2': float(best_result['leak_area']),
            'leak_relative_position': float(best_result['leak_relative_position']),
            'loss': float(best_result['loss']),
            'confidence': self._compute_confidence(best_result['loss']),
            'inference_time_ms': best_result['time_ms'],
        }

        if leak_type == 'node':
            localization_result['node_id'] = node_names[loc_idx] if loc_idx < len(node_names) else str(loc_idx + 2)
        else:
            pipe_idx = loc_idx - num_original_nodes
            localization_result['pipe_index'] = int(pipe_idx)
            localization_result['pipe_id'] = f'{pipe_idx + 1}'
            localization_result['leak_node_id'] = f'Leak_{pipe_idx + 1}'

        leak_area = best_result['leak_area']
        if leak_area > 0 and best_result.get('pred_pressure', 0) > 0:
            h = best_result['pred_pressure']
            leak_flow = 0.75 * leak_area * np.sqrt(2 * self.G * h)
            localization_result['estimated_leak_flow_m3s'] = float(leak_flow)

        return localization_result

    def _fast_screen_locations(self, measured_heads, demands, reservoir_head,
                               num_original_nodes, num_total_locations):
        """快速筛选候选泄漏位置（仅前向推理）"""
        model = self.inference.model
        model.eval()
        measured = np.asarray(measured_heads, dtype=np.float32)
        losses = np.zeros(num_total_locations, dtype=np.float64)

        leak_loc_zeros = np.zeros(num_total_locations, dtype=np.float32)

        with torch.no_grad():
            for loc_idx in range(num_total_locations):
                leak_loc = leak_loc_zeros.copy()
                leak_loc[loc_idx] = 1.0
                k = 0.5 if loc_idx >= num_original_nodes else 0.0
                inp = self.inference.construct_input(
                    demands, leak_loc, k, 1e-4, reservoir_head
                )
                if self.inference._norm_loaded:
                    inp = self.inference.normalize_input(inp)
                x = torch.FloatTensor(inp).unsqueeze(0).to(self.device)
                out = model(x).cpu().numpy().flatten()
                if self.inference._norm_loaded:
                    out = self.inference.denormalize_output(out)
                pred_monitor = out[self.monitor_node_indices]
                losses[loc_idx] = np.mean((pred_monitor - measured) ** 2)

        return losses

    def _optimize_for_location(self, loc_idx, measured_heads, demands,
                               reservoir_head, num_original_nodes):
        """对固定泄漏位置优化面积 A 与管段相对位置 k"""
        model = self.inference.model
        model.eval()

        leak_area = torch.tensor([1e-5], dtype=torch.float32, device=self.device, requires_grad=True)
        leak_k = torch.tensor([0.5], dtype=torch.float32, device=self.device, requires_grad=True)
        measured_t = torch.FloatTensor(measured_heads).to(self.device)

        optimizer = torch.optim.LBFGS(
            [leak_area, leak_k],
            lr=1.0,
            max_iter=self.inv_config['max_iterations'],
            tolerance_grad=1e-7,
            tolerance_change=self.inv_config['convergence_threshold'],
        )

        no_improvement = 0
        prev_loss = float('inf')
        start_time = time.time()
        lambda_sparse = self.inv_config.get('lambda_sparse', 1e-4)
        pred_pressure_holder = [0.0]

        def closure():
            nonlocal prev_loss, no_improvement
            optimizer.zero_grad()

            area_clamped = torch.clamp(leak_area[0], min=0.0)
            k_clamped = torch.clamp(leak_k[0], 0.05, 0.95)

            inp_np = self._build_input_numpy(
                demands, loc_idx, float(area_clamped.item()),
                float(k_clamped.item()) if loc_idx >= num_original_nodes else 0.0,
                reservoir_head, num_original_nodes,
            )
            if self.inference._norm_loaded:
                inp_np = self.inference.normalize_input(inp_np)

            x = torch.FloatTensor(inp_np).unsqueeze(0).to(self.device)
            out_norm = model(x)

            if self.inference._norm_loaded:
                prep = self.inference.preprocessor
                o_min = torch.FloatTensor(prep.norm_params['output_min']).to(self.device)
                o_max = torch.FloatTensor(prep.norm_params['output_max']).to(self.device)
                out_phys = out_norm * (o_max - o_min) + o_min
            else:
                out_phys = out_norm

            pred_heads = out_phys[0, :65]
            monitor_pred = pred_heads[self.monitor_node_indices]
            data_loss = torch.mean((monitor_pred - measured_t) ** 2)

            sparse_loss = area_clamped
            k_reg = torch.zeros(1, device=self.device)
            if loc_idx >= num_original_nodes:
                k_reg = (k_clamped - 0.5) ** 2 * 0.001

            loss = data_loss + lambda_sparse * sparse_loss + k_reg
            loss.backward()

            if loc_idx < len(self.monitor_node_indices):
                pred_pressure_holder[0] = float(pred_heads[loc_idx].detach().cpu().item())

            return loss

        try:
            for _ in range(10):
                loss_val = optimizer.step(closure)
                lv = loss_val.item() if hasattr(loss_val, 'item') else float(loss_val)
                if abs(prev_loss - lv) < self.inv_config['convergence_threshold']:
                    no_improvement += 1
                else:
                    no_improvement = 0
                prev_loss = lv
                if no_improvement >= self.inv_config['no_improvement_limit']:
                    break
        except Exception:
            return None

        time_ms = (time.time() - start_time) * 1000
        with torch.no_grad():
            area_val = max(0.0, float(leak_area.item()))
            k_val = float(torch.clamp(leak_k, 0.05, 0.95).item()) if loc_idx >= num_original_nodes else 0.0

        return {
            'location_index': loc_idx,
            'leak_area': area_val,
            'leak_relative_position': k_val,
            'loss': prev_loss,
            'time_ms': time_ms,
            'pred_pressure': pred_pressure_holder[0],
        }

    def _build_input_numpy(self, demands, loc_idx, leak_area, leak_k,
                           reservoir_head, num_original_nodes):
        num_leak_locations = num_original_nodes + 34
        num_pipes = 34
        leak_area_per_node = np.zeros(num_leak_locations, dtype=np.float32)
        leak_area_per_node[loc_idx] = leak_area
        pipe_leak_positions = np.zeros(num_pipes, dtype=np.float32)
        if loc_idx >= num_original_nodes:
            pipe_leak_positions[loc_idx - num_original_nodes] = leak_k
        return np.concatenate([
            np.asarray(demands, dtype=np.float32),
            leak_area_per_node,
            pipe_leak_positions,
            np.array([reservoir_head], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
        ])

    def _compute_confidence(self, loss):
        return float(max(0.0, min(1.0, 1.0 - loss * 100)))

    def batch_verify(self, test_data_path, model_name='finetune_best', max_samples=50):
        """批量漏损定位精度验证"""
        self.load_model(model_name)
        if not os.path.exists(test_data_path):
            return {'message': f'测试数据不存在: {test_data_path}'}

        data = np.load(test_data_path)
        node_heads = data['node_heads']
        demands = data['demands']
        reservoir_heads = data['reservoir_heads']
        leak_location_ids = data['leak_location_ids']
        leak_relative_positions = data['leak_relative_positions']
        leak_areas = data['leak_areas']
        is_fault = data['is_fault']

        fault_indices = np.where(is_fault)[0]
        if len(fault_indices) == 0:
            return {'message': '测试集中无故障样本'}

        verify_indices = fault_indices[: min(max_samples, len(fault_indices))]

        correct_location = 0
        k_errors = []
        area_errors = []
        inference_times = []

        for idx in verify_indices:
            true_loc = int(np.argmax(leak_location_ids[idx]))
            true_k = float(leak_relative_positions[idx])
            true_area = float(leak_areas[idx])

            # 监测点总水头：node_heads 第0列为水库，junction 从列1起
            if node_heads.shape[1] > 65:
                junction_heads = node_heads[idx, 1:66]
            else:
                junction_heads = node_heads[idx, :65]
            monitor_heads = junction_heads[self.monitor_node_indices]

            boundary = {
                'demands': demands[idx],
                'reservoir_head': float(reservoir_heads[idx]),
            }

            start_time = time.time()
            result = self.localize(monitor_heads, boundary)
            inference_times.append((time.time() - start_time) * 1000)

            if result.get('success'):
                pred_loc = result['location_index']
                if pred_loc == true_loc:
                    correct_location += 1
                num_original = 31
                if true_loc >= num_original and result.get('leak_relative_position', 0) > 0:
                    k_errors.append(abs(result['leak_relative_position'] - true_k))
                if true_area > 0 and result.get('leak_area_m2', 0) > 0:
                    area_errors.append(abs(result['leak_area_m2'] - true_area) / true_area * 100)

        num_verify = len(verify_indices)
        report = {
            'num_verified': num_verify,
            'location_accuracy_pct': float(correct_location / num_verify * 100) if num_verify else 0,
            'mean_k_error': float(np.mean(k_errors)) if k_errors else 0,
            'max_k_error': float(np.max(k_errors)) if k_errors else 0,
            'mean_area_error_pct': float(np.mean(area_errors)) if area_errors else 0,
            'mean_inference_time_ms': float(np.mean(inference_times)) if inference_times else 0,
            'max_inference_time_ms': float(np.max(inference_times)) if inference_times else 0,
            'norm_params_loaded': self.inference._norm_loaded,
        }

        self._save_report(report, 'leak_localization')
        return report

    def _save_report(self, report, name):
        reports_dir = os.path.join(self._project_root(), 'reports')
        os.makedirs(reports_dir, exist_ok=True)
        filepath = os.path.join(reports_dir, f'{name}_report.json')
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    def _project_root(self):
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
