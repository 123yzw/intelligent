import torch
import numpy as np
import time
import os
import json
from datetime import datetime
from src.pinn.pinn_model import build_hanoi_topology
from src.pinn.loss_function import PINNLossFunction
from src.module4_inference.inference import PINNInference
from src.config_loader import get_config


class LeakLocalizer:
    """
    漏损定位反演器
    基于 L-BFGS 二阶优化器，固定 PINN 模型权重
    优化：泄漏位置（离散枚举 + 多泄漏面积粗筛）+ 管段相对位置 k + 泄漏孔口面积 A
    目标：最小化 6 个监测点水头残差 + λ_pde|R_pde|² + λ_sparse||x_leak||_1
    """

    NUM_ORIGINAL_NODES = 31
    NUM_PIPES = 34
    NUM_TOTAL_LOCATIONS = 65

    def __init__(self, config=None, device=None):
        self.config = config or get_config()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.inv_config = self.config['inverse']
        self.net_config = self.config['network']
        self.inference = PINNInference(self.config, device)
        self.G = 9.81
        self.topo = build_hanoi_topology()
        self.pipe_lengths = self.topo['original_pipe_lengths']
        self.node_names = self.topo.get('node_names', [])

        monitor_names = self.net_config.get('monitor_nodes', ['2', '5', '10', '15', '20', '30'])
        if len(self.node_names) == self.NUM_TOTAL_LOCATIONS:
            self.monitor_node_indices = [
                self.node_names.index(n) for n in monitor_names if n in self.node_names
            ]
        else:
            self.monitor_node_indices = [int(n) - 2 for n in monitor_names]

        self._physics_loss = None
        self._screen_areas = self._default_screen_areas()

    def _default_screen_areas(self):
        """粗筛候选泄漏面积（m²），覆盖常见泄漏孔径范围"""
        cm2_min, cm2_max = self.config['simulation'].get('leak_area_range_cm2', [0.1, 100.0])
        areas_m2 = np.logspace(
            np.log10(cm2_min * 1e-4),
            np.log10(cm2_max * 1e-4),
            num=7,
        )
        return areas_m2.astype(np.float32)

    def _init_physics_loss(self):
        """初始化物理残差计算器（含归一化参数）"""
        if self._physics_loss is not None:
            return
        self._physics_loss = PINNLossFunction(self.config, mode='finetune').to(self.device)
        if self.inference._norm_loaded:
            prep = self.inference.preprocessor
            self._physics_loss.set_norm_params(
                prep.norm_params['output_min'],
                prep.norm_params['output_max'],
                prep.norm_params['input_min'],
                prep.norm_params['input_max'],
            )

    def load_model(self, model_name='finetune_best'):
        """加载微调后的 PINN 模型及归一化参数"""
        self.inference.load_model(model_name)
        self._physics_loss = None

    def localize(self, measured_heads, boundary_conditions):
        """
        单泄漏点精准定位
        measured_heads: 6 个监测节点总水头 (m)，物理单位
        boundary_conditions: {demands, reservoir_head}
        """
        demands = np.asarray(boundary_conditions['demands'], dtype=np.float32).flatten()
        reservoir_head = float(boundary_conditions['reservoir_head'])
        measured = np.asarray(measured_heads, dtype=np.float32).flatten()

        candidate_scores, candidate_areas = self._fast_screen_locations(
            measured, demands, reservoir_head
        )
        top_k = min(3, self.NUM_TOTAL_LOCATIONS)
        top_indices = np.argsort(candidate_scores)[:top_k]

        candidates = []
        screening_losses = {}

        for loc_idx in top_indices:
            loc_idx = int(loc_idx)
            init_area = float(candidate_areas[loc_idx])
            init_k = float(getattr(self, '_screen_best_k', np.zeros(self.NUM_TOTAL_LOCATIONS))[loc_idx])
            screening_losses[loc_idx] = float(candidate_scores[loc_idx])
            result = self._optimize_for_location(
                loc_idx, measured, demands, reservoir_head, init_area, init_k=init_k
            )
            if result is not None:
                candidates.append(result)

        if candidates:
            best_result = min(
                candidates,
                key=lambda r: (r['loss'], screening_losses.get(r['location_index'], float('inf'))),
            )
        else:
            selected_idx = int(top_indices[0])
            best_result = {
                'location_index': selected_idx,
                'leak_area': float(candidate_areas[selected_idx]),
                'leak_relative_position': float(getattr(self, '_screen_best_k', np.zeros(self.NUM_TOTAL_LOCATIONS))[selected_idx])
                if selected_idx >= self.NUM_ORIGINAL_NODES else 0.0,
                'loss': float(candidate_scores[selected_idx]),
                'time_ms': 0.0,
                'pred_head_at_leak': 0.0,
            }

        return self._format_result(
            best_result, screening_losses.get(best_result['location_index'])
        )

    def _fast_screen_locations(self, measured_heads, demands, reservoir_head):
        """
        多泄漏面积 + 多管段 k 值 + 批量前向推理快速筛选候选位置
        返回每个位置的最小监测残差及对应最优面积
        """
        model = self.inference.model
        model.eval()
        measured = np.asarray(measured_heads, dtype=np.float32)
        demands = np.asarray(demands, dtype=np.float32).flatten()
        best_losses = np.full(self.NUM_TOTAL_LOCATIONS, np.inf, dtype=np.float64)
        best_areas = np.zeros(self.NUM_TOTAL_LOCATIONS, dtype=np.float32)
        best_k = np.zeros(self.NUM_TOTAL_LOCATIONS, dtype=np.float32)

        k_min = self.net_config.get('leak_k_min', 0.05)
        k_max = self.net_config.get('leak_k_max', 0.95)
        pipe_k_candidates = np.linspace(k_min, k_max, 5, dtype=np.float32)

        batch_specs = []
        for loc_idx in range(self.NUM_TOTAL_LOCATIONS):
            k_list = [0.0] if loc_idx < self.NUM_ORIGINAL_NODES else pipe_k_candidates
            for area in self._screen_areas:
                for k in k_list:
                    batch_specs.append((loc_idx, float(area), float(k)))

        chunk_size = 128
        with torch.no_grad():
            for start in range(0, len(batch_specs), chunk_size):
                chunk = batch_specs[start:start + chunk_size]
                batch_inputs = []
                for loc_idx, area, k in chunk:
                    leak_loc = np.zeros(self.NUM_TOTAL_LOCATIONS, dtype=np.float32)
                    leak_loc[loc_idx] = 1.0
                    pipe_k = np.zeros(self.NUM_PIPES, dtype=np.float32)
                    if loc_idx >= self.NUM_ORIGINAL_NODES:
                        pipe_k[loc_idx - self.NUM_ORIGINAL_NODES] = k
                    inp = np.concatenate([
                        demands,
                        leak_loc * area,
                        pipe_k,
                        np.array([reservoir_head, 1.0], dtype=np.float32),
                    ])
                    if self.inference._norm_loaded:
                        inp = self.inference.normalize_input(inp)
                    batch_inputs.append(inp)

                x = torch.FloatTensor(np.stack(batch_inputs)).to(self.device)
                out = model(x).cpu().numpy()
                if self.inference._norm_loaded:
                    out = self.inference.preprocessor.inverse_normalize(out, 'output')

                for i, (loc_idx, area, k) in enumerate(chunk):
                    pred_monitor = out[i, self.monitor_node_indices]
                    loss = float(np.mean((pred_monitor - measured) ** 2))
                    if loss < best_losses[loc_idx]:
                        best_losses[loc_idx] = loss
                        best_areas[loc_idx] = area
                        best_k[loc_idx] = k

        self._screen_best_k = best_k
        return best_losses, best_areas

    def _optimize_for_location(self, loc_idx, measured_heads, demands,
                               reservoir_head, init_area, init_k=0.5):
        """对固定泄漏位置优化面积 A 与管段相对位置 k（L-BFGS + 物理约束）"""
        self._init_physics_loss()
        model = self.inference.model
        model.eval()

        log_area = torch.tensor(
            [np.log(max(init_area, 1e-8))],
            dtype=torch.float32, device=self.device, requires_grad=True,
        )
        k_init = init_k if loc_idx >= self.NUM_ORIGINAL_NODES else 0.5
        leak_k = torch.tensor(
            [k_init], dtype=torch.float32, device=self.device, requires_grad=True,
        )
        measured_t = torch.FloatTensor(measured_heads).to(self.device)

        lambda_sparse = self.inv_config.get('lambda_sparse', 1e-4)
        lambda_pde = self.inv_config.get('lambda_physics_inv', 0.2)
        k_min = self.net_config.get('leak_k_min', 0.05)
        k_max = self.net_config.get('leak_k_max', 0.95)

        optimizer = torch.optim.LBFGS(
            [log_area, leak_k],
            lr=1.0,
            max_iter=self.inv_config['max_iterations'],
            tolerance_grad=1e-7,
            tolerance_change=self.inv_config['convergence_threshold'],
        )

        no_improvement = 0
        prev_loss = float('inf')
        start_time = time.time()
        pred_head_at_leak = [0.0]

        def closure():
            nonlocal prev_loss, no_improvement
            optimizer.zero_grad()

            area = torch.exp(log_area[0]).clamp(min=1e-8, max=0.01)
            k_clamped = torch.clamp(leak_k[0], k_min, k_max)
            k_val = k_clamped if loc_idx >= self.NUM_ORIGINAL_NODES else torch.tensor(
                0.0, device=self.device, dtype=torch.float32
            )

            x_norm = self._build_input_tensor(
                demands, loc_idx, area, k_val, reservoir_head
            )
            out_norm = model(x_norm)

            if self.inference._norm_loaded:
                prep = self.inference.preprocessor
                o_min = torch.as_tensor(prep.norm_params['output_min'], device=self.device, dtype=torch.float32).flatten()
                o_max = torch.as_tensor(prep.norm_params['output_max'], device=self.device, dtype=torch.float32).flatten()
                out_phys = out_norm * (o_max - o_min) + o_min
                i_min = torch.as_tensor(prep.norm_params['input_min'], device=self.device, dtype=torch.float32).flatten()
                i_max = torch.as_tensor(prep.norm_params['input_max'], device=self.device, dtype=torch.float32).flatten()
                inp_phys = x_norm * (i_max - i_min) + i_min
            else:
                out_phys = out_norm
                inp_phys = x_norm

            pred_heads = out_phys[0, :65]
            monitor_pred = pred_heads[self.monitor_node_indices]
            rel_err = (monitor_pred - measured_t) / (torch.abs(measured_t) + 1e-3)
            data_loss = torch.mean(rel_err ** 2)

            if self._physics_loss is not None and self._physics_loss._norm_params_set:
                L_pde, _ = self._physics_loss._compute_physics_loss(out_phys, inp_phys)
            else:
                L_pde = torch.tensor(0.0, device=self.device)

            sparse_loss = area
            loss = data_loss + lambda_pde * L_pde + lambda_sparse * sparse_loss
            loss.backward()

            pred_head_at_leak[0] = float(pred_heads[loc_idx].detach().cpu().item())
            lv = float(loss.detach().cpu().item())
            if abs(prev_loss - lv) < self.inv_config['convergence_threshold']:
                no_improvement += 1
            else:
                no_improvement = 0
            prev_loss = lv
            return loss

        try:
            for _ in range(5):
                optimizer.step(closure)
                if no_improvement >= min(30, self.inv_config['no_improvement_limit']):
                    break
        except Exception:
            return None

        time_ms = (time.time() - start_time) * 1000
        with torch.no_grad():
            area_val = float(torch.exp(log_area[0]).clamp(min=1e-8, max=0.01).item())
            k_val = float(torch.clamp(leak_k, k_min, k_max).item()) if loc_idx >= self.NUM_ORIGINAL_NODES else 0.0

        return {
            'location_index': loc_idx,
            'leak_area': area_val,
            'leak_relative_position': k_val,
            'loss': prev_loss,
            'time_ms': time_ms,
            'pred_head_at_leak': pred_head_at_leak[0],
        }

    def _build_input_tensor(self, demands, loc_idx, leak_area, leak_k, reservoir_head):
        """可微分输入向量构建（支持 L-BFGS 对 A、k 求梯度）"""
        inp = torch.zeros(132, device=self.device, dtype=torch.float32)
        inp[:self.NUM_ORIGINAL_NODES] = torch.as_tensor(
            demands, device=self.device, dtype=torch.float32
        )
        inp[self.NUM_ORIGINAL_NODES + loc_idx] = leak_area
        if loc_idx >= self.NUM_ORIGINAL_NODES:
            pipe_idx = loc_idx - self.NUM_ORIGINAL_NODES
            inp[96 + pipe_idx] = leak_k
        inp[130] = reservoir_head
        inp[131] = 1.0

        if self.inference._norm_loaded:
            prep = self.inference.preprocessor
            i_min = torch.as_tensor(
                prep.norm_params['input_min'], device=self.device, dtype=torch.float32
            ).flatten()
            i_max = torch.as_tensor(
                prep.norm_params['input_max'], device=self.device, dtype=torch.float32
            ).flatten()
            inp = (inp - i_min) / (i_max - i_min + 1e-8)
        return inp.unsqueeze(0)

    def _build_input_numpy(self, demands, loc_idx, leak_area, leak_k, reservoir_head):
        leak_area_per_node = np.zeros(self.NUM_TOTAL_LOCATIONS, dtype=np.float32)
        leak_area_per_node[loc_idx] = leak_area
        pipe_leak_positions = np.zeros(self.NUM_PIPES, dtype=np.float32)
        if loc_idx >= self.NUM_ORIGINAL_NODES:
            pipe_leak_positions[loc_idx - self.NUM_ORIGINAL_NODES] = leak_k
        return np.concatenate([
            np.asarray(demands, dtype=np.float32),
            leak_area_per_node,
            pipe_leak_positions,
            np.array([reservoir_head, 1.0], dtype=np.float32),
        ])

    def _format_result(self, best_result, screening_loss=None):
        loc_idx = best_result['location_index']
        leak_type = 'node' if loc_idx < self.NUM_ORIGINAL_NODES else 'pipe'

        result = {
            'success': True,
            'leak_type': leak_type,
            'location_index': int(loc_idx),
            'leak_area_m2': float(best_result['leak_area']),
            'leak_relative_position': float(best_result['leak_relative_position']),
            'loss': float(best_result['loss']),
            'confidence': self._compute_confidence(best_result['loss'], screening_loss),
            'inference_time_ms': best_result['time_ms'],
        }

        if leak_type == 'node':
            result['node_id'] = self.node_names[loc_idx] if loc_idx < len(self.node_names) else str(loc_idx + 2)
        else:
            pipe_idx = loc_idx - self.NUM_ORIGINAL_NODES
            pipe_id = str(pipe_idx + 1)
            result['pipe_index'] = int(pipe_idx)
            result['pipe_id'] = pipe_id
            result['leak_node_id'] = f'Leak_{pipe_id}'
            pipe_len = float(self.pipe_lengths[pipe_idx])
            k = best_result['leak_relative_position']
            result['distance_from_start_m'] = float(k * pipe_len)
            result['distance_from_end_m'] = float((1.0 - k) * pipe_len)
            result['pipe_length_m'] = pipe_len

        leak_area = best_result['leak_area']
        h = best_result.get('pred_head_at_leak', 0.0)
        if leak_area > 0 and h > 0:
            result['estimated_leak_flow_m3s'] = float(0.75 * leak_area * np.sqrt(2 * self.G * h))

        return result

    def _compute_confidence(self, loss, screening_loss=None):
        ref = float(screening_loss if screening_loss is not None else loss)
        return float(max(0.0, min(1.0, np.exp(-ref * 20))))

    def batch_verify(self, test_data_path, model_name='finetune_best', max_samples=100):
        """批量漏损定位精度验证"""
        self.load_model(model_name)
        if not os.path.exists(test_data_path):
            return {'message': f'测试数据不存在: {test_data_path}'}

        data = np.load(test_data_path)
        is_fault = data['is_fault']
        fault_indices = np.where(is_fault)[0]
        if len(fault_indices) == 0:
            return {'message': '测试集中无故障样本'}

        verify_indices = fault_indices[: min(max_samples, len(fault_indices))]

        correct_node = correct_pipe = 0
        count_node = count_pipe = 0
        k_errors = []
        flow_errors = []
        inference_times = []

        for idx in verify_indices:
            true_loc = int(np.argmax(data['leak_location_ids'][idx]))
            true_k = float(data['leak_relative_positions'][idx])
            true_area = float(data['leak_areas'][idx])

            junction_heads = data['node_heads'][idx, :65]
            monitor_heads = junction_heads[self.monitor_node_indices]
            boundary = {
                'demands': data['demands'][idx],
                'reservoir_head': float(data['reservoir_heads'][idx]),
            }

            start_time = time.time()
            result = self.localize(monitor_heads, boundary)
            inference_times.append((time.time() - start_time) * 1000)

            if not result.get('success'):
                continue

            pred_loc = result['location_index']
            if true_loc < self.NUM_ORIGINAL_NODES:
                count_node += 1
                if pred_loc == true_loc:
                    correct_node += 1
            else:
                count_pipe += 1
                if pred_loc == true_loc:
                    correct_pipe += 1
                if result.get('leak_relative_position', 0) > 0:
                    k_errors.append(abs(result['leak_relative_position'] - true_k))

            if true_area > 0 and result.get('estimated_leak_flow_m3s') is not None:
                true_h = float(junction_heads[true_loc])
                true_flow = 0.75 * true_area * np.sqrt(2 * self.G * max(true_h, 0))
                if true_flow > 1e-10:
                    pred_flow = result['estimated_leak_flow_m3s']
                    flow_errors.append(abs(pred_flow - true_flow) / true_flow * 100)

        num_verify = len(verify_indices)
        location_accuracy = (correct_node + correct_pipe) / num_verify * 100 if num_verify else 0

        report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_name': model_name,
            'num_verified': num_verify,
            'location_accuracy_pct': float(location_accuracy),
            'node_location_accuracy_pct': float(correct_node / count_node * 100) if count_node else 0,
            'pipe_location_accuracy_pct': float(correct_pipe / count_pipe * 100) if count_pipe else 0,
            'count_node': count_node,
            'count_pipe': count_pipe,
            'mean_k_error': float(np.mean(k_errors)) if k_errors else 0,
            'max_k_error': float(np.max(k_errors)) if k_errors else 0,
            'mean_flow_error_pct': float(np.mean(flow_errors)) if flow_errors else 0,
            'mean_inference_time_ms': float(np.mean(inference_times)) if inference_times else 0,
            'max_inference_time_ms': float(np.max(inference_times)) if inference_times else 0,
            'norm_params_loaded': self.inference._norm_loaded,
            'acceptance': self._evaluate_localization_acceptance(
                location_accuracy, k_errors, flow_errors, inference_times
            ),
        }

        self._save_report(report, 'leak_localization')
        return report

    def _evaluate_localization_acceptance(self, location_accuracy, k_errors, flow_errors, inference_times):
        mean_k = float(np.mean(k_errors)) if k_errors else 0.0
        mean_flow = float(np.mean(flow_errors)) if flow_errors else 0.0
        mean_time = float(np.mean(inference_times)) if inference_times else 999.0
        checks = {
            'location_accuracy_95': bool(location_accuracy >= 95.0),
            'mean_k_error_003': bool(mean_k <= 0.03),
            'flow_error_5pct': bool(mean_flow <= 5.0),
            'inference_500ms': bool(mean_time <= 500.0),
            'sparse_monitor_90pct': bool(location_accuracy >= 90.0),
        }
        return {'checks': checks, 'overall_pass': bool(all(checks.values()))}

    def _save_report(self, report, name):
        reports_dir = os.path.join(self._project_root(), 'reports')
        os.makedirs(reports_dir, exist_ok=True)
        filepath = os.path.join(reports_dir, f'{name}_report.json')
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    def _project_root(self):
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
