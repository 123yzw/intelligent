"""
可视化模块业务逻辑：WNTR 稳态仿真、PINN 推理对比、拓扑元数据。
"""
import copy
import json
import os
import warnings

import numpy as np
import wntr

from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.simulator import WNTRSimulatorEngine
from src.simulation.result_ordering import (
    extract_from_simulation,
    get_pinn_node_names,
    get_pinn_pipe_names,
)
from src.pinn.pinn_model import build_hanoi_topology


class VisualizationService:
    """封装管网配置、WNTR 仿真与 PINN/WNTR 对比逻辑。"""

    ORIGINAL_NODE_NAMES = [str(i) for i in range(2, 33)]

    def __init__(self, config, network_mgr, inference_engine):
        self.config = config
        self.network_mgr = network_mgr
        self.inference_engine = inference_engine
        self.simulator = WNTRSimulatorEngine(config)
        self.topo = build_hanoi_topology()
        self._project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )

    def get_topology_meta(self):
        """返回 PINN 拓扑顺序的节点/管段名称列表，供前端颜色映射对齐。"""
        return {
            'node_names': get_pinn_node_names(),
            'pipe_names': get_pinn_pipe_names(),
            'reservoir_name': self.network_mgr.reservoir_name,
            'monitor_nodes': self.config['network'].get(
                'monitor_nodes', ['2', '5', '10', '15', '20', '30']
            ),
        }

    def _apply_boundary_conditions(self, wn, demands, reservoir_head):
        """在管网副本上设置需水量与水库水头。"""
        for i, node_name in enumerate(self.ORIGINAL_NODE_NAMES):
            if i >= len(demands):
                break
            try:
                node = wn.get_node(node_name)
            except Exception:
                continue
            if not hasattr(node, 'demand_timeseries_list'):
                continue
            if len(node.demand_timeseries_list) > 0:
                node.demand_timeseries_list[0].base_value = float(demands[i])
            else:
                node.add_demand(base=float(demands[i]), pattern_name=None)

        if self.network_mgr.reservoir_name:
            wn.get_node(self.network_mgr.reservoir_name).base_head = float(reservoir_head)

    def _clear_leaks_on_copy(self, wn):
        """在仿真副本上清除所有泄漏，不修改主管网对象。"""
        for _, node in wn.nodes():
            if not isinstance(node, wntr.network.Junction):
                continue
            if hasattr(node, '_leak') and node._leak:
                if hasattr(node, 'remove_leak'):
                    try:
                        node.remove_leak(wn)
                        continue
                    except Exception:
                        pass
                if hasattr(node, 'leak_area'):
                    node.leak_area = None
                if hasattr(node, '_leak'):
                    node._leak = False

    def _reset_pipe_lengths_on_copy(self, wn):
        """将副本中所有拆分管段重置为 k=0.5 均分长度。"""
        for pipe_id, params in self.network_mgr.original_pipe_params.items():
            L = params['length']
            try:
                wn.get_link(f'{pipe_id}_left').length = L / 2.0
                wn.get_link(f'{pipe_id}_right').length = L / 2.0
            except Exception as exc:
                warnings.warn(f'重置管段 {pipe_id} 失败: {exc}', stacklevel=2)

    def _apply_leak_conditions(self, wn, leak_location_id, leak_relative_position, leak_area):
        """在管网副本上配置泄漏位置与孔口面积。"""
        leak_location_id = np.asarray(leak_location_id, dtype=np.float32).flatten()
        leak_area = float(leak_area)
        if leak_area <= 0 or np.max(leak_location_id) <= 0:
            return

        loc_idx = int(np.argmax(leak_location_id))
        if loc_idx < 31:
            node_name = self.ORIGINAL_NODE_NAMES[loc_idx]
            node = wn.get_node(node_name)
            node.add_leak(wn, area=leak_area, discharge_coeff=0.75, start_time=0)
            return

        pipe_idx = loc_idx - 31
        pipe_id = str(pipe_idx + 1)
        k = float(np.asarray(leak_relative_position).reshape(-1)[0])
        k = float(np.clip(k, self.config['network']['leak_k_min'], self.config['network']['leak_k_max']))

        L_original = self.network_mgr.original_pipe_params[pipe_id]['length']
        left_id = f'{pipe_id}_left'
        right_id = f'{pipe_id}_right'
        wn.get_link(left_id).length = L_original * k
        wn.get_link(right_id).length = L_original * (1.0 - k)

        start_node = self.network_mgr.original_pipe_params[pipe_id]['start_node']
        end_node = self.network_mgr.original_pipe_params[pipe_id]['end_node']
        start_coord = wn.get_node(start_node).coordinates
        end_coord = wn.get_node(end_node).coordinates
        leak_coord = (
            start_coord[0] + k * (end_coord[0] - start_coord[0]),
            start_coord[1] + k * (end_coord[1] - start_coord[1]),
        )
        wn.get_node(f'Leak_{pipe_id}').coordinates = leak_coord
        wn.get_node(f'Leak_{pipe_id}').add_leak(wn, area=leak_area, discharge_coeff=0.75, start_time=0)

    def run_wntr_simulation(self, demands, leak_location_id, leak_relative_position,
                            leak_area, reservoir_head):
        """
        单工况 WNTR 稳态仿真，返回与 PINN 输出对齐的 65 节点 + 68 管段结果。
        """
        if self.network_mgr.wn_extended is None:
            raise RuntimeError('扩展管网未构建')

        wn = copy.deepcopy(self.network_mgr.wn_extended)
        self._clear_leaks_on_copy(wn)
        self._reset_pipe_lengths_on_copy(wn)
        self._apply_boundary_conditions(wn, demands, reservoir_head)
        self._apply_leak_conditions(wn, leak_location_id, leak_relative_position, leak_area)

        wn.reset_initial_values()
        sim = wntr.sim.WNTRSimulator(wn)
        try:
            results = sim.run_sim()
            if results.node['pressure'].empty:
                raise RuntimeError('WNTR 仿真未收敛')
        except Exception as exc:
            raise RuntimeError(f'WNTR 仿真失败: {exc}') from exc

        ordered = extract_from_simulation(results)

        link_headloss = None
        if 'headloss' in results.link:
            link_headloss = self._reorder_link_values(results.link['headloss'].iloc[-1])
        elif 'head_loss' in results.link:
            link_headloss = self._reorder_link_values(results.link['head_loss'].iloc[-1])

        return {
            'node_heads': ordered['node_head'].tolist(),
            'node_demands': ordered['node_demand'].tolist(),
            'link_flows': ordered['link_flowrate'].tolist(),
            'link_headloss': link_headloss.tolist() if link_headloss is not None else None,
            'leak_demand': ordered['leak_demand'].tolist() if ordered.get('leak_demand') is not None else None,
        }

    def _reorder_link_values(self, series):
        pipe_names = get_pinn_pipe_names()
        index_names = [str(n) for n in series.index]
        name_to_val = {n: float(v) for n, v in zip(index_names, series.values)}
        return np.array([name_to_val.get(n, 0.0) for n in pipe_names], dtype=np.float32)

    def compare_pinn_wntr(self, demands, leak_location_id, leak_relative_position,
                          leak_area, reservoir_head):
        """同一工况下 PINN 推理与 WNTR 仿真对比。"""
        input_vector = self.inference_engine.construct_input(
            demands=demands,
            leak_location_id=np.array(leak_location_id),
            leak_relative_positions=leak_relative_position,
            leak_areas=leak_area,
            reservoir_head=reservoir_head,
        )
        pinn = self.inference_engine.predict_single(input_vector)
        wntr = self.run_wntr_simulation(
            demands, leak_location_id, leak_relative_position, leak_area, reservoir_head
        )

        pinn_heads = np.asarray(pinn['node_heads'], dtype=np.float64)
        wntr_heads = np.asarray(wntr['node_heads'], dtype=np.float64)
        pinn_flows = np.asarray(pinn['link_flows'], dtype=np.float64)
        wntr_flows = np.asarray(wntr['link_flows'], dtype=np.float64)

        head_errors = pinn_heads - wntr_heads
        flow_errors = pinn_flows - wntr_flows

        monitor_names = self.config['network'].get('monitor_nodes', ['2', '5', '10', '15', '20', '30'])
        node_names = get_pinn_node_names()
        monitor_indices = [node_names.index(n) for n in monitor_names if n in node_names]

        return {
            'pinn': {
                'node_heads': pinn_heads.tolist(),
                'link_flows': pinn_flows.tolist(),
                'inference_time_ms': pinn['inference_time_ms'],
            },
            'wntr': wntr,
            'errors': {
                'head_abs': np.abs(head_errors).tolist(),
                'head_rel_pct': (np.abs(head_errors) / (np.abs(wntr_heads) + 1e-6) * 100).tolist(),
                'flow_abs': np.abs(flow_errors).tolist(),
                'flow_rel_pct': (np.abs(flow_errors) / (np.abs(wntr_flows) + 1e-6) * 100).tolist(),
                'head_rmse_m': float(np.sqrt(np.mean(head_errors ** 2))),
                'flow_rmse_Ls': float(np.sqrt(np.mean(flow_errors ** 2)) * 1000),
            },
            'monitor_indices': monitor_indices,
            'monitor_names': monitor_names,
        }

    def load_training_history(self):
        """加载预训练/微调损失曲线数据。"""
        models_dir = os.path.join(self._project_root, 'models')
        history = {'pretrain': [], 'finetune': []}

        pretrain_path = os.path.join(models_dir, 'pretrain_history.json')
        if os.path.exists(pretrain_path):
            with open(pretrain_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                history['pretrain'] = self._downsample_history(data)

        progress_path = os.path.join(models_dir, 'training_progress.json')
        if os.path.exists(progress_path):
            with open(progress_path, 'r', encoding='utf-8') as f:
                progress = json.load(f)
                if 'finetune' in progress:
                    history['finetune'] = progress['finetune']

        return history

    def _downsample_history(self, records, max_points=500):
        """下采样训练历史，避免前端渲染过慢。"""
        if len(records) <= max_points:
            return records
        step = max(1, len(records) // max_points)
        return records[::step]

    def load_accuracy_report(self):
        """加载精度验收报告。"""
        path = os.path.join(self._project_root, 'models', 'accuracy_report.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
