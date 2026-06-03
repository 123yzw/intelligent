import numpy as np
import os
import json
import time
from src.module4_inference.inference import PINNInference
from src.simulation.preprocessor import SamplePreprocessor
from src.config_loader import get_config


class AccuracyVerifier:
    """
    PINN模型精度验证器
    预训练模型验证基准：标称糙率(C=130)下WNTRSimulator解算真值
    微调后模型验证基准：糙率增大10%(C=143)后WNTRSimulator解算真值
    验证数据集：1万组独立测试集
    """

    def __init__(self, config=None, device=None):
        self.config = config or get_config()
        self.device = device
        self.inference = PINNInference(self.config, device)
        self.preprocessor = SamplePreprocessor(self.config)
        monitor_names = self.config['network'].get('monitor_nodes', ['2', '5', '10', '15', '20', '30'])
        self.monitor_node_indices = [int(n) - 2 for n in monitor_names]

    def verify_pretrain_model(self, test_data_path, model_name='pretrain_best'):
        """
        验证预训练模型精度
        验收指标：
        - 正常工况：节点水头相对误差≤3%，管段流量相对误差≤3%
        - 故障工况：节点水头相对误差≤5%，管段流量相对误差≤5%
        """
        self.inference.load_model(model_name)
        data = np.load(test_data_path)

        node_heads_true = data['node_heads']
        link_flowrates_true = data['link_flowrates']
        demands = data['demands']
        reservoir_heads = data['reservoir_heads']
        leak_location_ids = data['leak_location_ids']
        leak_relative_positions = data['leak_relative_positions']
        leak_areas = data['leak_areas']
        is_fault = data['is_fault']

        inputs = self.preprocessor._construct_inputs(
            demands, reservoir_heads, leak_location_ids,
            leak_relative_positions, leak_areas
        )

        result = self.inference.predict_batch(inputs, physical_units=True)
        node_heads_pred = result['node_heads']
        link_flows_pred = result['link_flows']

        node_heads_true_junctions = node_heads_true[:, 1:66] if node_heads_true.shape[1] > 65 else node_heads_true[:, 1:]

        normal_mask = ~is_fault
        fault_mask = is_fault

        normal_metrics = self._compute_metrics(
            node_heads_pred[normal_mask], node_heads_true_junctions[normal_mask],
            link_flows_pred[normal_mask], link_flowrates_true[normal_mask]
        )

        fault_metrics = self._compute_metrics(
            node_heads_pred[fault_mask], node_heads_true_junctions[fault_mask],
            link_flows_pred[fault_mask], link_flowrates_true[fault_mask]
        )

        overall_metrics = self._compute_metrics(
            node_heads_pred, node_heads_true_junctions,
            link_flows_pred, link_flowrates_true
        )

        report = {
            'model_type': 'pretrain',
            'overall': overall_metrics,
            'normal': normal_metrics,
            'fault': fault_metrics,
            'inference_time_ms': result['inference_time_ms'],
            'throughput': result['throughput'],
            'num_samples': len(inputs),
            'num_normal': int(np.sum(normal_mask)),
            'num_fault': int(np.sum(fault_mask))
        }

        self._save_report(report, 'pretrain_verification')
        return report

    def verify_finetune_model(self, test_data_path, model_name='finetune_best'):
        """
        验证微调后模型精度
        验收指标：
        - 6个监测节点水头预测相对误差≤2%
        - 全管网非监测节点水头预测相对误差≤5%
        - 管段流量预测相对误差≤5%
        """
        self.inference.load_model(model_name)
        data = np.load(test_data_path)

        node_heads_true = data['node_heads']
        link_flowrates_true = data['link_flowrates']
        demands = data['demands']
        reservoir_heads = data['reservoir_heads']
        leak_location_ids = data['leak_location_ids']
        leak_relative_positions = data['leak_relative_positions']
        leak_areas = data['leak_areas']

        inputs = self.preprocessor._construct_inputs(
            demands, reservoir_heads, leak_location_ids,
            leak_relative_positions, leak_areas
        )

        result = self.inference.predict_batch(inputs, physical_units=True)
        node_heads_pred = result['node_heads']
        link_flows_pred = result['link_flows']

        node_heads_true_junctions = node_heads_true[:, 1:66] if node_heads_true.shape[1] > 65 else node_heads_true[:, 1:]

        monitor_metrics = self._compute_monitor_metrics(
            node_heads_pred, node_heads_true_junctions
        )

        non_monitor_metrics = self._compute_non_monitor_metrics(
            node_heads_pred, node_heads_true_junctions
        )

        flow_metrics = self._compute_flow_metrics(
            link_flows_pred, link_flowrates_true
        )

        report = {
            'model_type': 'finetune',
            'monitor_nodes': monitor_metrics,
            'non_monitor_nodes': non_monitor_metrics,
            'flow': flow_metrics,
            'inference_time_ms': result['inference_time_ms'],
            'throughput': result['throughput'],
            'num_samples': len(inputs)
        }

        self._save_report(report, 'finetune_verification')
        return report

    def _compute_metrics(self, pred_heads, true_heads, pred_flows, true_flows):
        """计算精度指标：MAE, RMSE, MAPE, R²"""
        head_mae = np.mean(np.abs(pred_heads - true_heads))
        head_rmse = np.sqrt(np.mean((pred_heads - true_heads) ** 2))
        head_mape = np.mean(np.abs((pred_heads - true_heads) / (np.abs(true_heads) + 1e-8))) * 100

        ss_res = np.sum((pred_heads - true_heads) ** 2)
        ss_tot = np.sum((true_heads - np.mean(true_heads)) ** 2)
        head_r2 = 1 - ss_res / (ss_tot + 1e-10)

        flow_mae = np.mean(np.abs(pred_flows - true_flows))
        flow_rmse = np.sqrt(np.mean((pred_flows - true_flows) ** 2))
        flow_mape = np.mean(np.abs((pred_flows - true_flows) / (np.abs(true_flows) + 1e-8))) * 100

        ss_res_f = np.sum((pred_flows - true_flows) ** 2)
        ss_tot_f = np.sum((true_flows - np.mean(true_flows)) ** 2)
        flow_r2 = 1 - ss_res_f / (ss_tot_f + 1e-10)

        return {
            'head_mae': float(head_mae),
            'head_rmse': float(head_rmse),
            'head_mape': float(head_mape),
            'head_r2': float(head_r2),
            'flow_mae': float(flow_mae),
            'flow_rmse': float(flow_rmse),
            'flow_mape': float(flow_mape),
            'flow_r2': float(flow_r2)
        }

    def _compute_monitor_metrics(self, pred_heads, true_heads):
        """计算监测节点精度"""
        monitor_pred = pred_heads[:, self.monitor_node_indices]
        monitor_true = true_heads[:, self.monitor_node_indices]
        mape = np.mean(np.abs((monitor_pred - monitor_true) / (np.abs(monitor_true) + 1e-8))) * 100
        mae = np.mean(np.abs(monitor_pred - monitor_true))
        rmse = np.sqrt(np.mean((monitor_pred - monitor_true) ** 2))
        return {'mape': float(mape), 'mae': float(mae), 'rmse': float(rmse)}

    def _compute_non_monitor_metrics(self, pred_heads, true_heads):
        """计算非监测节点精度"""
        all_indices = list(range(65))
        non_monitor = [i for i in all_indices if i not in self.monitor_node_indices]
        nm_pred = pred_heads[:, non_monitor]
        nm_true = true_heads[:, non_monitor]
        mape = np.mean(np.abs((nm_pred - nm_true) / (np.abs(nm_true) + 1e-8))) * 100
        mae = np.mean(np.abs(nm_pred - nm_true))
        rmse = np.sqrt(np.mean((nm_pred - nm_true) ** 2))
        return {'mape': float(mape), 'mae': float(mae), 'rmse': float(rmse)}

    def _compute_flow_metrics(self, pred_flows, true_flows):
        """计算管段流量精度"""
        mape = np.mean(np.abs((pred_flows - true_flows) / (np.abs(true_flows) + 1e-8))) * 100
        mae = np.mean(np.abs(pred_flows - true_flows))
        rmse = np.sqrt(np.mean((pred_flows - true_flows) ** 2))
        return {'mape': float(mape), 'mae': float(mae), 'rmse': float(rmse)}

    def _save_report(self, report, name):
        """保存验证报告"""
        reports_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'reports'
        )
        os.makedirs(reports_dir, exist_ok=True)
        filepath = os.path.join(reports_dir, f'{name}_report.json')
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
