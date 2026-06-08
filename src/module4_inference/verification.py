import numpy as np
import os
import json
import time
from datetime import datetime
from src.module4_inference.inference import PINNInference
from src.module4_inference.report_charts import generate_verification_charts
from src.simulation.preprocessor import SamplePreprocessor
from src.config_loader import get_config


# 验收阈值（水头）；流量验收暂缓，仅作参考统计
HEAD_ACCEPTANCE = {
    'pretrain': {
        'normal_head_mape': 3.0,
        'fault_head_mape': 5.0,
    },
    'finetune': {
        'monitor_head_mape': 2.0,
        'non_monitor_head_mape': 5.0,
    },
}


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
        self.monitor_node_indices = self.inference.get_monitor_indices()

    def _project_root(self):
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _reports_dir(self):
        path = os.path.join(self._project_root(), 'reports')
        os.makedirs(path, exist_ok=True)
        return path

    def _load_test_data(self, test_data_path):
        """加载并对齐测试集到 PINN 拓扑顺序"""
        data = np.load(test_data_path)
        node_heads, link_flowrates = self.preprocessor._align_sample_arrays_to_pinn(
            data['node_heads'], data['link_flowrates'], data
        )
        inputs = self.preprocessor._construct_inputs(
            data['demands'], data['reservoir_heads'],
            data['leak_location_ids'], data['leak_relative_positions'],
            data['leak_areas'],
        )
        return {
            'node_heads': node_heads,
            'link_flowrates': link_flowrates,
            'inputs': inputs,
            'is_fault': data['is_fault'],
            'num_samples': len(inputs),
        }

    def verify_pretrain_model(self, test_data_path, model_name='pretrain_best'):
        """
        验证预训练模型精度
        验收指标（水头）：
        - 正常工况：节点水头相对误差≤3%
        - 故障工况：节点水头相对误差≤5%
        """
        self.inference.load_model(model_name)
        dataset = self._load_test_data(test_data_path)

        result = self.inference.predict_batch(dataset['inputs'], physical_units=True)
        node_heads_pred = result['node_heads']
        link_flows_pred = result['link_flows']
        node_heads_true = dataset['node_heads']
        link_flowrates_true = dataset['link_flowrates']
        is_fault = dataset['is_fault']

        normal_mask = ~is_fault
        fault_mask = is_fault

        normal_metrics = self._compute_metrics(
            node_heads_pred[normal_mask], node_heads_true[normal_mask],
            link_flows_pred[normal_mask], link_flowrates_true[normal_mask],
        )
        fault_metrics = self._compute_metrics(
            node_heads_pred[fault_mask], node_heads_true[fault_mask],
            link_flows_pred[fault_mask], link_flowrates_true[fault_mask],
        )
        overall_metrics = self._compute_metrics(
            node_heads_pred, node_heads_true,
            link_flows_pred, link_flowrates_true,
        )

        benchmark = self.inference.benchmark_single(dataset['inputs'][0])
        acceptance = self._evaluate_pretrain_acceptance(normal_metrics, fault_metrics)

        charts = generate_verification_charts(
            'pretrain_verification',
            node_heads_pred, node_heads_true,
            link_flows_pred, link_flowrates_true,
            output_dir=self._reports_dir(),
        )

        report = {
            'model_type': 'pretrain',
            'model_name': model_name,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'overall': overall_metrics,
            'normal': normal_metrics,
            'fault': fault_metrics,
            'acceptance': acceptance,
            'inference_time_ms': result['inference_time_ms'],
            'throughput': result['throughput'],
            'single_inference_benchmark': benchmark,
            'num_samples': dataset['num_samples'],
            'num_normal': int(np.sum(normal_mask)),
            'num_fault': int(np.sum(fault_mask)),
            'norm_params_loaded': self.inference._norm_loaded,
            'flow_acceptance_deferred': True,
            'charts': charts,
        }

        self._save_report(report, 'pretrain_verification')
        return report

    def verify_finetune_model(self, test_data_path, model_name='finetune_best'):
        """
        验证微调后模型精度
        验收指标（水头）：
        - 6个监测节点水头预测相对误差≤2%
        - 全管网非监测节点水头预测相对误差≤5%
        """
        self.inference.load_model(model_name)
        dataset = self._load_test_data(test_data_path)

        result = self.inference.predict_batch(dataset['inputs'], physical_units=True)
        node_heads_pred = result['node_heads']
        link_flows_pred = result['link_flows']
        node_heads_true = dataset['node_heads']
        link_flowrates_true = dataset['link_flowrates']

        monitor_metrics = self._compute_monitor_metrics(node_heads_pred, node_heads_true)
        non_monitor_metrics = self._compute_non_monitor_metrics(node_heads_pred, node_heads_true)
        flow_metrics = self._compute_flow_metrics(link_flows_pred, link_flowrates_true)
        overall_head_metrics = self._compute_head_metrics(node_heads_pred, node_heads_true)

        benchmark = self.inference.benchmark_single(dataset['inputs'][0])
        acceptance = self._evaluate_finetune_acceptance(monitor_metrics, non_monitor_metrics)

        charts = generate_verification_charts(
            'finetune_verification',
            node_heads_pred, node_heads_true,
            link_flows_pred, link_flowrates_true,
            output_dir=self._reports_dir(),
        )

        report = {
            'model_type': 'finetune',
            'model_name': model_name,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'overall_head': overall_head_metrics,
            'monitor_nodes': monitor_metrics,
            'non_monitor_nodes': non_monitor_metrics,
            'flow': flow_metrics,
            'acceptance': acceptance,
            'inference_time_ms': result['inference_time_ms'],
            'throughput': result['throughput'],
            'single_inference_benchmark': benchmark,
            'num_samples': dataset['num_samples'],
            'norm_params_loaded': self.inference._norm_loaded,
            'flow_acceptance_deferred': True,
            'charts': charts,
        }

        self._save_report(report, 'finetune_verification')
        return report

    def _evaluate_pretrain_acceptance(self, normal_metrics, fault_metrics):
        th = HEAD_ACCEPTANCE['pretrain']
        checks = {
            'normal_head_mape': bool(normal_metrics['head_mape'] <= th['normal_head_mape']),
            'fault_head_mape': bool(fault_metrics['head_mape'] <= th['fault_head_mape']),
        }
        return {
            'thresholds': th,
            'checks': checks,
            'overall_pass': bool(all(checks.values())),
        }

    def _evaluate_finetune_acceptance(self, monitor_metrics, non_monitor_metrics):
        th = HEAD_ACCEPTANCE['finetune']
        checks = {
            'monitor_head_mape': bool(monitor_metrics['mape'] <= th['monitor_head_mape']),
            'non_monitor_head_mape': bool(non_monitor_metrics['mape'] <= th['non_monitor_head_mape']),
        }
        return {
            'thresholds': th,
            'checks': checks,
            'overall_pass': bool(all(checks.values())),
        }

    def _compute_head_metrics(self, pred_heads, true_heads):
        head_mae = np.mean(np.abs(pred_heads - true_heads))
        head_rmse = np.sqrt(np.mean((pred_heads - true_heads) ** 2))
        head_mape = np.mean(np.abs((pred_heads - true_heads) / (np.abs(true_heads) + 1e-8))) * 100
        ss_res = np.sum((pred_heads - true_heads) ** 2)
        ss_tot = np.sum((true_heads - np.mean(true_heads)) ** 2)
        head_r2 = 1 - ss_res / (ss_tot + 1e-10)
        return {
            'head_mae': float(head_mae),
            'head_rmse': float(head_rmse),
            'head_mape': float(head_mape),
            'head_r2': float(head_r2),
        }

    def _compute_metrics(self, pred_heads, true_heads, pred_flows, true_flows):
        """计算精度指标：MAE, RMSE, MAPE, R²"""
        head = self._compute_head_metrics(pred_heads, true_heads)

        flow_mae = np.mean(np.abs(pred_flows - true_flows))
        flow_rmse = np.sqrt(np.mean((pred_flows - true_flows) ** 2))
        flow_mape = np.mean(np.abs((pred_flows - true_flows) / (np.abs(true_flows) + 1e-8))) * 100
        ss_res_f = np.sum((pred_flows - true_flows) ** 2)
        ss_tot_f = np.sum((true_flows - np.mean(true_flows)) ** 2)
        flow_r2 = 1 - ss_res_f / (ss_tot_f + 1e-10)

        return {
            **head,
            'flow_mae': float(flow_mae),
            'flow_rmse': float(flow_rmse),
            'flow_mape': float(flow_mape),
            'flow_r2': float(flow_r2),
        }

    def _compute_monitor_metrics(self, pred_heads, true_heads):
        monitor_pred = pred_heads[:, self.monitor_node_indices]
        monitor_true = true_heads[:, self.monitor_node_indices]
        mape = np.mean(np.abs((monitor_pred - monitor_true) / (np.abs(monitor_true) + 1e-8))) * 100
        mae = np.mean(np.abs(monitor_pred - monitor_true))
        rmse = np.sqrt(np.mean((monitor_pred - monitor_true) ** 2))
        ss_res = np.sum((monitor_pred - monitor_true) ** 2)
        ss_tot = np.sum((monitor_true - np.mean(monitor_true)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        return {'mape': float(mape), 'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2)}

    def _compute_non_monitor_metrics(self, pred_heads, true_heads):
        all_indices = list(range(65))
        non_monitor = [i for i in all_indices if i not in self.monitor_node_indices]
        nm_pred = pred_heads[:, non_monitor]
        nm_true = true_heads[:, non_monitor]
        mape = np.mean(np.abs((nm_pred - nm_true) / (np.abs(nm_true) + 1e-8))) * 100
        mae = np.mean(np.abs(nm_pred - nm_true))
        rmse = np.sqrt(np.mean((nm_pred - nm_true) ** 2))
        ss_res = np.sum((nm_pred - nm_true) ** 2)
        ss_tot = np.sum((nm_true - np.mean(nm_true)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        return {'mape': float(mape), 'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2)}

    def _compute_flow_metrics(self, pred_flows, true_flows):
        mape = np.mean(np.abs((pred_flows - true_flows) / (np.abs(true_flows) + 1e-8))) * 100
        mae = np.mean(np.abs(pred_flows - true_flows))
        rmse = np.sqrt(np.mean((pred_flows - true_flows) ** 2))
        return {'mape': float(mape), 'mae': float(mae), 'rmse': float(rmse)}

    def _save_report(self, report, name):
        filepath = os.path.join(self._reports_dir(), f'{name}_report.json')
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return filepath
