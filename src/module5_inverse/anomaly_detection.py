import numpy as np
import os
import json
from datetime import datetime
from src.module4_inference.inference import PINNInference
from src.config_loader import get_config


class AnomalyDetector:
    """
    异常检测器
    基于6个稀疏监测点的压力数据，检测管网泄漏异常
    检测原理：对比PINN正常无泄漏推理结果与实测值，计算相对残差
    告警规则：相对残差超过5%，且持续3个连续工况步长
    """

    def __init__(self, config=None, device=None):
        self.config = config or get_config()
        self.inv_config = self.config['inverse']
        self.inference = PINNInference(self.config, device)
        self.anomaly_threshold = self.inv_config['anomaly_threshold']
        self.consecutive_steps = self.inv_config['anomaly_consecutive_steps']
        self.monitor_node_names = self.config['network'].get(
            'monitor_nodes', ['2', '5', '10', '15', '20', '30']
        )
        self.monitor_node_indices = self.inference.get_monitor_indices()
        self.residual_history = []
        self.alert_log = []

    def load_model(self, model_name='finetune_best'):
        """加载PINN模型"""
        self.inference.load_model(model_name)

    def detect(self, measured_pressures, boundary_conditions):
        """
        异常检测
        measured_pressures: 6个监测点的实测总水头(m)或 dict {node_name: head}
        boundary_conditions: 工况边界条件 dict {demands, reservoir_head}
        return: 检测结果 dict
        """
        demands = boundary_conditions['demands']
        reservoir_head = boundary_conditions['reservoir_head']

        normal_input = self.inference.construct_input(
            demands=demands,
            leak_location_id=np.zeros(65),
            leak_relative_positions=0.0,
            leak_areas=0.0,
            reservoir_head=reservoir_head,
        )

        normal_result = self.inference.predict_single(normal_input, physical_units=True)
        normal_monitor_heads = self.inference.get_monitor_heads(normal_result['node_heads'])

        if isinstance(measured_pressures, dict):
            measured_values = np.array([
                measured_pressures.get(name, 0.0) for name in self.monitor_node_names
            ], dtype=np.float64)
        else:
            measured_values = np.asarray(measured_pressures, dtype=np.float64).flatten()

        relative_residuals = np.abs(measured_values - normal_monitor_heads) / (
            np.abs(normal_monitor_heads) + 1e-8
        )

        max_residual = np.max(relative_residuals)
        mean_residual = np.mean(relative_residuals)
        is_anomaly = max_residual > self.anomaly_threshold

        self.residual_history.append({
            'max_residual': float(max_residual),
            'mean_residual': float(mean_residual),
            'is_anomaly': is_anomaly,
        })

        consecutive_anomaly = self._check_consecutive_anomaly()

        result = {
            'is_anomaly': consecutive_anomaly,
            'instant_anomaly': is_anomaly,
            'max_relative_residual': float(max_residual),
            'mean_relative_residual': float(mean_residual),
            'residuals_per_node': {
                name: float(relative_residuals[i])
                for i, name in enumerate(self.monitor_node_names)
            },
            'predicted_monitor_heads': {
                name: float(normal_monitor_heads[i])
                for i, name in enumerate(self.monitor_node_names)
            },
            'consecutive_anomaly_count': self._get_consecutive_count(),
            'severity': self._classify_severity(max_residual),
        }

        if consecutive_anomaly:
            alert_entry = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'max_residual': float(max_residual),
                'severity': result['severity'],
                'residuals': result['residuals_per_node'],
            }
            self.alert_log.append(alert_entry)

        return result

    def batch_detect(self, measured_series, boundary_series):
        """
        批量时序异常检测
        measured_series: list/array of 6维监测值，每步一个
        boundary_series: list of {demands, reservoir_head}
        """
        results = []
        for measured, boundary in zip(measured_series, boundary_series):
            results.append(self.detect(measured, boundary))
        return results

    def _check_consecutive_anomaly(self):
        if len(self.residual_history) < self.consecutive_steps:
            return False
        recent = self.residual_history[-self.consecutive_steps:]
        return all(r['is_anomaly'] for r in recent)

    def _get_consecutive_count(self):
        count = 0
        for r in reversed(self.residual_history):
            if r['is_anomaly']:
                count += 1
            else:
                break
        return count

    def _classify_severity(self, max_residual):
        if max_residual < self.anomaly_threshold:
            return 'normal'
        elif max_residual < 0.10:
            return 'minor'
        elif max_residual < 0.20:
            return 'moderate'
        else:
            return 'severe'

    def reset(self):
        self.residual_history = []
        self.alert_log = []

    def get_alert_log(self):
        return self.alert_log

    def save_alert_log(self, filepath=None):
        """持久化异常告警日志"""
        if filepath is None:
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            filepath = os.path.join(root, 'reports', 'anomaly_alert_log.json')
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.alert_log, f, ensure_ascii=False, indent=2)
        return filepath
