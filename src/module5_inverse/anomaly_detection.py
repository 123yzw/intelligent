import numpy as np
from src.module4_inference.inference import PINNInference
from src.config_loader import get_config


class AnomalyDetector:
    """
    异常检测器
    基于6个稀疏监测点的压力数据，检测管网泄漏异常
    检测原理：对比PINN正常无泄漏推理结果与实测值，计算相对残差
    告警规则：相对残差超过5%，且持续3个连续工况步长
    """

    # 与 config.yaml monitor_nodes 一致（Hanoi 原生节点 ID 2~32，非水库 1）
    MONITOR_NODE_NAMES = ['2', '5', '10', '15', '20', '30']
    MONITOR_NODE_INDICES = [0, 3, 8, 13, 18, 28]  # 对应节点名 - 2

    def __init__(self, config=None, device=None):
        self.config = config or get_config()
        self.inv_config = self.config['inverse']
        self.inference = PINNInference(self.config, device)
        self.anomaly_threshold = self.inv_config['anomaly_threshold']
        self.consecutive_steps = self.inv_config['anomaly_consecutive_steps']
        self.residual_history = []
        self.alert_log = []

    def load_model(self, model_name='finetune_best'):
        """加载PINN模型"""
        self.inference.load_model(model_name)

    def detect(self, measured_pressures, boundary_conditions):
        """
        异常检测
        measured_pressures: 6个监测点的实测压力值 dict {node_name: pressure}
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
            reservoir_head=reservoir_head
        )

        normal_result = self.inference.predict_single(normal_input, physical_units=True)
        normal_heads = normal_result['node_heads']
        normal_monitor_heads = normal_heads[self.MONITOR_NODE_INDICES]

        if isinstance(measured_pressures, dict):
            measured_values = np.array([
                measured_pressures.get(name, 0.0) for name in self.MONITOR_NODE_NAMES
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
            'is_anomaly': is_anomaly
        })

        consecutive_anomaly = self._check_consecutive_anomaly()

        result = {
            'is_anomaly': consecutive_anomaly,
            'max_relative_residual': float(max_residual),
            'mean_relative_residual': float(mean_residual),
            'residuals_per_node': {
                name: float(relative_residuals[i])
                for i, name in enumerate(self.MONITOR_NODE_NAMES)
            },
            'consecutive_anomaly_count': self._get_consecutive_count(),
            'severity': self._classify_severity(max_residual)
        }

        if consecutive_anomaly:
            self.alert_log.append({
                'max_residual': float(max_residual),
                'severity': result['severity'],
                'residuals': result['residuals_per_node']
            })

        return result

    def _check_consecutive_anomaly(self):
        """检查是否连续N个步长均为异常"""
        if len(self.residual_history) < self.consecutive_steps:
            return False
        recent = self.residual_history[-self.consecutive_steps:]
        return all(r['is_anomaly'] for r in recent)

    def _get_consecutive_count(self):
        """获取当前连续异常步数"""
        count = 0
        for r in reversed(self.residual_history):
            if r['is_anomaly']:
                count += 1
            else:
                break
        return count

    def _classify_severity(self, max_residual):
        """异常程度分级"""
        if max_residual < 0.05:
            return 'normal'
        elif max_residual < 0.1:
            return 'minor'
        elif max_residual < 0.2:
            return 'moderate'
        else:
            return 'severe'

    def reset(self):
        """重置检测状态"""
        self.residual_history = []
        self.alert_log = []

    def get_alert_log(self):
        """获取异常告警日志"""
        return self.alert_log
