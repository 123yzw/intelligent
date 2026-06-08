import torch
import numpy as np
import time
import os
from src.pinn.pinn_model import PINNModel
from src.pinn.model_manager import ModelManager
from src.simulation.preprocessor import SamplePreprocessor
from src.config_loader import get_config


class PINNInference:
    """
    PINN正向推理引擎
    支持单工况推理、批量推理、ONNX加速
    训练数据经 Min-Max 归一化，推理时必须对输入归一化、对输出反归一化
    """

    def __init__(self, config=None, device=None):
        self.config = config or get_config()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = PINNModel(self.config).to(self.device)
        self.model_manager = ModelManager(self.config)
        self.preprocessor = SamplePreprocessor(self.config)
        self.onnx_session = None
        self._norm_loaded = False
        self._current_model_name = None

    def _project_root(self):
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _norm_search_paths(self, model_name=None):
        """归一化参数查找路径（按优先级）"""
        root = self._project_root()
        paths = []
        if model_name:
            paths.append(os.path.join(self.model_manager.models_dir, f'{model_name}_norm.npz'))
        paths.extend([
            os.path.join(root, 'data', 'samples', 'norm_params.npz'),
            os.path.join(self.model_manager.models_dir, 'norm_params.npz'),
        ])
        return paths

    def load_norm_params(self, model_name=None, norm_path=None):
        """
        加载归一化参数（推理必需）
        优先：{model_name}_norm.npz → norm_params.npz
        """
        if norm_path and os.path.exists(norm_path):
            self.preprocessor.load_norm_params(norm_path)
            self._norm_loaded = True
            return True

        for path in self._norm_search_paths(model_name):
            if os.path.exists(path):
                self.preprocessor.load_norm_params(path)
                self._norm_loaded = True
                return True

        self._norm_loaded = False
        return False

    def load_model(self, model_name='pretrain_best', norm_path=None, use_onnx=None):
        """加载训练好的模型及对应归一化参数"""
        self.model = self.model_manager.load_model(self.model, model_name)
        self.model.eval()
        self._current_model_name = model_name
        if not self.load_norm_params(model_name=model_name, norm_path=norm_path):
            print(
                f"警告：未找到模型 '{model_name}' 的归一化参数，"
                "推理结果将为归一化空间数值，无法与 WNTR 物理量直接对比。"
                "请运行样本预处理并保存 norm_params.npz，或重新训练并保存模型。"
            )
        if use_onnx is None:
            use_onnx = self.config.get('inference', {}).get('onnx_acceleration', False)
        if use_onnx:
            onnx_name = model_name if os.path.exists(
                os.path.join(self.model_manager.models_dir, f'{model_name}.onnx')
            ) else 'pinn_model'
            self.load_onnx_model(onnx_name)
        return self.model

    def normalize_input(self, input_vector):
        """将物理单位输入向量归一化到 [0,1]"""
        if not self._norm_loaded:
            return np.asarray(input_vector, dtype=np.float32)
        x = np.asarray(input_vector, dtype=np.float32)
        return self.preprocessor._minmax_normalize_transform(
            x.reshape(1, -1),
            self.preprocessor.norm_params['input_min'],
            self.preprocessor.norm_params['input_max'],
        ).flatten()

    def denormalize_output(self, output_vector):
        """将模型输出反归一化到物理单位（水头 m、流量 m³/s）"""
        if not self._norm_loaded:
            return np.asarray(output_vector, dtype=np.float32)
        y = np.asarray(output_vector, dtype=np.float32)
        return self.preprocessor.inverse_normalize(y.reshape(1, -1), 'output').flatten()

    def load_onnx_model(self, model_name='pinn_model'):
        """加载ONNX格式模型用于加速推理"""
        try:
            import onnxruntime as ort
            model_path = os.path.join(self.model_manager.models_dir, f'{model_name}.onnx')
            if os.path.exists(model_path):
                self.onnx_session = ort.InferenceSession(model_path)
                return True
        except ImportError:
            pass
        return False

    def predict_single(self, input_vector, physical_units=True):
        """
        单工况正向推理
        input_vector: (132,) 物理单位输入向量
        physical_units: True 时输入/输出均为物理单位；False 时保持归一化空间
        return: dict with node_heads(65,) + link_flows(68,)
        """
        self.model.eval()
        x_raw = np.asarray(input_vector, dtype=np.float32).flatten()
        if physical_units and self._norm_loaded:
            x_raw = self.normalize_input(x_raw)

        with torch.no_grad():
            x = torch.FloatTensor(x_raw).unsqueeze(0).to(self.device)
            start_time = time.time()
            output = self.model(x)
            inference_time = (time.time() - start_time) * 1000
            result = output.cpu().numpy().flatten()

        if physical_units and self._norm_loaded:
            result = self.denormalize_output(result)

        node_heads = result[:65]
        link_flows = result[65:133]

        return {
            'node_heads': node_heads,
            'link_flows': link_flows,
            'inference_time_ms': inference_time,
            'normalized': not (physical_units and self._norm_loaded),
        }

    def predict_batch(self, input_matrix, physical_units=True):
        """
        批量正向推理
        input_matrix: (N, 132) 物理单位输入矩阵
        """
        self.model.eval()
        x_raw = np.asarray(input_matrix, dtype=np.float32)
        if physical_units and self._norm_loaded:
            x_raw = self.preprocessor._minmax_normalize_transform(
                x_raw,
                self.preprocessor.norm_params['input_min'],
                self.preprocessor.norm_params['input_max'],
            )

        with torch.no_grad():
            x = torch.FloatTensor(x_raw).to(self.device)
            start_time = time.time()
            output = self.model(x)
            inference_time = (time.time() - start_time) * 1000
            result = output.cpu().numpy()

        if physical_units and self._norm_loaded:
            result = self.preprocessor.inverse_normalize(result, 'output')

        return {
            'node_heads': result[:, :65],
            'link_flows': result[:, 65:133],
            'inference_time_ms': inference_time,
            'throughput': len(input_matrix) / max(inference_time / 1000, 1e-9),
            'normalized': not (physical_units and self._norm_loaded),
        }

    def predict_with_onnx(self, input_vector, physical_units=True):
        """使用ONNX Runtime加速推理"""
        if self.onnx_session is None:
            return self.predict_single(input_vector, physical_units=physical_units)

        x_raw = np.asarray(input_vector, dtype=np.float32).flatten()
        if physical_units and self._norm_loaded:
            x_raw = self.normalize_input(x_raw)

        start_time = time.time()
        input_name = self.onnx_session.get_inputs()[0].name
        output = self.onnx_session.run(
            None, {input_name: x_raw.reshape(1, -1).astype(np.float32)}
        )
        inference_time = (time.time() - start_time) * 1000

        result = output[0].flatten()
        if physical_units and self._norm_loaded:
            result = self.denormalize_output(result)

        num_nodes = self.config['pinn'].get('num_total_nodes', 65)
        return {
            'node_heads': result[:num_nodes],
            'link_flows': result[num_nodes:num_nodes + 68],
            'inference_time_ms': inference_time,
        }

    def construct_input(self, demands, leak_location_id, leak_relative_positions,
                        leak_areas, reservoir_head):
        """
        构建PINN输入向量(132维，物理单位)
        [0:31]需水量 + [31:96]泄漏面积(65) + [96:130]泄漏位置k(34) + [130]水库水头 + [131]时间步标识(1.0)
        """
        demands = np.asarray(demands, dtype=np.float32).flatten()
        leak_location_id = np.asarray(leak_location_id, dtype=np.float32).flatten()
        reservoir_head = float(reservoir_head)

        num_original_nodes = len(demands)
        num_leak_locations = len(leak_location_id)
        num_pipes = num_leak_locations - num_original_nodes

        leak_area_per_node = np.zeros(num_leak_locations, dtype=np.float32)
        if np.max(leak_location_id) > 0:
            loc_idx = int(np.argmax(leak_location_id))
            area_val = float(np.asarray(leak_areas).reshape(-1)[0]) if np.ndim(leak_areas) else float(leak_areas)
            leak_area_per_node[loc_idx] = area_val

        pipe_leak_positions = np.zeros(num_pipes, dtype=np.float32)
        if np.max(leak_location_id) > 0:
            loc_idx = int(np.argmax(leak_location_id))
            if loc_idx >= num_original_nodes:
                pipe_idx = loc_idx - num_original_nodes
                k_val = float(np.asarray(leak_relative_positions).reshape(-1)[0])
                pipe_leak_positions[pipe_idx] = k_val

        input_vector = np.concatenate([
            demands,
            leak_area_per_node,
            pipe_leak_positions,
            np.array([reservoir_head], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
        ])
        return input_vector

    def get_monitor_indices(self):
        """获取监测节点在65维输出中的索引"""
        monitor_names = self.config['network'].get('monitor_nodes', ['2', '5', '10', '15', '20', '30'])
        return [int(name) - 2 for name in monitor_names]

    def get_monitor_heads(self, node_heads):
        """从65维节点总水头中提取6个监测节点水头（物理单位）"""
        indices = self.get_monitor_indices()
        return np.asarray(node_heads)[indices]

    def benchmark_single(self, input_vector=None, n_warmup=5, n_repeat=100, use_onnx=False):
        """
        单工况推理性能基准测试
        返回平均/最大耗时(ms)及是否满足≤10ms要求
        """
        if input_vector is None:
            input_vector = np.zeros(self.config['pinn']['input_dim'], dtype=np.float32)
            input_vector[130] = 100.0
            input_vector[131] = 1.0

        predict_fn = self.predict_with_onnx if use_onnx and self.onnx_session else self.predict_single
        for _ in range(n_warmup):
            predict_fn(input_vector, physical_units=True)

        times = []
        for _ in range(n_repeat):
            result = predict_fn(input_vector, physical_units=True)
            times.append(result['inference_time_ms'])

        times = np.asarray(times, dtype=np.float64)
        max_ms = float(self.config.get('inference', {}).get('max_inference_time_ms', 10))
        return {
            'mean_ms': float(np.mean(times)),
            'p95_ms': float(np.percentile(times, 95)),
            'max_ms': float(np.max(times)),
            'min_ms': float(np.min(times)),
            'pass_10ms': bool(np.mean(times) <= max_ms),
            'backend': 'onnx' if use_onnx and self.onnx_session else 'pytorch',
        }
