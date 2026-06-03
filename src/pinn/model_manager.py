import torch
import os
import json
import time
import numpy as np
from src.config_loader import get_config


class ModelManager:
    """
    PINN模型管理器
    ══════════════════════════════════════════════════════════════════════════
    【模型管理功能】
      - 模型权重保存/加载（带版本管理，时间戳+epoch+指标）
      - 导出为ONNX格式（支持推理加速部署）
      - 版本管理（自动记录每次保存的元信息，限制历史版本数量）
      - 训练过程损失曲线可视化（由trainer调用）
      - 精度指标实时展示与报告生成（由trainer调用）

    【存储架构】（安全分离权重与元数据）
      .pt文件：仅包含model_state_dict（可用weights_only=True安全加载）
      .json文件：包含config/epoch/val_loss/metrics等元数据
      快捷方式：{name}.pt + {name}_meta.json（始终为最新版本）
      历史版本：{name}_epoch{N}_{timestamp}.pt + 对应_meta.json

    【版本管理策略】（防止索引无限增长）
      每个name最多保留max_versions_per_name(10)个历史版本
      超出时自动删除最旧的时间戳文件和对应元数据
      快捷方式文件每次覆盖，不占额外空间
    ══════════════════════════════════════════════════════════════════════════
    """

    MAX_VERSIONS_PER_NAME = 10

    def __init__(self, config=None):
        self.config = config or get_config()
        self.models_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'models'
        )
        os.makedirs(self.models_dir, exist_ok=True)

        self.version_file = os.path.join(self.models_dir, 'version_index.json')
        self.version_index = self._load_version_index()

    def _load_version_index(self):
        """加载版本管理索引"""
        if os.path.exists(self.version_file):
            with open(self.version_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {'versions': []}

    def _save_version_index(self):
        """保存版本管理索引"""
        with open(self.version_file, 'w', encoding='utf-8') as f:
            json.dump(self.version_index, f, ensure_ascii=False, indent=2)

    def _save_metadata(self, meta_path, name, epoch, val_loss, metrics, timestamp):
        """
        将元数据保存为独立JSON文件
        与模型权重(.pt)分离，避免weights_only=False的安全风险
        """
        meta_dict = {
            'model_name': name,
            'save_time': timestamp,
            'config': self.config,
        }
        if epoch is not None:
            meta_dict['epoch'] = epoch
        if val_loss is not None:
            meta_dict['val_loss'] = val_loss
        if metrics is not None:
            meta_dict['metrics'] = metrics
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_dict, f, ensure_ascii=False, indent=2, default=str)

    def _load_metadata(self, meta_path):
        """加载元数据JSON文件"""
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _cleanup_old_versions(self, name, current_filepath):
        """
        清理超出限制的旧版本文件
        删除最旧的时间戳.pt文件和对应_meta.json文件，并从索引中移除
        """
        name_versions = [v for v in self.version_index['versions'] if v['name'] == name]
        if len(name_versions) <= self.MAX_VERSIONS_PER_NAME:
            return

        oldest_to_remove = name_versions[:-self.MAX_VERSIONS_PER_NAME]
        for v in oldest_to_remove:
            old_path = v.get('filepath', '')
            if old_path and os.path.exists(old_path) and old_path != current_filepath:
                try:
                    os.remove(old_path)
                except OSError:
                    pass
            old_meta = v.get('meta_path', '')
            if old_meta and os.path.exists(old_meta):
                try:
                    os.remove(old_meta)
                except OSError:
                    pass
            if v in self.version_index['versions']:
                self.version_index['versions'].remove(v)

    def save_norm_params(self, norm_params, name):
        """保存与模型配套的归一化参数"""
        if not norm_params:
            return None
        path = os.path.join(self.models_dir, f'{name}_norm.npz')
        np_data = {}
        for key, val in norm_params.items():
            if val is not None:
                np_data[key] = np.asarray(val)
        if not np_data:
            return None
        np.savez(path, **np_data)
        return path

    def load_norm_params(self, name):
        """加载模型配套的归一化参数"""
        import numpy as np
        path = os.path.join(self.models_dir, f'{name}_norm.npz')
        if os.path.exists(path):
            data = np.load(path)
            return {key: data[key] for key in data.files}
        return None

    def save_model(self, model, name, epoch=None, val_loss=None, metrics=None, norm_params=None):
        """
        保存模型权重（带版本管理）

        【存储架构】（安全分离权重与元数据）
          权重文件(.pt)：仅包含model_state_dict，可用weights_only=True安全加载
          元数据文件(_meta.json)：包含config/epoch/val_loss/metrics等

        保存策略：
          1. 快捷方式：{name}.pt + {name}_meta.json（每次覆盖，始终最新）
          2. 历史版本：{name}_epoch{N}_{timestamp}.pt + 对应_meta.json
          3. 版本索引：记录所有历史版本，超出限制自动清理

        参数：
          model: PINN模型实例
          name: 模型名称（如'pretrain_best', 'finetune_best', 'pinn_final'）
          epoch: 当前训练轮次
          val_loss: 验证集损失值
          metrics: 各损失分量指标字典
        """
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        epoch_str = f'_epoch{epoch}' if epoch is not None else ''
        filename = f'{name}{epoch_str}_{timestamp}.pt'
        filepath = os.path.join(self.models_dir, filename)
        meta_filename = f'{name}{epoch_str}_{timestamp}_meta.json'
        meta_filepath = os.path.join(self.models_dir, meta_filename)

        # .pt文件仅保存state_dict，元数据保存到JSON
        torch.save(model.state_dict(), filepath)
        self._save_metadata(meta_filepath, name, epoch, val_loss, metrics, timestamp)

        # ── 更新版本索引 ──
        version_info = {
            'filename': filename,
            'name': name,
            'timestamp': timestamp,
            'epoch': epoch,
            'val_loss': val_loss,
            'filepath': filepath,
            'meta_path': meta_filepath,
        }
        self.version_index['versions'].append(version_info)

        # 清理超出限制的旧版本
        self._cleanup_old_versions(name, filepath)
        self._save_version_index()

        # ── 快捷方式：始终保存最新版本（不带时间戳，每次覆盖）──
        latest_path = os.path.join(self.models_dir, f'{name}.pt')
        latest_meta_path = os.path.join(self.models_dir, f'{name}_meta.json')
        torch.save(model.state_dict(), latest_path)
        self._save_metadata(latest_meta_path, name, epoch, val_loss, metrics, timestamp)

        if norm_params:
            self.save_norm_params(norm_params, name)

        return filepath

    def load_model(self, model, name):
        """
        加载模型权重

        【安全加载】
          使用weights_only=True加载.pt文件（仅包含state_dict，安全）
          元数据从独立的_meta.json文件读取

        加载优先级：
          1. 快捷方式：{name}.pt（始终最新）
          2. 版本索引中最新的历史版本

        参数：
          model: PINN模型实例
          name: 模型名称（如'pretrain_best', 'finetune_best'）

        返回：
          加载了权重的模型实例
        """
        # 优先加载快捷方式
        latest_path = os.path.join(self.models_dir, f'{name}.pt')
        if os.path.exists(latest_path):
            state_dict = torch.load(latest_path, map_location='cpu', weights_only=True)
            model.load_state_dict(state_dict)
            return model

        # 从版本索引中查找最新的同名模型
        matching_versions = [
            v for v in self.version_index['versions'] if v['name'] == name
        ]
        if matching_versions:
            latest_version = matching_versions[-1]
            filepath = latest_version['filepath']
            if os.path.exists(filepath):
                state_dict = torch.load(filepath, map_location='cpu', weights_only=True)
                model.load_state_dict(state_dict)
                return model

        print(f"警告：未找到模型'{name}'，返回未加载权重的模型")
        return model

    def load_metadata(self, name):
        """
        加载模型元数据（从独立JSON文件）

        参数：
          name: 模型名称

        返回：
          元数据字典，包含config/epoch/val_loss/metrics等
        """
        latest_meta_path = os.path.join(self.models_dir, f'{name}_meta.json')
        if os.path.exists(latest_meta_path):
            return self._load_metadata(latest_meta_path)

        matching_versions = [
            v for v in self.version_index['versions'] if v['name'] == name
        ]
        if matching_versions:
            latest_version = matching_versions[-1]
            meta_path = latest_version.get('meta_path', '')
            if meta_path and os.path.exists(meta_path):
                return self._load_metadata(meta_path)

        return {}

    def export_onnx(self, model, name):
        """
        导出模型为ONNX格式

        ONNX格式支持跨框架部署和推理加速
        导出后可使用ONNX Runtime进行高效推理

        参数：
          model: PINN模型实例
          name: 导出文件名

        返回：
          ONNX文件路径
        """
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            print("ONNX/ONNX Runtime未安装，跳过ONNX导出")
            return None

        model.eval()
        onnx_path = os.path.join(self.models_dir, f'{name}.onnx')

        input_dim = self.config['pinn']['input_dim']
        model_device = next(model.parameters()).device
        dummy_input = torch.randn(1, input_dim, device=model_device)

        # 自动选择可用的opset版本，避免高版本不兼容
        available_opset = 14
        try:
            available_opset = min(18, onnx.defs.onnx_opset_version())
        except (ImportError, AttributeError):
            pass
        try:
            from torch.onnx import _ONNX_OPSET
            available_opset = min(available_opset, _ONNX_OPSET)
        except (ImportError, AttributeError):
            pass

        export_kwargs = dict(
            export_params=True,
            opset_version=available_opset,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )

        # dynamo=False仅PyTorch>=2.1支持
        # 旧版本torch.onnx.export不接受dynamo参数，会抛出TypeError
        # 此try/except为版本兼容性回退：新版用dynamo=False关闭dynamo导出，
        # 旧版回退为默认的TorchScript追踪方式
        try:
            torch.onnx.export(
                model,
                dummy_input,
                onnx_path,
                dynamo=False,
                **export_kwargs
            )
        except TypeError:
            torch.onnx.export(
                model,
                dummy_input,
                onnx_path,
                **export_kwargs
            )

        # 验证ONNX模型
        try:
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)

            sess = ort.InferenceSession(onnx_path)
            ort_inputs = {sess.get_inputs()[0].name: dummy_input.detach().cpu().numpy()}
            ort_output = sess.run(None, ort_inputs)[0]

            with torch.no_grad():
                torch_output = model(dummy_input).detach().cpu().numpy()

            max_diff = abs(ort_output - torch_output).max()
            print(f"ONNX导出成功: {onnx_path}")
            print(f"  ONNX vs PyTorch 最大差异: {max_diff:.8f}")
        except Exception as e:
            print(f"ONNX验证警告: {e}")

        return onnx_path

    def list_versions(self, name=None):
        """
        列出所有模型版本

        参数：
          name: 模型名称过滤，None则列出所有

        返回：
          版本信息列表
        """
        versions = self.version_index['versions']
        if name:
            versions = [v for v in versions if v['name'] == name]
        return versions

    def get_latest_version(self, name):
        """获取指定名称的最新版本信息"""
        matching = [v for v in self.version_index['versions'] if v['name'] == name]
        return matching[-1] if matching else None

    def delete_version(self, filename):
        """删除指定版本的模型文件及对应元数据"""
        filepath = os.path.join(self.models_dir, filename)
        if os.path.exists(filepath):
            os.remove(filepath)

        meta_filename = filename.replace('.pt', '_meta.json')
        meta_filepath = os.path.join(self.models_dir, meta_filename)
        if os.path.exists(meta_filepath):
            os.remove(meta_filepath)

        self.version_index['versions'] = [
            v for v in self.version_index['versions'] if v['filename'] != filename
        ]
        self._save_version_index()
        return True
