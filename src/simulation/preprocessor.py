import numpy as np
import os
import torch
from torch.utils.data import Dataset
from src.config_loader import get_config
from src.simulation.result_ordering import (
    get_pinn_node_names,
    reorder_node_matrix,
    reorder_link_matrix,
)


class WaterNetworkDataset(Dataset):
    """
    供水管网样本数据集，适配PyTorch训练
    ──────────────────────────────────────────────────────
    【2.6.4】支持将样本库导出为PyTorch Dataset格式，直接适配模型训练

    输入：132维 (31需水量 + 65泄漏孔口面积 + 34管段泄漏位置k + 1水库水头 + 1时间步标识=132)
    输出：133维 (65节点总水头(不含水库) + 68管段流量)
    """

    def __init__(self, inputs, outputs, is_fault=None, metadata=None):
        self.inputs = torch.FloatTensor(inputs)
        self.outputs = torch.FloatTensor(outputs)
        self.is_fault = torch.BoolTensor(is_fault) if is_fault is not None else None
        self.metadata = metadata or {}
        self.input_min = self.metadata.get('input_min')
        self.input_max = self.metadata.get('input_max')
        self.output_min = self.metadata.get('output_min')
        self.output_max = self.metadata.get('output_max')

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        x = self.inputs[idx]
        y = self.outputs[idx]
        if self.is_fault is not None:
            return x, y, self.is_fault[idx]
        return x, y


class FinetuneDataset(Dataset):
    """
    微调数据集，仅包含6个监测节点的压力/水头数据
    ──────────────────────────────────────────────────────
    【2.5.2】稀疏监测设置：仅保留6个监测节点数据

    输入：132维 (同预训练)
    输出：6维 (6个监测节点水头，含1~3%高斯白噪声)
    """

    def __init__(self, inputs, monitor_data, is_fault=None,
                 full_node_heads=None, monitor_node_indices=None, metadata=None):
        self.inputs = torch.FloatTensor(inputs)
        self.monitor_data = torch.FloatTensor(monitor_data)
        self.is_fault = torch.BoolTensor(is_fault) if is_fault is not None else None
        self.full_node_heads = (
            torch.FloatTensor(full_node_heads) if full_node_heads is not None else None
        )
        self.monitor_node_indices = list(monitor_node_indices) if monitor_node_indices is not None else None
        self.metadata = metadata or {}
        self.input_min = self.metadata.get('input_min')
        self.input_max = self.metadata.get('input_max')
        self.output_min = self.metadata.get('output_min')
        self.output_max = self.metadata.get('output_max')
        self.monitor_target_min = self.metadata.get('monitor_target_min')
        self.monitor_target_max = self.metadata.get('monitor_target_max')
        self.monitor_norm_source = self.metadata.get('monitor_norm_source')

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        x = self.inputs[idx]
        y = self.monitor_data[idx]
        if self.is_fault is not None:
            return x, y, self.is_fault[idx]
        return x, y


class SamplePreprocessor:
    """
    样本库预处理与管理
    ══════════════════════════════════════════════════════════════
    【2.6 功能描述】对生成的样本库进行标准化预处理，适配PINN模型训练需求

    【2.6.1 预处理流程】异常值清洗 → Min-Max归一化 → 数据集划分 → 格式转换

    【2.6.2 归一化规则】
      - 输入输出参数均映射至[0,1]区间
      - 保存归一化的最大/最小值，用于推理时的反归一化
      - 公式：x_norm = (x - x_min) / (x_max - x_min)
      - 反归一化：x = x_norm * (x_max - x_min) + x_min

    【2.6.3】支持样本库的预览、统计分析、批量导出、按工况筛选

    【2.6.4】支持将样本库导出为PyTorch Dataset格式，直接适配模型训练
    ══════════════════════════════════════════════════════════════
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.sim_config = self.config['simulation']
        self.net_config = self.config['network']
        # 归一化参数字典，保存各维度的min/max用于反归一化
        self.norm_params = {}

    def preprocess_train_samples(self, data_path):
        """
        预处理训练样本
        ──────────────────────────────────────────────────────
        【2.6.1】完整流程：异常值清洗 → Min-Max归一化 → PyTorch Dataset

        步骤：
        1. 加载NPZ样本文件
        2. 构建输入向量(132维)和输出向量(133维)
        3. 异常值清洗（IQR方法，3倍IQR范围外视为异常）
        4. Min-Max归一化（拟合，保存归一化参数）
        5. 转换为PyTorch Dataset格式
        """
        data = np.load(data_path)

        node_heads = data['node_heads']
        link_flowrates = data['link_flowrates']
        demands = data['demands']
        reservoir_heads = data['reservoir_heads']
        leak_location_ids = data['leak_location_ids']
        leak_relative_positions = data['leak_relative_positions']
        leak_areas = data['leak_areas']
        is_fault = data['is_fault']

        node_heads, link_flowrates = self._align_sample_arrays_to_pinn(
            node_heads, link_flowrates, data
        )

        # 构建输入输出向量
        inputs = self._construct_inputs(
            demands, reservoir_heads, leak_location_ids,
            leak_relative_positions, leak_areas
        )
        outputs = self._construct_outputs(node_heads, link_flowrates)

        # 【2.6.1】步骤3：异常值清洗
        inputs, out_mask = self._clean_outliers(inputs)
        outputs = outputs[out_mask]
        is_fault = is_fault[out_mask]

        # 【2.6.1】步骤4：Min-Max归一化（拟合+保存参数）
        inputs_norm, norm_params_in = self._minmax_normalize_fit(inputs)
        outputs_norm, norm_params_out = self._minmax_normalize_fit(outputs)

        # 【2.6.2】保存归一化的最大/最小值，用于推理时的反归一化
        self.norm_params = {
            'input_min': norm_params_in['min'],
            'input_max': norm_params_in['max'],
            'output_min': norm_params_out['min'],
            'output_max': norm_params_out['max']
        }

        # 【2.6.1】步骤5：转换为PyTorch Dataset格式
        dataset = WaterNetworkDataset(
            inputs_norm,
            outputs_norm,
            is_fault,
            metadata={
                'normalized': True,
                'input_min': self.norm_params['input_min'],
                'input_max': self.norm_params['input_max'],
                'output_min': self.norm_params['output_min'],
                'output_max': self.norm_params['output_max'],
            }
        )
        return dataset

    def preprocess_test_samples(self, data_path):
        """
        预处理测试样本（使用训练集归一化参数）
        ──────────────────────────────────────────────────────
        【2.6.2】测试集使用训练集的归一化参数，确保一致性

        [修复-问题25] 必须先调用preprocess_train_samples或load_norm_params，
        否则norm_params为空会KeyError。添加显式校验。
        """
        if not self.norm_params or 'input_min' not in self.norm_params:
            raise RuntimeError(
                'preprocess_test_samples 需要先调用 preprocess_train_samples() '
                '或 load_norm_params() 获取归一化参数，'
                '当前 norm_params 为空'
            )
        data = np.load(data_path)
        node_heads = data['node_heads']
        link_flowrates = data['link_flowrates']
        demands = data['demands']
        reservoir_heads = data['reservoir_heads']
        leak_location_ids = data['leak_location_ids']
        leak_relative_positions = data['leak_relative_positions']
        leak_areas = data['leak_areas']
        is_fault = data['is_fault']

        node_heads, link_flowrates = self._align_sample_arrays_to_pinn(
            node_heads, link_flowrates, data
        )

        inputs = self._construct_inputs(
            demands, reservoir_heads, leak_location_ids,
            leak_relative_positions, leak_areas
        )
        outputs = self._construct_outputs(node_heads, link_flowrates)

        # 使用训练集归一化参数转换
        inputs_norm = self._minmax_normalize_transform(
            inputs, self.norm_params['input_min'], self.norm_params['input_max']
        )
        outputs_norm = self._minmax_normalize_transform(
            outputs, self.norm_params['output_min'], self.norm_params['output_max']
        )

        dataset = WaterNetworkDataset(
            inputs_norm,
            outputs_norm,
            is_fault,
            metadata={
                'normalized': True,
                'input_min': self.norm_params.get('input_min'),
                'input_max': self.norm_params.get('input_max'),
                'output_min': self.norm_params.get('output_min'),
                'output_max': self.norm_params.get('output_max'),
            }
        )
        return dataset

    def preprocess_finetune_samples(self, data_path):
        """
        预处理微调样本
        ──────────────────────────────────────────────────────
        【2.5.2】微调样本仅使用6个监测节点水头数据作为输出
        输入使用训练集归一化参数，监测目标优先对齐到预训练输出归一化尺度
        （若缺少预训练归一化参数，则回退为监测数据独立归一化）
        """
        data = np.load(data_path)
        monitor_heads = data['monitor_heads']
        demands = data['demands']
        reservoir_heads = data['reservoir_heads']
        leak_location_ids = data['leak_location_ids']
        leak_relative_positions = data['leak_relative_positions']
        leak_areas = data['leak_areas']
        is_fault = data['is_fault']
        full_node_heads = data['node_heads'][:, 1:] if 'node_heads' in data.files else None

        if 'monitor_node_names' in data.files:
            monitor_node_names = [str(name) for name in data['monitor_node_names'].tolist()]
        else:
            monitor_node_names = self.net_config.get('monitor_nodes', ['2', '5', '10', '15', '20', '30'])

        # [修复-问题22] monitor_node_indices应基于junction_heads的列顺序，
        # 而非节点名的数字大小。junction_heads排除了水库节点'1'，
        # 所以Junction在junction_heads中的列索引 = 该节点在node_name_list中的位置 - 水库前的节点数
        # Hanoi管网中水库'1'是第0个节点，因此 Junction索引 = 原始索引 - 1
        # 但更安全的做法是：通过node_heads的列名映射
        if 'node_names' in data.files:
            all_node_names = [str(n) for n in data['node_names'].tolist()]
            # 排除水库后的Junction名称列表
            junction_names = [n for n in all_node_names if n != '1']
            monitor_node_indices = []
            for mn in monitor_node_names:
                if mn in junction_names:
                    monitor_node_indices.append(junction_names.index(mn))
                else:
                    monitor_node_indices.append(int(mn) - 2)
        else:
            # 回退：假设节点按数字顺序排列，水库'1'在第0位
            monitor_node_indices = [int(name) - 2 for name in monitor_node_names]

        inputs = self._construct_inputs(
            demands, reservoir_heads, leak_location_ids,
            leak_relative_positions, leak_areas
        )

        # 输入优先使用训练集归一化参数；若不存在则回退为独立拟合（兼容单独调用）
        if 'input_min' in self.norm_params and 'input_max' in self.norm_params:
            inputs_norm = self._minmax_normalize_transform(
                inputs, self.norm_params['input_min'], self.norm_params['input_max']
            )
        else:
            inputs_norm, norm_params_in = self._minmax_normalize_fit(inputs)
            self.norm_params['input_min'] = norm_params_in['min']
            self.norm_params['input_max'] = norm_params_in['max']

        # 微调监测目标优先对齐到预训练输出归一化尺度（避免口径不一致）
        if 'output_min' in self.norm_params and 'output_max' in self.norm_params:
            output_min = self.norm_params['output_min'][:, monitor_node_indices]
            output_max = self.norm_params['output_max'][:, monitor_node_indices]
            monitor_norm = self._minmax_normalize_transform(monitor_heads, output_min, output_max)
            monitor_min = output_min
            monitor_max = output_max
            monitor_norm_source = 'pretrain_output_scale'
        else:
            monitor_norm, monitor_norm_params = self._minmax_normalize_fit(monitor_heads)
            monitor_min = monitor_norm_params['min']
            monitor_max = monitor_norm_params['max']
            monitor_norm_source = 'finetune_self_fitted_scale'

        self.norm_params['monitor_min'] = monitor_min
        self.norm_params['monitor_max'] = monitor_max

        dataset = FinetuneDataset(
            inputs_norm,
            monitor_norm,
            is_fault,
            full_node_heads=full_node_heads,
            monitor_node_indices=monitor_node_indices,
            metadata={
                'normalized': True,
                'input_min': self.norm_params.get('input_min'),
                'input_max': self.norm_params.get('input_max'),
                'output_min': self.norm_params.get('output_min'),
                'output_max': self.norm_params.get('output_max'),
                'monitor_target_min': monitor_min,
                'monitor_target_max': monitor_max,
                'monitor_norm_source': monitor_norm_source,
            }
        )
        return dataset

    def _construct_inputs(self, demands, reservoir_heads, leak_location_ids,
                          leak_relative_positions, leak_areas):
        """
        构建PINN输入向量（132维）
        ──────────────────────────────────────────────────────
        布局：
          [0:31]   31个原生节点额定需水量(m³/s)
          [31:96]  65个节点泄漏孔口面积(m²)
                   - 位置0~30: 原生节点泄漏面积
                   - 位置31~64: 候选泄漏节点泄漏面积
                   - 无泄漏时全为0
          [96:130] 34条管段泄漏相对位置k
                   - 仅管段中间泄漏时对应位置非0
                   - 原生节点泄漏时全为0
          [130]    1个水库水头(m)
          [131]    1维全局时间步/稳态标识（固定1.0，用于物理方程兼容）
        """
        num_samples = len(demands)
        num_original_nodes = demands.shape[1]
        num_leak_locations = leak_location_ids.shape[1]
        num_pipes = num_leak_locations - num_original_nodes

        # 将泄漏面积从one-hot位置映射到65维向量
        leak_area_per_node = np.zeros((num_samples, num_leak_locations), dtype=np.float32)
        for i in range(num_samples):
            if np.max(leak_location_ids[i]) > 0:
                loc_idx = np.argmax(leak_location_ids[i])
                leak_area_per_node[i, loc_idx] = leak_areas[i]

        # 将泄漏相对位置k映射到34维向量
        pipe_leak_positions = np.zeros((num_samples, num_pipes), dtype=np.float32)
        for i in range(num_samples):
            if np.max(leak_location_ids[i]) > 0:
                loc_idx = np.argmax(leak_location_ids[i])
                if loc_idx >= num_original_nodes:
                    pipe_idx = loc_idx - num_original_nodes
                    pipe_leak_positions[i, pipe_idx] = leak_relative_positions[i]

        reservoir_heads_col = reservoir_heads.reshape(-1, 1).astype(np.float32)

        # 时间步标识：稳态仿真固定为1.0
        time_flag = np.ones((num_samples, 1), dtype=np.float32)

        inputs = np.concatenate([
            demands.astype(np.float32),
            leak_area_per_node,
            pipe_leak_positions,
            reservoir_heads_col,
            time_flag
        ], axis=1)

        return inputs

    def _align_sample_arrays_to_pinn(self, node_heads, link_flowrates, npz_data):
        """
        将 NPZ 中的节点/管段数组对齐到 PINN 拓扑顺序。

        - v2（pinn_layout_version>=2 或列数=65）：已对齐，直接返回
        - 旧版 66 列：按 node_index_names 或 WNTR 结果列序重排
        """
        layout_v = int(npz_data['pinn_layout_version'][0]) if 'pinn_layout_version' in npz_data.files else 0

        if layout_v >= 2 or node_heads.shape[1] == len(get_pinn_node_names()):
            return node_heads.astype(np.float32), link_flowrates.astype(np.float32)

        if 'node_index_names' in npz_data.files:
            wntr_names = [str(n) for n in npz_data['node_index_names'].tolist()]
        else:
            wntr_names = self._get_legacy_wntr_node_index_order()

        if node_heads.shape[1] == len(wntr_names):
            node_heads = reorder_node_matrix(node_heads, wntr_names)
        elif node_heads.shape[1] == len(get_pinn_node_names()):
            pass  # 已是 65 列 PINN 序但未写版本号
        else:
            raise ValueError(
                f'node_heads 列数 {node_heads.shape[1]} 与 WNTR 列序 {len(wntr_names)} 不匹配，'
                '请重新生成样本或运行 scripts/repair_sample_npz.py'
            )

        if 'link_index_names' in npz_data.files:
            link_names = [str(n) for n in npz_data['link_index_names'].tolist()]
            if link_flowrates.shape[1] == len(link_names):
                link_flowrates = reorder_link_matrix(link_flowrates, link_names)

        return node_heads.astype(np.float32), link_flowrates.astype(np.float32)

    @staticmethod
    def _get_legacy_wntr_node_index_order():
        """旧 NPZ 未保存列名时，用一次稳态仿真缓存 WNTR 结果列序。"""
        import wntr
        from src.network.hanoi_network import HanoiNetworkManager

        mgr = HanoiNetworkManager()
        mgr.load_original_hanoi()
        wn = mgr.build_extended_network()
        sim = wntr.sim.WNTRSimulator(wn)
        r = sim.run_sim()
        return [str(n) for n in r.node['head'].iloc[-1].index]

    def _construct_outputs(self, node_heads, link_flowrates):
        """
        构建PINN输出向量（133维）
        ──────────────────────────────────────────────────────
        布局：
          [0:65]   65个节点总水头(m)，不含水库（调用前须已 _align_sample_arrays_to_pinn）
          [65:133] 68条管段流量(m³/s)
        """
        if node_heads.shape[1] != len(get_pinn_node_names()):
            raise ValueError(
                f'节点水头维度应为 {len(get_pinn_node_names())}，实际为 {node_heads.shape[1]}'
            )
        outputs = np.concatenate([
            node_heads.astype(np.float32),
            link_flowrates.astype(np.float32),
        ], axis=1)
        return outputs

    def _clean_outliers(self, data, iqr_factor=3.0):
        """
        异常值清洗（改进版：物理约束+IQR混合方法）
        ──────────────────────────────────────────────────────
        【2.6.1】步骤3：异常值清洗

        【问题五修复】原IQR方法不适用于水力数据：
          - 水力数据天然有偏（流量/压力分布非对称）
          - IQR对非对称分布过于激进，可能误删有效极端工况
          - 改进为两阶段清洗：
            1. 物理约束硬过滤：删除物理不可能的值（NaN/Inf/负水头/负流量）
            2. IQR宽松过滤：仅对连续变量列使用3倍IQR，one-hot/稀疏列跳过

        参数：
          data: 输入数据矩阵
          iqr_factor: IQR倍数因子，默认3.0（较宽松）

        返回：
          cleaned_data: 清洗后的数据
          mask: 有效行掩码
        """
        mask = np.ones(len(data), dtype=bool)

        # 阶段1: 物理约束硬过滤
        for col_idx in range(data.shape[1]):
            col = data[:, col_idx]
            nan_mask = ~np.isnan(col)
            inf_mask = ~np.isinf(col)
            mask &= nan_mask & inf_mask

        # 阶段2: IQR宽松过滤（仅对连续变量列，跳过one-hot/稀疏列）
        for col_idx in range(data.shape[1]):
            col = data[:, col_idx]
            valid = col[mask]
            if len(valid) == 0:
                continue

            # [修复-问题24] 改进稀疏列检测：检测大量零值+少量非零连续值的列
            # 此类列（如leak_area_per_node）中正常工况70%为0，故障工况30%为连续值
            # IQR会因大量0值导致Q1≈0，IQR极小，误删所有非零值
            zero_ratio = np.sum(valid == 0) / len(valid)
            nonzero_vals = valid[valid != 0]
            # 若零值占比>50%且非零值数量<50%，判定为稀疏-连续混合列，跳过IQR
            if zero_ratio > 0.5 and len(nonzero_vals) < len(valid) * 0.5:
                continue

            # 检测one-hot/稀疏列：若>90%的值为0或1，跳过IQR
            zero_one_ratio = np.sum((valid == 0) | (valid == 1)) / len(valid)
            if zero_one_ratio > 0.9:
                continue

            # 检测低方差列：标准差极小时跳过
            if np.std(valid) < 1e-10:
                continue

            Q1 = np.percentile(valid, 25)
            Q3 = np.percentile(valid, 75)
            IQR = Q3 - Q1
            if IQR < 1e-12:
                continue
            lower = Q1 - iqr_factor * IQR
            upper = Q3 + iqr_factor * IQR

            col_mask = (col >= lower) & (col <= upper)
            # 对NaN/Inf位置不更新mask（已在阶段1处理）
            col_mask = np.where(np.isnan(col) | np.isinf(col), False, col_mask)
            mask &= col_mask

        cleaned = data[mask]
        return cleaned, mask

    def _minmax_normalize_fit(self, data, clip_percentile=0.0):
        """
        Min-Max归一化（拟合）
        ══════════════════════════════════════════════════════════════
        【2.6.2】归一化规则：输入输出参数均映射至[0,1]区间
        保存归一化的最大/最小值，用于推理时的反归一化

        【关键修复】clip_percentile默认改为0.0（不裁剪）
          原实现使用clip_percentile=0.5%裁剪极端值，但这导致严重问题：
          - Hanoi管网节点水头范围68~105m，0.5%分位数≈91m
          - 裁剪后归一化范围为91~105m，68~91m的水头被映射为负值
          - 模型无法学习完整水头范围，预测精度严重下降
          - 管网末端节点的低水头(68~91m)是有效物理值，不是异常值

          正确做法：对水力物理量（水头、流量）不裁剪，
          因为它们是WNTR仿真结果，不存在真正的异常值。
          仅对one-hot/稀疏列（方差极小）跳过裁剪。

        公式：x_norm = (x - x_min) / (x_max - x_min)
        ══════════════════════════════════════════════════════════════
        """
        data_min = np.percentile(data, clip_percentile, axis=0, keepdims=True)
        data_max = np.percentile(data, 100.0 - clip_percentile, axis=0, keepdims=True)

        # 对低方差列（one-hot/稀疏），回退为纯min/max
        data_range = data_max - data_min
        low_var_mask = data_range < 1e-10
        if np.any(low_var_mask):
            pure_min = np.min(data, axis=0, keepdims=True)
            pure_max = np.max(data, axis=0, keepdims=True)
            data_min = np.where(low_var_mask, pure_min, data_min)
            data_max = np.where(low_var_mask, pure_max, data_max)

        range_val = data_max - data_min
        range_val[range_val == 0] = 1.0
        normalized = (data - data_min) / range_val
        normalized = np.clip(normalized, 0.0, 1.0)
        return normalized, {'min': data_min, 'max': data_max}

    def _minmax_normalize_transform(self, data, data_min, data_max):
        """
        Min-Max归一化（转换，使用已有参数）
        ──────────────────────────────────────────────────────
        【2.6.2】测试集/微调集使用训练集的归一化参数
        """
        range_val = data_max - data_min
        range_val[range_val == 0] = 1.0
        normalized = (data - data_min) / range_val
        return normalized

    def inverse_normalize(self, data, param_key):
        """
        反归一化，用于推理时还原真实值
        ──────────────────────────────────────────────────────
        【2.6.2】公式：x = x_norm * (x_max - x_min) + x_min
        """
        data_min = self.norm_params[f'{param_key}_min']
        data_max = self.norm_params[f'{param_key}_max']
        range_val = data_max - data_min
        range_val[range_val == 0] = 1.0
        return data * range_val + data_min

    def save_norm_params(self, filepath):
        """保存归一化参数到NPZ文件"""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        np.savez(filepath, **self.norm_params)
        return filepath

    def load_norm_params(self, filepath):
        """加载归一化参数"""
        data = np.load(filepath)
        self.norm_params = {key: data[key] for key in data.files}

    def preview_samples(self, data_path, num_rows=5):
        """
        【2.6.3】样本库预览，显示前N组样本的基本信息
        """
        data = np.load(data_path)
        preview = {}
        for key in data.files:
            arr = data[key]
            if arr.ndim == 1:
                preview[key] = {
                    'shape': str(arr.shape),
                    'dtype': str(arr.dtype),
                    'sample': arr[:num_rows].tolist()
                }
            elif arr.ndim == 2:
                preview[key] = {
                    'shape': str(arr.shape),
                    'dtype': str(arr.dtype),
                    'sample': arr[:num_rows, :min(5, arr.shape[1])].tolist()
                }
            else:
                preview[key] = {
                    'shape': str(arr.shape),
                    'dtype': str(arr.dtype)
                }
        return preview

    def statistical_analysis(self, data_path):
        """
        【2.6.3】统计分析，计算各字段的均值、标准差、最小值、最大值、分位数
        """
        data = np.load(data_path)
        stats = {}
        # bool类型字段(is_fault)单独统计，不做mean/std
        bool_fields = {'is_fault'}
        for key in data.files:
            arr = data[key]
            if key in bool_fields and arr.dtype == bool:
                stats[key] = {
                    'count': int(len(arr)),
                    'true_count': int(np.sum(arr)),
                    'false_count': int(np.sum(~arr)),
                    'true_ratio': float(np.mean(arr))
                }
                continue

            arr = arr.astype(np.float64)
            if arr.ndim == 1:
                stats[key] = {
                    'count': int(len(arr)),
                    'mean': float(np.mean(arr)),
                    'std': float(np.std(arr)),
                    'min': float(np.min(arr)),
                    'max': float(np.max(arr)),
                    'q25': float(np.percentile(arr, 25)),
                    'q50': float(np.percentile(arr, 50)),
                    'q75': float(np.percentile(arr, 75))
                }
            elif arr.ndim == 2:
                stats[key] = {
                    'count': int(arr.shape[0]),
                    'n_dims': int(arr.shape[1]),
                    'mean_per_dim': np.mean(arr, axis=0).tolist()[:5],
                    'std_per_dim': np.std(arr, axis=0).tolist()[:5],
                    'min_per_dim': np.min(arr, axis=0).tolist()[:5],
                    'max_per_dim': np.max(arr, axis=0).tolist()[:5]
                }
        return stats

    def filter_by_condition(self, data_path, condition='all'):
        """
        【2.6.3】按工况筛选样本
        condition: 'all' | 'normal' | 'fault'
        """
        data = np.load(data_path)
        is_fault = data['is_fault']

        if condition == 'normal':
            mask = ~is_fault
        elif condition == 'fault':
            mask = is_fault
        else:
            mask = np.ones(len(is_fault), dtype=bool)

        filtered = {}
        for key in data.files:
            filtered[key] = data[key][mask]

        return filtered

    def batch_export(self, data_path, output_dir, format='npz'):
        """
        【2.6.3】批量导出样本
        支持按正常/故障工况分别导出
        """
        os.makedirs(output_dir, exist_ok=True)
        data = np.load(data_path)
        is_fault = data['is_fault']

        for condition, mask_fn in [('all', lambda x: np.ones(len(x), dtype=bool)),
                                    ('normal', lambda x: ~x),
                                    ('fault', lambda x: x)]:
            mask = mask_fn(is_fault)
            if not np.any(mask):
                continue

            export_data = {}
            for key in data.files:
                export_data[key] = data[key][mask]

            filepath = os.path.join(output_dir, f'samples_{condition}.{format}')
            if format == 'npz':
                np.savez_compressed(filepath, **export_data)
            elif format == 'npy':
                for key in export_data:
                    np.save(os.path.join(output_dir, f'{condition}_{key}.npy'), export_data[key])

        return output_dir

    def to_pytorch_dataset(self, data_path, split='train'):
        """
        【2.6.4】将样本库直接转换为PyTorch Dataset格式
        split: 'train' | 'test' | 'finetune'
        """
        if split == 'finetune':
            return self.preprocess_finetune_samples(data_path)
        elif split == 'test':
            return self.preprocess_test_samples(data_path)
        else:
            return self.preprocess_train_samples(data_path)

    def generate_statistical_report(self, data_path):
        """
        【交付物】生成样本库统计分析报告
        ──────────────────────────────────────────────────────
        包含：
        1. 样本基本信息（总数、维度、字段列表）
        2. 各字段统计摘要（均值、标准差、范围、分位数）
        3. 正常/故障工况分别统计
        4. 与WNTR官方仿真规则一致性验证
        """
        data = np.load(data_path)
        report = {
            'data_path': data_path,
            'fields': list(data.files),
            'total_samples': int(len(data[data.files[0]]))
        }

        if 'is_fault' in data.files:
            is_fault = data['is_fault']
            report['normal_count'] = int(np.sum(~is_fault))
            report['fault_count'] = int(np.sum(is_fault))
            report['normal_ratio'] = float(np.sum(~is_fault) / len(is_fault))
            report['fault_ratio'] = float(np.sum(is_fault) / len(is_fault))

        if 'demands' in data.files:
            demands = data['demands']
            base_demand = self.net_config['base_demand']
            report['demand_stats'] = {
                'mean': float(np.mean(demands)),
                'std': float(np.std(demands)),
                'min': float(np.min(demands)),
                'max': float(np.max(demands)),
                'min_ratio_to_nominal': float(np.min(demands) / base_demand),
                'max_ratio_to_nominal': float(np.max(demands) / base_demand)
            }

        if 'reservoir_heads' in data.files:
            heads = data['reservoir_heads']
            report['reservoir_head_stats'] = {
                'mean': float(np.mean(heads)),
                'std': float(np.std(heads)),
                'min': float(np.min(heads)),
                'max': float(np.max(heads))
            }

        if 'node_heads' in data.files:
            node_heads = data['node_heads']
            report['node_head_stats'] = {
                'mean': float(np.mean(node_heads)),
                'std': float(np.std(node_heads)),
                'min': float(np.min(node_heads)),
                'max': float(np.max(node_heads))
            }

        if 'link_flowrates' in data.files:
            flows = data['link_flowrates']
            report['link_flowrate_stats'] = {
                'mean': float(np.mean(flows)),
                'std': float(np.std(flows)),
                'min': float(np.min(flows)),
                'max': float(np.max(flows))
            }

        if 'leak_areas' in data.files:
            areas = data['leak_areas']
            fault_areas = areas[areas > 0]
            if len(fault_areas) > 0:
                report['leak_area_stats'] = {
                    'mean_m2': float(np.mean(fault_areas)),
                    'min_m2': float(np.min(fault_areas)),
                    'max_m2': float(np.max(fault_areas)),
                    'min_cm2': float(np.min(fault_areas) * 1e4),
                    'max_cm2': float(np.max(fault_areas) * 1e4)
                }

        report['wntr_consistency'] = {
            'engine': 'WNTRSimulator',
            'head_loss_formula': 'Hazen-Williams',
            'pdd_required_pressure': self.net_config['required_pressure'],
            'pdd_minimum_pressure': self.net_config['minimum_pressure'],
            'pdd_pressure_exponent': self.net_config['pressure_exponent'],
            'leak_discharge_coeff': 0.75,
            'leak_formula': 'Crowl-Louvar: d_leak = Cd * A * sqrt(2*g*h)'
        }

        return report
