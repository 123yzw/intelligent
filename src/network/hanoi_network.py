import os
import wntr
import pickle
import warnings
import numpy as np
import copy
from src.config_loader import get_config
from src.network.hanoi_builder import create_hanoi_network


def _sort_original_node_names(names):
    return sorted(names, key=lambda n: int(n))


def _sort_leak_node_names(names):
    return sorted(names, key=lambda n: int(str(n).replace('Leak_', '')))


def _sort_pipe_ids(names):
    def _pid(name):
        return int(str(name).split('_')[0])
    return sorted(names, key=_pid)


class HanoiNetworkManager:
    """
    Hanoi供水管网建模与管理类
    功能：加载原生Hanoi管网、构建扩展固定拓扑管网、导入导出、拓扑校验
    严格匹配WNTR官方API规范
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.net_config = self.config['network']
        self.wn_original = None
        self.wn_extended = None

        # 原生管段原始参数（34 条，键为原管段 ID，值含 length/diameter/roughness 等）
        # 注意：此字典中的 length 始终是原始管段总长度，不随 set_leak_position() 变化
        self.original_pipe_params = {}

        # 各类节点/管段名称列表
        self.original_node_names = []
        self.original_pipe_names = []
        self.leak_node_names = []
        self.extended_pipe_names = []

        self.reservoir_name = None

        # 记录当前糙率偏置因子，默认为1.0（无偏置）
        # 用于防止 set_roughness_bias() 重复调用导致二次偏置
        self._current_roughness_bias = 1.0

    def load_original_hanoi(self):
        """
        加载纯原生Hanoi标准管网基准模型
        参数严格匹配EPA官方INP文件标准
        官方文档：https://usepa.github.io/WNTR/networks.html
        """
        self.wn_original = create_hanoi_network()
        self._set_global_pdd_params(self.wn_original)
        self._collect_original_params()
        return self.wn_original

    def _set_global_pdd_params(self, wn):
        """
        设置全局PDD水力参数
        仅设置wn.options中的全局参数，不覆盖节点级参数
        节点级PDD参数(required_pressure/minimum_pressure/pressure_exponent)默认为None，
        表示使用全局参数；仅当需要自定义时才通过set_node_pressure_params设置

        兼容WNTR 1.4.0(PDA)和旧版本(PDD)命名
        官方文档：https://usepa.github.io/WNTR/hydraulics.html#pressure-driven-demand

        全局水力参数默认设置（与后续仿真模块完全一致）：
        - 额定服务压力 required_pressure = 30m
        - 最低压力阈值 minimum_pressure = 5m
        - 压力指数 pressure_exponent = 0.5
        """

        wn.options.hydraulic.demand_model = 'PDA'
        wn.options.hydraulic.required_pressure = self.net_config['required_pressure']
        wn.options.hydraulic.minimum_pressure = self.net_config['minimum_pressure']
        wn.options.hydraulic.pressure_exponent = self.net_config['pressure_exponent']

    def _collect_original_params(self):
        """收集原生管网核心参数"""
        self.original_node_names = _sort_original_node_names([
            name for name, node in self.wn_original.nodes() if isinstance(node, wntr.network.Junction)
        ])
        self.original_pipe_names = _sort_pipe_ids([name for name, pipe in self.wn_original.pipes()])
        self.reservoir_name = None
        for name, node in self.wn_original.nodes():
            if isinstance(node, wntr.network.Reservoir):
                self.reservoir_name = name

        for pipe_id, pipe in self.wn_original.pipes():
            self.original_pipe_params[pipe_id] = {
                'start_node': pipe.start_node_name,
                'end_node': pipe.end_node_name,
                'length': pipe.length,
                'diameter': pipe.diameter,
                'roughness': pipe.roughness,
                'minor_loss': pipe.minor_loss,
                'status': pipe.status
            }

    def build_extended_network(self):
        """
        构建扩展固定拓扑管网（PINN训练专用，本次验证核心）

        核心设计原则：
        1. 将原生34条管段每条拆分为2段，中间新增1个固定候选泄漏节点
        2. 单条管段节点连接关系：原始始节点 → 候选泄漏节点 → 原始末节点
        3. 拓扑结构永久固定，节点连接关系、节点总数、管段总数永不改变

        扩展后固定拓扑参数：
        - 总节点数 = 31(原生用户节点) + 34(单管单候选泄漏节点) = 65个固定节点 + 1水库 = 66
        - 总管段数 = 34 × 2 = 68条固定管段

        候选泄漏节点强制参数设置（无任何例外）：
        - 节点额定需水量base_demand永久固定为0，所有工况下均不修改
        - 节点高程与原管段两端节点一致（原生Hanoi管网所有节点高程为0m）
        - PDD压力参数与全局设置完全一致（使用None表示跟随全局参数）

        拆分后管段参数设置规则（核心水力保真逻辑）：
        - 两段管段的管径、H-W糙率系数、局部阻力系数、运行状态与原管段完全一致
        - 两段管段的长度之和永久等于原管段的总长度：L_left + L_right = L_original
        - 初始默认k=0.5（均分），后续可通过set_leak_position()调整

        水力保真保证：
        无泄漏工况下（候选节点泄漏孔口面积=0），无论k取何值，
        扩展管网与原生Hanoi管网的节点压力、管段流量偏差≤0.01%

        官方文档：https://usepa.github.io/WNTR/network.html
        """
        if self.wn_original is None:
            self.load_original_hanoi()

        self.wn_extended = copy.deepcopy(self.wn_original)

        self._set_global_pdd_params(self.wn_extended)
        self._current_roughness_bias = 1.0

        self.leak_node_names = []
        self.extended_pipe_names = []

        pipe_list = list(self.wn_extended.pipes())
        for pipe_id, pipe in pipe_list:
            start_node = pipe.start_node_name
            end_node = pipe.end_node_name
            L_original = pipe.length
            D = pipe.diameter
            C = pipe.roughness
            minor_loss = pipe.minor_loss
            status = pipe.status

            leak_node_id = f'Leak_{pipe_id}'

            start_coord = self.wn_extended.get_node(start_node).coordinates
            end_coord = self.wn_extended.get_node(end_node).coordinates
            leak_coord = (
                (start_coord[0] + end_coord[0]) / 2.0,
                (start_coord[1] + end_coord[1]) / 2.0
            )

            self.wn_extended.add_junction(
                leak_node_id,
                base_demand=0.0,
                elevation=0.0,
                coordinates=leak_coord
            )

            self.wn_extended.remove_link(pipe_id)

            left_pipe_id = f'{pipe_id}_left'
            right_pipe_id = f'{pipe_id}_right'

            # [修复-重要1] 补充 initial_status=status 参数，确保管段运行状态与原管段一致
            # WNTR add_pipe() 使用 initial_status 而非 status 关键字
            self.wn_extended.add_pipe(
                left_pipe_id,
                start_node_name=start_node,
                end_node_name=leak_node_id,
                length=L_original / 2.0,
                diameter=D,
                roughness=C,
                minor_loss=minor_loss,
                initial_status=status,
            )

            self.wn_extended.add_pipe(
                right_pipe_id,
                start_node_name=leak_node_id,
                end_node_name=end_node,
                length=L_original / 2.0,
                diameter=D,
                roughness=C,
                minor_loss=minor_loss,
                initial_status=status,
            )

            self.leak_node_names.append(leak_node_id)
            self.extended_pipe_names.append(left_pipe_id)
            self.extended_pipe_names.append(right_pipe_id)

        self.leak_node_names = _sort_leak_node_names(self.leak_node_names)
        self.extended_pipe_names = _sort_pipe_ids(self.extended_pipe_names)

        return self.wn_extended

    def set_leak_position(self, pipe_id, k):
        """
        设置管段泄漏相对位置k，动态调整拆分管段长度和Leak节点坐标
        仅修改管段长度参数，不改变拓扑结构（节点数/管段数/连接关系不变）

        泄漏相对位置定义：k = L_left / L_original
        - k=0.2代表泄漏点距始节点20%管长处
        - k取值范围：0.05~0.95（避免过于靠近管段两端）

        长度守恒保证：L_left + L_right = L_original（永久成立）
        - L_left = k × L_original（泄漏点距原始始节点的管段长度）
        - L_right = (1-k) × L_original（泄漏点距原始末节点的管段长度）

        水力保真保证：
        无泄漏工况下，无论k取何值，H-W公式保证两段管段的总沿程水头损失
        与原管段完全一致，扩展管网与原生管网计算偏差≤0.01%

        官方文档：https://usepa.github.io/WNTR/network.html#wntr.network.model.WaterNetworkModel
        """
        if pipe_id not in self.original_pipe_params:
            raise ValueError(
                f'管段{pipe_id}不存在于原生管网中,'
                f'合法管段：{list(self.original_pipe_params.keys())}'
            )
        L_original = self.original_pipe_params[pipe_id]['length']
        k = np.clip(k, self.net_config['leak_k_min'], self.net_config['leak_k_max'])

        L_left = L_original * k
        L_right = L_original * (1.0 - k)

        left_pipe_id = f'{pipe_id}_left'
        right_pipe_id = f'{pipe_id}_right'

        left_pipe = self.wn_extended.get_link(left_pipe_id)
        right_pipe = self.wn_extended.get_link(right_pipe_id)

        left_pipe.length = L_left
        right_pipe.length = L_right

        start_node = self.original_pipe_params[pipe_id]['start_node']
        end_node = self.original_pipe_params[pipe_id]['end_node']
        start_coord = self.wn_extended.get_node(start_node).coordinates
        end_coord = self.wn_extended.get_node(end_node).coordinates
        leak_coord = (
            start_coord[0] + k * (end_coord[0] - start_coord[0]),
            start_coord[1] + k * (end_coord[1] - start_coord[1])
        )

        leak_node_id = f'Leak_{pipe_id}'
        leak_node = self.wn_extended.get_node(leak_node_id)
        leak_node.coordinates = leak_coord

    def add_leak(self, node_id, leak_area):
        """
        在指定节点添加泄漏，严格遵循WNTR官方add_leak方法
        公式：Q_leak = Cd * A * sqrt(2 * g * P)，Cd=0.75(湍流默认)
        start_time=0确保稳态仿真时泄漏立即激活

        [修复-严重1] 先调用 _remove_single_leak() 移除已有泄漏，再添加新泄漏
        避免批量仿真时节点已有泄漏导致静默跳过、数据污染

        官方文档：https://usepa.github.io/WNTR/hydraulics.html
        """
        if leak_area <= 0:
            return

        node = self.wn_extended.get_node(node_id)
        if not isinstance(node, wntr.network.Junction):
            warnings.warn(f'节点 {node_id} 不是 Junction，无法添加泄漏', stacklevel=2)
            return

        # [修复-严重1] 先移除已有泄漏，再添加新泄漏，避免批量仿真状态污染
        self._remove_single_leak(node)

        node.add_leak(
            self.wn_extended,
            area=leak_area,
            discharge_coeff=0.75,
            start_time=0,
        )

    def _remove_single_leak(self, node: wntr.network.Junction):
        """
        安全移除单个节点上的泄漏（内部方法）

        [修复-严重2] 优先调用官方 remove_leak()；回退时确保 _leak 标志被置 False。
        若回退逻辑未置 _leak=False，WNTRSimulator 仍会将该节点纳入泄漏计算，
        导致仿真结果错误（泄漏流量非零）。

        官方文档：
            https://usepa.github.io/WNTR/network.html#wntr.network.elements.Junction.remove_leak
        """
        if not (hasattr(node, '_leak') and node._leak):
            return

        if hasattr(node, 'remove_leak'):
            try:
                node.remove_leak(self.wn_extended)
                return
            except Exception as e:
                warnings.warn(
                    f'节点 {node.name} 调用 remove_leak() 失败（{e}），使用手动回退',
                    stacklevel=3,
                )

        # 手动回退：必须将 _leak 置 False，否则 WNTRSimulator 仍计算泄漏
        # 同时必须移除WNTR内部的控制对象，否则后续add_leak会因控制名冲突报错
        if hasattr(node, 'leak_area'):
            node.leak_area = None
        if hasattr(node, 'leak_discharge_coeff'):
            node.leak_discharge_coeff = None
        if hasattr(node, '_leak'):
            node._leak = False
        # [修复] 移除WNTR内部泄漏控制对象，避免控制名冲突
        if hasattr(node, '_leak_start_control_name'):
            ctrl_name = node._leak_start_control_name
            if ctrl_name is not None and self.wn_extended is not None:
                try:
                    self.wn_extended.remove_control(ctrl_name)
                except Exception:
                    pass
        if hasattr(node, '_leak_end_control_name'):
            ctrl_name_end = node._leak_end_control_name
            if ctrl_name_end is not None and self.wn_extended is not None:
                try:
                    self.wn_extended.remove_control(ctrl_name_end)
                except Exception:
                    pass

    def remove_all_leaks(self) -> None:
        """
        移除扩展管网中所有节点上的泄漏

        批量仿真时，每个新样本开始前应调用此方法，确保管网初始状态干净。
        内部复用 _remove_single_leak() 保证移除逻辑一致。

        [修复-严重2] 复用 _remove_single_leak()，确保回退时 _leak=False 被正确设置。

        官方文档：
            https://usepa.github.io/WNTR/network.html#wntr.network.elements.Junction.remove_leak
        """
        if self.wn_extended is None:
            return
        for _, node in self.wn_extended.nodes():
            if isinstance(node, wntr.network.Junction):
                self._remove_single_leak(node)

    def reset_pipe_lengths(self):
        """将所有拆分管段长度重置为均分(k=0.5)"""
        for pipe_id in self.original_pipe_params:
            L_original = self.original_pipe_params[pipe_id]['length']
            left_pipe_id = f'{pipe_id}_left'
            right_pipe_id = f'{pipe_id}_right'
            try:
                self.wn_extended.get_link(left_pipe_id).length = L_original / 2.0
                self.wn_extended.get_link(right_pipe_id).length = L_original / 2.0
            except Exception as e:
                warnings.warn(f'重置管段 {pipe_id} 长度失败：{e}', stacklevel=2)

    def set_node_demands(self, demand_dict):
        """
        设置原生节点额定需水量
        demand_dict: {node_name: base_demand_value}

        [修复-严重3] 非空时修改 base_value，空列表时调用 add_demand()
        直接访问 demand_timeseries_list[0] 在空列表时静默失败，
        导致节点需水量设置丢失，仿真结果错误。
        """
        for node_name, demand in demand_dict.items():
            try:
                node = self.wn_extended.get_node(node_name)
            except Exception:
                warnings.warn(f'节点 {node_name} 不存在，跳过需水量设置', stacklevel=2)
                continue

            if not isinstance(node, wntr.network.Junction):
                warnings.warn(
                    f'节点 {node_name} 不是 Junction（类型：{type(node).__name__}），'
                    '跳过需水量设置',
                    stacklevel=2,
                )
                continue

            # [修复-严重3] 安全访问时序列表
            if len(node.demand_timeseries_list) > 0:
                node.demand_timeseries_list[0].base_value = float(demand)
            else:
                # 列表为空时用官方 add_demand() 创建时序
                node.add_demand(base=float(demand), pattern_name=None)

    def set_node_pressure_params(self, node_name, required_pressure=None,
                                  minimum_pressure=None, pressure_exponent=None):
        """
        设置单个节点的独立PDD压力参数
        同时设置wn_original和wn_extended中的对应节点
        未单独设置的节点使用全局参数(节点级参数保持None)
        官方文档：https://usepa.github.io/WNTR/hydraulics.html#pressure-driven-demand
        """
        for wn in filter(None, [self.wn_original, self.wn_extended]):
            try:
                node = wn.get_node(node_name)
            except Exception as e:
                warnings.warn(
                    f'在管网中未找到节点 {node_name}，跳过PDD参数设置（{e}）',
                    stacklevel=2,
                )
                continue
            if not isinstance(node, wntr.network.Junction):
                continue
            if required_pressure is not None:
                node.required_pressure = required_pressure
            if minimum_pressure is not None:
                node.minimum_pressure = minimum_pressure
            if pressure_exponent is not None:
                node.pressure_exponent = pressure_exponent

    def set_batch_node_pressure_params(self, params_dict):
        """
        批量设置节点PDD压力参数
        params_dict: {node_name: {'required_pressure': float, 'minimum_pressure': float, 'pressure_exponent': float}}
        未指定的参数保持当前值（全局默认值或之前设置的值）
        """
        for node_name, params in params_dict.items():
            self.set_node_pressure_params(
                node_name,
                required_pressure=params.get('required_pressure'),
                minimum_pressure=params.get('minimum_pressure'),
                pressure_exponent=params.get('pressure_exponent')
            )

    def reset_node_pressure_params(self, node_name=None):
        """
        重置节点PDD参数为全局默认值
        将节点级参数设为None，表示使用wn.options中的全局参数
        同时重置wn_original和wn_extended中的对应节点
        node_name: 指定节点名，None则重置所有节点
        """
        for wn in filter(None, [self.wn_original, self.wn_extended]):
            targets = []
            if node_name is not None:
                try:
                    targets = [wn.get_node(node_name)]
                except Exception as e:
                    warnings.warn(
                        f'在管网中未找到节点 {node_name}，跳过PDD参数重置（{e}）',
                        stacklevel=2,
                    )
            else:
                targets = [
                    node for _, node in wn.nodes()
                    if isinstance(node, wntr.network.Junction)
                ]
            for node in targets:
                if isinstance(node, wntr.network.Junction):
                    node.required_pressure = None
                    node.minimum_pressure = None
                    node.pressure_exponent = None

    def set_reservoir_head(self, head):
        """设置水库固定水头"""
        if not self.reservoir_name:
            warnings.warn('未找到水库节点，无法设置水头', stacklevel=2)
            return
        try:
            reservoir = self.wn_extended.get_node(self.reservoir_name)
            reservoir.base_head = float(head)
        except Exception as e:
            warnings.warn(f'设置水库水头失败：{e}', stacklevel=2)

    def set_roughness_bias(self, bias_factor=1.1):
        """
        设置管道糙率系统偏差
        将所有管道Hazen-Williams糙率系数统一调大10%
        标称值130→修正值143

        [修复-重要3] 始终以 original_pipe_params 中的原始糙率为基准，
        而非当前糙率（pipe.roughness），防止重复调用导致二次偏置（130→143→157.3）。
        记录 _current_roughness_bias 以便查询当前偏置状态。
        """
        if self.wn_extended is None:
            warnings.warn('扩展管网未加载，无法设置糙率偏置', stacklevel=2)
            return

        for pipe_id, pipe in self.wn_extended.pipes():
            base_pipe_id = pipe_id.replace('_left', '').replace('_right', '')
            if base_pipe_id not in self.original_pipe_params:
                warnings.warn(
                    f'管段 {pipe_id} 的原始糙率未找到（base_id={base_pipe_id}），'
                    '跳过糙率偏置设置',
                    stacklevel=2,
                )
                continue
            # [修复-重要3] 始终以原始糙率为基准，而非当前糙率
            original_roughness = self.original_pipe_params[base_pipe_id]['roughness']
            pipe.roughness = original_roughness * bias_factor

        self._current_roughness_bias = bias_factor

    def reset_roughness(self):
        """重置管道糙率为标称值"""
        for pipe_id, pipe in self.wn_extended.pipes():
            base_pipe_id = pipe_id.replace('_left', '').replace('_right', '')
            if base_pipe_id in self.original_pipe_params:
                pipe.roughness = self.original_pipe_params[base_pipe_id]['roughness']
        self._current_roughness_bias = 1.0

    def export_to_inp(self, filepath):
        """
        将管网模型导出为EPANET 2.2标准INP格式文件
        导出的INP文件可直接在EPANET桌面版中打开、编辑、求解

        技术要求：
        - 支持将任意管网模型导出为EPANET 2.2标准INP格式
        - 可直接在EPANET桌面版中打开、编辑、求解
        - 自动包含管网拓扑、部件参数、水力选项等完整信息

        官方文档：https://usepa.github.io/WNTR/io.html#wntr.network.io.write_inpfile
        """
        if self.wn_extended is None:
            raise RuntimeError('扩展管网未加载，无法导出')
        wntr.network.write_inpfile(self.wn_extended, filepath, version=2.2)

    def import_from_inp(self, filepath):
        """
        加载符合EPANET 2.2规范的INP格式管网文件
        自动解析管网拓扑、部件参数、水力选项

        技术要求：
        - 支持加载符合EPANET 2.2规范的INP格式管网文件
        - 自动解析管网拓扑、部件参数、水力选项
        - 加载后自动设置全局PDD参数，确保兼容WNTRSimulator

        官方文档：https://usepa.github.io/WNTR/io.html#wntr.network.io.WaterNetworkModel
        """
        self.wn_extended = wntr.network.WaterNetworkModel(filepath)
        self._set_global_pdd_params(self.wn_extended)
        self._collect_extended_params()
        return self.wn_extended

    def save_model(self, filepath):
        """
        通过Pickle序列化保存管网模型
        匹配WNTR官方推荐的模型持久化方案

        [修复-一般3] 保存 {'wn': ..., 'original_pipe_params': ...} 字典，
        而非仅保存 WaterNetworkModel，确保加载时可恢复原始参数。
        向下兼容旧格式（load_model 自动识别）。

        官方文档：https://docs.python.org/3/library/pickle.html
        """
        if self.wn_extended is None:
            raise RuntimeError('扩展管网未加载，无法保存')
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        # [修复-一般3] 保存字典格式，包含原始管段参数
        payload = {
            'wn': self.wn_extended,
            'original_pipe_params': self.original_pipe_params,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(payload, f)

    def load_model(self, filepath):
        """
        通过Pickle反序列化加载管网模型
        匹配WNTR官方推荐的模型持久化方案

        [修复-一般3] 优先从字典格式恢复 original_pipe_params；
        旧格式（直接保存 WaterNetworkModel）向下兼容，但会发出警告。

        [修复-重要2] load_model() 直接恢复 original_pipe_params，
        不再依赖 _collect_extended_params() 从运行时管段长度反推原始长度
        （k≠0.5 时反推不可靠）。

        官方文档：https://docs.python.org/3/library/pickle.html
        """
        with open(filepath, 'rb') as f:
            payload = pickle.load(f)

        if isinstance(payload, dict) and 'wn' in payload:
            # 新格式：直接恢复 original_pipe_params
            self.wn_extended = payload['wn']
            self.original_pipe_params = payload.get('original_pipe_params', {})
        else:
            # 旧格式兼容：payload 直接是 WaterNetworkModel
            self.wn_extended = payload
            warnings.warn(
                '检测到旧版 Pickle 格式，original_pipe_params 将通过反推恢复。'
                '建议重新调用 save_model() 生成新格式文件。',
                stacklevel=2,
            )
            self.original_pipe_params = {}

        self._set_global_pdd_params(self.wn_extended)
        # 仅当 original_pipe_params 为空时才反推
        if not self.original_pipe_params:
            self._collect_extended_params()
        else:
            # 从已有 original_pipe_params 恢复节点/管段名称列表
            self._collect_names_from_extended()
        self._current_roughness_bias = 1.0
        return self.wn_extended

    def _collect_names_from_extended(self):
        """
        从已加载的扩展管网中仅收集节点/管段名称列表
        不覆盖 original_pipe_params（已从 save_model 恢复）

        [修复-重要2] 与 _collect_extended_params() 分离，
        避免从运行时管段长度反推原始长度（k≠0.5 时不可靠）
        """
        self.leak_node_names = []
        self.extended_pipe_names = []
        self.original_node_names = []
        self.reservoir_name = None

        for name, node in self.wn_extended.nodes():
            if isinstance(node, wntr.network.Reservoir):
                self.reservoir_name = name
            elif isinstance(node, wntr.network.Junction) and name.startswith('Leak_'):
                self.leak_node_names.append(name)
            elif isinstance(node, wntr.network.Junction):
                self.original_node_names.append(name)

        self.original_node_names = _sort_original_node_names(self.original_node_names)
        self.leak_node_names = _sort_leak_node_names(self.leak_node_names)

        for name, pipe in self.wn_extended.pipes():
            self.extended_pipe_names.append(name)
        self.extended_pipe_names = _sort_pipe_ids(self.extended_pipe_names)

    def _collect_extended_params(self):
        """
        从已加载的扩展管网中收集参数（仅用于旧格式兼容）

        [修复-重要2] 注意：此方法从运行时管段长度反推原始长度，
        当 k≠0.5 时 L_left + L_right 仍等于 L_original（长度守恒），
        因此反推的 length 是可靠的。但 roughness/diameter 等参数
        可能已被 set_roughness_bias() 修改，不如 save_model 保存的原始值准确。
        """
        self.leak_node_names = []
        self.extended_pipe_names = []
        self.original_node_names = []
        self.reservoir_name = None

        for name, node in self.wn_extended.nodes():
            if isinstance(node, wntr.network.Reservoir):
                self.reservoir_name = name
            elif isinstance(node, wntr.network.Junction) and name.startswith('Leak_'):
                self.leak_node_names.append(name)
            elif isinstance(node, wntr.network.Junction):
                self.original_node_names.append(name)

        self.original_node_names = _sort_original_node_names(self.original_node_names)
        self.leak_node_names = _sort_leak_node_names(self.leak_node_names)

        for name, pipe in self.wn_extended.pipes():
            self.extended_pipe_names.append(name)
        self.extended_pipe_names = _sort_pipe_ids(self.extended_pipe_names)

        # 从扩展管段反推原始管段参数
        if not self.original_pipe_params:
            for pipe_id in self._get_base_pipe_ids():
                left_name = f'{pipe_id}_left'
                right_name = f'{pipe_id}_right'
                try:
                    left_pipe = self.wn_extended.get_link(left_name)
                    right_pipe = self.wn_extended.get_link(right_name)
                    self.original_pipe_params[pipe_id] = {
                        'start_node': left_pipe.start_node_name,
                        'end_node': right_pipe.end_node_name,
                        'length': left_pipe.length + right_pipe.length,
                        'diameter': left_pipe.diameter,
                        'roughness': left_pipe.roughness,
                        'minor_loss': left_pipe.minor_loss,
                        'status': left_pipe.status
                    }
                except Exception as e:
                    warnings.warn(
                        f'反推管段 {pipe_id} 原始参数失败：{e}，'
                        '建议使用 save_model()/load_model() 保存完整参数',
                        stacklevel=2,
                    )

    def _get_base_pipe_ids(self):
        """从扩展管段名称中提取原始管段ID列表"""
        base_ids = set()
        for name in self.extended_pipe_names:
            base_id = name.replace('_left', '').replace('_right', '')
            base_ids.add(base_id)
        return sorted(base_ids, key=lambda x: int(x) if x.isdigit() else x)

    def validate_topology(self):
        """
        内置管网拓扑校验功能
        自动检查以下错误并给出修正提示，确保模型可被WNTRSimulator正常求解

        校验项目：
        1. 无水源管网：检查是否存在水库节点（无水源则无法仿真）
        2. 孤立节点：检查是否存在无连接管段的节点
        3. 管径为0或负值：检查管段管径参数是否合法
        4. 长度为0或负值：检查管段长度参数是否合法
        5. 管段总长度不符：检查拆分后L_left+L_right是否等于原管段长度
        6. 节点数/管段数不符：检查与预期数量是否一致
        7. 候选泄漏节点base_demand非0：违反固定拓扑约束
        8. 拆分管段管径/糙率与原管段不一致：违反水力保真约束

        返回值：
        - errors: 严重错误列表（必须修正才能仿真）
        - warnings: 警告列表（建议修正但不影响仿真）

        官方文档：https://usepa.github.io/WNTR/network.html
        """
        errors = []
        warnings_list = []

        if self.wn_extended is None:
            return {'errors': ['管网模型未加载'], 'warnings': []}

        has_reservoir = False
        for name, node in self.wn_extended.nodes():
            if isinstance(node, wntr.network.Reservoir):
                has_reservoir = True
                break
        if not has_reservoir:
            errors.append('管网无水源（水库），无法进行水力仿真')

        junction_links = {}
        for name, link in self.wn_extended.links():
            start = link.start_node_name
            end = link.end_node_name
            junction_links.setdefault(start, []).append(name)
            junction_links.setdefault(end, []).append(name)

        for name, node in self.wn_extended.nodes():
            if isinstance(node, wntr.network.Junction):
                if name not in junction_links or len(junction_links[name]) == 0:
                    errors.append(f'节点{name}为孤立节点，无连接管段')

        for name, pipe in self.wn_extended.pipes():
            if pipe.diameter <= 0:
                errors.append(f'管段{name}管径为0或负值({pipe.diameter}m)，请检查管径参数')

        for name, pipe in self.wn_extended.pipes():
            if pipe.length <= 0:
                errors.append(f'管段{name}长度为0或负值({pipe.length}m)，请检查管长参数')

        for pipe_id in self.original_pipe_params:
            L_original = self.original_pipe_params[pipe_id]['length']
            left_id = f'{pipe_id}_left'
            right_id = f'{pipe_id}_right'
            try:
                L_left = self.wn_extended.get_link(left_id).length
                L_right = self.wn_extended.get_link(right_id).length
                L_total = L_left + L_right
                if abs(L_total - L_original) > 1e-6:
                    errors.append(
                        f'管段{pipe_id}拆分后总长度({L_total:.4f}m)与原管段长度({L_original:.4f}m)不符，'
                        f'请检查set_leak_position参数'
                    )
            except Exception as e:
                errors.append(f'管段{pipe_id}的拆分子管段{left_id}/{right_id}不存在：{e}')

        expected_junctions = len(self.original_node_names) + len(self.leak_node_names)
        actual_junctions = sum(1 for _, n in self.wn_extended.nodes() if isinstance(n, wntr.network.Junction))
        if actual_junctions != expected_junctions:
            warnings_list.append(f'节点数({actual_junctions})与预期({expected_junctions})不符')

        expected_pipes = len(self.original_pipe_params) * 2
        actual_pipes = sum(1 for _ in self.wn_extended.pipes())
        if actual_pipes != expected_pipes:
            warnings_list.append(f'管段数({actual_pipes})与预期({expected_pipes})不符')

        for name, node in self.wn_extended.nodes():
            if isinstance(node, wntr.network.Junction) and name.startswith('Leak_'):
                bd = node.demand_timeseries_list[0].base_value if node.demand_timeseries_list else 0
                if abs(bd) > 1e-10:
                    errors.append(f'候选泄漏节点{name}的base_demand={bd}不为0，违反固定拓扑约束')

        for pipe_id in self.original_pipe_params:
            left_id = f'{pipe_id}_left'
            right_id = f'{pipe_id}_right'
            try:
                left_pipe = self.wn_extended.get_link(left_id)
                right_pipe = self.wn_extended.get_link(right_id)
                orig_D = self.original_pipe_params[pipe_id]['diameter']
                orig_C = self.original_pipe_params[pipe_id]['roughness']
                if abs(left_pipe.diameter - orig_D) > 1e-10:
                    errors.append(f'管段{left_id}管径({left_pipe.diameter})与原管段({orig_D})不一致')
                if abs(right_pipe.diameter - orig_D) > 1e-10:
                    errors.append(f'管段{right_id}管径({right_pipe.diameter})与原管段({orig_D})不一致')
                if abs(left_pipe.roughness - orig_C) > 1e-10:
                    errors.append(f'管段{left_id}糙率({left_pipe.roughness})与原管段({orig_C})不一致')
                if abs(right_pipe.roughness - orig_C) > 1e-10:
                    errors.append(f'管段{right_id}糙率({right_pipe.roughness})与原管段({orig_C})不一致')
            except Exception as e:
                warnings_list.append(f'校验管段{pipe_id}参数时出错：{e}')

        return {'errors': errors, 'warnings': warnings_list}

    def verify_hydraulic_consistency(self, demand_multiplier=1.0, reservoir_head=100.0, k_values=None):
        """
        验证扩展管网与原生管网的水力一致性
        无泄漏工况下，无论k取何值，扩展管网与原生管网水力计算结果偏差应≤0.01%
        验收要点：节点65个、管段68条，水力偏差≤0.01%
        官方文档：https://usepa.github.io/WNTR/hydraulics.html
        """
        if self.wn_original is None or self.wn_extended is None:
            return {'passed': False, 'error': '管网模型未加载'}

        if k_values is None:
            k_values = [0.5, 0.2, 0.8, 0.05, 0.95]


        wn_orig_copy = copy.deepcopy(self.wn_original)
        wn_ext_copy = copy.deepcopy(self.wn_extended)

        for name, node in wn_orig_copy.nodes():
            if isinstance(node, wntr.network.Junction):
                if len(node.demand_timeseries_list) > 0:
                    node.demand_timeseries_list[0].base_value = self.net_config['base_demand'] * demand_multiplier
                else:
                    node.add_demand(base=self.net_config['base_demand'] * demand_multiplier, pattern_name=None)
        for name, node in wn_orig_copy.nodes():
            if isinstance(node, wntr.network.Reservoir):
                node.base_head = reservoir_head

        try:
            sim_orig = wntr.sim.WNTRSimulator(wn_orig_copy)
            results_orig = sim_orig.run_sim()
        except Exception as e:
            return {'passed': False, 'error': f'原生管网仿真失败: {e}'}

        if results_orig.node['pressure'].empty:
            return {'passed': False, 'error': '原生管网仿真无结果'}

        last_time = results_orig.node['pressure'].index[-1]
        orig_pressure = results_orig.node['pressure'].loc[last_time]
        orig_head = results_orig.node['head'].loc[last_time]
        orig_flow = results_orig.link['flowrate'].loc[last_time]

        all_results = []
        for k in k_values:
            wn_test = copy.deepcopy(self.wn_extended)

            for name, node in wn_test.nodes():
                if isinstance(node, wntr.network.Junction) and not name.startswith('Leak_'):
                    if len(node.demand_timeseries_list) > 0:
                        node.demand_timeseries_list[0].base_value = self.net_config['base_demand'] * demand_multiplier
                    else:
                        node.add_demand(base=self.net_config['base_demand'] * demand_multiplier, pattern_name=None)
                elif isinstance(node, wntr.network.Junction) and name.startswith('Leak_'):
                    if len(node.demand_timeseries_list) > 0:
                        node.demand_timeseries_list[0].base_value = 0.0
            for name, node in wn_test.nodes():
                if isinstance(node, wntr.network.Reservoir):
                    node.base_head = reservoir_head

            for pipe_id in self.original_pipe_params:
                L_original = self.original_pipe_params[pipe_id]['length']
                left_id = f'{pipe_id}_left'
                right_id = f'{pipe_id}_right'
                try:
                    wn_test.get_link(left_id).length = L_original * k
                    wn_test.get_link(right_id).length = L_original * (1.0 - k)
                except Exception as e:
                    warnings.warn(f'设置管段 {pipe_id} 长度失败：{e}', stacklevel=2)

            try:
                sim_ext = wntr.sim.WNTRSimulator(wn_test)
                results_ext = sim_ext.run_sim()
            except Exception as e:
                all_results.append({'k': k, 'passed': False, 'error': f'扩展管网仿真失败: {e}'})
                continue

            if results_ext.node['pressure'].empty:
                all_results.append({'k': k, 'passed': False, 'error': '扩展管网仿真无结果'})
                continue

            ext_pressure = results_ext.node['pressure'].loc[last_time]
            ext_head = results_ext.node['head'].loc[last_time]
            ext_flow = results_ext.link['flowrate'].loc[last_time]

            max_pressure_diff = 0.0
            max_flow_diff = 0.0
            pressure_details = {}
            flow_details = {}

            for node_name in self.original_node_names:
                if node_name in orig_pressure.index and node_name in ext_pressure.index:
                    p_orig = orig_pressure[node_name]
                    p_ext = ext_pressure[node_name]
                    if abs(p_orig) > 1e-10:
                        rel_diff = abs(p_ext - p_orig) / abs(p_orig) * 100.0
                    else:
                        rel_diff = abs(p_ext - p_orig) * 100.0
                    max_pressure_diff = max(max_pressure_diff, rel_diff)
                    if rel_diff > 0.001:
                        pressure_details[node_name] = {
                            'original': float(p_orig),
                            'extended': float(p_ext),
                            'relative_diff_pct': float(rel_diff)
                        }

            # [修复-重要4] 扩展管网中不存在原管段ID（已拆分为_left/_right），
            # 改用左段流量（X_left）近似原管段流量进行对比
            for pipe_name in self.original_pipe_params:
                left_id = f'{pipe_name}_left'
                if pipe_name in orig_flow.index and left_id in ext_flow.index:
                    f_orig = orig_flow[pipe_name]
                    f_ext = ext_flow[left_id]
                    if abs(f_orig) > 1e-10:
                        rel_diff = abs(f_ext - f_orig) / abs(f_orig) * 100.0
                    else:
                        rel_diff = abs(f_ext - f_orig) * 100.0
                    max_flow_diff = max(max_flow_diff, rel_diff)
                    if rel_diff > 0.001:
                        flow_details[pipe_name] = {
                            'original': float(f_orig),
                            'extended': float(f_ext),
                            'relative_diff_pct': float(rel_diff)
                        }

            threshold = 0.01
            k_passed = max_pressure_diff <= threshold and max_flow_diff <= threshold
            all_results.append({
                'k': k,
                'passed': k_passed,
                'max_pressure_diff_pct': float(max_pressure_diff),
                'max_flow_diff_pct': float(max_flow_diff),
                'pressure_details': pressure_details,
                'flow_details': flow_details
            })

        overall_passed = all(r.get('passed', False) for r in all_results)
        return {
            'passed': overall_passed,
            'threshold_pct': 0.01,
            'results_by_k': all_results,
            'num_junctions': sum(1 for _, n in self.wn_extended.nodes() if isinstance(n, wntr.network.Junction)),
            'num_reservoirs': sum(1 for _, n in self.wn_extended.nodes() if isinstance(n, wntr.network.Reservoir)),
            'num_pipes': sum(1 for _ in self.wn_extended.pipes())
        }

    def get_network_info(self):
        """获取管网信息摘要"""
        if self.wn_extended is None:
            return {}
        info = {
            'num_junctions': sum(1 for _, n in self.wn_extended.nodes() if isinstance(n, wntr.network.Junction)),
            'num_reservoirs': sum(1 for _, n in self.wn_extended.nodes() if isinstance(n, wntr.network.Reservoir)),
            'num_pipes': sum(1 for _ in self.wn_extended.pipes()),
            'original_nodes': self.original_node_names,
            'original_pipes': list(self.original_pipe_params.keys()),
            'leak_nodes': self.leak_node_names,
            'extended_pipes': self.extended_pipe_names,
            'reservoir_name': self.reservoir_name,
            'pdd_params': {
                'required_pressure': self.net_config['required_pressure'],
                'minimum_pressure': self.net_config['minimum_pressure'],
                'pressure_exponent': self.net_config['pressure_exponent']
            }
        }
        return info

    def get_node_coordinates(self):
        """获取所有节点坐标，用于3D可视化"""
        coords = {}
        if self.wn_extended is not None:
            for name, node in self.wn_extended.nodes():
                coords[name] = {
                    'x': node.coordinates[0] if node.coordinates else 0,
                    'y': node.coordinates[1] if node.coordinates else 0,
                    'z': node.elevation if hasattr(node, 'elevation') else 0
                }
        return coords

    def get_pipe_topology(self):
        """获取管段拓扑连接关系，用于3D可视化"""
        topology = {}
        if self.wn_extended is not None:
            for name, pipe in self.wn_extended.pipes():
                topology[name] = {
                    'start_node': pipe.start_node_name,
                    'end_node': pipe.end_node_name,
                    'diameter': pipe.diameter,
                    'length': pipe.length,
                    'roughness': pipe.roughness
                }
        return topology
