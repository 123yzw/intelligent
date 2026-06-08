import torch
import torch.nn as nn
import numpy as np
from src.config_loader import get_config
from src.network.hanoi_builder import HANOI_PIPE_DATA


def build_hanoi_topology():
    """
    构建扩展固定拓扑Hanoi管网的拓扑信息
    ══════════════════════════════════════════════════════════════
    【功能描述】
    提取扩展Hanoi管网的节点-管段关联关系、管段物理参数等拓扑信息，
    用于PINN物理约束方程（质量守恒、能量守恒）的计算。

    【扩展Hanoi管网拓扑参数】
    - 总节点数 = 31(原生用户节点) + 34(单管单候选泄漏节点) = 65个 + 1水库
    - 总管段数 = 34 × 2 = 68条
    - 每条原生管段拆分为left/right两段，中间插入1个候选泄漏节点

    【节点索引映射】（对应PINN输出[0:65]）
    - 原生31个用户节点：'2'~'32' → PINN输出索引0~30
    - 34个候选泄漏节点：'Leak_1'~'Leak_34' → PINN输出索引31~64
    - 水库节点'1'：不在65节点输出数组中，用索引-1标记

    【管段索引映射】（对应PINN输出[65:133]）
    - 扩展管段顺序：'1_left','1_right','2_left','2_right',...,'34_left','34_right'
    - 左段索引 = 2×(原管段序号-1)，右段索引 = 2×(原管段序号-1)+1

    【关联矩阵A定义】（用于质量守恒方程）
    A[m,j] = +1：管段j的流量流入节点m（管段终止节点为m）
    A[m,j] = -1：管段j的流量流出节点m（管段起始节点为m）
    A[m,j] = 0 ：管段j与节点m无连接
    质量守恒方程：Σ_j A[m,j] × q_j = D_act,m + d_leak,m，∀m∈N

    【返回值】包含以下键的字典：
      - incidence_matrix: (65, 68) 节点-管段关联矩阵
      - pipe_start_node_idx: (68,) 管段起始节点索引，-1表示水库
      - pipe_end_node_idx: (68,) 管段终止节点索引，-1表示水库
      - pipe_hw_coeff: (68,) H-W阻力系数（不含长度部分）
      - original_pipe_lengths: (34,) 原始管段长度(m)
      - pipe_to_original_map: (68,) 扩展管段到原始管段的映射索引
      - node_names: 节点名称列表(65个)
      - pipe_names: 管段名称列表(68个)
    ══════════════════════════════════════════════════════════════
    """
    pipe_data = HANOI_PIPE_DATA

    node_name_to_idx = {}
    original_node_names = [str(i) for i in range(2, 33)]
    for i, name in enumerate(original_node_names):
        node_name_to_idx[name] = i
    leak_node_names = [f'Leak_{pid}' for pid, _, _, _, _, _ in pipe_data]
    for i, name in enumerate(leak_node_names):
        node_name_to_idx[name] = 31 + i
    node_names = original_node_names + leak_node_names

    num_original_pipes = 34
    num_extended_pipes = 68
    num_nodes = 65

    pipe_names = []
    pipe_start_node_idx = np.zeros(num_extended_pipes, dtype=np.int64)
    pipe_end_node_idx = np.zeros(num_extended_pipes, dtype=np.int64)
    pipe_hw_coeff = np.zeros(num_extended_pipes, dtype=np.float64)
    original_pipe_lengths = np.zeros(num_original_pipes, dtype=np.float64)
    pipe_to_original_map = np.zeros(num_extended_pipes, dtype=np.int64)
    incidence_matrix = np.zeros((num_nodes, num_extended_pipes), dtype=np.float64)

    for i, (pid, start, end, length, diam_mm, roughness) in enumerate(pipe_data):
        diam_m = diam_mm / 1000.0
        original_pipe_lengths[i] = length
        hw_coeff = 10.667 * (roughness ** (-1.852)) * (diam_m ** (-4.871))

        left_idx = 2 * i
        right_idx = 2 * i + 1

        pipe_names.append(f'{pid}_left')
        pipe_start_node_idx[left_idx] = node_name_to_idx.get(start, -1)
        pipe_end_node_idx[left_idx] = node_name_to_idx[f'Leak_{pid}']
        pipe_hw_coeff[left_idx] = hw_coeff
        pipe_to_original_map[left_idx] = i

        pipe_names.append(f'{pid}_right')
        pipe_start_node_idx[right_idx] = node_name_to_idx[f'Leak_{pid}']
        pipe_end_node_idx[right_idx] = node_name_to_idx.get(end, -1)
        pipe_hw_coeff[right_idx] = hw_coeff
        pipe_to_original_map[right_idx] = i

        if start in node_name_to_idx:
            incidence_matrix[node_name_to_idx[start], left_idx] = -1.0
        incidence_matrix[node_name_to_idx[f'Leak_{pid}'], left_idx] = +1.0
        incidence_matrix[node_name_to_idx[f'Leak_{pid}'], right_idx] = -1.0
        if end in node_name_to_idx:
            incidence_matrix[node_name_to_idx[end], right_idx] = +1.0

    return {
        'incidence_matrix': incidence_matrix,
        'pipe_start_node_idx': pipe_start_node_idx,
        'pipe_end_node_idx': pipe_end_node_idx,
        'pipe_hw_coeff': pipe_hw_coeff,
        'original_pipe_lengths': original_pipe_lengths,
        'pipe_to_original_map': pipe_to_original_map,
        'node_names': node_names,
        'pipe_names': pipe_names,
        'num_nodes': num_nodes,
        'num_pipes': num_extended_pipes,
        'num_original_pipes': num_original_pipes,
        'num_original_nodes': 31,
        'num_leak_nodes': 34,
    }


class PINNModel(nn.Module):
    """
    物理信息神经网络（PINN）模型
    ══════════════════════════════════════════════════════════════
    【功能描述】
    构建适配扩展固定拓扑Hanoi管网的物理信息神经网络，
    物理约束方程严格匹配WNTR官方水力公式。

    网络架构：共享backbone + 双输出头（Head/Flow分离）
    ┌──────────┬────────┬──────────┬──────────┬──────────┬──────────────────┐
    │ 网络层    │ 类型    │ 输入维度  │ 输出维度  │ 激活函数  │ 附加设置          │
    ├──────────┼────────┼──────────┼──────────┼──────────┼──────────────────┤
    │ 输入层    │ 线性层  │ 132      │ 512      │ Tanh     │ -                │
    │ 隐藏层1   │ 线性层  │ 512      │ 256      │ Tanh     │ Dropout失活率0.1 │
    │ 隐藏层2   │ 线性层  │ 256      │ 128      │ Tanh     │ Dropout失活率0.1 │
    │ 隐藏层3   │ 线性层  │ 128      │ 64       │ Tanh     │ Dropout失活率0.1 │
    │ 隐藏层4   │ 线性层  │ 64       │ 32       │ Tanh     │ Dropout失活率0.1 │
    ├──────────┼────────┼──────────┼──────────┼──────────┼──────────────────┤
    │ Head头    │ 线性层  │ 32       │ 65       │ 无       │ 节点水头输出      │
    │ Flow头    │ 线性层  │ 32       │ 68       │ 无       │ 管段流量输出      │
    └──────────┴────────┴──────────┴──────────┴──────────┴──────────────────┘
    共享backbone提取水力特征，双头分别回归水头和流量，
    允许两个物理量在输出层学习不同的映射模式

    禁止使用GAT等图网络（仅作为后续扩展预留）

    输入输出维度严格匹配扩展Hanoi管网
    输入层132维：
      [0:31]   31个原生用户节点额定需水量(m³/s)
      [31:96]  65个节点泄漏孔口面积(m²)
      [96:130] 34条管段泄漏相对位置k
      [130]    1个水库水头(m)
      [131]    1个全局时间步/稳态标识（固定1.0，用于物理方程兼容）
      维度校验：31 + 65 + 34 + 1 + 1 = 132 ✓
    输出层133维（由双头拼接）：
      [0:65]   65个节点总水头(m)，不含水库  ← head_output
      [65:133] 68条管段流量(m³/s)           ← flow_output
      维度校验：65 + 68 = 133 ✓

    微分机制
    采用PyTorch原生自动微分（Auto Differentiation）技术，
    计算物理方程残差，禁止使用数值微分

     通用性要求
    支持通过配置文件快速修改网络层数、维度、激活函数，
    适配不同规模的管网模型

    【残差连接设计】Pre-activation ResNet风格
      output = Activation(Linear(x) + Projection(residual))
      残差在激活之前相加（Pre-activation），确保梯度直通
      投影层零初始化：训练初始时残差贡献为零，不干扰主路径
    ══════════════════════════════════════════════════════════════
    """

    def __init__(self, config=None):
        """
        初始化PINN模型
        ──────────────────────────────────────────────────────
        网络架构参数从config.yaml读取，支持快速修改：
          - pinn.input_dim: 输入维度(默认132)
          - pinn.hidden_dims: 隐藏层维度列表(默认[512,256,128,64,32])
          - pinn.activation: 激活函数(默认tanh)
          - pinn.dropout_rate: Dropout失活率(默认0.1)
          - pinn.num_total_nodes: 节点水头数(默认65)
          - pinn.num_pipes: 管段流量数(默认68)

        共享backbone + 双输出头架构：
          fc_blocks构建共享backbone（input_dim → hidden_dims[-1]）
          head_output: hidden_dims[-1] → num_total_nodes (节点水头)
          flow_output: hidden_dims[-1] → num_pipes (管段流量)

        使用nn.ModuleList动态构建，forward()不再硬编码索引
        残差连接采用Pre-activation风格：Linear+Residual→Activation
        残差投影层零初始化，训练初始时不干扰主路径
        """
        super(PINNModel, self).__init__()
        self.config = config or get_config()
        pinn_config = self.config['pinn']

        input_dim = pinn_config['input_dim']
        hidden_dims = pinn_config['hidden_dims']
        dropout_rate = pinn_config['dropout_rate']
        num_total_nodes = pinn_config.get('num_total_nodes', 65)
        num_pipes = pinn_config.get('num_pipes', 68)

        activation_name = pinn_config.get('activation', 'tanh').lower()
        activation_cls = self._get_activation_class(activation_name)

        all_dims = [input_dim] + hidden_dims
        num_fc_layers = len(all_dims) - 1

        self.fc_blocks = nn.ModuleList()
        self.has_dropout = []
        self.has_residual = []

        for i in range(num_fc_layers):
            in_d = all_dims[i]
            out_d = all_dims[i + 1]
            is_input_layer = (i == 0)
            is_hidden_layer = not is_input_layer

            block = nn.ModuleDict({
                'linear': nn.Linear(in_d, out_d),
                'activation': activation_cls(),
                'dropout': nn.Dropout(dropout_rate) if is_hidden_layer else nn.Identity(),
            })
            self.fc_blocks.append(block)
            self.has_dropout.append(is_hidden_layer)
            self.has_residual.append(
                is_hidden_layer and (in_d != out_d)
            )

        self.head_output = nn.Linear(hidden_dims[-1], num_total_nodes)
        self.flow_output = nn.Linear(hidden_dims[-1], num_pipes)

        # ── 残差投影层──
        self.residual_projections = nn.ModuleList()
        for i in range(num_fc_layers):
            if self.has_residual[i]:
                in_d = all_dims[i]
                out_d = all_dims[i + 1]
                proj = nn.Linear(in_d, out_d)
                # 零初始化：训练初始时残差贡献为零，不干扰主路径信号
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
                self.residual_projections.append(proj)
            else:
                self.residual_projections.append(None)

        # 记录线性层列表（用于freeze_layers）
        self._linear_layer_indices = list(range(num_fc_layers))

        self._init_weights()

    @staticmethod
    def _get_activation_class(name):
        """
        根据配置文件选择激活函数类
        支持的激活函数：tanh, relu, sigmoid, gelu
        返回激活函数类（非实例），确保每层创建独立的激活函数实例
        """
        activations = {
            'tanh': nn.Tanh,
            'relu': nn.ReLU,
            'sigmoid': nn.Sigmoid,
            'gelu': nn.GELU
        }
        return activations.get(name.lower(), nn.Tanh)

    def _init_weights(self):
        """
        权重初始化
        ──────────────────────────────────────────────────────
        主路径Linear层：Xavier正态初始化（适配Tanh激活）
        残差投影层：零初始化（已在__init__中完成，此处跳过）
        """
        for i, block in enumerate(self.fc_blocks):
            linear = block['linear']
            if self.residual_projections[i] is not None:
                continue
            nn.init.xavier_normal_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

        nn.init.xavier_normal_(self.head_output.weight)
        nn.init.zeros_(self.head_output.bias)
        nn.init.xavier_normal_(self.flow_output.weight)
        nn.init.zeros_(self.flow_output.bias)

    def forward(self, x):
        """
        前向传播（动态构建，含Pre-activation残差连接）
        ──────────────────────────────────────────────────────
        不再硬编码层索引，通过遍历fc_blocks动态执行
        Pre-activation残差风格：
          x = block.linear(x) + projection(residual)  ← 残差在激活前相加
          x = block.activation(x)                      ← 激活作用于合并结果
          x = block.dropout(x)                         ← Dropout在激活后
          residual = x                                  ← 保存为下一层残差

        参数：
          x: (batch_size, 132) 输入向量

        返回：
          (batch_size, 133) 输出向量
        """
        residual = None

        for i, block in enumerate(self.fc_blocks):
            x = block['linear'](x)

            if self.has_residual[i] and residual is not None:
                x = x + self.residual_projections[i](residual)

            x = block['activation'](x)
            x = block['dropout'](x)

            residual = x

        head_pred = self.head_output(x)
        flow_pred = self.flow_output(x)
        self._last_head_pred = head_pred
        self._last_flow_pred = flow_pred
        return torch.cat([head_pred, flow_pred], dim=1)

    def get_heads_and_flows(self, output):
        """
        从输出向量中分离节点水头和管段流量
        ──────────────────────────────────────────────────────
        优先使用forward()中缓存的双头输出，避免重复切片；
        若缓存不可用则回退到从合并输出中切片（兼容旧调用方式）

        参数：
          output: (batch_size, 133) 模型输出

        返回：
          node_heads: (batch_size, 65) 节点总水头
          link_flows: (batch_size, 68) 管段流量
        """
        if hasattr(self, '_last_head_pred') and self._last_head_pred is not None:
            return self._last_head_pred, self._last_flow_pred
        num_total_nodes = self.config['pinn'].get('num_total_nodes', 65)
        node_heads = output[:, :num_total_nodes]
        link_flows = output[:, num_total_nodes:]
        return node_heads, link_flows

    def freeze_layers(self, num_layers_to_freeze):
        """
        冻结前N层全连接层（迁移学习微调用）
        ──────────────────────────────────────────────────────
        微调阶段冻结前3层全连接层，
        仅解冻后3层全连接层进行训练，避免小样本场景下的过拟合

        同时冻结对应的残差投影层，防止通过残差路径绕过冻结

        参数：
          num_layers_to_freeze: 需要冻结的全连接层数量
          例：num_layers_to_freeze=3 → 冻结输入层+隐藏层1+隐藏层2
        """
        for i in range(len(self.fc_blocks)):
            if i < num_layers_to_freeze:
                # 冻结主路径线性层
                block = self.fc_blocks[i]
                block['linear'].weight.requires_grad = False
                block['linear'].bias.requires_grad = False

                # 同时冻结对应的残差投影层
                # 残差投影层proj_i与前第i层线性层深度相关，
                # 若不冻结，等于通过残差路径间接优化已冻结层
                if self.residual_projections[i] is not None:
                    self.residual_projections[i].weight.requires_grad = False
                    self.residual_projections[i].bias.requires_grad = False

    def unfreeze_all(self):
        """解冻所有层，恢复全部参数可训练"""
        for param in self.parameters():
            param.requires_grad = True

    def get_pretrain_param_groups(self):
        """拆分骨干 / 水头头 / 流量头，用于分层学习率（不冻结水头）"""
        backbone = []
        for i, block in enumerate(self.fc_blocks):
            backbone.extend(block['linear'].parameters())
            if self.residual_projections[i] is not None:
                backbone.extend(self.residual_projections[i].parameters())
        return backbone, list(self.head_output.parameters()), list(self.flow_output.parameters())
