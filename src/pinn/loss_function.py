import torch
import torch.nn as nn
import numpy as np
from src.config_loader import get_config
from src.pinn.pinn_model import build_hanoi_topology
from src.simulation.simulator import compute_pdd_demand_scalar


class PINNLossFunction(nn.Module):
    """
    PINN全约束复合损失函数
    ══════════════════════════════════════════════════════════════════════════
    构建包含数据损失、物理残差损失、边界条件损失的复合损失函数，
    所有物理残差方程严格匹配WNTR官方水力公式。

    总损失函数公式
      L_total = λ_data × L_data + λ_pde × L_pde + λ_bc × L_bc

    各损失项详细定义

      数据损失项 L_data：
        预训练阶段（覆盖全节点水头、全管段流量）：
          L_data = (1/N) × Σ_{n=1}^{N} [
              (1/65) × Σ_{m=1}^{65} (H_{m,pred}^n - H_{m,sim}^n)²
            + (1/68) × Σ_{k=1}^{68} (Q_{k,pred}^n - Q_{k,sim}^n)²
          ]
        微调阶段（仅6个监测节点水头MSE）：
          L_data = (1/6) × Σ_{m=1}^{6} (H_{mon,m,pred} - H_{mon,m,sim})²

      物理残差损失项 L_pde（5个子项加权组成）：
        L_pde = 0.3×L_mass + 0.3×L_energy + 0.1×L_pump + 0.1×L_valve + 0.2×L_leak

        i.  L_mass  ：节点质量守恒残差（严格匹配WNTR官方质量平衡方程）
        ii. L_energy：管段能量守恒残差（严格匹配Hazen-Williams公式）
        iii.L_pump  ：水泵特性残差（本次无水泵，固定为0，预留扩展）
        iv. L_valve ：阀门特性残差（本次无阀门，固定为0，预留扩展）
        v.  L_leak  ：泄漏流量残差（严格匹配WNTR官方Crowl-Louvar公式）

      边界条件损失项 L_bc：
        L_bc = (1/N) × Σ_{n=1}^{N} |H_{res,pred}^n - H_{res,set}^n|²

    损失权重固定设置
      预训练阶段：λ_data=0.5, λ_pde=0.3, λ_bc=0.15
      微调阶段：λ_data=0.7, λ_pde=0.2, λ_bc=0.1

    【输入132维布局】
      [0:31]   31个原生用户节点额定需水量(m³/s)
      [31:96]  65个节点泄漏孔口面积(m²)
      [96:130] 34条管段泄漏相对位置k
      [130]    1个水库水头(m)
      [131]    1个全局时间步/稳态标识

    【输出133维布局】
      [0:65]   65个节点总水头(m)，不含水库
      [65:133] 68条管段流量(m³/s)
    ══════════════════════════════════════════════════════════════════════════
    """

    INPUT_DEMAND_END = 31
    INPUT_LEAK_AREA_END = 96
    INPUT_K_START = 96
    INPUT_K_END = 130
    INPUT_RESERVOIR_IDX = 130
    INPUT_TIMESTEP_IDX = 131

    def __init__(self, config=None, mode='pretrain'):
        """
        初始化PINN损失函数
        ──────────────────────────────────────────────────────
        参数：
          config: 配置字典，None则从config.yaml加载
          mode: 训练模式，'pretrain'(预训练)或'finetune'(微调)
        """
        super(PINNLossFunction, self).__init__()
        self.config = config or get_config()
        self.net_config = self.config['network']
        self.pinn_config = self.config['pinn']

        # ── 物理常数 ──
        self.G = 9.81   # 重力加速度(m/s²)
        self.Cd = 0.75  # 泄漏排放系数（WNTR官方默认值，假设湍流）

        # ── 管网维度参数（从配置文件读取，避免硬编码）──
        self.num_original_nodes = self.pinn_config.get('num_original_nodes', 31)
        self.num_leak_nodes = self.pinn_config.get('num_leak_nodes', 34)
        self.num_total_nodes = self.pinn_config.get('num_total_nodes', 65)
        self.num_pipes = self.pinn_config.get('num_pipes', 68)
        self.num_original_pipes = self.pinn_config.get('num_original_pipes', 34)

        # ── PDD模式参数（严格匹配WNTR官方定义）──
        # required_pressure=30m, minimum_pressure=5m, pressure_exponent=0.5
        self.required_pressure = self.net_config['required_pressure']
        self.minimum_pressure = self.net_config['minimum_pressure']
        self.pressure_exponent = self.net_config['pressure_exponent']

        # ── 监测节点索引（微调阶段仅使用6个监测节点）──
        # 监测节点名称：'2','5','10','15','20','30'
        # 对应PINN输出索引：0,3,8,13,18,28（节点名-2）
        monitor_node_names = self.net_config.get('monitor_nodes',
                                                 ['2', '5', '10', '15', '20', '30'])
        self.monitor_node_indices = [int(name) - 2 for name in monitor_node_names]
        self.num_monitor_nodes = len(self.monitor_node_indices)

        # ── 【3.2 技术要求2】物理残差子项权重 ──
        # L_pde = 0.3×L_mass + 0.3×L_energy + 0.1×L_pump + 0.1×L_valve + 0.2×L_leak
        self.w_mass = 0.3
        self.w_energy = 0.3
        self.w_pump = 0.1
        self.w_valve = 0.1
        self.w_leak = 0.2

        # ── 【3.2 技术要求3】训练模式与损失权重 ──
        self.mode = mode
        self._update_weights()

        # ── 初始化管网拓扑信息为注册缓冲区 ──
        self._topology_initialized = False
        self.set_network_topology(build_hanoi_topology())

        # ── PDD公式一致性验证（确保与simulator.py的标量版本公式一致）──
        self._verify_pdd_formula_consistency()

        self._norm_params_set = False
        self._train_epoch = 0
        self._validation_mode = False
        self._alpha_flow_scale = 1.0
        self._head_guard_weight = 0.0
        self._head_teacher = None
        self._lambda_pde_scale = 1.0
        self._lambda_bc_scale = 1.0

    def set_train_epoch(self, epoch):
        """供 Trainer 传入当前 epoch，用于物理流量损失 warmup（仅训练步）"""
        self._train_epoch = int(epoch)

    def set_validation_mode(self, enabled: bool):
        """验证/早停时使用完整物理流量权重，避免 warmup 使 val_loss 随 epoch 虚高"""
        self._validation_mode = bool(enabled)

    def set_flow_boost(self, enabled: bool, alpha_flow_scale: float = 1.0, head_guard_weight: float = 0.0):
        self._flow_boost_active = bool(enabled)
        self._alpha_flow_scale = float(alpha_flow_scale)
        self._head_guard_weight = float(head_guard_weight) if enabled else 0.0

    def set_head_teacher(self, teacher_model):
        self._head_teacher = teacher_model

    def set_loss_weight_scales(self, lambda_pde_scale=1.0, lambda_bc_scale=1.0):
        self._lambda_pde_scale = float(lambda_pde_scale)
        self._lambda_bc_scale = float(lambda_bc_scale)

    def _compute_head_guard_loss(self, predictions, inputs):
        if self._head_teacher is None or self._head_guard_weight <= 0:
            return torch.tensor(0.0, device=predictions.device)
        was_training = self._head_teacher.training
        self._head_teacher.eval()
        with torch.no_grad():
            teacher_heads = self._head_teacher(inputs)[:, :self.num_total_nodes]
        if was_training:
            self._head_teacher.train()
        pred_heads = predictions[:, :self.num_total_nodes]
        return torch.mean((pred_heads - teacher_heads) ** 2)

    def _physical_flow_loss_weight(self):
        """训练：warmup 逐步加大；验证：固定用完整权重，保证 val_loss 可跨 epoch 比较"""
        w = float(self.pinn_config.get('physical_flow_weight', 1.0))
        if getattr(self, '_validation_mode', False):
            return w
        warmup = int(self.pinn_config.get('physical_flow_warmup_epochs', 0))
        if warmup <= 0:
            return w
        return w * min(1.0, self._train_epoch / warmup)

    def set_network_topology(self, topology_dict):
        """
        设置管网拓扑信息为注册缓冲区
        注册缓冲区会随模型自动移动到GPU/CPU，不需要手动管理设备

        参数：
          topology_dict: build_hanoi_topology()返回的拓扑字典
        """
        self.register_buffer('incidence_matrix',
                             torch.tensor(topology_dict['incidence_matrix'], dtype=torch.float32))
        self.register_buffer('pipe_start_node_idx',
                             torch.tensor(topology_dict['pipe_start_node_idx'], dtype=torch.long))
        self.register_buffer('pipe_end_node_idx',
                             torch.tensor(topology_dict['pipe_end_node_idx'], dtype=torch.long))
        self.register_buffer('pipe_hw_coeff',
                             torch.tensor(topology_dict['pipe_hw_coeff'], dtype=torch.float32))
        self.register_buffer('original_pipe_lengths',
                             torch.tensor(topology_dict['original_pipe_lengths'], dtype=torch.float32))
        self.register_buffer('pipe_to_original_map',
                             torch.tensor(topology_dict['pipe_to_original_map'], dtype=torch.long))

        # 预计算水库节点掩码
        self.register_buffer('start_is_reservoir',
                             (self.pipe_start_node_idx == -1))
        self.register_buffer('end_is_reservoir',
                             (self.pipe_end_node_idx == -1))

        # 安全索引（将-1替换为0，用于gather操作，后续用where替换为水库水头）
        self.register_buffer('start_idx_safe',
                             self.pipe_start_node_idx.clone())
        self.register_buffer('end_idx_safe',
                             self.pipe_end_node_idx.clone())
        self.start_idx_safe[self.start_is_reservoir] = 0
        self.end_idx_safe[self.end_is_reservoir] = 0

        # 【问题8修复】显式验证节点索引映射一致性
        # 确保拓扑中前31个节点为原生用户节点、后34个为候选泄漏节点
        # 与PINN输出[0:65]和preprocessor输出顺序一致
        node_names = topology_dict.get('node_names', [])
        if len(node_names) == self.num_total_nodes:
            for i in range(self.num_original_nodes):
                assert node_names[i] == str(i + 2), \
                    f'节点索引映射不一致: 索引{i} 实际={node_names[i]} 期望={str(i+2)}，' \
                    f'loss_function中node_heads[:, :31]取原生节点的假设将失效'
            for i in range(self.num_leak_nodes):
                leak_idx = self.num_original_nodes + i
                assert node_names[leak_idx] == f'Leak_{i+1}', \
                    f'节点索引映射不一致: 索引{leak_idx} 实际={node_names[leak_idx]} 期望=Leak_{i+1}，' \
                    f'loss_function中node_heads[:, 31:65]取候选泄漏节点的假设将失效'

        self._topology_initialized = True

    def set_norm_params(self, output_min, output_max, input_min, input_max):
        output_min_t = torch.tensor(np.asarray(output_min).flatten(), dtype=torch.float32)
        output_max_t = torch.tensor(np.asarray(output_max).flatten(), dtype=torch.float32)
        input_min_t = torch.tensor(np.asarray(input_min).flatten(), dtype=torch.float32)
        input_max_t = torch.tensor(np.asarray(input_max).flatten(), dtype=torch.float32)

        self.register_buffer('_output_min', output_min_t)
        self.register_buffer('_output_max', output_max_t)
        self.register_buffer('_input_min', input_min_t)
        self.register_buffer('_input_max', input_max_t)

        head_scale = torch.mean(torch.clamp(output_max_t[:65] - output_min_t[:65], min=1.0))
        flow_scale = torch.mean(torch.clamp(output_max_t[65:] - output_min_t[65:], min=1e-6))
        demand_scale = torch.mean(torch.clamp(input_max_t[:31] - input_min_t[:31], min=1e-6))

        self.register_buffer('head_scale', head_scale)
        self.register_buffer('flow_scale', flow_scale)
        self.register_buffer('demand_scale', demand_scale)

        self._norm_params_set = True

    def _denorm_predictions(self, predictions):
        # 确保归一化参数与 predictions 在同一设备上
        output_max = self._output_max.to(predictions.device)
        output_min = self._output_min.to(predictions.device)
        return predictions * (output_max - output_min) + output_min

    def _denorm_inputs(self, inputs):
        input_max = self._input_max.to(inputs.device)
        input_min = self._input_min.to(inputs.device)
        denormed = inputs * (input_max - input_min) + input_min
        k_normalized = inputs[:, self.INPUT_K_START:self.INPUT_K_END]
        k_denormed = denormed[:, self.INPUT_K_START:self.INPUT_K_END]
        k_denormed_fixed = torch.where(
            k_normalized < 1e-6,
            torch.zeros_like(k_denormed),
            k_denormed
        )
        denormed = torch.cat([
            denormed[:, :self.INPUT_K_START],
            k_denormed_fixed,
            denormed[:, self.INPUT_K_END:]
        ], dim=1)
        return denormed

    def _verify_pdd_formula_consistency(self):
        """
        验证PyTorch向量化PDD公式与simulator.py标量版本的一致性
        在初始化时自动执行，确保两处PDD公式定义完全一致
        """
        test_pressures = [3.0, 10.0, 20.0, 30.0, 50.0]
        test_base_demand = 0.01
        for p in test_pressures:
            scalar_result = compute_pdd_demand_scalar(
                p, test_base_demand,
                self.required_pressure, self.minimum_pressure, self.pressure_exponent
            )
            tensor_p = torch.tensor([[p]])
            tensor_d = torch.tensor([[test_base_demand]])
            vector_result = self._compute_pdd_demands(tensor_p, tensor_d)[0, 0].item()
            assert abs(scalar_result - vector_result) < 1e-8, \
                f'PDD公式不一致: pressure={p}, scalar={scalar_result}, vector={vector_result}'

    def _update_weights(self):
        """
        根据训练模式更新损失权重
        预训练阶段：λ_data=0.5, λ_pde=0.3, λ_bc=0.15
        微调阶段：λ_data=0.7, λ_pde=0.2, λ_bc=0.1
        """
        train_config = self.config['training']
        if self.mode == 'pretrain':
            self.lambda_data = train_config['pretrain']['lambda_data']
            self.lambda_pde = train_config['pretrain']['lambda_pde']
            self.lambda_bc = train_config['pretrain']['lambda_bc']
        else:
            self.lambda_data = train_config['finetune']['lambda_data']
            self.lambda_pde = train_config['finetune']['lambda_pde']
            self.lambda_bc = train_config['finetune']['lambda_bc']

    def set_mode(self, mode):
        """切换训练模式并更新损失权重"""
        self.mode = mode
        self._update_weights()

    def forward(self, predictions, targets, inputs, network_info=None):
        """
        计算复合损失函数
        ──────────────────────────────────────────────────────
        总损失函数
          L_total = λ_data × L_data + λ_pde × L_pde + λ_bc × L_bc

        参数：
          predictions: (B, 133) 模型预测输出
          targets: (B, 133)或(B, 6) 目标值
          inputs: (B, 132) 输入向量
          network_info: 保留接口兼容性

        返回：
          total_loss: 标量损失值
          metrics: 各损失分量的字典
        """
        L_data = self._compute_data_loss(predictions, targets, inputs)
        if self.mode == 'pretrain' and self._head_guard_weight > 0:
            L_data = L_data + self._head_guard_weight * self._compute_head_guard_loss(predictions, inputs)

        if inputs is not None:
            if self._norm_params_set:
                pred_denorm = self._denorm_predictions(predictions)
                inputs_denorm = self._denorm_inputs(inputs)
            else:
                pred_denorm = predictions
                inputs_denorm = inputs

            L_pde, pde_metrics = self._compute_physics_loss(pred_denorm, inputs_denorm)
            L_bc = self._compute_bc_loss(pred_denorm, inputs_denorm)
        else:
            L_pde = torch.tensor(0.0, device=predictions.device)
            L_bc = torch.tensor(0.0, device=predictions.device)
            pde_metrics = {'mass': 0.0, 'energy': 0.0, 'pump': 0.0, 'valve': 0.0, 'leak': 0.0}

        total_loss = (self.lambda_data * L_data +
                      self.lambda_pde * self._lambda_pde_scale * L_pde +
                      self.lambda_bc * self._lambda_bc_scale * L_bc)

        return total_loss, {
            'total': total_loss.item(),
            'data': L_data.item(),
            'physics': L_pde.item(),
            'bc': L_bc.item(),
            'mass': pde_metrics['mass'],
            'energy': pde_metrics['energy'],
            'pump': pde_metrics['pump'],
            'valve': pde_metrics['valve'],
            'leak': pde_metrics['leak'],
        }

    def _flow_element_loss(self, pred_flows, target_flows, is_fault_sample=None):
        """流量逐元素损失：正常样本 Huber；故障样本可选纯 MSE 避免梯度饱和。"""
        err = pred_flows - target_flows
        sq = err ** 2
        if not self.pinn_config.get('use_huber_flow_loss', False):
            return sq
        delta = float(self.pinn_config.get('huber_flow_delta', 0.05))
        abs_err = torch.abs(err)
        huber = torch.where(
            abs_err <= delta,
            0.5 * sq,
            delta * (abs_err - 0.5 * delta),
        )
        if is_fault_sample is not None and self.pinn_config.get('use_mse_flow_for_fault', True):
            fault = is_fault_sample.unsqueeze(1).float()
            return fault * sq + (1.0 - fault) * huber
        return huber

    def _compute_data_loss(self, predictions, targets, inputs=None):
        """
        数据损失项 L_data
        ══════════════════════════════════════════════════════════════
        预训练阶段（覆盖全节点水头、全管段流量）：
          L_data = α_head × (1/65) × Σ_{m=1}^{65} (H_{m,pred}^n - H_{m,sim}^n)²
                 + α_flow × (1/68) × Σ_{k=1}^{68} (Q_{k,pred}^n - Q_{k,sim}^n)²

        【流量损失量级补偿】
          归一化后水头和流量均映射到[0,1]，但流量值的归一化方差远小于水头。
          原因：Hanoi管网中水头范围约30~100m（归一化后覆盖0~1），
          流量范围约0.001~0.05 m³/s（归一化后也覆盖0~1），
          但MSE对两者等权计算时，水头误差的梯度信号远强于流量，
          导致模型优先拟合水头而忽略流量。

          解决方案：引入α_head和α_flow权重系数，补偿量级差异。
          默认α_head=1.0, α_flow=50.0（流量损失放大50倍）。
          可通过config.yaml中pinn.alpha_head和pinn.alpha_flow调整。

          α_flow=50的理论依据：
          - 归一化后流量MSE约为水头MSE的1/50~1/100
          - 放大50倍使流量梯度与水头梯度量级相当
          - 确保流量损失获得足够的反向传播信号

        微调阶段（仅6个监测节点水头MSE）：
          L_data = (1/6) × Σ_{m=1}^{6} (H_{mon,m,pred} - H_{mon,m,sim})²
        ══════════════════════════════════════════════════════════════
        """
        if self.mode == 'pretrain':
            pred_heads = predictions[:, :self.num_total_nodes]
            pred_flows = predictions[:, self.num_total_nodes:]
            target_heads = targets[:, :self.num_total_nodes]
            target_flows = targets[:, self.num_total_nodes:]

            alpha_head = self.pinn_config.get('alpha_head', 1.0)
            alpha_flow = self.pinn_config.get('alpha_flow', 1.0) * getattr(self, '_alpha_flow_scale', 1.0)
            is_fault_sample = None

            if inputs is not None and inputs.shape[1] >= 96:
                leak_areas_input = inputs[:, 31:96]
                has_leak = (leak_areas_input > 0).float()
                is_fault_sample = (has_leak > 0).any(dim=1)
                w_node_fault = float(self.pinn_config.get('fault_node_weight', 1.0))
                w_pipe_fault = float(self.pinn_config.get('fault_pipe_weight', 0.8))
                w_non_leak = float(self.pinn_config.get('fault_pipe_non_leak_weight', 0.25))
                node_weight = 1.0 + w_node_fault * has_leak
                pipe_leak_adjacency = torch.matmul(has_leak, self.incidence_matrix.abs()) > 0
                fault_flag = is_fault_sample.float().unsqueeze(1)
                pipe_weight = (
                    1.0
                    + w_pipe_fault * pipe_leak_adjacency.float()
                    + fault_flag * (1.0 - pipe_leak_adjacency.float()) * (w_non_leak - 1.0)
                )
                flow_sq = self._flow_element_loss(pred_flows, target_flows, is_fault_sample)
                weighted_head_mse = torch.mean(node_weight * (pred_heads - target_heads) ** 2, dim=1)
                weighted_flow_mse = torch.mean(pipe_weight * flow_sq, dim=1)
                L_data = torch.mean(alpha_head * weighted_head_mse + alpha_flow * weighted_flow_mse)
            else:
                head_mse = torch.mean((pred_heads - target_heads) ** 2, dim=1)
                flow_mse = torch.mean(self._flow_element_loss(pred_flows, target_flows), dim=1)
                L_data = torch.mean(alpha_head * head_mse + alpha_flow * flow_mse)

            # 物理空间流量损失：按 L/s 相对验收阈值 0.2 L/s 计损（无量纲，≈1 表示达到目标 RMSE）
            if (self._norm_params_set
                    and self.pinn_config.get('use_physical_flow_loss', False)):
                pred_phys = self._denorm_predictions(predictions)
                o_min = self._output_min.to(predictions.device)
                o_max = self._output_max.to(predictions.device)
                targ_phys = targets * (o_max - o_min) + o_min
                pred_flow_phys = pred_phys[:, self.num_total_nodes:]
                targ_flow_phys = targ_phys[:, self.num_total_nodes:]
                flow_err_ls = (pred_flow_phys - targ_flow_phys) * 1000.0
                target_rmse_ls = float(
                    self.config.get('training', {}).get('pretrain', {}).get(
                        'flow_rmse_target_Ls', 0.2))
                target_rmse_ls = max(target_rmse_ls, 1e-6)
                # 相对误差 ratio=err/0.2；若用 ratio²，5 L/s 时 ratio=25 → ratio²=625，
                # 再 ×weight(40) 会使 L_data≈25000、val_loss≈1.5万（与日志 18828 一致）
                ratio = flow_err_ls / target_rmse_ls
                per_sample_phys = torch.mean(torch.log1p(ratio * ratio), dim=1)
                if inputs is not None and inputs.shape[1] >= 96:
                    is_fault_sample = (inputs[:, 31:96] > 0).any(dim=1).float()
                    fscale = float(self.pinn_config.get('fault_physical_flow_scale', 0.15))
                    sample_w = 1.0 - is_fault_sample * (1.0 - fscale)
                    flow_phys_loss = torch.mean(sample_w * per_sample_phys)
                else:
                    flow_phys_loss = torch.mean(per_sample_phys)
                L_data = L_data + self._physical_flow_loss_weight() * flow_phys_loss

            if (self._norm_params_set
                    and self.pinn_config.get('use_flow_log_physical_loss', False)):
                pred_phys = self._denorm_predictions(predictions)
                o_min = self._output_min.to(predictions.device)
                o_max = self._output_max.to(predictions.device)
                targ_phys = targets * (o_max - o_min) + o_min
                err_ls = (pred_phys[:, self.num_total_nodes:] - targ_phys[:, self.num_total_nodes:]) * 1000.0
                scale_ls = max(float(self.pinn_config.get('flow_log_scale_Ls', 2.0)), 1e-6)
                per_sample = torch.mean(torch.log1p((err_ls / scale_ls) ** 2), dim=1)
                if is_fault_sample is not None:
                    fscale = float(self.pinn_config.get('fault_log_physical_scale', 0.6))
                    sample_w = 1.0 - is_fault_sample.float() * (1.0 - fscale)
                    log_phys = torch.mean(sample_w * per_sample)
                else:
                    log_phys = torch.mean(per_sample)
                w_log = float(self.pinn_config.get('flow_log_physical_weight', 0.12))
                L_data = L_data + w_log * log_phys

            return L_data
        else:
            pred_heads = predictions[:, :self.num_total_nodes]
            monitor_pred = pred_heads[:, self.monitor_node_indices]

            if targets.shape[1] == self.num_monitor_nodes:
                monitor_target = targets
            else:
                monitor_target = targets[:, self.monitor_node_indices]

            L_data = torch.mean((monitor_pred - monitor_target) ** 2)
            return L_data

    def _compute_physics_loss(self, predictions, inputs):
        """
        物理残差损失项 L_pde
        ══════════════════════════════════════════════════════════════
        L_pde = 0.3×L_mass + 0.3×L_energy + 0.1×L_pump + 0.1×L_valve + 0.2×L_leak

        所有物理方程严格匹配WNTR官方水力公式：
        - L_mass  ：节点质量守恒（含PDD需水量+泄漏流量耦合）
        - L_energy：管段能量守恒（Hazen-Williams公式）
        - L_pump  ：水泵特性残差（本次无水泵，固定为0，预留扩展）
        - L_valve ：阀门特性残差（本次无阀门，固定为0，预留扩展）
        - L_leak  ：泄漏流量残差（Crowl-Louvar公式）
        ══════════════════════════════════════════════════════════════
        """
        L_mass = self._compute_mass_conservation_residual(predictions, inputs)
        L_energy = self._compute_energy_conservation_residual(predictions, inputs)
        L_pump = self._compute_pump_residual(predictions, inputs)
        L_valve = self._compute_valve_residual(predictions, inputs)
        L_leak = self._compute_leak_flow_residual(predictions, inputs)

        if self._norm_params_set:
            # 确保缩放系数在正确的设备上（与 predictions 一致）
            flow_scale = self.flow_scale.to(predictions.device)
            head_scale = self.head_scale.to(predictions.device)
            L_mass = L_mass / (flow_scale ** 2)
            L_energy = L_energy / (head_scale ** 2)
            L_leak = L_leak / (flow_scale ** 2)

        L_pde = (self.w_mass * L_mass +
                 self.w_energy * L_energy +
                 self.w_pump * L_pump +
                 self.w_valve * L_valve +
                 self.w_leak * L_leak)

        pde_metrics = {
            'mass': L_mass.item(),
            'energy': L_energy.item(),
            'pump': L_pump.item(),
            'valve': L_valve.item(),
            'leak': L_leak.item(),
        }

        return L_pde, pde_metrics

    def _compute_pdd_demands(self, node_pressures, base_demands):
        """
        计算PDD实际需水量（PyTorch向量化实现，用于PINN自动微分）
        ══════════════════════════════════════════════════════════════
        【WNTR官方PDD三段式公式】
        公式定义与 simulator.compute_pdd_demand_scalar() 完全一致，
        本方法为PyTorch向量化版本，支持批量计算与自动微分。

          d = 0                                    当 p ≤ P0
          d = Df × ((p-P0)/(Pf-P0))^(1/e)         当 P0 < p < Pf
          d = Df                                    当 p ≥ Pf

        式中：
          d：节点实际需水量(m³/s)
          Df：节点额定需水量(m³/s)
          p：节点自由水压(m)，Hanoi管网高程0m故p=head
          P0=5m：最低压力阈值
          Pf=30m：额定服务压力
          e=0.5：压力指数，故1/e=2.0

        指数为1/e=2.0，不是e=0.5
        ══════════════════════════════════════════════════════════════

        参数：
          node_pressures: (B, 31) 原生节点压力
          base_demands: (B, 31) 原生节点额定需水量

        返回：
          demands_pdd: (B, 65) 全节点PDD实际需水量（候选泄漏节点永久为0）
        """
        B = node_pressures.shape[0]
        Pf = self.required_pressure
        P0 = self.minimum_pressure
        e = self.pressure_exponent

        # clamp确保(p-P0)/(Pf-P0)在[0,1]范围内，避免负数幂运算产生NaN
        pressure_ratio = torch.clamp(
            (node_pressures - P0) / (Pf - P0), min=0.0, max=1.0
        )

        # 【关键】PDD公式指数为1/e，不是e
        # 当e=0.5时，1/e=2.0，即压力-需水量关系为二次方
        pdd_factor = pressure_ratio ** (1.0 / e)

        # 三段式PDD需水量：
        # p ≤ P0 → ratio=0 → factor=0 → d=0
        # p ≥ Pf → ratio=1 → factor=1 → d=Df
        # P0 < p < Pf → d = Df × ((p-P0)/(Pf-P0))^(1/e)
        d_pdd = base_demands * pdd_factor  # (B, 31)

        # 构建全节点需水量：原生节点用PDD计算值，候选泄漏节点永久为0
        demands_pdd = torch.zeros(B, self.num_total_nodes, device=node_pressures.device)
        demands_pdd[:, :self.num_original_nodes] = d_pdd

        return demands_pdd

    def _compute_leak_flows_from_prediction(self, node_pressures, leak_areas):
        """
        根据PINN预测的节点水头计算泄漏流量
        ══════════════════════════════════════════════════════════════
        【WNTR官方泄漏公式】（Crowl and Louvar）
          d_leak = Cd × A × sqrt(2 × g × h)

        式中：
          d_leak：泄漏流量(m³/s)
          Cd = 0.75：排放系数（WNTR官方默认值，假设湍流）
          A：泄漏孔口面积(m²)
          g = 9.81 m/s²：重力加速度
          h：节点表压水头(m) = head - elevation
          Hanoi管网所有节点高程为0m，故h = head
        ══════════════════════════════════════════════════════════════

        参数：
          node_pressures: (B, 65) 节点压力（=节点水头，高程0m）
          leak_areas: (B, 65) 节点泄漏孔口面积

        返回：
          leak_flows: (B, 65) 节点泄漏流量
        """
        # clamp确保压力非负，避免对负数开方
        p = torch.clamp(node_pressures, min=0.0)
        # 泄漏流量：d_leak = 0.75 × A × sqrt(2 × g × p)
        # 加1e-10防止梯度爆炸（当p≈0时sqrt梯度趋近无穷）
        leak_flows = self.Cd * leak_areas * torch.sqrt(2.0 * self.G * p + 1e-10)
        return leak_flows

    def _compute_mass_conservation_residual(self, predictions, inputs):
        """
        节点质量守恒残差 L_mass
        ══════════════════════════════════════════════════════════════
        严格匹配WNTR官方质量平衡方程，包含泄漏流量耦合
          L_mass = (1/65) × Σ_{m=1}^{65} | Σ_{j∈Γm} Q_{mj,pred} - (D_{act,m,pred} + d_{leak,m,pred}) |²

        式中：
          Γm：节点m连接的管段集合
          Q_mj,pred：管段流入节点m的流量(m³/s，流入为正，流出为负)
          D_act,m,pred：节点用户实际需水量(m³/s)
            - 原生31个节点由PDD三段式公式计算
            - 34个候选泄漏节点永久为0
          d_leak,m,pred：节点泄漏流量(m³/s)

        【关联矩阵实现】
          净流入 = q @ A^T，其中A为(65,68)关联矩阵
          A[m,j]=+1：管段j终止于节点m（流量流入）
          A[m,j]=-1：管段j起始于节点m（流量流出）

        【代码等价实现】
          torch.mean(residual**2) 
            = (1/(B×65)) × Σ_n Σ_m residual²
            等价于 (1/65)×Σ_m|residual|² 再对批次取均值
        ══════════════════════════════════════════════════════════════
        """
        node_heads = predictions[:, :self.num_total_nodes]   # (B, 65)
        link_flows = predictions[:, self.num_total_nodes:]   # (B, 68)

        # ── 步骤1：计算每个节点的净流入流量 ──
        # 使用关联矩阵：net_inflow = q @ A^T
        net_inflow = torch.matmul(link_flows, self.incidence_matrix.T)  # (B, 65)

        # ── 步骤2：计算PDD实际需水量 ──
        base_demands = inputs[:, :self.num_original_nodes]  # (B, 31)
        node_pressures_original = node_heads[:, :self.num_original_nodes]  # (B, 31)
        demands_pdd = self._compute_pdd_demands(node_pressures_original, base_demands)  # (B, 65)

        # ── 步骤3：计算泄漏流量 ──
        leak_areas = inputs[:, self.num_original_nodes:
                              self.num_original_nodes + self.num_total_nodes]  # (B, 65)
        leak_flows = self._compute_leak_flows_from_prediction(node_heads, leak_areas)  # (B, 65)

        # ── 步骤4：计算质量守恒残差 ──
        # 残差 = 净流入 - 实际需水量 - 泄漏流量 = 0
        residual = net_inflow - demands_pdd - leak_flows  # (B, 65)

        # (1/65) × Σ_{m=1}^{65} |residual_m|²，等价于torch.mean
        L_mass = torch.mean(residual ** 2)
        return L_mass

    @staticmethod
    def _compute_hw_friction_head_loss(resistance_R, link_flows):
        """
        Hazen-Williams 沿程水头损失（恒为正值，与流量方向无关）
          hf = R × |q|^1.852
        R：阻力系数；|q|：流量绝对值，保证沿程水头损耗非负。
        """
        return resistance_R * (torch.abs(link_flows) + 1e-10) ** 1.852

    @staticmethod
    def _compute_directed_energy_residual(head_start, head_end, hw_loss, link_flows):
        """
        有向能量守恒残差：上游水头 − 下游水头 = hf（hf 已恒正，不再用 q×|q|^0.852）
          q ≥ 0：流向 start→end  →  H_start − H_end = hf
          q < 0：流向 end→start  →  H_end − H_start = hf
        """
        q_forward = link_flows >= 0
        return torch.where(
            q_forward,
            head_start - head_end - hw_loss,
            head_end - head_start - hw_loss,
        )

    @staticmethod
    def _infer_reservoir_head_from_pipe(head_neighbor, hw_loss, link_flows, pipe_start_is_reservoir):
        """
        由邻接节点水头与 hf 反推水库水头（hf = R|q|^1.852 恒正）
          起始端为水库：q≥0 时 H_res=H_end+hf；q<0 时 H_res=H_end−hf
          终止端为水库：q≥0 时 H_res=H_start−hf；q<0 时 H_res=H_start+hf
        """
        q_forward = link_flows >= 0
        if pipe_start_is_reservoir:
            return torch.where(q_forward, head_neighbor + hw_loss, head_neighbor - hw_loss)
        return torch.where(q_forward, head_neighbor - hw_loss, head_neighbor + hw_loss)

    def _compute_energy_conservation_residual(self, predictions, inputs):
        """
        管段能量守恒残差 L_energy
        ══════════════════════════════════════════════════════════════
        严格匹配官方 Hazen-Williams 公式，适配动态管长参数
          hf = R × |Q|^1.852   （沿程水头损失恒为正）
          L_energy = (1/68) × Σ_k | ΔH_upstream,downstream − hf |²

        流向判定（hf 中不含 q 的符号）：
          Q ≥ 0：ΔH = H_start − H_end
          Q < 0：ΔH = H_end − H_start

        式中 R = 10.667 × C^(-1.852) × D^(-4.871) × L_k,pred

        【水库边界处理】
          若管段起始/终止节点为水库（索引=-1），则使用输入中的水库水头

        【管段长度动态计算】
          左段长度 L_left = k × L_original
          右段长度 L_right = (1-k) × L_original
          k值从输入[96:130]获取

        【代码等价实现】
          torch.mean(residual**2)
            = (1/(B×68)) × Σ_n Σ_k residual²
            等价于 (1/68)×Σ_k|residual|² 再对批次取均值
        ══════════════════════════════════════════════════════════════
        """
        node_heads = predictions[:, :self.num_total_nodes]   # (B, 65)
        link_flows = predictions[:, self.num_total_nodes:]   # (B, 68)
        B = node_heads.shape[0]

        # ── 获取水库水头 ──
        reservoir_head = inputs[:, self.INPUT_RESERVOIR_IDX]  # (B,)

        # ── 获取管段两端节点水头 ──
        head_start = node_heads[:, self.start_idx_safe]  # (B, 68)
        head_end = node_heads[:, self.end_idx_safe]       # (B, 68)

        # 替换水库节点的水头为输入中的水库水头
        reservoir_expanded = reservoir_head.unsqueeze(1).expand(-1, self.num_pipes)  # (B, 68)
        head_start = torch.where(
            self.start_is_reservoir.unsqueeze(0).expand(B, -1),
            reservoir_expanded, head_start
        )
        head_end = torch.where(
            self.end_is_reservoir.unsqueeze(0).expand(B, -1),
            reservoir_expanded, head_end
        )

        # ── 从输入k值动态计算管段长度 ──
        # 正常工况k=0时，左段长度为0，物理上不合理
        # k=0的语义是"无管段泄漏，k无意义"，而非"泄漏点在管段起点"
        # 正确做法：当k<1e-6时（正常工况），将k替换为0.5，使管段均匀拆分
        # 这样左右段各占原管段一半，总水头损失与原管段一致
        k_values = inputs[:, self.INPUT_K_START:self.INPUT_K_END]  # (B, 34)
        k_safe = torch.where(k_values < 1e-6,
                             torch.tensor(0.5, device=k_values.device, dtype=k_values.dtype),
                             k_values)
        left_lengths = k_safe * self.original_pipe_lengths.unsqueeze(0)   # (B, 34)
        right_lengths = (1 - k_safe) * self.original_pipe_lengths.unsqueeze(0)  # (B, 34)
        # 交错排列为68条管段长度：[left_0, right_0, left_1, right_1, ...]
        pipe_lengths = torch.stack([left_lengths, right_lengths], dim=2).reshape(B, -1)  # (B, 68)

        # ── 计算H-W阻力系数 ──
        # R = hw_coeff × L，其中hw_coeff = 10.667 × C^(-1.852) × d^(-4.871)
        R = self.pipe_hw_coeff.unsqueeze(0) * pipe_lengths  # (B, 68)

        hw_loss = self._compute_hw_friction_head_loss(R, link_flows)  # hf = R|q|^1.852 ≥ 0

        residual = self._compute_directed_energy_residual(
            head_start, head_end, hw_loss, link_flows
        )

        # (1/68) × Σ_{k=1}^{68} |residual_k|²，等价于torch.mean
        L_energy = torch.mean(residual ** 2)
        return L_energy

    def _compute_pump_residual(self, predictions, inputs):
        """
        水泵特性残差 L_pump
        ══════════════════════════════════════════════════════════════
        本次验证的Hanoi管网无水泵，该项固定为0
        预留扩展能力：后续添加水泵时，在此实现水泵特性曲线约束
        水泵特性曲线：H_pump = a - b×Q^c（WNTR官方三点/多点定义）

        【规范写法】使用 predictions.sum() * 0.0 使零值连接到计算图，
        避免返回脱离计算图的独立零张量
        ══════════════════════════════════════════════════════════════
        """
        return predictions.sum() * 0.0

    def _compute_valve_residual(self, predictions, inputs):
        """
        阀门特性残差 L_valve
        ══════════════════════════════════════════════════════════════
        本次验证的Hanoi管网无阀门，该项固定为0
        预留扩展能力：后续添加阀门时，在此实现阀门开度-流量约束
        阀门特性：Q_valve = Cv × sign(ΔP) × sqrt(|ΔP|)（WNTR官方定义）

        【规范写法】使用 predictions.sum() * 0.0 使零值连接到计算图，
        避免返回脱离计算图的独立零张量
        ══════════════════════════════════════════════════════════════
        """
        return predictions.sum() * 0.0

    def _compute_leak_flow_residual(self, predictions, inputs):
        """
        泄漏流量残差 L_leak
        ══════════════════════════════════════════════════════════════
        严格匹配WNTR官方泄漏公式，约束泄漏流量与节点压力的物理关系
          L_leak = (1/N_leak) × Σ_{m ∈ Ω_leak} | d_{leak,m,pred} - C_d × A_m × √(2g × h_{m,pred}) |²

        式中：
          N_leak：存在泄漏的节点数量（泄漏孔口面积>0的节点）
          Ω_leak：泄漏节点集合
          Cd = 0.75：排放系数（WNTR官方默认值，假设湍流）
          A_m：节点m的泄漏孔口面积(m²)
          h_m,pred：PINN预测的节点表压水头(m)

        【物理含义】
          约束PINN模型预测的泄漏流量（隐含在质量守恒方程中）
          必须与根据预测水头通过Crowl-Louvar公式计算的泄漏流量一致
          这是独立于质量守恒的额外约束，确保泄漏流量与压力的物理关系正确
        ══════════════════════════════════════════════════════════════
        """
        node_heads = predictions[:, :self.num_total_nodes]   # (B, 65)

        # ── 步骤1：获取泄漏孔口面积 ──
        leak_areas = inputs[:, self.num_original_nodes:
                              self.num_original_nodes + self.num_total_nodes]  # (B, 65)

        # ── 步骤2：根据预测水头计算理论泄漏流量 ──
        # d_leak,theory = Cd × A × sqrt(2 × g × h)
        leak_flows_theory = self._compute_leak_flows_from_prediction(node_heads, leak_areas)  # (B, 65)

        # ── 步骤3：从质量守恒方程反推PINN隐含的泄漏流量 ──
        # 质量守恒：net_inflow - D_act - d_leak_implicit = 0
        # 因此：d_leak_implicit = net_inflow - D_act
        link_flows = predictions[:, self.num_total_nodes:]   # (B, 68)
        net_inflow = torch.matmul(link_flows, self.incidence_matrix.T)  # (B, 65)

        base_demands = inputs[:, :self.num_original_nodes]  # (B, 31)
        node_pressures_original = node_heads[:, :self.num_original_nodes]  # (B, 31)
        demands_pdd = self._compute_pdd_demands(node_pressures_original, base_demands)  # (B, 65)

        # PINN隐含的泄漏流量 = 净流入 - PDD需水量
        leak_flows_implicit = net_inflow - demands_pdd  # (B, 65)

        # ── 步骤4：计算泄漏流量残差 ──
        # 仅对有泄漏的节点（A>0）计算残差
        leak_mask = (leak_areas > 0)  # (B, 65)

        residual = leak_flows_implicit - leak_flows_theory  # (B, 65)

        # (1/N_leak) × Σ_{m ∈ Ω_leak} |residual|²
        if leak_mask.any():
            masked_residual = residual * leak_mask.float()
            num_leak_active = leak_mask.float().sum()
            L_leak = (masked_residual ** 2).sum() / num_leak_active.clamp(min=1.0)
        else:
            L_leak = predictions.sum() * 0.0

        return L_leak

    def _compute_bc_loss(self, predictions, inputs):
        """
        边界条件损失项 L_bc
        ══════════════════════════════════════════════════════════════
        强制模型输出符合水库边界约束
          L_bc = (1/N_res) × Σ_{j ∈ Ω_res} | H_{res,pred,j} - H_{res,set} |²

        式中：
          Ω_res：与水库直接相连的管段集合（Hanoi管网中仅管段1_left，
                  但代码通用处理所有水库连接管段）
          N_res：水库连接管段数量
          H_res,pred,j：通过管段j反推的PINN隐含水库水头
          H_res,set：输入中设定的水库水头（边界条件）

        【实现方式】
          水库水头不在 PINN 输出中，通过水库连接管段的能量方程反推：
            hf = R × |q|^1.852（恒正，禁止 R×q×|q|^0.852）
            按流向确定上下游后：H_upstream − H_downstream = hf
        ══════════════════════════════════════════════════════════════
        """
        node_heads = predictions[:, :self.num_total_nodes]   # (B, 65)
        link_flows = predictions[:, self.num_total_nodes:]   # (B, 68)
        reservoir_head_set = inputs[:, self.INPUT_RESERVOIR_IDX]  # (B,)
        B = node_heads.shape[0]

        # ── 步骤1：计算所有管段的动态长度（与能量守恒一致）──
        k_values = inputs[:, self.INPUT_K_START:self.INPUT_K_END]  # (B, 34)
        k_safe = torch.where(k_values < 1e-6,
                             torch.tensor(0.5, device=k_values.device, dtype=k_values.dtype),
                             k_values)
        left_lengths = k_safe * self.original_pipe_lengths.unsqueeze(0)   # (B, 34)
        right_lengths = (1 - k_safe) * self.original_pipe_lengths.unsqueeze(0)  # (B, 34)
        pipe_lengths = torch.stack([left_lengths, right_lengths], dim=2).reshape(B, -1)  # (B, 68)

        # ── 步骤2：计算所有管段的H-W阻力 R = hw_coeff × L ──
        R_all = self.pipe_hw_coeff.unsqueeze(0) * pipe_lengths  # (B, 68)

        # ── 步骤3：获取管段两端节点水头（水库节点用安全索引+替换）──
        head_start = node_heads[:, self.start_idx_safe]  # (B, 68)
        head_end = node_heads[:, self.end_idx_safe]       # (B, 68)
        reservoir_expanded = reservoir_head_set.unsqueeze(1).expand(-1, self.num_pipes)
        head_start = torch.where(
            self.start_is_reservoir.unsqueeze(0).expand(B, -1),
            reservoir_expanded, head_start
        )
        head_end = torch.where(
            self.end_is_reservoir.unsqueeze(0).expand(B, -1),
            reservoir_expanded, head_end
        )

        # ── 步骤4：反推每条水库连接管段隐含的水库水头（hf 恒正 + 流向判定）──
        hw_loss = self._compute_hw_friction_head_loss(R_all, link_flows)

        reservoir_pred_from_start = self._infer_reservoir_head_from_pipe(
            head_end, hw_loss, link_flows, pipe_start_is_reservoir=True,
        )
        reservoir_pred_from_end = self._infer_reservoir_head_from_pipe(
            head_start, hw_loss, link_flows, pipe_start_is_reservoir=False,
        )

        # ── 步骤5：收集所有水库连接管段的反推水头 ──
        start_res_mask = self.start_is_reservoir  # (68,)
        end_res_mask = self.end_is_reservoir      # (68,)

        all_reservoir_preds = []
        if start_res_mask.any():
            start_indices = start_res_mask.nonzero(as_tuple=True)[0]
            for idx in start_indices:
                all_reservoir_preds.append(reservoir_pred_from_start[:, idx])  # (B,)
        if end_res_mask.any():
            end_indices = end_res_mask.nonzero(as_tuple=True)[0]
            for idx in end_indices:
                all_reservoir_preds.append(reservoir_pred_from_end[:, idx])  # (B,)

        if not all_reservoir_preds:
            return predictions.sum() * 0.0

        # ── 步骤6：计算边界条件损失 ──
        # L_bc = (1/N_res) × Σ |H_res,pred - H_res,set|²
        total_bc = torch.tensor(0.0, device=predictions.device)
        for pred in all_reservoir_preds:
            total_bc = total_bc + torch.mean((pred - reservoir_head_set) ** 2)
        L_bc = total_bc / len(all_reservoir_preds)

        if self._norm_params_set:
            head_scale = self.head_scale.to(predictions.device)
            L_bc = L_bc / (head_scale ** 2)

        return L_bc
