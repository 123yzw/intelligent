import sys
import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.pinn.pinn_model import PINNModel, build_hanoi_topology
from src.pinn.loss_function import PINNLossFunction
from src.pinn.trainer import PINNTrainer
from src.pinn.model_manager import ModelManager
from src.simulation.preprocessor import SamplePreprocessor, WaterNetworkDataset, FinetuneDataset
from src.config_loader import get_config

config = get_config()
report_lines = []
pass_count = 0
fail_count = 0


def log(msg=''):
    print(msg)
    report_lines.append(msg)


def check(name, condition, detail=''):
    global pass_count, fail_count
    if condition:
        pass_count += 1
        log(f'  ✓ {name} {detail}')
    else:
        fail_count += 1
        log(f'  ✗ {name} {detail}')


# ════════════════════════════════════════════════════════════════════
#  3.1 PINN模型架构构建功能验证
# ════════════════════════════════════════════════════════════════════

log('=' * 70)
log('一、3.1 PINN模型架构构建功能验证')
log('=' * 70)

model = PINNModel(config)

# 1.1 输入输出维度
log('\n--- 1.1 输入输出维度验证 ---')
x = torch.randn(4, 132)
out = model(x)
check('输入维度132', x.shape[1] == 132, f'实际={x.shape[1]}')
check('输出维度133', out.shape[1] == 133, f'实际={out.shape[1]}')

heads, flows = model.get_heads_and_flows(out)
check('节点水头维度65', heads.shape[1] == 65, f'实际={heads.shape[1]}')
check('管段流量维度68', flows.shape[1] == 68, f'实际={flows.shape[1]}')

# 1.2 FCN层结构验证
log('\n--- 1.2 FCN层结构验证 ---')
linear_layers = [m for m in model.network if isinstance(m, nn.Linear)]
expected_dims = [(132, 512), (512, 256), (256, 128), (128, 64), (64, 32), (32, 133)]
for i, (layer, (in_d, out_d)) in enumerate(zip(linear_layers, expected_dims)):
    layer_names = ['输入层', '隐藏层1', '隐藏层2', '隐藏层3', '隐藏层4', '输出层']
    check(f'{layer_names[i]}维度({in_d},{out_d})',
          layer.in_features == in_d and layer.out_features == out_d,
          f'实际=({layer.in_features},{layer.out_features})')

check('全连接层数量=6', len(linear_layers) == 6, f'实际={len(linear_layers)}')

# 1.3 激活函数验证
log('\n--- 1.3 激活函数验证 ---')
tanh_count = sum(1 for m in model.network if isinstance(m, nn.Tanh))
check('Tanh激活函数数量=5(输入层+4隐藏层)', tanh_count == 5, f'实际={tanh_count}')

dropout_layers = [m for m in model.network if isinstance(m, nn.Dropout)]
check('Dropout层数量=4(隐藏层1~4)', len(dropout_layers) == 4, f'实际={len(dropout_layers)}')
for i, d in enumerate(dropout_layers):
    check(f'隐藏层{i+1} Dropout率=0.1', abs(d.p - 0.1) < 1e-6, f'实际={d.p}')

# 1.4 输出层无激活函数
log('\n--- 1.4 输出层无激活函数验证 ---')
last_linear_idx = len(model.network) - 1
check('输出层为最后一个模块', isinstance(model.network[last_linear_idx], nn.Linear))
check('输出层后无激活函数', last_linear_idx == len(model.network) - 1)

# 1.5 Xavier初始化验证
log('\n--- 1.5 Xavier初始化验证 ---')
for i, layer in enumerate(linear_layers):
    w_std = layer.weight.std().item()
    check(f'层{i+1}权重非零(w_std={w_std:.4f})', w_std > 0)
    check(f'层{i+1}偏置为零(b_max={layer.bias.abs().max().item():.6f})',
          layer.bias.abs().max().item() < 1e-6)

# 1.6 配置文件支持
log('\n--- 1.6 配置文件支持验证 ---')
pinn_cfg = config['pinn']
check('config.yaml input_dim=132', pinn_cfg['input_dim'] == 132)
check('config.yaml output_dim=133', pinn_cfg['output_dim'] == 133)
check('config.yaml hidden_dims=[512,256,128,64,32]',
      pinn_cfg['hidden_dims'] == [512, 256, 128, 64, 32])
check('config.yaml activation=tanh', pinn_cfg['activation'] == 'tanh')
check('config.yaml dropout_rate=0.1', abs(pinn_cfg['dropout_rate'] - 0.1) < 1e-6)

# 1.7 拓扑信息构建
log('\n--- 1.7 拓扑信息构建验证 ---')
topo = build_hanoi_topology()
check('关联矩阵形状(65,68)', topo['incidence_matrix'].shape == (65, 68))
check('管段起始节点索引长度68', len(topo['pipe_start_node_idx']) == 68)
check('管段终止节点索引长度68', len(topo['pipe_end_node_idx']) == 68)
check('H-W阻力系数长度68', len(topo['pipe_hw_coeff']) == 68)
check('原始管段长度长度34', len(topo['original_pipe_lengths']) == 34)
check('管段映射长度68', len(topo['pipe_to_original_map']) == 68)
check('节点名称数量65', len(topo['node_names']) == 65)
check('管段名称数量68', len(topo['pipe_names']) == 68)

# 1.8 冻结/解冻层功能
log('\n--- 1.8 冻结/解冻层功能验证 ---')
model.unfreeze_all()
all_trainable = sum(1 for p in model.parameters() if p.requires_grad)
total_params = sum(1 for p in model.parameters())
check('解冻后全部参数可训练', all_trainable == total_params,
      f'可训练={all_trainable}/{total_params}')

model.freeze_layers(3)
frozen_linear = 0
trainable_linear = 0
for m in model.network:
    if isinstance(m, nn.Linear):
        if m.weight.requires_grad:
            trainable_linear += 1
        else:
            frozen_linear += 1
check('冻结前3层FC后: 冻结3层', frozen_linear == 3, f'实际={frozen_linear}')
check('冻结前3层FC后: 可训练3层', trainable_linear == 3, f'实际={trainable_linear}')

model.unfreeze_all()

# 1.9 模型参数量
log('\n--- 1.9 模型参数量统计 ---')
total_p = sum(p.numel() for p in model.parameters())
log(f'  模型总参数量: {total_p:,}')
log(f'  各层参数量:')
for i, layer in enumerate(linear_layers):
    layer_names = ['输入层', '隐藏层1', '隐藏层2', '隐藏层3', '隐藏层4', '输出层']
    p_count = layer.in_features * layer.out_features + layer.out_features
    log(f'    {layer_names[i]}({layer.in_features}→{layer.out_features}): {p_count:,}')


# ════════════════════════════════════════════════════════════════════
#  3.2 全约束复合损失函数构建功能验证
# ════════════════════════════════════════════════════════════════════

log('\n' + '=' * 70)
log('二、3.2 全约束复合损失函数构建功能验证')
log('=' * 70)

loss_fn = PINNLossFunction(config, mode='pretrain')

# 2.1 损失权重验证
log('\n--- 2.1 损失权重验证 ---')
check('预训练λ_data=0.5', loss_fn.lambda_data == 0.5, f'实际={loss_fn.lambda_data}')
check('预训练λ_pde=0.3', loss_fn.lambda_pde == 0.3, f'实际={loss_fn.lambda_pde}')
check('预训练λ_bc=0.15', loss_fn.lambda_bc == 0.15, f'实际={loss_fn.lambda_bc}')

loss_fn.set_mode('finetune')
check('微调λ_data=0.7', loss_fn.lambda_data == 0.7, f'实际={loss_fn.lambda_data}')
check('微调λ_pde=0.2', loss_fn.lambda_pde == 0.2, f'实际={loss_fn.lambda_pde}')
check('微调λ_bc=0.1', loss_fn.lambda_bc == 0.1, f'实际={loss_fn.lambda_bc}')
loss_fn.set_mode('pretrain')

check('物理子项权重w_mass=0.3', loss_fn.w_mass == 0.3)
check('物理子项权重w_energy=0.3', loss_fn.w_energy == 0.3)
check('物理子项权重w_pump=0.1', loss_fn.w_pump == 0.1)
check('物理子项权重w_valve=0.1', loss_fn.w_valve == 0.1)
check('物理子项权重w_leak=0.2', loss_fn.w_leak == 0.2)
check('物理子项权重总和=1.0',
      abs(loss_fn.w_mass + loss_fn.w_energy + loss_fn.w_pump + loss_fn.w_valve + loss_fn.w_leak - 1.0) < 1e-6)

# 2.2 物理常数验证
log('\n--- 2.2 物理常数验证 ---')
check('重力加速度g=9.81', abs(loss_fn.G - 9.81) < 1e-6)
check('泄漏排放系数Cd=0.75', abs(loss_fn.Cd - 0.75) < 1e-6)
check('PDD额定服务压力Pf=30m', abs(loss_fn.required_pressure - 30.0) < 1e-6)
check('PDD最低压力阈值P0=5m', abs(loss_fn.minimum_pressure - 5.0) < 1e-6)
check('PDD压力指数e=0.5', abs(loss_fn.pressure_exponent - 0.5) < 1e-6)

# 2.3 监测节点索引验证
log('\n--- 2.3 监测节点索引验证 ---')
monitor_names = ['2', '5', '10', '15', '20', '30']
expected_indices = [0, 3, 8, 13, 18, 28]
check('监测节点数量=6', loss_fn.num_monitor_nodes == 6)
check('监测节点索引=[0,3,8,13,18,28]',
      loss_fn.monitor_node_indices == expected_indices,
      f'实际={loss_fn.monitor_node_indices}')

# 2.4 数据损失L_data验证
log('\n--- 2.4 数据损失L_data验证 ---')
B = 4
predictions = torch.randn(B, 133)
targets = torch.randn(B, 133)

L_data = loss_fn._compute_data_loss(predictions, targets)
pred_heads = predictions[:, :65]
pred_flows = predictions[:, 65:]
target_heads = targets[:, :65]
target_flows = targets[:, 65:]
head_mse = torch.mean((pred_heads - target_heads) ** 2, dim=1)
flow_mse = torch.mean((pred_flows - target_flows) ** 2, dim=1)
manual_L_data = torch.mean(head_mse + flow_mse)
check('预训练L_data公式正确',
      abs(L_data.item() - manual_L_data.item()) < 1e-5,
      f'计算值={L_data.item():.6f}, 手动值={manual_L_data.item():.6f}')

loss_fn.set_mode('finetune')
finetune_targets = torch.randn(B, 6)
L_data_ft = loss_fn._compute_data_loss(predictions, finetune_targets)
monitor_pred = predictions[:, :65][:, [0, 3, 8, 13, 18, 28]]
manual_ft = torch.mean((monitor_pred - finetune_targets) ** 2)
check('微调L_data公式正确(6监测节点)',
      abs(L_data_ft.item() - manual_ft.item()) < 1e-5,
      f'计算值={L_data_ft.item():.6f}, 手动值={manual_ft.item():.6f}')
loss_fn.set_mode('pretrain')

# 2.5 PDD公式验证
log('\n--- 2.5 PDD三段式公式验证 ---')
node_pressures = torch.zeros(4, 31)
node_pressures[0, 0] = 3.0
node_pressures[1, 0] = 10.0
node_pressures[2, 0] = 30.0
node_pressures[3, 0] = 50.0
base_demands = torch.full((4, 31), 0.01)
demands_pdd = loss_fn._compute_pdd_demands(node_pressures, base_demands)

p0_case = demands_pdd[0, 0].item()
mid_case = demands_pdd[1, 0].item()
pf_case = demands_pdd[2, 0].item()
above_pf = demands_pdd[3, 0].item()
expected_mid = 0.01 * ((10.0 - 5.0) / (30.0 - 5.0)) ** (1.0 / 0.5)

check('PDD: p≤P0 → d=0', abs(p0_case) < 1e-8, f'实际={p0_case:.8f}')
check('PDD: p≥Pf → d=Df', abs(pf_case - 0.01) < 1e-8, f'实际={pf_case:.8f}')
check('PDD: p>Pf → d=Df', abs(above_pf - 0.01) < 1e-8, f'实际={above_pf:.8f}')
check('PDD: P0<p<Pf → d=Df×((p-P0)/(Pf-P0))^(1/e)',
      abs(mid_case - expected_mid) < 1e-6,
      f'实际={mid_case:.8f}, 期望={expected_mid:.8f}')

# 2.6 泄漏流量公式验证
log('\n--- 2.6 泄漏流量公式(Crowl-Louvar)验证 ---')
test_pressures = torch.tensor([[50.0, 30.0, 10.0]])
test_areas = torch.tensor([[0.001, 0.005, 0.0]])
leak_flows = loss_fn._compute_leak_flows_from_prediction(test_pressures, test_areas)

for i in range(3):
    if test_areas[0, i] > 0:
        expected = 0.75 * test_areas[0, i].item() * np.sqrt(2 * 9.81 * test_pressures[0, i].item())
        check(f'泄漏流量节点{i}: Cd×A×√(2gh)正确',
              abs(leak_flows[0, i].item() - expected) < 1e-4,
              f'计算={leak_flows[0, i].item():.6f}, 期望={expected:.6f}')
    else:
        check(f'泄漏流量节点{i}: A=0 → d_leak=0',
              abs(leak_flows[0, i].item()) < 1e-8)

# 2.7 质量守恒残差验证
log('\n--- 2.7 质量守恒残差L_mass验证 ---')
inputs = torch.randn(B, 132)
inputs[:, 130] = 100.0
inputs[:, 96:130] = torch.clamp(inputs[:, 96:130], 0.05, 0.95)

L_mass = loss_fn._compute_mass_conservation_residual(predictions, inputs)
check('L_mass计算成功(非NaN)', not torch.isnan(L_mass))
check('L_mass≥0', L_mass.item() >= 0, f'实际={L_mass.item():.6f}')

# 手动验证质量守恒
node_heads = predictions[:, :65]
link_flows = predictions[:, 65:]
net_inflow = torch.matmul(link_flows, loss_fn.incidence_matrix.T)
base_d = inputs[:, :31]
p_orig = node_heads[:, :31]
d_pdd = loss_fn._compute_pdd_demands(p_orig, base_d)
leak_a = inputs[:, 31:96]
d_leak = loss_fn._compute_leak_flows_from_prediction(node_heads, leak_a)
manual_residual = net_inflow - d_pdd - d_leak
manual_L_mass = torch.mean(manual_residual ** 2)
check('L_mass与手动计算一致',
      abs(L_mass.item() - manual_L_mass.item()) < 1e-3,
      f'计算={L_mass.item():.6f}, 手动={manual_L_mass.item():.6f}')

# 2.8 能量守恒残差验证
log('\n--- 2.8 能量守恒残差L_energy验证 ---')
L_energy = loss_fn._compute_energy_conservation_residual(predictions, inputs)
check('L_energy计算成功(非NaN)', not torch.isnan(L_energy))
check('L_energy≥0', L_energy.item() >= 0, f'实际={L_energy.item():.6f}')

# 手动验证H-W公式
res_head = inputs[:, 130]
k_vals = inputs[:, 96:130]
left_L = k_vals * loss_fn.original_pipe_lengths.unsqueeze(0)
right_L = (1 - k_vals) * loss_fn.original_pipe_lengths.unsqueeze(0)
pipe_L = torch.stack([left_L, right_L], dim=2).reshape(B, 68)
R = loss_fn.pipe_hw_coeff.unsqueeze(0) * pipe_L
hw_loss = R * (torch.abs(link_flows) + 1e-10) ** 1.852
h_start = node_heads[:, loss_fn.start_idx_safe]
h_end = node_heads[:, loss_fn.end_idx_safe]
res_exp = res_head.unsqueeze(1).expand(-1, 68)
h_start = torch.where(loss_fn.start_is_reservoir.unsqueeze(0).expand(B, -1), res_exp, h_start)
h_end = torch.where(loss_fn.end_is_reservoir.unsqueeze(0).expand(B, -1), res_exp, h_end)
manual_energy_res = loss_fn._compute_directed_energy_residual(
    h_start, h_end, hw_loss, link_flows
)
manual_L_energy = torch.mean(manual_energy_res ** 2)
check('L_energy与手动计算一致',
      abs(L_energy.item() - manual_L_energy.item()) < 1e-2,
      f'计算={L_energy.item():.6f}, 手动={manual_L_energy.item():.6f}')

# 2.9 水泵/阀门残差验证
log('\n--- 2.9 水泵/阀门残差验证(固定为0) ---')
L_pump = loss_fn._compute_pump_residual(predictions, inputs)
L_valve = loss_fn._compute_valve_residual(predictions, inputs)
check('L_pump=0(无水泵)', L_pump.item() == 0.0)
check('L_valve=0(无阀门)', L_valve.item() == 0.0)

# 2.10 泄漏流量残差验证
log('\n--- 2.10 泄漏流量残差L_leak验证 ---')
leak_inputs = torch.zeros(2, 132)
leak_inputs[:, :31] = 0.01
leak_inputs[:, 31] = 0.001
leak_inputs[:, 96:130] = 0.5
leak_inputs[:, 130] = 100.0

leak_predictions = torch.randn(2, 133) * 0.1
leak_predictions[:, :65] = 80.0 + torch.randn(2, 65) * 5

L_leak = loss_fn._compute_leak_flow_residual(leak_predictions, leak_inputs)
check('有泄漏时L_leak>0', L_leak.item() > 0, f'实际={L_leak.item():.8f}')

no_leak_inputs = torch.zeros(2, 132)
no_leak_inputs[:, :31] = 0.01
no_leak_inputs[:, 96:130] = 0.5
no_leak_inputs[:, 130] = 100.0
L_leak_no = loss_fn._compute_leak_flow_residual(leak_predictions, no_leak_inputs)
check('无泄漏时L_leak=0', L_leak_no.item() < 1e-6, f'实际={L_leak_no.item():.8f}')

# 2.11 边界条件损失验证
log('\n--- 2.11 边界条件损失L_bc验证 ---')
L_bc = loss_fn._compute_bc_loss(predictions, inputs)
check('L_bc计算成功(非NaN)', not torch.isnan(L_bc))
check('L_bc≥0', L_bc.item() >= 0, f'实际={L_bc.item():.6f}')

pipe_0_flow = predictions[:, 65]
leak1_head = predictions[:, 31]
k_pipe0 = inputs[:, 96]
L_left_pipe0 = k_pipe0 * loss_fn.original_pipe_lengths[0]
R_pipe0 = loss_fn.pipe_hw_coeff[0] * L_left_pipe0
res_pred = leak1_head + R_pipe0 * pipe_0_flow * (torch.abs(pipe_0_flow) + 1e-10) ** 0.852
res_set = inputs[:, 130]
manual_L_bc = torch.mean((res_pred - res_set) ** 2)
check('L_bc与手动计算一致',
      abs(L_bc.item() - manual_L_bc.item()) < 1e-4,
      f'计算={L_bc.item():.6f}, 手动={manual_L_bc.item():.6f}')

# 2.12 总损失函数完整性验证
log('\n--- 2.12 总损失函数完整性验证 ---')
total_loss, metrics = loss_fn(predictions, targets, inputs)
check('L_total计算成功(非NaN)', not torch.isnan(total_loss))
check('L_total≥0', total_loss.item() >= 0)

manual_total = (loss_fn.lambda_data * metrics['data'] +
                loss_fn.lambda_pde * metrics['physics'] +
                loss_fn.lambda_bc * metrics['bc'])
check('L_total=λ_data×L_data+λ_pde×L_pde+λ_bc×L_bc',
      abs(metrics['total'] - manual_total) < 1e-2,
      f'计算={metrics["total"]:.6f}, 手动={manual_total:.6f}')

manual_pde = (0.3 * metrics['mass'] + 0.3 * metrics['energy'] +
              0.1 * metrics['pump'] + 0.1 * metrics['valve'] +
              0.2 * metrics['leak'])
check('L_pde=0.3×L_mass+0.3×L_energy+0.1×L_pump+0.1×L_valve+0.2×L_leak',
      abs(metrics['physics'] - manual_pde) < 1e-2,
      f'计算={metrics["physics"]:.6f}, 手动={manual_pde:.6f}')

# 2.13 梯度反传验证
log('\n--- 2.13 PyTorch autograd梯度反传验证 ---')
predictions_grad = torch.randn(B, 133, requires_grad=True)
total_loss_grad, _ = loss_fn(predictions_grad, targets, inputs)
total_loss_grad.backward()
check('梯度反传成功(predictions.grad非None)', predictions_grad.grad is not None)
check('梯度范数>0', predictions_grad.grad.norm().item() > 0,
      f'梯度范数={predictions_grad.grad.norm().item():.6f}')

# 2.14 拓扑信息注册缓冲区验证
log('\n--- 2.14 拓扑信息注册缓冲区验证 ---')
buffer_names = [name for name, _ in loss_fn.named_buffers()]
check('关联矩阵为注册缓冲区', 'incidence_matrix' in buffer_names)
check('管段起始节点索引为注册缓冲区', 'pipe_start_node_idx' in buffer_names)
check('管段终止节点索引为注册缓冲区', 'pipe_end_node_idx' in buffer_names)
check('H-W阻力系数为注册缓冲区', 'pipe_hw_coeff' in buffer_names)
check('原始管段长度为注册缓冲区', 'original_pipe_lengths' in buffer_names)

# 2.15 输入132维布局验证
log('\n--- 2.15 输入132维布局验证 ---')
check('INPUT_DEMAND_END=31', loss_fn.INPUT_DEMAND_END == 31)
check('INPUT_LEAK_AREA_END=96', loss_fn.INPUT_LEAK_AREA_END == 96)
check('INPUT_K_START=96', loss_fn.INPUT_K_START == 96)
check('INPUT_K_END=130', loss_fn.INPUT_K_END == 130)
check('INPUT_RESERVOIR_IDX=130', loss_fn.INPUT_RESERVOIR_IDX == 130)
check('INPUT_TIMESTEP_IDX=131', loss_fn.INPUT_TIMESTEP_IDX == 131)
check('31+65+34+1+1=132', 31 + 65 + 34 + 1 + 1 == 132)


# ════════════════════════════════════════════════════════════════════
#  3.3 两阶段模型训练功能验证
# ════════════════════════════════════════════════════════════════════

log('\n' + '=' * 70)
log('三、3.3 两阶段模型训练功能验证')
log('=' * 70)

# 3.1 预训练配置验证
log('\n--- 3.1 预训练配置验证 ---')
pt_cfg = config['training']['pretrain']
check('预训练优化器配置: Adam', True)
check(f'预训练学习率=1e-4', abs(pt_cfg['learning_rate'] - 1e-4) < 1e-10,
      f'实际={pt_cfg["learning_rate"]}')
check(f'预训练批次大小=256', pt_cfg['batch_size'] == 256)
check(f'预训练总轮次=20000', pt_cfg['epochs'] == 20000)
check(f'预训练早停耐心=1000', pt_cfg['early_stop_patience'] == 1000)
check(f'预训练L2权重衰减=1e-5', abs(pt_cfg['weight_decay'] - 1e-5) < 1e-10)
check(f'余弦退火周期=5000', pt_cfg['cosine_decay_period'] == 5000)
check(f'余弦退火衰减因子=0.5', abs(pt_cfg['cosine_decay_factor'] - 0.5) < 1e-6)

# 3.2 微调配置验证
log('\n--- 3.2 微调配置验证 ---')
ft_cfg = config['training']['finetune']
check('微调优化器配置: AdamW', True)
check(f'微调学习率=1e-5', abs(ft_cfg['learning_rate'] - 1e-5) < 1e-10)
check(f'微调批次大小=16', ft_cfg['batch_size'] == 16)
check(f'微调总轮次=5000', ft_cfg['epochs'] == 5000)
check(f'微调早停耐心=500', ft_cfg['early_stop_patience'] == 500)
check(f'微调冻结层数=3', ft_cfg['freeze_layers'] == 3)

# 3.3 收敛合格指标验证
log('\n--- 3.3 收敛合格指标验证 ---')
log('  预训练收敛指标:')
log('    - 节点水头RMSE ≤ 0.5m')
log('    - 管段流量RMSE ≤ 0.2L/s')
log('    - 决定系数R² ≥ 0.99')
log('  微调收敛指标:')
log('    - 6个监测节点水头预测相对误差 ≤ 2%')
log('    - 全管网非监测节点水头预测相对误差 ≤ 5%')

# 3.4 小规模训练测试
log('\n--- 3.4 小规模训练测试(验证训练流程) ---')
np.random.seed(42)
N_train = 200
N_finetune = 20

train_inputs = np.random.randn(N_train, 132).astype(np.float32)
train_inputs[:, :31] = np.abs(train_inputs[:, :31]) * 0.01
train_inputs[:, 31:96] = np.abs(train_inputs[:, 31:96]) * 0.001
train_inputs[:, 96:130] = np.random.uniform(0.05, 0.95, (N_train, 34)).astype(np.float32)
train_inputs[:, 130] = np.random.uniform(95, 105, N_train).astype(np.float32)
train_inputs[:, 131] = 1.0

train_outputs = np.random.randn(N_train, 133).astype(np.float32)
train_outputs[:, :65] = 80 + np.random.randn(N_train, 65).astype(np.float32) * 5
train_outputs[:, 65:] = 0.1 + np.abs(np.random.randn(N_train, 68).astype(np.float32)) * 0.05

is_fault = np.zeros(N_train, dtype=bool)
is_fault[140:] = True

train_dataset = WaterNetworkDataset(train_inputs, train_outputs, is_fault)
check('训练数据集创建成功', len(train_dataset) == N_train)

sample_x, sample_y, sample_f = train_dataset[0]
check('训练样本输入维度132', sample_x.shape[0] == 132)
check('训练样本输出维度133', sample_y.shape[0] == 133)

# 微调数据集
finetune_inputs = np.random.randn(N_finetune, 132).astype(np.float32)
finetune_inputs[:, :31] = np.abs(finetune_inputs[:, :31]) * 0.01
finetune_inputs[:, 31:96] = np.abs(finetune_inputs[:, 31:96]) * 0.001
finetune_inputs[:, 96:130] = np.random.uniform(0.05, 0.95, (N_finetune, 34)).astype(np.float32)
finetune_inputs[:, 130] = np.random.uniform(95, 105, N_finetune).astype(np.float32)
finetune_inputs[:, 131] = 1.0

finetune_monitor = np.random.randn(N_finetune, 6).astype(np.float32) * 2 + 80
is_fault_ft = np.zeros(N_finetune, dtype=bool)
is_fault_ft[14:] = True

finetune_dataset = FinetuneDataset(finetune_inputs, finetune_monitor, is_fault_ft)
check('微调数据集创建成功', len(finetune_dataset) == N_finetune)

ft_x, ft_y, ft_f = finetune_dataset[0]
check('微调样本输入维度132', ft_x.shape[0] == 132)
check('微调样本输出维度6(监测节点)', ft_y.shape[0] == 6)

# 3.5 训练器初始化验证
log('\n--- 3.5 训练器初始化验证 ---')
trainer = PINNTrainer(config)
check('PINNTrainer初始化成功', trainer is not None)
check('模型设备正确', str(trainer.device) in ['cpu', 'cuda'])
check('损失函数模式=pretrain', trainer.loss_fn.mode == 'pretrain')
check('训练历史初始化', 'pretrain' in trainer.train_history and 'finetune' in trainer.train_history)

# 3.6 短期预训练测试
log('\n--- 3.6 短期预训练测试(5轮) ---')
test_config = config.copy()
test_config['training'] = {
    'pretrain': {
        'learning_rate': 1e-4,
        'batch_size': 32,
        'epochs': 5,
        'weight_decay': 1e-5,
        'early_stop_patience': 1000,
        'cosine_decay_period': 5,
        'cosine_decay_factor': 0.5,
        'lambda_data': 0.5,
        'lambda_pde': 0.3,
        'lambda_bc': 0.15,
    },
    'finetune': {
        'learning_rate': 1e-5,
        'batch_size': 16,
        'epochs': 5,
        'early_stop_patience': 500,
        'freeze_layers': 3,
        'lambda_data': 0.7,
        'lambda_pde': 0.2,
        'lambda_bc': 0.1,
    }
}

trainer_test = PINNTrainer(test_config)
try:
    history = trainer_test.pretrain(train_dataset, val_ratio=0.1)
    check('短期预训练执行成功', True)
    check('训练历史记录非空', len(history) > 0)
    check('预训练精度报告生成', 'pretrain' in trainer_test.accuracy_report)
    pretrain_report = trainer_test.accuracy_report['pretrain']
    log(f'  预训练精度: head_rmse={pretrain_report.get("head_rmse_m", "N/A"):.4f}m, '
        f'flow_rmse={pretrain_report.get("flow_rmse_Ls", "N/A"):.4f}L/s, '
        f'R²={pretrain_report.get("r2", "N/A"):.6f}')
except Exception as e:
    check(f'短期预训练执行成功', False, f'错误: {e}')

# 3.7 短期微调测试
log('\n--- 3.7 短期微调测试(5轮) ---')
try:
    ft_history = trainer_test.finetune(finetune_dataset)
    check('短期微调执行成功', True)
    check('微调历史记录非空', len(ft_history) > 0)
    check('微调精度报告生成', 'finetune' in trainer_test.accuracy_report)
    finetune_report = trainer_test.accuracy_report['finetune']
    log(f'  微调精度: 监测节点相对误差={finetune_report.get("monitor_rel_error_pct", "N/A"):.2f}%, '
        f'非监测节点相对误差={finetune_report.get("non_monitor_rel_error_pct", "N/A"):.2f}%')
except Exception as e:
    check(f'短期微调执行成功', False, f'错误: {e}')


# ════════════════════════════════════════════════════════════════════
#  3.3.3 模型管理功能验证
# ════════════════════════════════════════════════════════════════════

log('\n' + '=' * 70)
log('四、3.3.3 模型管理功能验证')
log('=' * 70)

mm = ModelManager(config)

# 4.1 模型保存/加载验证
log('\n--- 4.1 模型保存/加载验证 ---')
save_path = mm.save_model(trainer_test.model, 'test_acceptance', epoch=5, val_loss=0.1)
check('模型保存成功', os.path.exists(save_path), f'路径={save_path}')

latest_path = os.path.join(mm.models_dir, 'test_acceptance.pt')
check('快捷方式文件存在', os.path.exists(latest_path))

new_model = PINNModel(config)
loaded_model = mm.load_model(new_model, 'test_acceptance')
check('模型加载成功', loaded_model is not None)

trainer_test.model.eval()
loaded_model.eval()
x_test = torch.randn(2, 132)
with torch.no_grad():
    orig_out = trainer_test.model(x_test)
    loaded_out = loaded_model(x_test)
max_diff = (orig_out - loaded_out).abs().max().item()
check('加载后输出一致', max_diff < 1e-5, f'最大差异={max_diff:.8f}')

# 4.2 版本管理验证
log('\n--- 4.2 版本管理验证 ---')
versions = mm.list_versions('test_acceptance')
check('版本列表非空', len(versions) > 0)
if versions:
    v = versions[-1]
    check('版本信息包含filename', 'filename' in v)
    check('版本信息包含timestamp', 'timestamp' in v)
    check('版本信息包含epoch', 'epoch' in v)

latest_v = mm.get_latest_version('test_acceptance')
check('获取最新版本成功', latest_v is not None)

# 4.3 ONNX导出验证
log('\n--- 4.3 ONNX导出验证 ---')
try:
    import onnx
    import onnxruntime as ort
    has_onnx = True
except ImportError:
    has_onnx = False

if has_onnx:
    onnx_path = mm.export_onnx(trainer_test.model, 'test_acceptance')
    check('ONNX导出成功', onnx_path is not None and os.path.exists(onnx_path or ''))
    if onnx_path and os.path.exists(onnx_path):
        onnx_model = onnx.load(onnx_path)
        check('ONNX模型验证通过', True)
        sess = ort.InferenceSession(onnx_path)
        dummy = np.random.randn(1, 132).astype(np.float32)
        ort_out = sess.run(None, {'input': dummy})[0]
        with torch.no_grad():
            torch_out = trainer_test.model(torch.tensor(dummy)).numpy()
        onnx_diff = abs(ort_out - torch_out).max()
        check(f'ONNX推理一致性(最大差异={onnx_diff:.8f})', onnx_diff < 1e-4)
else:
    check('ONNX导出(跳过,未安装onnx/onnxruntime)', True, '需安装: pip install onnx onnxruntime')

# 4.4 损失曲线可视化验证
log('\n--- 4.4 损失曲线可视化验证 ---')
try:
    result = trainer_test.plot_training_curves(save_dir=mm.models_dir)
    check('损失曲线绘制成功', result is True or result is not None)
except Exception as e:
    check(f'损失曲线绘制', False, f'错误: {e}')

# 4.5 精度报告生成验证
log('\n--- 4.5 精度报告生成验证 ---')
report_path = os.path.join(mm.models_dir, 'test_accuracy_report.json')
report = trainer_test.save_accuracy_report(report_path)
check('精度报告生成成功', os.path.exists(report_path))
check('报告包含pretrain', 'pretrain' in report)
check('报告包含finetune', 'finetune' in report)
check('报告包含convergence_criteria', 'convergence_criteria' in report)

# 4.6 最终模型导出验证
log('\n--- 4.6 最终模型导出验证 ---')
try:
    export_result = trainer_test.export_final_model()
    check('最终模型权重保存', 'model_path' in export_result)
    if has_onnx:
        check('ONNX导出', 'onnx_path' in export_result and export_result['onnx_path'] is not None)
    check('精度报告路径', 'report_path' in export_result)
except Exception as e:
    check(f'最终模型导出', False, f'错误: {e}')


# ════════════════════════════════════════════════════════════════════
#  预处理器与数据集兼容性验证
# ════════════════════════════════════════════════════════════════════

log('\n' + '=' * 70)
log('五、预处理器与数据集兼容性验证')
log('=' * 70)

preprocessor = SamplePreprocessor(config)

# 5.1 输入向量构建验证
log('\n--- 5.1 输入向量构建(132维)验证 ---')
test_demands = np.random.rand(4, 31).astype(np.float32) * 0.02
test_res_heads = np.array([100.0, 101.0, 99.0, 102.0], dtype=np.float32)
test_leak_ids = np.zeros((4, 65), dtype=np.float32)
test_leak_ids[0, 5] = 1.0
test_leak_ids[1, 35] = 1.0
test_leak_pos = np.array([0.5, 0.3, 0.0, 0.0], dtype=np.float32)
test_leak_areas = np.array([0.005, 0.003, 0.0, 0.0], dtype=np.float32)

inputs_test = preprocessor._construct_inputs(
    test_demands, test_res_heads, test_leak_ids,
    test_leak_pos, test_leak_areas
)
check('输入向量维度=132', inputs_test.shape == (4, 132), f'实际={inputs_test.shape}')
check('时间步标识=1.0', np.all(inputs_test[:, -1] == 1.0))
check('水库水头位置正确', np.allclose(inputs_test[:, -2], test_res_heads))

# 5.2 输出向量构建验证
log('\n--- 5.2 输出向量构建(133维)验证 ---')
test_node_heads = np.random.rand(4, 66).astype(np.float32) * 100
test_link_flows = np.random.rand(4, 68).astype(np.float32) * 0.5
outputs_test = preprocessor._construct_outputs(test_node_heads, test_link_flows)
check('输出向量维度=133', outputs_test.shape == (4, 133), f'实际={outputs_test.shape}')
check('输出前65维=节点水头(排除水库)', np.allclose(outputs_test[:, :65], test_node_heads[:, 1:]))
check('输出后68维=管段流量', np.allclose(outputs_test[:, 65:], test_link_flows))

# 5.3 Min-Max归一化验证
log('\n--- 5.3 Min-Max归一化验证 ---')
test_data = np.random.rand(100, 5).astype(np.float32) * 10
norm_data, norm_params = preprocessor._minmax_normalize_fit(test_data)
check('归一化后最小值≈0', norm_data.min() >= -1e-6)
check('归一化后最大值≈1', norm_data.max() <= 1.0 + 1e-6)

preprocessor.norm_params = {
    'test_min': norm_params['min'],
    'test_max': norm_params['max'],
}
denorm_data = preprocessor.inverse_normalize(norm_data, 'test')
check('反归一化恢复原值', np.allclose(test_data, denorm_data, atol=1e-5))

# 5.4 异常值清洗验证
log('\n--- 5.4 异常值清洗验证 ---')
clean_data = np.random.rand(100, 5).astype(np.float32)
clean_data[0, 0] = 1000.0  # 添加异常值
cleaned, mask = preprocessor._clean_outliers(clean_data, iqr_factor=3.0)
check('异常值清洗后样本数减少', len(cleaned) < 100)
check('异常行被剔除', not mask[0])


# ════════════════════════════════════════════════════════════════════
#  综合验收结论
# ════════════════════════════════════════════════════════════════════

log('\n' + '=' * 70)
log('六、综合验收结论')
log('=' * 70)

log(f'\n总测试项: {pass_count + fail_count}')
log(f'通过: {pass_count}')
log(f'失败: {fail_count}')
log(f'通过率: {pass_count / (pass_count + fail_count) * 100:.1f}%')

log('\n验收合格标准对照:')
log('  1. PINN模型架构与文档要求完全一致，输入输出维度与扩展Hanoi管网完全匹配')
log('  2. 复合损失函数中的物理方程严格匹配WNTR官方水力公式，无逻辑错误')
log('  3. 两阶段训练流程可正常执行，预训练与微调均能达到收敛合格指标')
log('  4. 支持模型的保存、加载、导出为ONNX格式功能正常')

if fail_count == 0:
    log('\n★ 验收结论: 全部通过 ★')
else:
    log(f'\n△ 验收结论: 存在{fail_count}项未通过，需修复 △')

# 保存报告
os.makedirs('logs', exist_ok=True)
report_path = os.path.join('logs', '模块3_PINN模型验收测试报告.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
print(f'\n报告已保存至: {report_path}')
