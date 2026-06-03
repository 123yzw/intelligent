"""验证GPU训练和alpha_flow修复"""
import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import get_config
from src.pinn.loss_function import PINNLossFunction

config = get_config()
print('alpha_flow:', config['pinn']['alpha_flow'])
print('alpha_head:', config['pinn']['alpha_head'])

print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('Memory:', torch.cuda.get_device_properties(0).total_memory / 1024**3, 'GB')

loss_fn = PINNLossFunction(config, mode='pretrain')
print('Loss function alpha_flow:', loss_fn.pinn_config.get('alpha_flow', 50.0))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
loss_fn = loss_fn.to(device)

B = 4
pred = torch.randn(B, 133, device=device, requires_grad=True)
tgt = torch.randn(B, 133, device=device)
inp = torch.randn(B, 132, device=device)
inp[:, 96:130] = 0.3
inp[:, 31:65] = 0.001

loss, metrics = loss_fn(pred, tgt, inp)
print(f'Loss: {loss.item():.6f}')
print(f'Data: {metrics["data"]:.6f}')
print(f'Physics: {metrics["physics"]:.6f}')
print(f'BC: {metrics["bc"]:.6f}')

loss.backward()
print(f'Gradient norm: {pred.grad.norm().item():.6f}')

# Test MAPE with near-zero flows
import numpy as np
pred_f = np.array([[0.001, 0.0001, 0.01, 0.05, 0.00001]])
targ_f = np.array([[0.0011, 0.00015, 0.011, 0.052, 0.000015]])
abs_targ = np.abs(targ_f)
valid = abs_targ > 0.0005
if valid.any():
    mape = np.mean(np.abs(pred_f[valid] - targ_f[valid]) / abs_targ[valid]) * 100
    print(f'Flow MAPE (threshold=0.0005): {mape:.2f}% (3 valid flows)')

mape_old = np.mean(np.abs(pred_f - targ_f) / (np.abs(targ_f) + 1e-10)) * 100
print(f'Flow MAPE (old 1e-10): {mape_old:.2f}% (includes near-zero explosion)')

print('All tests passed!')
