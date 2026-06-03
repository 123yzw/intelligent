import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.network.hanoi_builder import create_hanoi_network, HANOI_PIPE_DATA
from src.pinn.pinn_model import build_hanoi_topology
from src.simulation.simulator import compute_pdd_demand_scalar, WNTRSimulatorEngine

print(f'HANOI_PIPE_DATA长度: {len(HANOI_PIPE_DATA)}')
assert len(HANOI_PIPE_DATA) == 34, 'pipe_data长度应为34'

topo = build_hanoi_topology()
print(f'拓扑原始管段长度: {len(topo["original_pipe_lengths"])}')
assert len(topo['original_pipe_lengths']) == 34

for p in [3.0, 10.0, 20.0, 30.0, 50.0]:
    d = compute_pdd_demand_scalar(p, 0.01)
    print(f'  p={p:5.1f}m -> d={d:.8f} m3/s')

sim = WNTRSimulatorEngine()
for p in [3.0, 10.0, 20.0, 30.0, 50.0]:
    d1 = compute_pdd_demand_scalar(p, 0.01)
    d2 = sim.compute_pdd_demand(p, 0.01)
    assert abs(d1 - d2) < 1e-10, f'标量函数与类方法不一致: {d1} vs {d2}'

from src.pinn.loss_function import PINNLossFunction
from src.config_loader import get_config
config = get_config()
loss_fn = PINNLossFunction(config, mode='pretrain')
print('PDD公式一致性验证通过（PINNLossFunction初始化时自动验证）')

print('\n所有验证通过！重构后代码功能正常。')
