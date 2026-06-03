import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import wntr
from src.network.hanoi_network import HanoiNetworkManager
import numpy as np

hn = HanoiNetworkManager()
wn = hn.build_extended_network()
wn.options.hydraulic.demand_model = 'PDA'
wn.options.hydraulic.required_pressure = 30
wn.options.hydraulic.minimum_pressure = 5
wn.options.hydraulic.pressure_exponent = 0.5
hn.add_leak('Leak_1', 1e-4)
sim = wntr.sim.WNTRSimulator(wn)
res = sim.run_sim()
print('Node result keys:', list(res.node.keys()))
last_t = res.node['demand'].index[-1]
leak_demand = res.node['demand'].loc[last_t, 'Leak_1']
leak_pressure = res.node['pressure'].loc[last_t, 'Leak_1']
print(f'Leak_1 demand={leak_demand:.8f}, pressure={leak_pressure:.4f}')
q_theory = 0.75 * 1e-4 * np.sqrt(2 * 9.81 * max(leak_pressure, 0))
print(f'Q_theory={q_theory:.8f}')
print(f'Diff={abs(leak_demand - q_theory)/max(abs(q_theory),1e-10)*100:.4f}%')
