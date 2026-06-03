"""更严格的泄漏工况质量守恒验证"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wntr
import copy
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.simulator import WNTRSimulatorEngine
from src.config_loader import get_config


# 获取配置对象
config = get_config()
# 实例化管网管理
mgr = HanoiNetworkManager(config)
# 加载原始Hanoi 管网数据
mgr.load_original_hanoi()
# 构建扩展管网
mgr.build_extended_network()
# 实例化自定义仿真引擎
engine = WNTRSimulatorEngine()

# 管段中间泄漏 - 使用更大面积确保泄漏激活
wn = copy.deepcopy(mgr.wn_extended)
leak_node = wn.get_node('Leak_1')
leak_node.add_leak(wn, area=0.01, discharge_coeff=0.75, start_time=0)
left_pipe = wn.get_link('1_left')
right_pipe = wn.get_link('1_right')
L_orig = left_pipe.length + right_pipe.length
# 重新分配泄露位置
left_pipe.length = L_orig * 0.3
right_pipe.length = L_orig * 0.7

# 确认泄漏状态
print(f"Leak_1 leak_status: {leak_node._leak}")
print(f"Leak_1 leak_area: {leak_node.leak_area}")

sim = wntr.sim.WNTRSimulator(wn)
results = sim.run_sim()
# 取最后一个时间步的索引（假设为稳态模拟或单时段快照），用于分析最终时刻的流量平衡
t = results.node['pressure'].index[-1]


leak1_demand = results.node['demand'].loc[t, 'Leak_1']
leak1_leak = results.node['leak_demand'].loc[t, 'Leak_1'] if 'leak_demand' in results.node else 0
leak1_pressure = results.node['pressure'].loc[t, 'Leak_1']

print(f"\nLeak_1仿真结果:")
print(f"  pressure: {leak1_pressure:.4f}m")
print(f"  D_act (node_demand): {leak1_demand:.8f}")
print(f"  d_leak (leak_demand): {leak1_leak:.8f}")

# 计算净流入
leak1_inflow = 0.0
# 遍历所有管道
for link_name, link in wn.links():
    if link.end_node_name == 'Leak_1':
        leak1_inflow += results.link['flowrate'].loc[t, link_name]
    elif link.start_node_name == 'Leak_1':
        leak1_inflow -= results.link['flowrate'].loc[t, link_name]

print(f"  inflow: {leak1_inflow:.8f}")
print(f"  D_act + d_leak: {leak1_demand + abs(leak1_leak):.8f}")
print(f"  残差: {abs(leak1_inflow - (leak1_demand + abs(leak1_leak))):.2e}")

# 使用verify_mass_conservation质量守恒验证
result = engine.verify_mass_conservation(wn)
print(f"\nverify_mass_conservation结果:")
print(f"  passed: {result['passed']}")
print(f"  max_residual: {result['max_residual']:.2e}")
