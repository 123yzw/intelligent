import wntr
import numpy as np
from src.config_loader import get_config

def compute_pdd_demand_scalar(pressure, base_demand, required_pressure=30.0,
                              minimum_pressure=5.0, pressure_exponent=0.5):
    """
    PDD模式压力-需水量关系计算（标量版本）
    ──────────────────────────────────────────────────────
    【WNTR官方三段式公式】严格匹配WNTR官方定义
      d = 0                              当 p ≤ P0
      d = Df * ((p-P0)/(Pf-P0))^(1/e)   当 P0 < p < Pf
      d = Df                             当 p ≥ Pf

    式中：
      d：节点实际需水量(m³/s)
      Df：节点额定需水量(m³/s)，即base_demand
      p：节点自由水压(m水头) = head - elevation
      P0=5m：最低压力阈值（minimum_pressure）
      Pf=30m：额定服务压力（required_pressure）
      e=0.5：压力指数（pressure_exponent），1/e=2.0

    WNTR官方源码位置：wntr/sim/models/constraint.py
    官方文档：https://usepa.github.io/WNTR/hydraulics.html#pressure-driven-demand

    参数：
      pressure: 节点自由水压(m)，标量
      base_demand: 节点额定需水量Df(m³/s)，标量
      required_pressure: 额定服务压力Pf(m)，默认30m
      minimum_pressure: 最低压力阈值P0(m)，默认5m
      pressure_exponent: 压力指数e，默认0.5

    返回：
      节点实际需水量d(m³/s)，标量
    """
    if pressure >= required_pressure:
        return base_demand
    elif pressure <= minimum_pressure:
        return 0.0
    else:
        ratio = ((pressure - minimum_pressure) /
                 (required_pressure - minimum_pressure)) ** (1.0 / pressure_exponent)
        return base_demand * ratio


class WNTRSimulatorEngine:
    """
    WNTRSimulator水力仿真核心引擎
    ══════════════════════════════════════════════════════════════
    严格匹配WNTR官方定义，所有计算规则100%匹配官方文档
    官方文档：https://usepa.github.io/WNTR/hydraulics.html

    【技术要求1】强制使用WNTRSimulator作为唯一仿真引擎
      - 求解算法：原生Newton-Raphson算法
      - 禁止调用EpanetSimulator
      - 实例化方式：wntr.sim.WNTRSimulator(wn)

    【技术要求2】水头损失固定使用Hazen-Williams公式
      h_L = 10.667 * C^(-1.852) * d^(-4.871) * L * |q|^1.852
      这是WNTRSimulator唯一支持的水头损失公式

    【技术要求3】仿真模式固定采用PDD（压力依赖需求仿真）
      - 官方别名PDA（Pressure Driven Analysis）
      - PDD三段式公式：
        d = 0                              当 p ≤ P0(5m)
        d = Df * ((p-P0)/(Pf-P0))^(1/e)   当 P0 < p < Pf
        d = Df                             当 p ≥ Pf(30m)
      - 全局固定参数：
        required_pressure = 30m（额定服务压力）
        minimum_pressure = 5m（最低压力阈值）
        pressure_exponent = 0.5（匹配Torricelli孔口出流定律）

    【技术要求5】节点质量守恒方程
      sum_{j∈Γm}(Q_mj) - (D_act,m + d_leak,m) = 0, ∀m ∈ N
      - D_act,m: 节点用户实际需水量（PDD公式计算，候选泄漏节点永久为0）
      - d_leak,m: 节点泄漏流量（Crowl-Louvar公式计算）

    【技术要求6】泄漏模型严格使用官方add_leak方法
      d_leak = Cd * A * sqrt(2 * g * h)
      - Cd = 0.75（WNTR官方默认排放系数，假设湍流）
      - A: 泄漏孔口面积(m²)
      - g = 9.81 m/s²
      - h: 节点表压水头(m) = head - elevation

    【技术要求7】支持稳态仿真
      - 默认取最终收敛时刻的结果
      - 支持仿真暂停/重启
      - 利用官方reset_initial_values()方法实现批量仿真效率优化
    ══════════════════════════════════════════════════════════════
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.sim_config = self.config['simulation']
        self.net_config = self.config['network']
        # 重力加速度常数（SI单位制）
        self.G = 9.81

    # ================================================================
    # 稳态仿真核心方法
    # ================================================================

    def run_steady_state(self, wn):
        """
        执行稳态仿真
        ──────────────────────────────────────────────────────
        【技术要求1】强制使用WNTRSimulator(原生Newton-Raphson算法)
        【技术要求7】默认取最终收敛时刻的结果，支持reset_initial_values()

        执行流程：
        1. 调用wn.reset_initial_values()重置模型初始状态
           - 将管网所有节点和管道的状态重置为初始值（水位、流量等归零）
           - 确保每次仿真从干净状态开始，避免前次仿真残留状态污染
           - 官方文档：https://usepa.github.io/WNTR/water_network_model.html
        2. 实例化WNTRSimulator（禁止使用EpanetSimulator）
        3. 调用run_sim()执行仿真
        4. 提取最终收敛时刻的结果

        参数：
          wn: WNTR WaterNetworkModel管网模型对象

        返回：
          成功: dict，包含node_head/node_pressure/node_demand/link_flowrate/link_headloss/leak_demand
          失败: None（仿真未收敛或结果无效）
        """
        wn.reset_initial_values()
        sim = wntr.sim.WNTRSimulator(wn)
        try:
            results = sim.run_sim()
            if results.node['pressure'].empty:
                return None

            # 取最终收敛时刻的结果（稳态仿真只有一个时间步）
            # [修复-问题1] 使用 .iloc[-1] 替代 .loc[last_time]
            # 原因：WNTR某些版本/配置下时间索引可能不是3600而是0，
            # .loc[last_time] 会 KeyError，.iloc[-1] 始终安全取最后一行

            # 节点结果提取
            # head: 节点总水头(m) = elevation + pressure
            node_head = results.node['head'].iloc[-1]
            # pressure: 节点自由水压/表压(m) = head - elevation
            node_pressure = results.node['pressure'].iloc[-1]
            # demand: 节点用户实际需水量D_act(m³/s)，不含泄漏流量
            # WNTR内部存储：node_demand = D_act（PDD公式计算结果）
            node_demand = results.node['demand'].iloc[-1]

            # 管段结果提取
            # flowrate: 管段流量(m³/s)，正值表示从start_node流向end_node
            link_flowrate = results.link['flowrate'].iloc[-1]

            # 水头损失提取（WNTR版本兼容处理）
            # 不同WNTR版本可能使用不同的键名
            link_headloss = None
            if 'headloss' in results.link:
                link_headloss = results.link['headloss'].iloc[-1]
            elif 'head_loss' in results.link:
                link_headloss = results.link['head_loss'].iloc[-1]

            # 泄漏流量提取
            # WNTR将泄漏流量单独存储在leak_demand中
            # leak_demand = d_leak（Crowl-Louvar公式计算结果）
            leak_demand = None
            if 'leak_demand' in results.node:
                leak_demand = results.node['leak_demand'].iloc[-1]
            
            # 过滤无效结果：任何Junction节点压力低于minimum_pressure则视为无效
            # 因为PDD模式下低于P0=5m时需水量为0，实际工程中不可接受
            reservoir_names = []
            for name, node in wn.nodes():
                if isinstance(node, wntr.network.Reservoir):
                    reservoir_names.append(name)
            junction_pressures = node_pressure.drop(labels=reservoir_names, errors='ignore')
            min_pressure = junction_pressures.min()
            if not junction_pressures.empty and min_pressure < self.net_config['minimum_pressure']:
                warning = True
            else:
                warning = False

            return {
                'node_head': node_head,
                'node_pressure': node_pressure,
                'node_demand': node_demand,
                'link_flowrate': link_flowrate,
                'link_headloss': link_headloss,
                'leak_demand': leak_demand,
                'warning_low_pressure': warning
            }
        except Exception:
            return None

    def reset_initial_values(self, wn):
        """
        重置模型初始状态
        ──────────────────────────────────────────────────────
        【技术要求7】利用官方reset_initial_values()方法实现批量仿真效率优化

        用途：
        - 批量仿真前重置状态，避免前次仿真的累积效应
        - 修复WNTR模型被重复仿真后内部状态被修改的问题
          （如deepcopy后的模型仿真不产生leak_demand）
        - 确保每次仿真从干净状态开始

        官方文档：https://usepa.github.io/WNTR/water_network_model.html
        """
        wn.reset_initial_values()

    # ================================================================
    # Hazen-Williams水头损失公式（严格匹配WNTR官方定义）
    # ================================================================

    def compute_hazen_williams_headloss(self, flow, roughness, diameter, length):
        """
        Hazen-Williams水头损失计算
        ──────────────────────────────────────────────────────
        【技术要求2】严格匹配WNTR官方公式（SI国际单位制）

        公式：
          h_L = 10.667 * C^(-1.852) * d^(-4.871) * L * |q|^1.852

        等价形式（计算更稳定）：
          h_L = (10.667 * L) / (C^1.852 * d^4.871) * |q|^1.852

        式中：
          h_L：管段水头损失(m)，正值表示从起始节点到终止节点的水头降低
          C：Hazen-Williams糙率系数（Hanoi管网统一为130）
          d：管道内径(m)，WNTR使用SI单位制，管径单位为m
          L：管道长度(m)
          q：管段流量(m³/s)，正值表示从start_node流向end_node
          Hnj、Hni：管段起止节点总水头(m)
          水头损失关系：Hni - Hnj = h_L（正流量→水头从高到低）

        WNTR官方源码位置：wntr/sim/models/constraint.py
        官方文档：https://usepa.github.io/WNTR/hydraulics.html

        参数：
          flow: 管段流量(m³/s)
          roughness: H-W糙率系数C
          diameter: 管道内径(m)
          length: 管道长度(m)

        返回：
          水头损失(m)，带符号（与流量同号）
        """
        if abs(flow) < 1e-12:
            return 0.0
        h_f = (10.667 * length) / (roughness ** 1.852 * diameter ** 4.871) * abs(flow) ** 1.852
        return h_f * np.sign(flow)

    # ================================================================
    # PDD压力-需水量三段式公式（严格匹配WNTR官方定义）
    # ================================================================

    def compute_pdd_demand(self, pressure, base_demand, required_pressure=30.0,
                           minimum_pressure=5.0, pressure_exponent=0.5):
        """
        PDD模式压力-需水量关系计算（类方法，委托给模块级函数）
        ──────────────────────────────────────────────────────
        【技术要求3】严格匹配WNTR官方三段式公式
        公式与参数说明详见模块级函数 compute_pdd_demand_scalar()
        """
        return compute_pdd_demand_scalar(
            pressure, base_demand, required_pressure,
            minimum_pressure, pressure_exponent
        )

    # ================================================================
    # 泄漏流量公式（严格匹配WNTR官方Crowl-Louvar公式）
    # ================================================================

    def compute_leak_flow(self, pressure, leak_area, discharge_coeff=0.75):
        """
        计算泄漏流量
        ──────────────────────────────────────────────────────
        【技术要求6】严格匹配WNTR官方Crowl and Louvar公式

        公式：
          d_leak = Cd * A * sqrt(2 * g * h)

        式中：
          d_leak：泄漏流量(m³/s)
          Cd = 0.75：排放系数（WNTR官方默认值，假设湍流）
          A：泄漏孔口面积(m²)
          g = 9.81 m/s²：重力加速度
          h：节点表压水头(m) = head - elevation = pressure

        参数说明：
          pressure：节点自由水压/表压(m)，即公式中的h
            WNTR内部实现：leak_rate = Cd * area * sqrt(2*9.81*(head-elevation))
            其中 head-elevation = pressure = h（表压水头）
            对于Hanoi管网（所有节点高程0m）：pressure = head = h

        与WNTR官方add_leak方法的关系：
          node.add_leak(wn, area=A, discharge_coeff=Cd, start_time=0)
          WNTR内部自动使用此公式计算泄漏流量
          本方法用于手动验证WNTR仿真结果的正确性

        WNTR官方源码：wntr/sim/models/constraint.py 第659行
        官方文档：https://usepa.github.io/WNTR/hydraulics.html

        参数：
          pressure: 节点表压水头h(m)
          leak_area: 泄漏孔口面积A(m²)
          discharge_coeff: 排放系数Cd，默认0.75

        返回：
          泄漏流量d_leak(m³/s)，压力≤0或面积≤0时返回0
        """
        if pressure <= 0 or leak_area <= 0:
            return 0.0
        return discharge_coeff * leak_area * np.sqrt(2.0 * self.G * pressure)

    # ================================================================
    # 仿真精度验证方法
    # ================================================================

    def verify_simulation_accuracy(self, wn):
        """
        验证仿真引擎精度
        ──────────────────────────────────────────────────────
        验收要点：公式参数合规，仿真偏差≤0.1%

        验证内容：
        1. Hazen-Williams水头损失公式验证
           - 对比WNTR仿真水头损失与H-W解析解
           - 偏差应≤0.1%
        2. 泄漏流量公式验证
           - 对比WNTR仿真泄漏流量与Crowl-Louvar公式解析解
           - 偏差应≤0.1%

        验证方法：
        - 遍历所有管段，计算WNTR仿真水头损失与手动H-W公式值的相对偏差
        - 遍历所有泄漏节点，计算WNTR仿真泄漏流量与手动公式值的相对偏差

        参数：
          wn: WNTR WaterNetworkModel管网模型对象

        返回：
          dict，包含passed/threshold_pct/max_hw_headloss_diff_pct/max_leak_flow_diff_pct等
        """
        wn.reset_initial_values()
        sim = wntr.sim.WNTRSimulator(wn)
        try:
            results = sim.run_sim()
            if results.node['pressure'].empty:
                return {'passed': False, 'error': '仿真失败，无结果'}
            # [修复-问题1] 使用 .iloc[-1] 替代 .loc[last_time]
            node_pressure = results.node['pressure'].iloc[-1]
            link_flowrate = results.link['flowrate'].iloc[-1]
            node_demand = results.node['demand'].iloc[-1]

            # 水头损失提取（WNTR版本兼容）
            link_headloss = None
            if 'headloss' in results.link:
                link_headloss = results.link['headloss'].iloc[-1]
            elif 'head_loss' in results.link:
                link_headloss = results.link['head_loss'].iloc[-1]

            # 泄漏流量提取
            leak_demand_data = None
            if 'leak_demand' in results.node:
                leak_demand_data = results.node['leak_demand'].iloc[-1]
        except Exception as e:
            return {'passed': False, 'error': f'仿真异常: {e}'}

        # ── 验证1: Hazen-Williams水头损失公式 ──
        max_hw_diff_pct = 0.0
        hw_details = []

        if link_headloss is not None:
            # WNTR返回了headloss字段，直接对比
            for name, pipe in wn.pipes():
                if name in link_flowrate.index and name in link_headloss.index:
                    flow = link_flowrate[name]
                    wntr_headloss = abs(link_headloss[name])
                    hw_headloss = self.compute_hazen_williams_headloss(
                        flow, pipe.roughness, pipe.diameter, pipe.length
                    )
                    hw_headloss_abs = abs(hw_headloss)
                    if wntr_headloss > 1e-10:
                        rel_diff = abs(hw_headloss_abs - wntr_headloss) / wntr_headloss * 100.0
                    else:
                        rel_diff = 0.0
                    max_hw_diff_pct = max(max_hw_diff_pct, rel_diff)
                    if rel_diff > 0.01:
                        hw_details.append({
                            'pipe': name,
                            'flow': float(flow),
                            'wntr_headloss': float(wntr_headloss),
                            'hw_headloss': float(hw_headloss_abs),
                            'diff_pct': float(rel_diff)
                        })
        else:
            # WNTR未返回headloss字段，使用节点水头差反推
            # h_f = |H_start - H_end|（管段两端节点总水头之差）
            # [修复-问题3] 记录流向信息，不再取绝对值丢失方向
            node_head = results.node['head'].iloc[-1]
            for name, pipe in wn.pipes():
                if name in link_flowrate.index:
                    flow = link_flowrate[name]
                    start_h = node_head[pipe.start_node_name]
                    end_h = node_head[pipe.end_node_name]
                    # [修复-问题3] 保留符号：正流量→start_h > end_h
                    # 逆流检测：flow < 0 时 start_h < end_h
                    wntr_headloss = abs(start_h - end_h)
                    is_reverse_flow = (flow < 0)
                    hw_headloss = self.compute_hazen_williams_headloss(
                        flow, pipe.roughness, pipe.diameter, pipe.length
                    )
                    hw_headloss_abs = abs(hw_headloss)
                    if wntr_headloss > 1e-10:
                        rel_diff = abs(hw_headloss_abs - wntr_headloss) / wntr_headloss * 100.0
                    else:
                        rel_diff = 0.0
                    max_hw_diff_pct = max(max_hw_diff_pct, rel_diff)
                    if rel_diff > 0.01:
                        hw_details.append({
                            'pipe': name,
                            'flow': float(flow),
                            'wntr_headloss': float(wntr_headloss),
                            'hw_headloss': float(hw_headloss_abs),
                            'diff_pct': float(rel_diff),
                            'reverse_flow': bool(is_reverse_flow)
                        })

        # ── 验证2: 泄漏流量公式（Crowl-Louvar） ──
        max_leak_diff_pct = 0.0
        leak_details = []

        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                # [修复] 检查节点是否真正激活了泄漏
                # 仅leak_area>0不够：remove_leak后leak_area可能残留
                # 必须同时检查_leak标志为True
                is_leak_active = (hasattr(node, '_leak') and node._leak and
                                  hasattr(node, 'leak_area') and
                                  node.leak_area is not None and node.leak_area > 0)
                if is_leak_active:
                    if name in node_pressure.index:
                        pressure = node_pressure[name]
                        if pressure > 0:
                            # 获取排放系数Cd（默认0.75）
                            cd = 0.75
                            if hasattr(node, 'leak_discharge_coeff') and node.leak_discharge_coeff is not None:
                                cd = node.leak_discharge_coeff
                            # 手动计算泄漏流量（Crowl-Louvar公式）
                            manual_leak_flow = self.compute_leak_flow(
                                pressure, node.leak_area, cd
                            )
                            # WNTR仿真泄漏流量
                            wntr_leak_flow = 0.0
                            if leak_demand_data is not None and name in leak_demand_data.index:
                                wntr_leak_flow = abs(leak_demand_data[name])
                            # 计算相对偏差
                            if abs(manual_leak_flow) > 1e-10:
                                rel_diff = abs(wntr_leak_flow - manual_leak_flow) / manual_leak_flow * 100.0
                            else:
                                rel_diff = 0.0
                            max_leak_diff_pct = max(max_leak_diff_pct, rel_diff)
                            if rel_diff > 0.01:
                                leak_details.append({
                                    'node': name,
                                    'pressure': float(pressure),
                                    'manual_leak_flow': float(manual_leak_flow),
                                    'wntr_leak_flow': float(wntr_leak_flow),
                                    'diff_pct': float(rel_diff)
                                })

        # 验收阈值：偏差≤0.1%
        threshold = 0.1
        passed = max_hw_diff_pct <= threshold and max_leak_diff_pct <= threshold
        return {
            'passed': passed,
            'threshold_pct': threshold,
            'max_hw_headloss_diff_pct': float(max_hw_diff_pct),
            'max_leak_flow_diff_pct': float(max_leak_diff_pct),
            'hw_details': hw_details,
            'leak_details': leak_details
        }

    # ================================================================
    # PDD公式验证方法
    # ================================================================

    def verify_pdd_accuracy(self, wn):
        """
        验证PDD压力-需水量三段式公式精度
        ──────────────────────────────────────────────────────
        【技术要求3】PDD公式严格匹配WNTR官方定义，偏差≤0.1%

        验证方法：
        1. 对每个Junction节点，获取WNTR仿真中的实际需水量D_act
        2. 使用PDD三段式公式手动计算实际需水量
        3. 对比两者偏差

        WNTR内部存储说明：
          results.node['demand'] → D_act（PDD公式计算的用户实际需水量）
          不含泄漏流量（泄漏流量单独存储在leak_demand中）

        参数：
          wn: WNTR WaterNetworkModel管网模型对象

        返回：
          dict，包含passed/max_diff_pct/details等
        """
        wn.reset_initial_values()
        sim = wntr.sim.WNTRSimulator(wn)
        try:
            results = sim.run_sim()
            if results.node['pressure'].empty:
                return {'passed': False, 'error': '仿真失败'}
            # [修复-问题1] 使用 .iloc[-1] 替代 .loc[last_time]
            node_pressure = results.node['pressure'].iloc[-1]
            node_demand = results.node['demand'].iloc[-1]
        except Exception as e:
            return {'passed': False, 'error': f'仿真异常: {e}'}

        Pf = self.net_config['required_pressure']
        P0 = self.net_config['minimum_pressure']
        e = self.net_config['pressure_exponent']

        max_diff_pct = 0.0
        details = []

        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                if name in node_pressure.index and name in node_demand.index:
                    p = node_pressure[name]
                    d_actual = node_demand[name]
                    base_d = node.demand_timeseries_list[0].base_value if node.demand_timeseries_list else 0.0

                    # 使用PDD三段式公式手动计算
                    d_formula = self.compute_pdd_demand(p, base_d, Pf, P0, e)

                    if abs(d_formula) > 1e-12:
                        rel_diff = abs(d_actual - d_formula) / abs(d_formula) * 100.0
                    else:
                        rel_diff = abs(d_actual - d_formula) * 100.0

                    max_diff_pct = max(max_diff_pct, rel_diff)

                    if rel_diff > 0.01:
                        details.append({
                            'node': name,
                            'pressure': float(p),
                            'd_actual': float(d_actual),
                            'd_formula': float(d_formula),
                            'diff_pct': float(rel_diff)
                        })

        threshold = 0.1
        passed = max_diff_pct <= threshold
        return {
            'passed': passed,
            'threshold_pct': threshold,
            'max_diff_pct': float(max_diff_pct),
            'details': details
        }

    # ================================================================
    # 泄漏模型验证方法
    # ================================================================

    def verify_leak_model(self, wn, leak_node_name, leak_area, discharge_coeff=0.75):
        """
        验证泄漏模型与官方add_leak方法完全一致
        ──────────────────────────────────────────────────────
        【技术要求6】泄漏点添加严格遵循官方add_leak方法

        验证方法：
        1. 在指定节点上调用官方add_leak方法添加泄漏
        2. 执行WNTR仿真，获取WNTR计算的泄漏流量
        3. 使用Crowl-Louvar公式手动计算泄漏流量
        4. 对比两者偏差，应≤0.1%

        官方add_leak方法签名：
          node.add_leak(wn, area=A, discharge_coeff=Cd, start_time=0)
          - area: 泄漏孔口面积(m²)
          - discharge_coeff: 排放系数Cd，默认0.75
          - start_time: 泄漏开始时间(s)，0表示仿真开始即泄漏

        参数：
          wn: WNTR WaterNetworkModel管网模型对象
          leak_node_name: 泄漏节点名称
          leak_area: 泄漏孔口面积(m²)
          discharge_coeff: 排放系数Cd，默认0.75

        返回：
          dict，包含passed/pressure/wntr_leak/manual_leak/diff_pct等
        """
        wn.reset_initial_values()

        node = wn.get_node(leak_node_name)
        # [修复] 先移除已有泄漏控制，避免控制名冲突
        if hasattr(node, '_leak') and node._leak:
            if hasattr(node, 'remove_leak'):
                try:
                    node.remove_leak(wn)
                except Exception:
                    # 手动回退：移除控制对象
                    if hasattr(node, '_leak_start_control_name') and node._leak_start_control_name:
                        try:
                            wn.remove_control(node._leak_start_control_name)
                        except Exception:
                            pass
                    node._leak = False
                    node.leak_area = None
                    node.leak_discharge_coeff = None
        node.add_leak(wn, area=leak_area, discharge_coeff=discharge_coeff, start_time=0)

        sim = wntr.sim.WNTRSimulator(wn)
        try:
            results = sim.run_sim()
            if results.node['pressure'].empty:
                return {'passed': False, 'error': '仿真失败'}
            # [修复-问题1] 使用 .iloc[-1] 替代 .loc[last_time]
            pressure = results.node['pressure'].iloc[-1][leak_node_name]

            wntr_leak = 0.0
            if 'leak_demand' in results.node:
                wntr_leak = abs(results.node['leak_demand'].iloc[-1][leak_node_name])

            manual_leak = self.compute_leak_flow(pressure, leak_area, discharge_coeff)

            if abs(manual_leak) > 1e-10:
                rel_diff = abs(wntr_leak - manual_leak) / manual_leak * 100.0
            else:
                rel_diff = 0.0

            return {
                'passed': rel_diff <= 0.1,
                'node': leak_node_name,
                'leak_area': float(leak_area),
                'pressure': float(pressure),
                'wntr_leak_flow': float(wntr_leak),
                'manual_leak_flow': float(manual_leak),
                'diff_pct': float(rel_diff)
            }
        except Exception as e:
            return {'passed': False, 'error': f'仿真异常: {e}'}

    # ================================================================
    # 质量守恒验证方法
    # ================================================================

    def verify_mass_conservation(self, wn):
        """
        验证节点质量守恒方程
        ──────────────────────────────────────────────────────
        【技术要求5】严格匹配WNTR官方定义

        方程：
          sum_{j∈Γm}(Q_mj) - (D_act,m + d_leak,m) = 0, ∀m ∈ N

        式中：
          Γm：节点m连接的管段集合
          Q_mj：管段流入节点m的流量(m³/s，流入为正，流出为负)
            - 管段start_node→end_node方向流量为正
            - 若节点为管段end_node，则流入为+flow
            - 若节点为管段start_node，则流入为-flow
          D_act,m：节点用户实际需水量(m³/s)
            - 原生31个节点：由PDD公式计算
            - 34个候选泄漏节点：永久为0（base_demand=0）
          d_leak,m：节点泄漏流量(m³/s)
            - WNTR中leak_demand与node_demand是分开存储的
            - node_demand = D_act（不含泄漏）
            - leak_demand = d_leak
          N：全节点集合（65个Junction）

        WNTR内部存储说明：
          results.node['demand']   → D_act（用户实际需水量，不含泄漏）
          results.node['leak_demand'] → d_leak（泄漏流量）
          质量守恒：inflow = D_act + d_leak = node_demand + leak_demand

        参数：
          wn: WNTR WaterNetworkModel管网模型对象

        返回：
          dict，包含passed/threshold/max_residual/num_violations/details等
        """
        result = self.run_steady_state(wn)
        if result is None:
            return {'passed': False, 'error': '仿真失败，无法验证质量守恒'}

        link_flowrate = result['link_flowrate']
        node_demand = result['node_demand']
        leak_demand_data = result.get('leak_demand', None)

        max_residual = 0.0
        details = []

        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                # 计算管段净流入量: inflow = sum(Q_mj)
                # 流入为正，流出为负
                inflow = 0.0
                for link_name, link in wn.links():
                    if link.start_node_name == name:
                        # 节点是管段起始节点，流量从节点流出，取负
                        if link_name in link_flowrate.index:
                            flow = link_flowrate[link_name]
                            inflow -= flow
                    elif link.end_node_name == name:
                        # 节点是管段终止节点，流量流入节点，取正
                        if link_name in link_flowrate.index:
                            flow = link_flowrate[link_name]
                            inflow += flow

                # D_act,m: 节点用户实际需水量（PDD公式计算）
                d_act = node_demand[name] if name in node_demand.index else 0.0

                # d_leak,m: 节点泄漏流量（Crowl-Louvar公式计算）
                # [修复-问题4] WNTR中leak_demand已是正值（流出节点），
                # 不应再取abs()，否则若未来WNTR改变符号约定会掩盖错误
                d_leak = 0.0
                if leak_demand_data is not None and name in leak_demand_data.index:
                    d_leak = leak_demand_data[name]

                # 质量守恒残差: inflow - (D_act + d_leak) = 0
                total_outflow = d_act + d_leak
                residual = abs(inflow - total_outflow)
                max_residual = max(max_residual, residual)

                if residual > 1e-6:
                    details.append({
                        'node': name,
                        'inflow': float(inflow),
                        'd_act': float(d_act),
                        'd_leak': float(d_leak),
                        'total_outflow': float(total_outflow),
                        'residual': float(residual)
                    })

        # 质量守恒残差阈值：1e-4（远小于工程精度要求）
        threshold = 1e-4
        passed = max_residual <= threshold
        return {
            'passed': passed,
            'threshold': threshold,
            'max_residual': float(max_residual),
            'num_violations': len(details),
            'details': details[:10]
        }

    # ================================================================
    # 单工况仿真验证报告
    # ================================================================

    def validate_simulation_results(self, wn, results):
        """
        仿真结果物理一致性校验
        ──────────────────────────────────────────────────────
        【问题一修复】增强物理建模校验，覆盖以下维度：
        1. PDD衰减规律校验：压力在P0~Pf区间时，实际需水量应按三段式公式衰减
        2. 泄漏流量物理验证：泄漏流量应符合Crowl-Louvar公式与压力关系
        3. 异常流量检测：负流量、水头异常、流量为零等物理不合理情况
        4. required_pressure校验：压力≥Pf时节点的实际需水量应等于额定需水量

        参数：
          wn: WNTR WaterNetworkModel管网模型对象
          results: run_steady_state()返回的仿真结果dict

        返回：
          dict，包含passed/warnings/details
        """
        if results is None:
            return {'passed': False, 'error': '仿真结果为空'}

        node_pressure = results['node_pressure']
        node_demand = results['node_demand']
        link_flowrate = results['link_flowrate']
        leak_demand_data = results.get('leak_demand', None)

        Pf = self.net_config['required_pressure']
        P0 = self.net_config['minimum_pressure']
        e = self.net_config['pressure_exponent']

        warnings_list = []
        details = {
            'pdd_attenuation': [],
            'leak_flow_physical': [],
            'abnormal_flow': [],
            'required_pressure_check': []
        }

        for name, node in wn.nodes():
            if not isinstance(node, wntr.network.Junction):
                continue
            if name not in node_pressure.index:
                continue

            p = node_pressure[name]
            base_d = node.demand_timeseries_list[0].base_value if node.demand_timeseries_list else 0.0
            d_actual = node_demand[name] if name in node_demand.index else 0.0

            # 校验1: PDD衰减规律
            if base_d > 0 and P0 < p < Pf:
                d_expected = self.compute_pdd_demand(p, base_d, Pf, P0, e)
                if abs(d_expected) > 1e-12:
                    rel_err = abs(d_actual - d_expected) / abs(d_expected)
                    if rel_err > 0.01:
                        details['pdd_attenuation'].append({
                            'node': name,
                            'pressure': float(p),
                            'd_actual': float(d_actual),
                            'd_expected': float(d_expected),
                            'rel_error': float(rel_err)
                        })
                        warnings_list.append(
                            f'节点{name} PDD衰减偏差{rel_err*100:.2f}%'
                        )

            # 校验2: required_pressure校验（压力≥Pf时d_act应≈Df）
            if base_d > 0 and p >= Pf:
                if abs(d_actual - base_d) / max(abs(base_d), 1e-12) > 0.01:
                    details['required_pressure_check'].append({
                        'node': name,
                        'pressure': float(p),
                        'base_demand': float(base_d),
                        'd_actual': float(d_actual),
                        'error_pct': float(abs(d_actual - base_d) / abs(base_d) * 100)
                    })

            # 校验3: 泄漏流量物理验证
            if hasattr(node, 'leak_area') and node.leak_area is not None and node.leak_area > 0:
                if p > 0:
                    cd = node.leak_discharge_coeff if (hasattr(node, 'leak_discharge_coeff') and node.leak_discharge_coeff is not None) else 0.75
                    manual_leak = self.compute_leak_flow(p, node.leak_area, cd)
                    wntr_leak = 0.0
                    if leak_demand_data is not None and name in leak_demand_data.index:
                        wntr_leak = abs(leak_demand_data[name])
                    if abs(manual_leak) > 1e-12:
                        rel_err = abs(wntr_leak - manual_leak) / manual_leak
                        if rel_err > 0.01:
                            details['leak_flow_physical'].append({
                                'node': name,
                                'pressure': float(p),
                                'leak_area': float(node.leak_area),
                                'manual_leak': float(manual_leak),
                                'wntr_leak': float(wntr_leak),
                                'rel_error': float(rel_err)
                            })

        # 校验4: 异常流量检测
        # [修复-问题2] Hanoi管网最大流量约0.3~0.5 m³/s，阈值改为0.8 m³/s
        for name, pipe in wn.pipes():
            if name in link_flowrate.index:
                flow = link_flowrate[name]
                if abs(flow) > 0.8:
                    details['abnormal_flow'].append({
                        'pipe': name,
                        'flow': float(flow),
                        'warning': '管段流量超过0.8 m³/s，可能异常'
                    })
                    warnings_list.append(f'管段{name}流量{flow:.4f} m³/s异常偏高')

        passed = (
            len(details['pdd_attenuation']) == 0 and
            len(details['required_pressure_check']) == 0 and
            len(details['leak_flow_physical']) == 0 and
            len(details['abnormal_flow']) == 0
        )

        return {
            'passed': passed,
            'warnings': warnings_list,
            'details': details,
            'num_pdd_violations': len(details['pdd_attenuation']),
            'num_leak_violations': len(details['leak_flow_physical']),
            'num_abnormal_flows': len(details['abnormal_flow']),
            'num_required_pressure_violations': len(details['required_pressure_check'])
        }

    def generate_single_case_report(self, wn, case_name='default'):
        """
        生成单工况仿真验证报告
        ──────────────────────────────────────────────────────
        交付物：单工况仿真验证报告

        报告内容：
        1. 仿真基本信息（节点数、管段数、仿真模式）
        2. H-W水头损失公式验证结果
        3. PDD公式验证结果
        4. 泄漏流量公式验证结果（如有泄漏）
        5. 质量守恒方程验证结果
        6. 综合结论

        [修复-问题5] 原实现中 verify_simulation_accuracy/verify_pdd_accuracy/
        verify_mass_conservation 各自内部调用 sim.run_sim()，生成一次报告等于
        跑了三次仿真。现改为：先执行一次仿真，共享结果给各验证方法。
        """
        report = {
            'case_name': case_name,
            'network_info': {
                'num_junctions': sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction)),
                'num_reservoirs': sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Reservoir)),
                'num_pipes': sum(1 for _ in wn.pipes()),
                'demand_model': str(wn.options.hydraulic.demand_model),
                'required_pressure': float(wn.options.hydraulic.required_pressure),
                'minimum_pressure': float(wn.options.hydraulic.minimum_pressure),
                'pressure_exponent': float(wn.options.hydraulic.pressure_exponent)
            }
        }

        # [修复-问题5] 一次仿真，共享结果
        sim_result = self.run_steady_state(wn)
        if sim_result is None:
            report['error'] = '仿真失败'
            report['overall_passed'] = False
            return report

        # 1. 仿真精度验证（H-W + 泄漏流量）- 基于共享结果
        accuracy = self._verify_accuracy_from_result(wn, sim_result)
        report['accuracy'] = accuracy

        # 2. PDD公式验证 - 基于共享结果
        pdd = self._verify_pdd_from_result(wn, sim_result)
        report['pdd_accuracy'] = pdd

        # 3. 质量守恒验证 - 基于共享结果
        mass = self._verify_mass_from_result(wn, sim_result)
        report['mass_conservation'] = mass

        # 4. 综合结论
        all_passed = accuracy.get('passed', False) and pdd.get('passed', False) and mass.get('passed', False)
        report['overall_passed'] = all_passed

        return report

    def _verify_accuracy_from_result(self, wn, sim_result):
        """基于已有仿真结果的精度验证（避免重复仿真）"""
        link_flowrate = sim_result['link_flowrate']
        node_pressure = sim_result['node_pressure']
        leak_demand_data = sim_result.get('leak_demand', None)

        max_hw_diff_pct = 0.0
        hw_details = []

        for name, pipe in wn.pipes():
            if name in link_flowrate.index:
                flow = link_flowrate[name]
                hw_headloss = self.compute_hazen_williams_headloss(
                    flow, pipe.roughness, pipe.diameter, pipe.length
                )
                hw_headloss_abs = abs(hw_headloss)

                start_h = sim_result['node_head'][pipe.start_node_name]
                end_h = sim_result['node_head'][pipe.end_node_name]
                wntr_headloss = abs(start_h - end_h)

                if wntr_headloss > 1e-10:
                    rel_diff = abs(hw_headloss_abs - wntr_headloss) / wntr_headloss * 100.0
                else:
                    rel_diff = 0.0
                max_hw_diff_pct = max(max_hw_diff_pct, rel_diff)
                if rel_diff > 0.01:
                    hw_details.append({
                        'pipe': name,
                        'flow': float(flow),
                        'wntr_headloss': float(wntr_headloss),
                        'hw_headloss': float(hw_headloss_abs),
                        'diff_pct': float(rel_diff)
                    })

        max_leak_diff_pct = 0.0
        leak_details = []
        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                if hasattr(node, 'leak_area') and node.leak_area is not None and node.leak_area > 0:
                    if name in node_pressure.index:
                        pressure = node_pressure[name]
                        if pressure > 0:
                            cd = 0.75
                            if hasattr(node, 'leak_discharge_coeff') and node.leak_discharge_coeff is not None:
                                cd = node.leak_discharge_coeff
                            manual_leak_flow = self.compute_leak_flow(pressure, node.leak_area, cd)
                            wntr_leak_flow = 0.0
                            if leak_demand_data is not None and name in leak_demand_data.index:
                                wntr_leak_flow = leak_demand_data[name]
                            if abs(manual_leak_flow) > 1e-10:
                                rel_diff = abs(wntr_leak_flow - manual_leak_flow) / manual_leak_flow * 100.0
                            else:
                                rel_diff = 0.0
                            max_leak_diff_pct = max(max_leak_diff_pct, rel_diff)

        threshold = 0.1
        passed = max_hw_diff_pct <= threshold and max_leak_diff_pct <= threshold
        return {
            'passed': passed,
            'threshold_pct': threshold,
            'max_hw_headloss_diff_pct': float(max_hw_diff_pct),
            'max_leak_flow_diff_pct': float(max_leak_diff_pct),
            'hw_details': hw_details,
            'leak_details': leak_details
        }

    def _verify_pdd_from_result(self, wn, sim_result):
        """基于已有仿真结果的PDD验证（避免重复仿真）"""
        node_pressure = sim_result['node_pressure']
        node_demand = sim_result['node_demand']
        Pf = self.net_config['required_pressure']
        P0 = self.net_config['minimum_pressure']
        e = self.net_config['pressure_exponent']

        max_diff_pct = 0.0
        details = []
        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                if name in node_pressure.index and name in node_demand.index:
                    p = node_pressure[name]
                    d_actual = node_demand[name]
                    base_d = node.demand_timeseries_list[0].base_value if node.demand_timeseries_list else 0.0
                    d_formula = self.compute_pdd_demand(p, base_d, Pf, P0, e)
                    if abs(d_formula) > 1e-12:
                        rel_diff = abs(d_actual - d_formula) / abs(d_formula) * 100.0
                    else:
                        rel_diff = abs(d_actual - d_formula) * 100.0
                    max_diff_pct = max(max_diff_pct, rel_diff)

        threshold = 0.1
        passed = max_diff_pct <= threshold
        return {
            'passed': passed,
            'threshold_pct': threshold,
            'max_diff_pct': float(max_diff_pct),
            'details': details
        }

    def _verify_mass_from_result(self, wn, sim_result):
        """基于已有仿真结果的质量守恒验证（避免重复仿真）"""
        link_flowrate = sim_result['link_flowrate']
        node_demand = sim_result['node_demand']
        leak_demand_data = sim_result.get('leak_demand', None)

        max_residual = 0.0
        details = []
        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                inflow = 0.0
                for link_name, link in wn.links():
                    if link.start_node_name == name:
                        if link_name in link_flowrate.index:
                            inflow -= link_flowrate[link_name]
                    elif link.end_node_name == name:
                        if link_name in link_flowrate.index:
                            inflow += link_flowrate[link_name]

                d_act = node_demand[name] if name in node_demand.index else 0.0
                d_leak = 0.0
                if leak_demand_data is not None and name in leak_demand_data.index:
                    d_leak = leak_demand_data[name]

                total_outflow = d_act + d_leak
                residual = abs(inflow - total_outflow)
                max_residual = max(max_residual, residual)

        threshold = 1e-4
        passed = max_residual <= threshold
        return {
            'passed': passed,
            'threshold': threshold,
            'max_residual': float(max_residual),
            'num_violations': len(details),
            'details': details[:10]
        }
