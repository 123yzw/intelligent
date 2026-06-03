import numpy as np
import pickle
import os
import warnings
import wntr
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.lhs_sampler import LHSSampler
from src.simulation.result_ordering import extract_from_simulation
from src.config_loader import get_config


class FinetuneSampleGenerator:
    """
    带系统偏差的稀疏微调样本生成器
    ══════════════════════════════════════════════════════════════
    【2.5 功能描述】模拟工程实际中仿真模型与真实管网的系统偏差，
    生成符合真实现场监测场景的稀疏微调样本。

    【2.5.1 系统偏差设置规则】
      - 管道糙率系统偏差：H-W糙率系数统一调大10%
        标称值130 → 修正值143
        模拟工程中糙率估计偏小、管道实际结垢导致的仿真系统偏差
      - 仿真核心参数：PDD模式全局参数不变
        required_pressure=30m, minimum_pressure=5m, pressure_exponent=0.5
        与预训练样本生成逻辑完全一致
      - 测量噪声：对监测节点的水头数据添加1%~3%高斯白噪声
        模拟现场压力传感器的测量误差

    【2.5.2 稀疏监测设置】
      - 固定选取6个原生节点作为唯一监测点：
        Node2、Node5、Node10、Node15、Node20、Node30
        （需求文档附录1中"Node1"为水库节点，不可作为监测点，实际为Node2）
      - 仅保留上述6个节点的水头监测数据
        其余所有节点的水头、所有管段的流量数据全部屏蔽
        完全模拟工程现场监测点位稀疏的现状

    【2.5.3 样本设置】
      - 微调样本总量固定为100组有效样本
        正常工况70组 + 故障漏损工况30组
      - 故障场景覆盖不同泄漏位置、不同泄漏程度
      - 样本采用拉丁超立方采样生成，保证工况参数空间均匀覆盖
      - 样本仅用于PINN模型第二阶段微调，不参与预训练过程

    【验收要点】
      - 可正确生成100组带糙率偏差的稀疏微调样本
      - 仅保留6个监测节点数据，符合真实监测场景
    ══════════════════════════════════════════════════════════════
    """

    # 【2.5.2】固定6个原生监测节点
    # Node2(近水源)、Node5(主干)、Node10(环路)、Node15(支路)、Node20(远端)、Node30(末梢)
    MONITOR_NODES = ['2', '5', '10', '15', '20', '30']

    def __init__(self, config=None):
        """
        初始化微调样本生成器

        参数：
          config: 配置字典，默认从config.yaml加载
        """
        self.config = config or get_config()
        self.sim_config = self.config['simulation']
        self.net_config = self.config['network']
        # 微调采样器使用seed_offset=5000，避免与预训练样本重叠
        self.sampler = LHSSampler(self.config, seed_offset=5000)
        # 噪声随机数生成器，固定种子保证可复现
        # [修复-问题19] 水头和压力使用独立rng，避免共享引入人为相关
        self.rng = np.random.default_rng(self.sim_config['random_seed'] + 9999)
        self.rng_pressure = np.random.default_rng(self.sim_config['random_seed'] + 8888)

    def generate_finetune_samples(self, base_model_path):
        """
        生成100组带系统偏差的稀疏微调样本
        ──────────────────────────────────────────────────────
        【2.5.3】微调样本总量固定为100组有效样本
          - 正常工况70组
          - 故障漏损工况30组
          - 故障场景覆盖不同泄漏位置、不同泄漏程度

        采用过采样策略（1.3倍）确保100组有效样本：
          - 正常工况采样91组→取前70组有效样本
          - 故障工况采样39组→取前30组有效样本

        参数：
          base_model_path: 基础扩展管网Pickle文件路径

        返回：
          list[dict]，100组微调样本
        """
        target_normal = self.sim_config['num_finetune_normal']   # 70
        target_fault = self.sim_config['num_finetune_fault']     # 30
        target_total = target_normal + target_fault              # 100

        # 加载基础扩展管网模型
        mgr = HanoiNetworkManager(self.config)
        if not os.path.exists(base_model_path):
            mgr.load_original_hanoi()
            mgr.build_extended_network()
            os.makedirs(os.path.dirname(base_model_path), exist_ok=True)
            mgr.save_model(base_model_path)

        mgr.load_model(base_model_path)
        node_names = mgr.original_node_names
        leak_node_names = mgr.leak_node_names
        original_pipe_names = list(mgr.original_pipe_params.keys())

        # 过采样策略：采样1.3倍目标数量，确保有效样本足够
        oversample_factor = 1.3
        sample_normal = int(target_normal * oversample_factor)
        sample_fault = int(target_fault * oversample_factor)

        # 【2.5.3】拉丁超立方采样生成工况参数
        normal_samples = self.sampler.sample_normal_conditions(
            sample_normal, node_names, leak_node_names
        )
        fault_samples = self.sampler.sample_fault_conditions(
            sample_fault, node_names, leak_node_names
        )

        # 正常工况仿真
        normal_results = []
        print("生成微调正常工况样本...")
        for i in range(sample_normal):
            if len(normal_results) >= target_normal:
                break
            result = self._simulate_with_bias(
                base_model_path,
                normal_samples['demands'][i],
                normal_samples['reservoir_head'][i],
                None, 0.0, 0.0,
                node_names, leak_node_names, original_pipe_names
            )
            if result is not None:
                normal_results.append(result)

        # 故障工况仿真
        fault_results = []
        print("生成微调故障工况样本...")
        for i in range(sample_fault):
            if len(fault_results) >= target_fault:
                break
            result = self._simulate_with_bias(
                base_model_path,
                fault_samples['demands'][i],
                fault_samples['reservoir_head'][i],
                fault_samples['leak_location_id'][i],
                fault_samples['leak_relative_position'][i],
                fault_samples['leak_area'][i],
                node_names, leak_node_names, original_pipe_names
            )
            if result is not None:
                fault_results.append(result)

        # 截取目标数量
        normal_results = normal_results[:target_normal]
        fault_results = fault_results[:target_fault]

        # [修复-问题18] 样本不足时报警
        if len(normal_results) < target_normal:
            warnings.warn(
                f'正常工况有效样本不足: 需要{target_normal}组，'
                f'实际{len(normal_results)}组，建议增大过采样倍数',
                stacklevel=2
            )
        if len(fault_results) < target_fault:
            warnings.warn(
                f'故障工况有效样本不足: 需要{target_fault}组，'
                f'实际{len(fault_results)}组，建议增大过采样倍数',
                stacklevel=2
            )

        all_results = normal_results + fault_results
        self._save_finetune_samples(all_results, node_names, leak_node_names)
        print(f"微调样本生成完成: 正常{len(normal_results)}组, "
              f"故障{len(fault_results)}组, 总计{len(all_results)}组")
        return all_results

    def _simulate_with_bias(self, base_model_path, demands, reservoir_head,
                            leak_location_id, leak_relative_position, leak_area,
                            node_names, leak_node_names, original_pipe_names):
        """
        带糙率系统偏差的仿真
        ──────────────────────────────────────────────────────
        仿真流程：
        1. 加载基础模型（Pickle反序列化，避免模型污染）
        2. 【2.5.1】设置10%糙率系统偏差（130→143）
           模拟工程中糙率估计偏小、管道实际结垢导致的仿真系统偏差
        3. PDD参数与预训练一致
           required_pressure=30m, minimum_pressure=5m, pressure_exponent=0.5
        4. 设置节点需水量、水库水头
        5. 设置泄漏（如有）：严格遵循官方add_leak方法
        6. 执行WNTRSimulator稳态仿真
        7. 【2.5.1】对6个监测节点水头数据添加1%~3%高斯白噪声
           模拟现场压力传感器的测量误差
        8. 【2.5.2】仅保留6个监测节点数据，其余全部屏蔽
        """
        # 1. 加载基础模型（避免模型污染）
        try:
            with open(base_model_path, 'rb') as f:
                payload = pickle.load(f)
            if isinstance(payload, dict) and 'wn' in payload:
                wn = payload['wn']
            else:
                wn = payload
        except Exception as e:
            warnings.warn(f'加载基础模型失败: {e}', stacklevel=2)
            return None

        try:
            # 4. 设置原生31个节点的额定需水量
            for i, name in enumerate(node_names):
                try:
                    node = wn.get_node(name)
                    if isinstance(node, wntr.network.Junction):
                        if len(node.demand_timeseries_list) > 0:
                            node.demand_timeseries_list[0].base_value = float(demands[i])
                        else:
                            node.add_demand(base=float(demands[i]), pattern_name=None)
                except Exception:
                    pass

            # 4. 设置水库水头
            for name, node in wn.nodes():
                if isinstance(node, wntr.network.Reservoir):
                    node.base_head = float(reservoir_head)
                    break

            # 2. 【2.5.1】设置10%糙率系统偏差
            # 标称值130 × 偏差因子1.1 = 修正值143
            # 模拟工程中糙率估计偏小、管道实际结垢导致的仿真系统偏差
            # [修复-问题17] 从payload中读取original_pipe_params获取原始糙率
            bias_factor = self.net_config.get('roughness_bias_factor', 1.1)
            opp = payload.get('original_pipe_params', {}) if isinstance(payload, dict) else {}
            for pipe_id, pipe in wn.pipes():
                base_pipe_id = pipe_id.replace('_left', '').replace('_right', '')
                if base_pipe_id in opp:
                    original_roughness = opp[base_pipe_id]['roughness']
                else:
                    original_roughness = self._get_original_roughness(
                        wn, base_pipe_id, pipe.roughness
                    )
                pipe.roughness = original_roughness * bias_factor

            # 5. 设置泄漏（如有）
            if leak_location_id is not None and np.max(leak_location_id) > 0:
                location_idx = np.argmax(leak_location_id)
                num_original_nodes = len(node_names)

                if location_idx < num_original_nodes:
                    # ── 原生节点泄漏 ──
                    # 直接在对应节点调用add_leak方法
                    leak_node = node_names[location_idx]
                    wn.get_node(leak_node).add_leak(
                        wn, area=float(leak_area), discharge_coeff=0.75, start_time=0
                    )
                else:
                    # ── 管段中间泄漏 ──
                    # 调整管段长度：L_left = k × L_original, L_right = (1-k) × L_original
                    pipe_idx = location_idx - num_original_nodes
                    if pipe_idx < len(original_pipe_names):
                        pipe_id = original_pipe_names[pipe_idx]
                        leak_node_name = leak_node_names[pipe_idx]

                        k = np.clip(float(leak_relative_position), 0.05, 0.95)
                        try:
                            left_pipe = wn.get_link(f'{pipe_id}_left')
                            right_pipe = wn.get_link(f'{pipe_id}_right')
                            L_original = left_pipe.length + right_pipe.length
                            left_pipe.length = L_original * k
                            right_pipe.length = L_original * (1.0 - k)
                        except Exception:
                            pass

                        # 在候选泄漏节点上调用add_leak方法
                        wn.get_node(leak_node_name).add_leak(
                            wn, area=float(leak_area), discharge_coeff=0.75, start_time=0
                        )

            # 6. 执行WNTRSimulator稳态仿真
            wn.reset_initial_values()
            sim = wntr.sim.WNTRSimulator(wn)
            results = sim.run_sim()

            if results.node['pressure'].empty:
                return None

            ordered = extract_from_simulation(results)
            node_head_series = results.node['head'].iloc[-1]
            node_pressure = results.node['pressure'].iloc[-1]

            # 剔除无效样本：节点压力低于minimum_pressure(5m)
            reservoir_names = [name for name, n in wn.nodes()
                               if isinstance(n, wntr.network.Reservoir)]
            junction_pressures = node_pressure.drop(labels=reservoir_names, errors='ignore')
            if not junction_pressures.empty and junction_pressures.min() < self.net_config['minimum_pressure']:
                return None

            leak_demand_data = None
            if 'leak_demand' in results.node:
                leak_demand_data = results.node['leak_demand'].iloc[-1]

            # 7. 【2.5.1】对6个监测节点水头数据添加混合噪声
            # [修复-问题19] 水头和压力使用独立rng，物理上应独立
            monitor_heads = {}
            monitor_pressures = {}
            for node_name in self.MONITOR_NODES:
                if node_name in node_head_series.index:
                    head_val = float(node_head_series[node_name])
                    noise_level = self.rng.uniform(0.01, 0.03)
                    noise = self.rng.normal(0, abs(head_val) * noise_level)
                    if self.rng.random() < 0.05:
                        impulse_level = self.rng.uniform(0.05, 0.10)
                        noise += self.rng.choice([-1, 1]) * abs(head_val) * impulse_level
                    drift = self.rng.uniform(0.001, 0.005) * head_val
                    monitor_heads[node_name] = head_val + noise + drift

                if node_name in node_pressure.index:
                    pressure_val = float(node_pressure[node_name])
                    noise_level_p = self.rng_pressure.uniform(0.01, 0.03)
                    noise_p = self.rng_pressure.normal(0, abs(pressure_val) * noise_level_p)
                    if self.rng_pressure.random() < 0.05:
                        impulse_level_p = self.rng_pressure.uniform(0.05, 0.10)
                        noise_p += self.rng_pressure.choice([-1, 1]) * abs(pressure_val) * impulse_level_p
                    drift_p = self.rng_pressure.uniform(0.001, 0.005) * pressure_val
                    monitor_pressures[node_name] = pressure_val + noise_p + drift_p

            # 8. 【2.5.2】仅保留6个监测节点数据
            # 其余所有节点的水头、所有管段的流量数据全部屏蔽
            is_fault = leak_area > 0 if leak_location_id is not None else False

            return {
                'type': 'fault' if is_fault else 'normal',
                'demands': demands.astype(np.float32) if isinstance(demands, np.ndarray) else np.array(demands, dtype=np.float32),
                'reservoir_head': float(reservoir_head),
                'leak_location_id': leak_location_id.astype(np.float32) if leak_location_id is not None and isinstance(leak_location_id, np.ndarray) else (np.zeros(len(node_names) + len(leak_node_names), dtype=np.float32) if leak_location_id is None else np.array(leak_location_id, dtype=np.float32)),
                'leak_relative_position': float(leak_relative_position),
                'leak_area': float(leak_area),
                # 【2.5.2】仅保留6个监测节点水头数据（含噪声）
                'monitor_heads': monitor_heads,
                'monitor_pressures': monitor_pressures,
                # 完整仿真结果（用于内部验证，不参与微调训练）
                'node_head': ordered['node_head'],
                'node_pressure': ordered['node_pressure'],
                'link_flowrate': ordered['link_flowrate'],
                'leak_demand': ordered['leak_demand'],
                'node_index_names': ordered['node_index_names'],
            }
        except Exception:
            return None

    def _get_original_roughness(self, wn, base_pipe_id, current_roughness):
        """
        获取原始糙率值（回退方法）
        ──────────────────────────────────────────────────────
        【2.5.1】Hanoi管网所有管段糙率标称值统一为130
        微调样本糙率偏差 = 标称值130 × 偏差因子1.1 = 143

        [修复-问题17] 此方法仅作为回退，优先从original_pipe_params获取。
        当original_pipe_params中无对应管段时，使用config中的标称值。
        base_pipe_id和current_roughness参数保留用于未来扩展（不同糙率管段）。
        """
        return self.net_config.get('roughness_nominal', 130)

    def _save_finetune_samples(self, results, node_names, leak_node_names):
        """
        保存微调样本
        ──────────────────────────────────────────────────────
        保存内容：
          - monitor_heads: 6个监测节点水头数据（含噪声）(N, 6)
          - monitor_pressures: 6个监测节点压力数据（含噪声）(N, 6)
          - demands: 31个原生节点需水量 (N, 31)
          - reservoir_heads: 水库水头 (N,)
          - leak_location_ids: 65维one-hot泄漏位置 (N, 65)
          - leak_relative_positions: 管段泄漏相对位置k (N,)
          - leak_areas: 泄漏孔口面积(m²) (N,)
          - is_fault: 是否故障工况 (N,)
          - node_heads: 完整节点水头（内部验证用）(N, 66)
          - node_pressures: 完整节点压力（内部验证用）(N, 66)
          - link_flowrates: 完整管段流量（内部验证用）(N, 68)
          - leak_demands: 泄漏流量 (N, 66)
          - monitor_node_names: 监测节点名称列表
        """
        # [修复-问题20] 使用config中配置的路径，避免硬编码三层dirname
        data_dir = self.sim_config.get(
            'finetune_data_dir',
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                'data', 'finetune'
            )
        )
        os.makedirs(data_dir, exist_ok=True)

        if len(results) == 0:
            return

        # 6个监测节点水头数据（含1~3%高斯白噪声）
        monitor_head_data = np.array([
            [r['monitor_heads'].get(n, 0.0) for n in self.MONITOR_NODES]
            for r in results
        ], dtype=np.float32)

        monitor_pressure_data = np.array([
            [r['monitor_pressures'].get(n, 0.0) for n in self.MONITOR_NODES]
            for r in results
        ], dtype=np.float32)

        demands = np.vstack([r['demands'] for r in results]).astype(np.float32)
        reservoir_heads = np.array([r['reservoir_head'] for r in results], dtype=np.float32)
        leak_location_ids = np.vstack([r['leak_location_id'] for r in results]).astype(np.float32)
        leak_relative_positions = np.array([r['leak_relative_position'] for r in results], dtype=np.float32)
        leak_areas = np.array([r['leak_area'] for r in results], dtype=np.float32)
        is_fault = np.array([r['type'] == 'fault' for r in results])

        node_heads = np.vstack([r['node_head'] for r in results]).astype(np.float32)
        node_pressures = np.vstack([r['node_pressure'] for r in results]).astype(np.float32)
        link_flowrates = np.vstack([r['link_flowrate'] for r in results]).astype(np.float32)

        leak_demands_list = []
        for r in results:
            if r.get('leak_demand') is not None:
                leak_demands_list.append(r['leak_demand'])
            else:
                leak_demands_list.append(np.zeros_like(r['node_head']))
        leak_demands = np.vstack(leak_demands_list).astype(np.float32)

        np.savez_compressed(
            os.path.join(data_dir, 'finetune_samples.npz'),
            monitor_heads=monitor_head_data,
            monitor_pressures=monitor_pressure_data,
            demands=demands,
            reservoir_heads=reservoir_heads,
            leak_location_ids=leak_location_ids,
            leak_relative_positions=leak_relative_positions,
            leak_areas=leak_areas,
            is_fault=is_fault,
            node_heads=node_heads,
            node_pressures=node_pressures,
            link_flowrates=link_flowrates,
            leak_demands=leak_demands,
            monitor_node_names=np.array(self.MONITOR_NODES)
        )
        print(f"  微调样本已保存: {data_dir}")
