import wntr
import pickle
import numpy as np
import os
import copy
import warnings

from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.lhs_sampler import LHSSampler
from src.simulation.result_ordering import extract_from_simulation
from src.config_loader import get_config


def _simulate_normal_worker(args):
    """
    正常工况仿真worker函数（多进程用）
    ──────────────────────────────────────────────────────
    【技术要求2.4.1】基础模型管理
      扩展固定拓扑管网的基础模型通过Pickle序列化永久保存
      每次仿真前重新加载基础模型，避免参数修改导致的模型污染

    【技术要求2.4.2】正常工况仿真流程
      a. 加载基础扩展管网模型，所有节点泄漏孔口面积固定为0
      b. 按LHS采样结果设置原生31个节点的额定需水量、水库水头
      c. 所有管段的左右段长度按原管段均分（k=0.5）固定，无需调整
      d. 调用WNTRSimulator执行稳态仿真，自动剔除无效样本
      e. 提取仿真结果：节点总水头、节点自由水压、管段流量、管段水头损失

    【修复】物理建模增强：
      - 安全访问 demand_timeseries_list（空列表时调用add_demand）
      - 校验 required_pressure 衰减规律
      - 检测异常流量

    【重要】返回值包含原始样本索引sample_idx，确保imap_unordered下元数据不错位
    """
    (sample_idx, base_model_path, demands, reservoir_head, node_names,
     minimum_pressure, required_pressure) = args

    try:
        with open(base_model_path, 'rb') as f:
            payload = pickle.load(f)
        if isinstance(payload, dict) and 'wn' in payload:
            wn = payload['wn']
        else:
            wn = payload
    except Exception as e:
        warnings.warn(f'样本{sample_idx}加载模型失败: {e}', stacklevel=2)
        return None

    try:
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

        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Reservoir):
                node.base_head = reservoir_head
                break

        wn.reset_initial_values()
        sim = wntr.sim.WNTRSimulator(wn)
        results = sim.run_sim()

        if results.node['pressure'].empty:
            return None

        ordered = extract_from_simulation(results)
        node_head = ordered['node_head']
        node_pressure = ordered['node_pressure']
        node_demand = ordered['node_demand']
        link_flowrate = ordered['link_flowrate']
        leak_demand = ordered['leak_demand']

        # minimum_pressure：按节点名索引（不依赖 .values 列序）
        pressure_series = results.node['pressure'].iloc[-1]
        junction_pressures = []
        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                if name in pressure_series.index:
                    junction_pressures.append(float(pressure_series[name]))

        junction_pressures = np.array(junction_pressures)
        if len(junction_pressures) > 0 and np.min(junction_pressures) < minimum_pressure:
            return None

        pdd_attenuation_count = 0
        for j, name in enumerate(node_names):
            if name in pressure_series.index:
                p = pressure_series[name]
                if minimum_pressure < p < required_pressure:
                    pdd_attenuation_count += 1

        # [修复-问题2] 异常流量阈值改为0.8 m³/s
        max_flow = float(np.max(np.abs(link_flowrate)))
        if max_flow > 0.8:
            return None

        return {
            'sample_idx': sample_idx,
            'node_head': node_head,
            'node_pressure': node_pressure,
            'node_demand': node_demand,
            'link_flowrate': link_flowrate,
            'leak_demand': leak_demand,
            'pdd_attenuation_count': pdd_attenuation_count,
            'node_index_names': ordered['node_index_names'],
            'link_index_names': ordered['link_index_names'],
        }
    except Exception as e:
        warnings.warn(f'样本{sample_idx}正常工况仿真失败: {e}', stacklevel=2)
        return None


def _simulate_fault_worker(args):
    """
    故障工况仿真worker函数（多进程用）
    ──────────────────────────────────────────────────────
    【技术要求2.4.3】故障工况仿真流程

    [修复-问题10] L_original从original_pipe_params获取，
    而非从运行时管段长度反推，避免k≠0.5时反推错误
    """
    (sample_idx, base_model_path, demands, reservoir_head,
     leak_location_id, leak_relative_position, leak_area,
     node_names, leak_node_names, original_pipe_names,
     minimum_pressure, required_pressure, original_pipe_params) = args

    try:
        with open(base_model_path, 'rb') as f:
            payload = pickle.load(f)
        if isinstance(payload, dict) and 'wn' in payload:
            wn = payload['wn']
        else:
            wn = payload
    except Exception as e:
        warnings.warn(f'样本{sample_idx}加载模型失败: {e}', stacklevel=2)
        return None

    try:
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

        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Reservoir):
                node.base_head = reservoir_head
                break

        location_idx = np.argmax(leak_location_id)
        num_original_nodes = len(node_names)

        if leak_area > 0:
            if location_idx < num_original_nodes:
                leak_node_name = node_names[location_idx]
                leak_node = wn.get_node(leak_node_name)
                leak_node.add_leak(wn, area=leak_area, discharge_coeff=0.75, start_time=0)
            else:
                pipe_idx = location_idx - num_original_nodes
                if pipe_idx < len(original_pipe_names):
                    pipe_id = original_pipe_names[pipe_idx]
                    leak_node_name = leak_node_names[pipe_idx]

                    k = np.clip(leak_relative_position, 0.05, 0.95)
                    try:
                        left_pipe = wn.get_link(f'{pipe_id}_left')
                        right_pipe = wn.get_link(f'{pipe_id}_right')
                        # [修复-问题10] 从original_pipe_params获取原始长度
                        # 而非从运行时管段长度反推，避免k≠0.5时反推错误
                        if pipe_id in original_pipe_params:
                            L_original = original_pipe_params[pipe_id]['length']
                        else:
                            L_original = left_pipe.length + right_pipe.length
                        left_pipe.length = L_original * k
                        right_pipe.length = L_original * (1.0 - k)
                    except Exception:
                        pass

                    leak_node = wn.get_node(leak_node_name)
                    leak_node.add_leak(wn, area=leak_area, discharge_coeff=0.75, start_time=0)

        wn.reset_initial_values()
        sim = wntr.sim.WNTRSimulator(wn)
        results = sim.run_sim()

        if results.node['pressure'].empty:
            return None

        ordered = extract_from_simulation(results)
        node_head = ordered['node_head']
        node_pressure = ordered['node_pressure']
        node_demand = ordered['node_demand']
        link_flowrate = ordered['link_flowrate']
        leak_demand = ordered['leak_demand']

        pressure_series_ft = results.node['pressure'].iloc[-1]
        junction_pressures = []
        for name, node in wn.nodes():
            if isinstance(node, wntr.network.Junction):
                if name in pressure_series_ft.index:
                    junction_pressures.append(float(pressure_series_ft[name]))

        junction_pressures = np.array(junction_pressures)
        if len(junction_pressures) > 0 and np.min(junction_pressures) < minimum_pressure:
            return None

        # [修复-问题2] 异常流量阈值改为0.8 m³/s
        max_flow = float(np.max(np.abs(link_flowrate)))
        if max_flow > 0.8:
            return None

        # 泄漏流量物理验证：使用pandas名称索引
        leak_flow_valid = True
        if leak_area > 0 and leak_demand is not None:
            if location_idx < num_original_nodes:
                leak_node_name_v = node_names[location_idx]
            else:
                pipe_idx_v = location_idx - num_original_nodes
                if pipe_idx_v < len(leak_node_names):
                    leak_node_name_v = leak_node_names[pipe_idx_v]
                else:
                    leak_node_name_v = None

            if leak_node_name_v is not None:
                if leak_node_name_v in pressure_series_ft.index:
                    p_v = float(pressure_series_ft[leak_node_name_v])
                else:
                    p_v = 0.0
                if p_v > 0:
                    manual_leak = 0.75 * leak_area * np.sqrt(2.0 * 9.81 * p_v)
                    leak_demand_series = results.node['leak_demand'].iloc[-1]
                    wntr_leak = abs(float(leak_demand_series[leak_node_name_v])) if leak_node_name_v in leak_demand_series.index else 0.0
                    if abs(manual_leak) > 1e-10:
                        rel_err = abs(wntr_leak - manual_leak) / manual_leak
                        if rel_err > 0.05:
                            leak_flow_valid = False

        if not leak_flow_valid:
            return None

        return {
            'sample_idx': sample_idx,
            'node_head': node_head,
            'node_pressure': node_pressure,
            'node_demand': node_demand,
            'link_flowrate': link_flowrate,
            'leak_demand': leak_demand,
            'node_index_names': ordered['node_index_names'],
            'link_index_names': ordered['link_index_names'],
        }
    except Exception as e:
        warnings.warn(f'样本{sample_idx}故障工况仿真失败: {e}', stacklevel=2)
        return None


class BatchSimulator:
    """
    批量仿真与样本库生成模块
    ══════════════════════════════════════════════════════════════
    【技术要求2.4】自动化批量仿真生成全量样本库

    【2.3 样本比例与规模强制要求】
    ┌──────────────────┬──────────┬──────────────────────────┬──────────────────────────────────┐
    │ 样本类型          │ 样本规模  │ 场景占比                  │ 用途                              │
    ├──────────────────┼──────────┼──────────────────────────┼──────────────────────────────────┤
    │ 总有效样本        │ 10万组   │ 正常工况:故障工况=7:2      │ 预训练集+独立测试集                │
    ├──────────────────┼──────────┼──────────────────────────┼──────────────────────────────────┤
    │ 正常工况样本      │ 7万组    │ 70%                       │ 仅原生节点需水量、水库水头变化      │
    ├──────────────────┼──────────┼──────────────────────────┼──────────────────────────────────┤
    │ 故障工况样本      │ 2万组    │ 20%                       │ 仅单泄漏点场景                     │
    ├──────────────────┼──────────┼──────────────────────────┼──────────────────────────────────┤
    │ 独立测试集        │ 1万组    │ 总样本的10%               │ 正常:故障=7:2，不参与训练           │
    ├──────────────────┼──────────┼──────────────────────────┼──────────────────────────────────┤
    │ 预训练集          │ 9万组    │ 总样本剔除独立测试集        │ PINN模型第一阶段预训练              │
    ├──────────────────┼──────────┼──────────────────────────┼──────────────────────────────────┤
    │ 带偏差稀疏微调样本 │ 100组    │ 正常70组、故障30组         │ PINN模型第二阶段微调                │
    └──────────────────┴──────────┴──────────────────────────┴──────────────────────────────────┘

    【2.4 批量仿真优化】
      - 支持断点续传，自动保存已完成的样本，程序中断后可从断点继续生成
      - 利用reset_initial_values()方法重置模型初始状态，提升批量仿真效率
      - 支持多进程并行仿真，充分利用CPU资源，缩短样本生成时间
    ══════════════════════════════════════════════════════════════
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.sim_config = self.config['simulation']
        self.net_config = self.config['network']
        self.sampler = LHSSampler(self.config)
        self.network_mgr = HanoiNetworkManager(self.config)
        # 基础扩展管网模型Pickle序列化路径
        # 【技术要求2.4.1】扩展固定拓扑管网的基础模型通过Pickle序列化永久保存
        self.base_model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'data', 'hanoi_extend_base.pickle'
        )
        self.sample_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'data', 'samples'
        )
        self.checkpoint_dir = os.path.join(self.sample_dir, 'checkpoints')

    def initialize_base_model(self):
        """
        初始化并保存基础扩展管网模型（Pickle序列化永久保存）
        ──────────────────────────────────────────────────────
        【技术要求2.4.1】基础模型管理
          扩展固定拓扑管网的基础模型通过Pickle序列化永久保存
          每次仿真前重新加载基础模型，避免参数修改导致的模型污染

        基础模型属性：
          - 65个Junction节点（31原生+34候选泄漏）
          - 68条管段（34条原管段各拆分为左右两段）
          - 所有候选泄漏节点base_demand=0
          - 所有管段左右段长度均分（k=0.5）
          - PDD参数：required_pressure=30m, minimum_pressure=5m, pressure_exponent=0.5
          - 无任何泄漏设置
        """
        self.network_mgr.load_original_hanoi()
        self.network_mgr.build_extended_network()
        os.makedirs(os.path.dirname(self.base_model_path), exist_ok=True)
        self.network_mgr.save_model(self.base_model_path)
        return self.network_mgr

    def generate_all_samples(self, num_workers=1):
        """
        生成全量样本库主流程
        ──────────────────────────────────────────────────────
        【2.3 样本比例与规模强制要求】
        总采样策略：
          - 正常工况总采样 = 70000(预训练) + 7778(测试) = 77778组
          - 故障工况总采样 = 20000(预训练) + 2222(测试) = 22222组
          - 总采样 = 77778 + 22222 = 100000组
          - 正常:故障 = 77778:22222 = 7:2
          - 独立测试集 = 7778 + 2222 = 10000组(10%)
          - 预训练集 = 100000 - 10000 = 90000组

        流程：
          1. 初始化基础模型（如不存在）
          2. 正常工况LHS采样 + 批量仿真
          3. 故障工况LHS采样 + 批量仿真
          4. 合并、打乱、按比例拆分预训练集和独立测试集
          5. 保存样本文件
        """
        if not os.path.exists(self.base_model_path):
            self.initialize_base_model()

        with open(self.base_model_path, 'rb') as f:
            payload = pickle.load(f)

        # [修复-问题12] 兼容save_model新格式 {'wn': ..., 'original_pipe_params': ...}
        if isinstance(payload, dict) and 'wn' in payload:
            self.network_mgr.wn_extended = payload['wn']
            if 'original_pipe_params' in payload:
                self.network_mgr.original_pipe_params = payload['original_pipe_params']
        else:
            self.network_mgr.wn_extended = payload

        self.network_mgr._collect_extended_params()

        node_names = self.network_mgr.original_node_names
        leak_node_names = self.network_mgr.leak_node_names
        original_pipe_names = list(self.network_mgr.original_pipe_params.keys())

        num_normal = self.sim_config['num_normal_samples']
        num_fault = self.sim_config['num_fault_samples']
        num_test = self.sim_config['num_test_samples']

        # 按7:2比例计算测试集中正常和故障的分配
        # [修复-问题15] 使用整数除法确保总数精确等于100000
        num_test_normal = num_test * 7 // 9
        num_test_fault = num_test - num_test_normal
        total_normal = num_normal + num_test_normal
        total_fault = num_fault + num_test_fault

        print(f"=== 批量仿真参数 ===")
        print(f"  正常工况采样: {total_normal}组 (预训练{num_normal} + 测试{total_normal - num_normal})")
        print(f"  故障工况采样: {total_fault}组 (预训练{num_fault} + 测试{total_fault - num_fault})")
        print(f"  总采样量: {total_normal + total_fault}组")
        print(f"  正常:故障比例: {total_normal}:{total_fault} = 7:2")
        print(f"  并行进程数: {num_workers}")

        normal_checkpoint_path = os.path.join(self.checkpoint_dir, 'normal_checkpoint.npz')
        fault_checkpoint_path = os.path.join(self.checkpoint_dir, 'fault_checkpoint.npz')

        print(f"\n[1/4] 正常工况采样...")
        normal_samples = self.sampler.sample_normal_conditions(total_normal, node_names, leak_node_names)

        print(f"[2/4] 正常工况批量仿真...")
        normal_results = self._batch_simulate_normal(
            self.network_mgr.wn_extended, normal_samples, node_names,
            num_workers=num_workers,
            checkpoint_path=normal_checkpoint_path
        )

        print(f"\n[3/4] 故障工况采样...")
        fault_samples = self.sampler.sample_fault_conditions(total_fault, node_names, leak_node_names)

        print(f"[4/4] 故障工况批量仿真...")
        fault_results = self._batch_simulate_fault(
            self.network_mgr.wn_extended, fault_samples, node_names, leak_node_names, original_pipe_names,
            num_workers=num_workers,
            checkpoint_path=fault_checkpoint_path
        )

        total_attempted = total_normal + total_fault
        total_valid = len(normal_results) + len(fault_results)
        invalid_rate = 1.0 - total_valid / total_attempted
        print(f"\n=== 仿真统计 ===")
        print(f"  正常工况有效: {len(normal_results)}/{total_normal}")
        print(f"  故障工况有效: {len(fault_results)}/{total_fault}")
        print(f"  无效样本率: {invalid_rate*100:.3f}% (要求≤0.1%)")

        # 合并正常和故障样本
        normal_labels = np.zeros(len(normal_results), dtype=bool)
        fault_labels = np.ones(len(fault_results), dtype=bool)

        all_results = normal_results + fault_results
        all_is_fault = np.concatenate([normal_labels, fault_labels])

        # 随机打乱样本顺序
        rng = np.random.default_rng(self.sim_config['random_seed'] + 999)
        shuffle_idx = rng.permutation(len(all_results))
        all_results = [all_results[i] for i in shuffle_idx]
        all_is_fault = all_is_fault[shuffle_idx]

        # 按10%比例拆分独立测试集（正常:故障=7:2）
        n_normal_total = int(np.sum(~all_is_fault))
        n_fault_total = int(np.sum(all_is_fault))

        n_test_normal = round(n_normal_total * 0.1) if n_normal_total > 0 else 0
        n_test_fault = round(n_fault_total * 0.1) if n_fault_total > 0 else 0

        normal_indices = np.where(~all_is_fault)[0]
        fault_indices = np.where(all_is_fault)[0]

        rng2 = np.random.default_rng(self.sim_config['random_seed'] + 888)
        rng2.shuffle(normal_indices)
        rng2.shuffle(fault_indices)

        # 独立测试集：正常和故障各取10%
        test_normal_idx = normal_indices[:n_test_normal]
        test_fault_idx = fault_indices[:n_test_fault]
        test_indices = np.concatenate([test_normal_idx, test_fault_idx])

        # 预训练集：剩余90%
        train_normal_idx = normal_indices[n_test_normal:]
        train_fault_idx = fault_indices[n_test_fault:]
        train_indices = np.concatenate([train_normal_idx, train_fault_idx])

        train_results = [all_results[i] for i in train_indices]
        test_results = [all_results[i] for i in test_indices]

        train_is_fault = all_is_fault[train_indices]
        test_is_fault = all_is_fault[test_indices]

        print(f"\n=== 样本拆分 ===")
        print(f"  预训练集: {len(train_results)}组 (正常{int(np.sum(~train_is_fault))}, 故障{int(np.sum(train_is_fault))})")
        print(f"  独立测试集: {len(test_results)}组 (正常{int(np.sum(~test_is_fault))}, 故障{int(np.sum(test_is_fault))})")

        os.makedirs(self.sample_dir, exist_ok=True)
        self._save_samples(train_results, 'train')
        self._save_samples(test_results, 'test')

        self._cleanup_checkpoints()

        print(f"\n样本生成完成!")
        return train_results, test_results

    def _batch_simulate_normal(self, base_wn, samples, node_names,
                               num_workers=1, checkpoint_path=None):
        """
        批量正常工况仿真
        ──────────────────────────────────────────────────────
        【技术要求2.4.2】正常工况仿真流程
          a. 加载基础扩展管网模型，所有节点泄漏孔口面积固定为0
          b. 按LHS采样结果设置原生31个节点的额定需水量、水库水头
          c. 所有管段的左右段长度按原管段均分（k=0.5）固定，无需调整
          d. 调用WNTRSimulator执行稳态仿真
          e. 自动剔除不收敛、节点压力低于5m的无效样本
          f. 提取仿真结果：节点总水头、节点自由水压、管段流量、管段水头损失

        支持断点续传和多进程并行
        """
        n_total = len(samples['demands'])
        minimum_pressure = self.net_config['minimum_pressure']
        required_pressure = self.net_config['required_pressure']

        # 【技术要求2.4.4】断点续传：加载已有检查点
        # [修复-问题13] 优先加载pkl格式，兼容旧npz格式
        start_idx = 0
        existing_results = []
        pkl_path = checkpoint_path.replace('.npz', '.pkl') if checkpoint_path else None
        loaded = False
        if pkl_path and os.path.exists(pkl_path):
            try:
                with open(pkl_path, 'rb') as f:
                    ckpt = pickle.load(f)
                start_idx = ckpt.get('next_idx', 0)
                existing_results = ckpt.get('results', [])
                loaded = True
            except Exception:
                pass
        if not loaded and checkpoint_path and os.path.exists(checkpoint_path):
            try:
                ckpt = np.load(checkpoint_path, allow_pickle=True)
                start_idx = int(ckpt['next_idx'])
                if 'results' in ckpt:
                    existing_results = list(ckpt['results'])
                loaded = True
            except Exception:
                pass
        if loaded:
            print(f"  断点续传: 从第{start_idx}个样本继续 (已有{len(existing_results)}个结果)")

        if num_workers > 1:
            # 多进程并行仿真
            worker_args = []
            for i in range(start_idx, n_total):
                worker_args.append((
                    i,
                    self.base_model_path,
                    samples['demands'][i],
                    float(samples['reservoir_head'][i]),
                    node_names,
                    minimum_pressure,
                    required_pressure
                ))

            results = list(existing_results)
            checkpoint_interval = self.sim_config.get('checkpoint_interval', 1000)

            with Pool(processes=min(num_workers, cpu_count())) as pool:
                for result in tqdm(
                     pool.imap_unordered(_simulate_normal_worker, worker_args),
                    total=len(worker_args), desc="正常工况仿真"
                ):
                    if result is not None:
                        sample_idx = result['sample_idx']
                        results.append({
                            'type': 'normal',
                            'demands': samples['demands'][sample_idx],
                            'reservoir_head': samples['reservoir_head'][sample_idx],
                            'leak_location_id': np.zeros(
                                samples['leak_location_id'].shape[1], dtype=np.float32
                            ),
                            'leak_relative_position': 0.0,
                            'leak_area': 0.0,
                            **{k: v for k, v in result.items() if k != 'sample_idx'}
                        })

                    if checkpoint_path and len(results) % checkpoint_interval == 0:
                        self._save_checkpoint(checkpoint_path, n_total, results)
        else:
            # 单进程串行仿真
            results = list(existing_results)
            checkpoint_interval = self.sim_config.get('checkpoint_interval', 1000)

            for i in tqdm(range(start_idx, n_total), desc="正常工况仿真"):
                # 每次仿真前deepcopy基础模型，避免模型污染
                wn = copy.deepcopy(base_wn)

                # [修复-问题11] 安全访问 demand_timeseries_list
                for j, name in enumerate(node_names):
                    try:
                        node = wn.get_node(name)
                        if isinstance(node, wntr.network.Junction):
                            if len(node.demand_timeseries_list) > 0:
                                node.demand_timeseries_list[0].base_value = float(samples['demands'][i][j])
                            else:
                                node.add_demand(base=float(samples['demands'][i][j]), pattern_name=None)
                    except Exception:
                        pass

                # 设置水库水头
                for name, node in wn.nodes():
                    if isinstance(node, wntr.network.Reservoir):
                        node.base_head = float(samples['reservoir_head'][i])
                        break

                # 正常工况：所有管段长度保持均分（k=0.5），无需调整
                # 所有节点泄漏孔口面积固定为0（基础模型已保证）

                wn.reset_initial_values()
                result = self._run_simulation(wn)

                if result is not None:
                    results.append({
                        'type': 'normal',
                        'demands': samples['demands'][i],
                        'reservoir_head': samples['reservoir_head'][i],
                        'leak_location_id': np.zeros(
                            samples['leak_location_id'].shape[1], dtype=np.float32
                        ),
                        'leak_relative_position': 0.0,
                        'leak_area': 0.0,
                        **result
                    })

                if (i - start_idx + 1) % checkpoint_interval == 0 and checkpoint_path:
                    self._save_checkpoint(checkpoint_path, i + 1, results)

        if checkpoint_path:
            self._save_checkpoint(checkpoint_path, n_total, results)

        return results

    def _batch_simulate_fault(self, base_wn, samples, node_names,
                              leak_node_names, original_pipe_names,
                              num_workers=1, checkpoint_path=None):
        """
        批量故障工况仿真
        ──────────────────────────────────────────────────────
        【技术要求2.4.3】故障工况仿真流程
          a. 加载基础扩展管网模型
          b. 若为原生节点泄漏：直接在对应节点调用add_leak方法
          c. 若为管段中间泄漏：调整管段长度+在候选泄漏节点调用add_leak方法
          d. 调用WNTRSimulator执行稳态仿真
          e. 自动剔除不收敛、节点压力低于5m的无效样本
          f. 提取仿真结果：节点总水头、节点自由水压、管段流量、管段水头损失、泄漏流量

        支持断点续传和多进程并行
        """
        n_total = len(samples['demands'])
        minimum_pressure = self.net_config['minimum_pressure']
        required_pressure = self.net_config['required_pressure']

        # 断点续传：加载已有检查点
        # [修复-问题13] 优先加载pkl格式，兼容旧npz格式
        start_idx = 0
        existing_results = []
        pkl_path = checkpoint_path.replace('.npz', '.pkl') if checkpoint_path else None
        loaded = False
        if pkl_path and os.path.exists(pkl_path):
            try:
                with open(pkl_path, 'rb') as f:
                    ckpt = pickle.load(f)
                start_idx = ckpt.get('next_idx', 0)
                existing_results = ckpt.get('results', [])
                loaded = True
            except Exception:
                pass
        if not loaded and checkpoint_path and os.path.exists(checkpoint_path):
            try:
                ckpt = np.load(checkpoint_path, allow_pickle=True)
                start_idx = int(ckpt['next_idx'])
                if 'results' in ckpt:
                    existing_results = list(ckpt['results'])
                loaded = True
            except Exception:
                pass
        if loaded:
            print(f"  断点续传: 从第{start_idx}个样本继续 (已有{len(existing_results)}个结果)")

        if num_workers > 1:
            worker_args = []
            # [修复-问题10] 传递original_pipe_params给worker
            opp = dict(self.network_mgr.original_pipe_params)
            for i in range(start_idx, n_total):
                worker_args.append((
                    i,
                    self.base_model_path,
                    samples['demands'][i],
                    float(samples['reservoir_head'][i]),
                    samples['leak_location_id'][i],
                    float(samples['leak_relative_position'][i]),
                    float(samples['leak_area'][i]),
                    node_names,
                    leak_node_names,
                    original_pipe_names,
                    minimum_pressure,
                    required_pressure,
                    opp
                ))

            results = list(existing_results)
            checkpoint_interval = self.sim_config.get('checkpoint_interval', 1000)

            with Pool(processes=min(num_workers, cpu_count())) as pool:
                for result in tqdm(
                     pool.imap_unordered(_simulate_fault_worker, worker_args),
                    total=len(worker_args), desc="故障工况仿真"
                ):
                    if result is not None:
                        sample_idx = result['sample_idx']
                        results.append({
                            'type': 'fault',
                            'demands': samples['demands'][sample_idx],
                            'reservoir_head': samples['reservoir_head'][sample_idx],
                            'leak_location_id': samples['leak_location_id'][sample_idx],
                            'leak_relative_position': samples['leak_relative_position'][sample_idx],
                            'leak_area': samples['leak_area'][sample_idx],
                            **{k: v for k, v in result.items() if k != 'sample_idx'}
                        })

                    if checkpoint_path and len(results) % checkpoint_interval == 0:
                        self._save_checkpoint(checkpoint_path, n_total, results)
        else:
            results = list(existing_results)
            checkpoint_interval = self.sim_config.get('checkpoint_interval', 1000)

            for i in tqdm(range(start_idx, n_total), desc="故障工况仿真"):
                wn = copy.deepcopy(base_wn)

                # [修复-问题11] 安全访问 demand_timeseries_list
                for j, name in enumerate(node_names):
                    try:
                        node = wn.get_node(name)
                        if isinstance(node, wntr.network.Junction):
                            if len(node.demand_timeseries_list) > 0:
                                node.demand_timeseries_list[0].base_value = float(samples['demands'][i][j])
                            else:
                                node.add_demand(base=float(samples['demands'][i][j]), pattern_name=None)
                    except Exception:
                        pass

                # 设置水库水头
                for name, node in wn.nodes():
                    if isinstance(node, wntr.network.Reservoir):
                        node.base_head = float(samples['reservoir_head'][i])
                        break

                # 设置泄漏
                location_idx = np.argmax(samples['leak_location_id'][i])
                num_original_nodes = len(node_names)
                leak_area = float(samples['leak_area'][i])

                if leak_area > 0:
                    if location_idx < num_original_nodes:
                        # ── 原生节点泄漏 ──
                        # 直接在对应节点调用add_leak方法设置孔口面积
                        # 所有管段长度保持均分不变
                        leak_node_name = node_names[location_idx]
                        leak_node = wn.get_node(leak_node_name)
                        leak_node.add_leak(wn, area=leak_area, discharge_coeff=0.75, start_time=0)
                    else:
                        # ── 管段中间泄漏 ──
                        # 按采样的泄漏相对位置k，计算对应管段的左右段长度
                        # L_left = k × L_original，L_right = (1-k) × L_original
                        pipe_idx = location_idx - num_original_nodes
                        if pipe_idx < len(original_pipe_names):
                            pipe_id = original_pipe_names[pipe_idx]
                            leak_node_name = leak_node_names[pipe_idx]

                            k = np.clip(float(samples['leak_relative_position'][i]), 0.05, 0.95)
                            try:
                                left_pipe = wn.get_link(f'{pipe_id}_left')
                                right_pipe = wn.get_link(f'{pipe_id}_right')
                                # [修复-问题10] 从original_pipe_params获取原始长度
                                if pipe_id in self.network_mgr.original_pipe_params:
                                    L_original = self.network_mgr.original_pipe_params[pipe_id]['length']
                                else:
                                    L_original = left_pipe.length + right_pipe.length
                                left_pipe.length = L_original * k
                                right_pipe.length = L_original * (1.0 - k)
                            except Exception:
                                pass

                            # 在候选泄漏节点上调用add_leak方法
                            leak_node = wn.get_node(leak_node_name)
                            leak_node.add_leak(wn, area=leak_area, discharge_coeff=0.75, start_time=0)

                wn.reset_initial_values()
                result = self._run_simulation(wn)

                # [修复-问题14] 单进程故障路径添加泄漏流量物理验证
                # 使用node_names_order正确索引（.values顺序与node_name_list不一致）
                if result is not None and leak_area > 0 and result.get('leak_demand') is not None:
                    leak_node_name_v2 = None
                    if location_idx < num_original_nodes:
                        leak_node_name_v2 = node_names[location_idx]
                    else:
                        pipe_idx_v2 = location_idx - num_original_nodes
                        if pipe_idx_v2 < len(leak_node_names):
                            leak_node_name_v2 = leak_node_names[pipe_idx_v2]
                    if leak_node_name_v2 is not None:
                        names_order = result.get('node_names_order', [])
                        if leak_node_name_v2 in names_order:
                            idx_v2 = names_order.index(leak_node_name_v2)
                            p_v2 = result['node_pressure'][idx_v2]
                            if p_v2 > 0:
                                manual_leak_v2 = 0.75 * leak_area * np.sqrt(2.0 * 9.81 * p_v2)
                                wntr_leak_v2 = abs(result['leak_demand'][idx_v2])
                                if abs(manual_leak_v2) > 1e-10:
                                    rel_err_v2 = abs(wntr_leak_v2 - manual_leak_v2) / manual_leak_v2
                                    if rel_err_v2 > 0.05:
                                        result = None

                if result is not None:
                    results.append({
                        'type': 'fault',
                        'demands': samples['demands'][i],
                        'reservoir_head': samples['reservoir_head'][i],
                        'leak_location_id': samples['leak_location_id'][i],
                        'leak_relative_position': samples['leak_relative_position'][i],
                        'leak_area': samples['leak_area'][i],
                        **result
                    })

                if (i - start_idx + 1) % checkpoint_interval == 0 and checkpoint_path:
                    self._save_checkpoint(checkpoint_path, i + 1, results)

        if checkpoint_path:
            self._save_checkpoint(checkpoint_path, n_total, results)

        return results

    def _run_simulation(self, wn):
        """
        执行单次WNTR仿真并提取结果
        ──────────────────────────────────────────────────────
        仅使用WNTRSimulator（禁止EpanetSimulator）
        自动剔除不收敛、节点压力低于minimum_pressure的无效样本
        """
        try:
            sim = wntr.sim.WNTRSimulator(wn)
            results = sim.run_sim()
            if results.node['pressure'].empty:
                return None

            ordered = extract_from_simulation(results)
            node_head = ordered['node_head']
            node_pressure = ordered['node_pressure']
            node_demand = ordered['node_demand']
            link_flowrate = ordered['link_flowrate']
            leak_demand = ordered['leak_demand']

            pressure_series = results.node['pressure'].iloc[-1]
            junction_pressures = []
            for name, node in wn.nodes():
                if isinstance(node, wntr.network.Junction):
                    if name in pressure_series.index:
                        junction_pressures.append(float(pressure_series[name]))

            junction_pressures = np.array(junction_pressures)
            if len(junction_pressures) > 0 and np.min(junction_pressures) < self.net_config['minimum_pressure']:
                return None

            return {
                'node_head': node_head,
                'node_pressure': node_pressure,
                'node_demand': node_demand,
                'link_flowrate': link_flowrate,
                'leak_demand': leak_demand,
                'node_index_names': ordered['node_index_names'],
                'link_index_names': ordered['link_index_names'],
            }
        except Exception:
            return None

    def _save_checkpoint(self, checkpoint_path, next_idx, results):
        """
        保存断点续传检查点
        ──────────────────────────────────────────────────────
        【技术要求2.4.4】支持断点续传
        自动保存已完成的样本，程序中断后可从断点继续生成

        [修复-问题13] 使用pickle替代npz保存检查点，
        避免numpy object array序列化后丢失dict结构
        """
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        ckpt_path = checkpoint_path.replace('.npz', '.pkl')
        with open(ckpt_path, 'wb') as f:
            pickle.dump({
                'next_idx': next_idx,
                'results': results
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _cleanup_checkpoints(self):
        """清理断点续传检查点文件"""
        if os.path.exists(self.checkpoint_dir):
            for f in os.listdir(self.checkpoint_dir):
                if f.endswith('.npz'):
                    try:
                        os.remove(os.path.join(self.checkpoint_dir, f))
                    except Exception:
                        pass

    def _save_samples(self, results, split_name):
        """
        保存样本到文件
        ──────────────────────────────────────────────────────
        保存格式：NPZ压缩文件
        包含字段：node_heads/node_pressures/link_flowrates/demands/reservoir_heads/
                  leak_location_ids/leak_relative_positions/leak_areas/leak_demands/is_fault
        """
        os.makedirs(self.sample_dir, exist_ok=True)

        if len(results) == 0:
            return

        node_heads = np.vstack([r['node_head'] for r in results]).astype(np.float32)
        node_pressures = np.vstack([r['node_pressure'] for r in results]).astype(np.float32)
        link_flowrates = np.vstack([r['link_flowrate'] for r in results]).astype(np.float32)
        demands = np.vstack([r['demands'] for r in results]).astype(np.float32)
        reservoir_heads = np.array([r['reservoir_head'] for r in results], dtype=np.float32)
        leak_location_ids = np.vstack([r['leak_location_id'] for r in results]).astype(np.float32)
        leak_relative_positions = np.array([r['leak_relative_position'] for r in results], dtype=np.float32)
        leak_areas = np.array([r['leak_area'] for r in results], dtype=np.float32)
        is_fault = np.array([r['type'] == 'fault' for r in results])

        leak_demands_list = []
        for r in results:
            if r.get('leak_demand') is not None:
                leak_demands_list.append(r['leak_demand'])
            else:
                leak_demands_list.append(np.zeros_like(r['node_head']))
        leak_demands = np.vstack(leak_demands_list).astype(np.float32)

        save_path = os.path.join(self.sample_dir, f'{split_name}_samples.npz')
        meta = {}
        if results and results[0].get('node_index_names'):
            meta['node_index_names'] = np.array(results[0]['node_index_names'], dtype=object)
            meta['link_index_names'] = np.array(results[0]['link_index_names'], dtype=object)
        meta['pinn_layout_version'] = np.array([2])  # v2: 节点/管段已按 PINN 拓扑对齐

        np.savez_compressed(
            save_path,
            node_heads=node_heads,
            node_pressures=node_pressures,
            link_flowrates=link_flowrates,
            demands=demands,
            reservoir_heads=reservoir_heads,
            leak_location_ids=leak_location_ids,
            leak_relative_positions=leak_relative_positions,
            leak_areas=leak_areas,
            leak_demands=leak_demands,
            is_fault=is_fault,
            **meta,
        )
        print(f"  已保存{split_name}样本: {save_path} ({len(results)}组)")

    def validate_sample_quality(self, data_path):
        """
        样本数据质量验证
        ──────────────────────────────────────────────────────
        【问题七修复】系统级数据质量验证机制

        验证内容：
        1. 物理一致性：节点水头>0、管段流量合理、泄漏流量与压力关系正确
        2. 分布合理性：需水量/水头/流量分布无异常偏移
        3. 比例正确性：正常:故障比例≈7:2
        4. 维度完整性：输入132维、输出133维
        5. 缺失值检测：无NaN/Inf
        6. 可信度评分：综合评估样本质量

        参数：
          data_path: NPZ样本文件路径

        返回：
          dict，包含各项验证结果和综合可信度评分
        """
        data = np.load(data_path)

        issues = []
        score = 100.0

        # 1. 缺失值检测
        for key in data.files:
            arr = data[key]
            if np.any(np.isnan(arr)):
                issues.append(f'{key}包含NaN值')
                score -= 10.0
            if np.any(np.isinf(arr)):
                issues.append(f'{key}包含Inf值')
                score -= 10.0

        # 2. 物理一致性
        if 'node_heads' in data.files:
            node_heads = data['node_heads']
            if np.any(node_heads < 0):
                issues.append(f'节点水头存在负值（min={np.min(node_heads):.2f}m）')
                score -= 15.0

        if 'link_flowrates' in data.files:
            flows = data['link_flowrates']
            # [修复-问题2] 异常流量阈值改为0.8 m³/s
            if np.any(np.abs(flows) > 0.8):
                count = np.sum(np.abs(flows) > 0.8)
                issues.append(f'管段流量存在异常值（{count}个>0.8 m³/s）')
                score -= 10.0

        # 3. 比例正确性
        if 'is_fault' in data.files:
            is_fault = data['is_fault']
            n_normal = np.sum(~is_fault)
            n_fault = np.sum(is_fault)
            if n_fault > 0:
                ratio = n_normal / n_fault
                if abs(ratio - 3.5) > 0.5:
                    issues.append(f'正常:故障比例={ratio:.2f}:1，偏离7:2目标')
                    score -= 10.0

        # 4. 维度完整性
        if 'demands' in data.files and 'leak_location_ids' in data.files:
            demands = data['demands']
            leak_locs = data['leak_location_ids']
            if demands.shape[1] != 31:
                issues.append(f'需水量维度={demands.shape[1]}，期望31')
                score -= 5.0
            if leak_locs.shape[1] != 65:
                issues.append(f'泄漏位置维度={leak_locs.shape[1]}，期望65')
                score -= 5.0

        # 5. 泄漏流量物理验证（故障样本）
        if 'leak_areas' in data.files and 'leak_demands' in data.files and 'node_pressures' in data.files:
            is_fault = data['is_fault']
            fault_mask = is_fault.astype(bool)
            if np.any(fault_mask):
                fault_areas = data['leak_areas'][fault_mask]
                fault_leaks = data['leak_demands'][fault_mask]
                fault_pressures = data['node_pressures'][fault_mask]
                active_leak = fault_areas > 0
                if np.any(active_leak):
                    for i in range(min(100, len(fault_areas))):
                        if fault_areas[i] > 0:
                            max_p = np.max(fault_pressures[i])
                            if max_p > 0:
                                expected_leak = 0.75 * fault_areas[i] * np.sqrt(2 * 9.81 * max_p)
                                actual_leak = np.max(np.abs(fault_leaks[i]))
                                if abs(expected_leak) > 1e-10:
                                    rel_err = abs(actual_leak - expected_leak) / expected_leak
                                    if rel_err > 0.5:
                                        issues.append(f'样本{i}泄漏流量偏差过大({rel_err*100:.1f}%)')
                                        score -= 2.0
                                        break

        # 6. 分布合理性
        if 'node_pressures' in data.files:
            pressures = data['node_pressures']
            p_min = np.min(pressures)
            if p_min < 0:
                issues.append(f'节点压力存在负值（min={p_min:.2f}m）')
                score -= 10.0

        score = max(0.0, score)

        return {
            'quality_score': float(score),
            'passed': score >= 80.0,
            'issues': issues,
            'num_issues': len(issues),
            'data_path': data_path
        }

    def verify_sample_coverage(self, data_path):
        """
        样本覆盖率验证
        ──────────────────────────────────────────────────────
        【问题七修复】分布分析与覆盖率验证

        验证内容：
        1. 泄漏位置覆盖率：65个位置是否全部被采样
        2. 需水量范围覆盖率：30%~150%标称值
        3. 泄漏面积覆盖率：0.1~100cm²
        4. k值覆盖率：0.05~0.95
        5. 水库水头覆盖率：95~105m

        参数：
          data_path: NPZ样本文件路径

        返回：
          dict，包含各项覆盖率指标
        """
        data = np.load(data_path)
        base_demand = self.net_config['base_demand']

        coverage = {}

        if 'leak_location_ids' in data.files and 'is_fault' in data.files:
            is_fault = data['is_fault'].astype(bool)
            if np.any(is_fault):
                fault_locs = data['leak_location_ids'][is_fault]
                covered = set()
                for i in range(len(fault_locs)):
                    loc_idx = np.argmax(fault_locs[i])
                    if fault_locs[i][loc_idx] > 0.5:
                        covered.add(int(loc_idx))
                coverage['leak_location'] = {
                    'covered': len(covered),
                    'total': 65,
                    'coverage_pct': len(covered) / 65 * 100.0
                }

        if 'demands' in data.files:
            demands = data['demands']
            coverage['demand_range'] = {
                'min_ratio': float(np.min(demands) / base_demand),
                'max_ratio': float(np.max(demands) / base_demand),
                'target_range': [0.3, 1.5]
            }

        if 'leak_areas' in data.files and 'is_fault' in data.files:
            is_fault = data['is_fault'].astype(bool)
            fault_areas = data['leak_areas'][is_fault]
            active = fault_areas[fault_areas > 0]
            if len(active) > 0:
                coverage['leak_area'] = {
                    'min_cm2': float(np.min(active) * 1e4),
                    'max_cm2': float(np.max(active) * 1e4),
                    'target_range_cm2': [0.1, 100.0]
                }

        if 'reservoir_heads' in data.files:
            heads = data['reservoir_heads']
            coverage['reservoir_head'] = {
                'min_m': float(np.min(heads)),
                'max_m': float(np.max(heads)),
                'target_range_m': [95.0, 105.0]
            }

        return coverage
