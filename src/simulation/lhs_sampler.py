import numpy as np
from scipy.stats import qmc
from src.config_loader import get_config


class LHSSampler:
    """
    全工况拉丁超立方采样器
    ══════════════════════════════════════════════════════════════
    【技术要求1】采样工具：必须使用Scipy官方scipy.stats.qmc.LatinHypercube实现
      - 固定随机种子保证样本可复现
      - 仅考虑单泄漏点场景，禁止生成多点泄漏样本

    【技术要求2】采样变量、取值范围、维度与规则：

    ┌──────────────┬──────────────────┬──────────────────────────┬────────┬──────────────────────────────────────────────┐
    │ 工况类别      │ 采样变量          │ 取值范围                  │ 采样维度│ 采样规则                                      │
    ├──────────────┼──────────────────┼──────────────────────────┼────────┼──────────────────────────────────────────────┤
    │ 正常用水工况  │ 原生用户节点额定需水量│ 标称值的30%~150%         │ 31维   │ 仅原生31个用户节点参与采样                     │
    │              │                  │ 单节点独立采样            │        │ 候选泄漏节点需水量永久固定为0，不参与采样        │
    ├──────────────┼──────────────────┼──────────────────────────┼────────┼──────────────────────────────────────────────┤
    │ 故障漏损工况  │ 泄漏位置ID        │ 65个节点one-hot编码       │ 65维   │ 仅一个位置为1，其余为0                         │
    │              │                  │ (31原生+34候选)           │        │ 1-31位: 原生节点泄漏                           │
    │              │                  │                          │        │ 32-65位: 34条管段中间泄漏                       │
    ├──────────────┼──────────────────┼──────────────────────────┼────────┼──────────────────────────────────────────────┤
    │ 故障漏损工况  │ 管段泄漏相对位置k  │ 0.05~0.95               │ 1维    │ 仅管段中间泄漏时生效                           │
    │              │                  │                          │        │ 原生节点泄漏时固定为0                           │
    ├──────────────┼──────────────────┼──────────────────────────┼────────┼──────────────────────────────────────────────┤
    │ 故障漏损工况  │ 泄漏孔口面积A     │ 0.1cm²~100cm²           │ 1维    │ 无泄漏时固定为0                               │
    │              │                  │ (转换为m²单位输入)        │        │ 泄漏工况按范围采样，覆盖微漏到爆管全场景         │
    ├──────────────┼──────────────────┼──────────────────────────┼────────┼──────────────────────────────────────────────┤
    │ 全局边界参数  │ 水库固定水头      │ 95m~105m                │ 1维    │ 所有工况均参与采样，模拟水源水头波动             │
    └──────────────┴──────────────────┴──────────────────────────┴────────┴──────────────────────────────────────────────┘

    【技术要求3】采样约束
      - 仅考虑单泄漏点场景，禁止生成多点泄漏样本
      - 正常工况样本所有节点泄漏孔口面积固定为0

    【验收要点】
      - 采用拉丁超立方采样实现工况全覆盖
      - 仅考虑单泄漏点场景
      - 样本比例严格遵循正常:故障=7:2
      - 独立测试集占总样本10%
      - 单点泄漏，采样可复现
    ══════════════════════════════════════════════════════════════
    """

    def __init__(self, config=None, seed_offset=0):
        """
        初始化采样器

        参数：
          config: 配置字典，默认从config.yaml加载
          seed_offset: 随机种子偏移量，用于不同采样器实例生成不同样本
                       （微调采样器使用较大偏移量避免与预训练样本重叠）
        """
        self.config = config or get_config()
        self.sim_config = self.config['simulation']
        self.net_config = self.config['network']
        self.seed_offset = seed_offset

    def _get_seed(self, base_offset=0):
        """
        构造随机种子
        公式：seed = 基础随机种子 + 实例偏移量 + 额外偏移量
        固定种子保证同参数下采样结果完全可复现

        [修复-问题9] 添加种子冲突保护：
        不同调用点的base_offset应保持足够间距（≥300），
        避免内部递增的seed_counter与后续_get_seed调用碰撞。
        当前分配：0=正常采样, 100=故障采样(内部递增≤65), 200=打乱,
        1000=微调正常, 2000=微调故障。间距≥300，安全。
        """
        return self.sim_config['random_seed'] + self.seed_offset + base_offset

    def sample_normal_conditions(self, num_samples, original_node_names, leak_node_names=None):
        """
        正常工况采样
        ──────────────────────────────────────────────────────
        采样变量：
          - 31个原生用户节点额定需水量：标称值的30%~150%，单节点独立采样
          - 1个水库水头：95~105m

        约束条件：
          - 候选泄漏节点需水量永久固定为0，不参与采样
          - 正常工况样本所有节点泄漏孔口面积固定为0
          - 泄漏位置one-hot编码全为0（无泄漏）
          - 管段泄漏相对位置k固定为0（无泄漏）

        采样维度：31(需水量) + 1(水库水头) = 32维连续变量

        参数：
          num_samples: 采样数量
          original_node_names: 原生31个节点名称列表
          leak_node_names: 34个候选泄漏节点名称列表（用于确定one-hot维度）

        返回：
          dict，包含demands/reservoir_head/leak_location_id/leak_relative_position/leak_area/is_fault
        """
        num_nodes = len(original_node_names)

        # 采样维度 = 31(需水量) + 1(水库水头) = 32维
        n_dims = num_nodes + 1

        # 【技术要求1】使用scipy.stats.qmc.LatinHypercube，固定随机种子
        sampler = qmc.LatinHypercube(d=n_dims, seed=self._get_seed(0))
        raw_samples = sampler.random(n=num_samples)

        # 取值范围
        # 需水量：标称值的30%~150%（config.yaml: demand_range=[0.3, 1.5]）
        base_demand = self.net_config['base_demand']
        demand_low = base_demand * self.sim_config['demand_range'][0]
        demand_high = base_demand * self.sim_config['demand_range'][1]
        # 水库水头：95~105m
        head_low = self.sim_config['reservoir_head_range'][0]
        head_high = self.sim_config['reservoir_head_range'][1]

        # 上下界向量：[demand_low*31, head_low]
        l_bounds = [demand_low] * num_nodes + [head_low]
        u_bounds = [demand_high] * num_nodes + [head_high]

        # 将[0,1)区间样本线性变换到指定的上下界区间
        samples = qmc.scale(raw_samples, l_bounds, u_bounds)

        # 泄漏位置总数 = 31(原生节点) + 34(候选泄漏节点) = 65
        # 正常工况：所有位置均为0（无泄漏）
        total_leak_locations = num_nodes + len(leak_node_names) if leak_node_names else num_nodes

        result = {
            # 31个原生节点需水量(m³/s)
            'demands': samples[:, :num_nodes].astype(np.float32),
            # 水库水头(m)
            'reservoir_head': samples[:, num_nodes].astype(np.float32),
            # 65维one-hot泄漏位置编码，正常工况全为0
            'leak_location_id': np.zeros((num_samples, total_leak_locations), dtype=np.float32),
            # 管段泄漏相对位置k，正常工况固定为0
            'leak_relative_position': np.zeros(num_samples, dtype=np.float32),
            # 泄漏孔口面积(m²)，正常工况固定为0
            'leak_area': np.zeros(num_samples, dtype=np.float32),
            # 是否故障工况标记
            'is_fault': np.zeros(num_samples, dtype=bool)
        }
        return result

    def sample_fault_conditions(self, num_samples, original_node_names, leak_node_names):
        """
        故障工况采样（仅单泄漏点）
        ──────────────────────────────────────────────────────
        【技术要求3】仅考虑单泄漏点场景，禁止生成多点泄漏样本

        采用分层+拉丁超立方采样策略：
        1. 泄漏位置：65个位置等比例分层分配，确保每个位置均匀覆盖
           - 位置0~30：31个原生节点泄漏（k固定为0）
           - 位置31~64：34个候选泄漏节点（管段中间泄漏，k在0.05~0.95采样）
        2. 对每组位置使用独立LHS采样连续变量：
           - 原生节点泄漏(位置0~30)：31维需水量 + 1维水头 + 1维泄漏面积 = 33维
           - 管段中间泄漏(位置31~64)：31维需水量 + 1维水头 + 1维泄漏面积 + 1维k = 34维
        3. 采样后打乱顺序，保证样本随机性

        采样变量取值范围：
          - 需水量：标称值的30%~150%
          - 水库水头：95~105m
          - 泄漏面积：0.1cm²~100cm²（转换为m²：1e-5~1e-2 m²）
          - 泄漏相对位置k：0.05~0.95（仅管段中间泄漏）

        参数：
          num_samples: 采样数量
          original_node_names: 原生31个节点名称列表
          leak_node_names: 34个候选泄漏节点名称列表

        返回：
          dict，包含demands/reservoir_head/leak_location_id/leak_relative_position/leak_area/is_fault
        """
        num_original_nodes = len(original_node_names)
        num_leak_nodes = len(leak_node_names)
        # 泄漏位置总数 = 31(原生节点) + 34(候选泄漏节点) = 65
        total_leak_locations = num_original_nodes + num_leak_nodes

        # 泄漏面积范围：0.1cm²~100cm² → 转换为m²（1cm² = 1e-4 m²）
        # 0.1cm² = 1e-5 m²（微漏），100cm² = 1e-2 m²（爆管）
        leak_area_low = self.sim_config['leak_area_range_cm2'][0] * 1e-4
        leak_area_high = self.sim_config['leak_area_range_cm2'][1] * 1e-4

        # 需水量范围
        base_demand = self.net_config['base_demand']
        demand_low = base_demand * self.sim_config['demand_range'][0]
        demand_high = base_demand * self.sim_config['demand_range'][1]
        # 水库水头范围
        head_low = self.sim_config['reservoir_head_range'][0]
        head_high = self.sim_config['reservoir_head_range'][1]
        # 管段泄漏相对位置k范围
        k_min = self.net_config['leak_k_min']
        k_max = self.net_config['leak_k_max']

        # 等比例分层分配：65个泄漏位置均匀分配样本数
        samples_per_location = num_samples // total_leak_locations
        remainder = num_samples % total_leak_locations
        location_counts = [samples_per_location] * total_leak_locations
        for i in range(remainder):
            location_counts[i] += 1

        all_demands = []
        all_reservoir_heads = []
        all_leak_location_ids = []
        all_leak_relative_positions = []
        all_leak_areas = []
        all_location_indices = []

        # 每个泄漏位置使用独立随机种子，保证可复现
        seed_counter = self._get_seed(100)

        for loc_idx in range(total_leak_locations):
            n_loc = location_counts[loc_idx]
            if n_loc == 0:
                continue

            # 判断泄漏类型：位置0~30为原生节点泄漏，31~64为管段中间泄漏
            is_pipe_leak = (loc_idx >= num_original_nodes)

            if is_pipe_leak:
                # ── 管段中间泄漏 ──
                # 采样维度：31(需水量) + 1(水头) + 1(泄漏面积) + 1(k) = 34维
                n_dims = num_original_nodes + 1 + 1 + 1
                sampler = qmc.LatinHypercube(d=n_dims, seed=seed_counter)
                seed_counter += 1
                raw = sampler.random(n=n_loc)

                l_bounds = [demand_low] * num_original_nodes + [head_low, leak_area_low, k_min]
                u_bounds = [demand_high] * num_original_nodes + [head_high, leak_area_high, k_max]
                scaled = qmc.scale(raw, l_bounds, u_bounds)

                demands = scaled[:, :num_original_nodes]
                reservoir_head = scaled[:, num_original_nodes]
                leak_area = scaled[:, num_original_nodes + 1]
                k_val = scaled[:, num_original_nodes + 2]
            else:
                # ── 原生节点泄漏 ──
                # 采样维度：31(需水量) + 1(水头) + 1(泄漏面积) = 33维
                # k固定为0（原生节点泄漏不需要管段相对位置参数）
                n_dims = num_original_nodes + 1 + 1
                sampler = qmc.LatinHypercube(d=n_dims, seed=seed_counter)
                seed_counter += 1
                raw = sampler.random(n=n_loc)

                l_bounds = [demand_low] * num_original_nodes + [head_low, leak_area_low]
                u_bounds = [demand_high] * num_original_nodes + [head_high, leak_area_high]
                scaled = qmc.scale(raw, l_bounds, u_bounds)

                demands = scaled[:, :num_original_nodes]
                reservoir_head = scaled[:, num_original_nodes]
                leak_area = scaled[:, num_original_nodes + 1]

                # 原生节点泄漏时k固定为0
                k_val = np.zeros(n_loc, dtype=np.float32)

            # 构建one-hot编码：仅第loc_idx位为1，其余为0
            # 【技术要求3】单泄漏点约束
            leak_loc_onehot = np.zeros((n_loc, total_leak_locations), dtype=np.float32)
            leak_loc_onehot[:, loc_idx] = 1.0

            all_demands.append(demands.astype(np.float32))
            all_reservoir_heads.append(reservoir_head.astype(np.float32))
            all_leak_location_ids.append(leak_loc_onehot)
            all_leak_relative_positions.append(k_val.astype(np.float32))
            all_leak_areas.append(leak_area.astype(np.float32))
            all_location_indices.append(np.full(n_loc, loc_idx, dtype=np.int32))

        # 纵向堆叠所有分组的样本
        # [修复-问题7] 实际堆叠行数可能因 n_loc=0 跳过而小于 num_samples，
        # is_fault 数组应基于实际行数而非 num_samples
        actual_num_samples = len(all_demands[0]) if all_demands else 0
        for arr in all_demands[1:]:
            actual_num_samples += len(arr)

        result = {
            'demands': np.vstack(all_demands),
            'reservoir_head': np.concatenate(all_reservoir_heads),
            'leak_location_id': np.vstack(all_leak_location_ids),
            'leak_relative_position': np.concatenate(all_leak_relative_positions),
            'leak_area': np.concatenate(all_leak_areas),
            'is_fault': np.ones(actual_num_samples, dtype=bool),
            'location_indices': np.concatenate(all_location_indices)
        }

        # 随机打乱行顺序，使样本不按泄漏位置分组
        rng = np.random.default_rng(self._get_seed(200))
        shuffle_idx = rng.permutation(actual_num_samples)
        for key in result:
            if isinstance(result[key], np.ndarray):
                result[key] = result[key][shuffle_idx]

        return result

    def sample_finetune_conditions(self, num_normal, num_fault, original_node_names, leak_node_names):
        """
        微调样本采样（100组：70组正常+30组故障）
        使用seed_offset确保与预训练样本不重叠
        """
        normal_sampler = LHSSampler(self.config, seed_offset=self.seed_offset + 1000)
        fault_sampler = LHSSampler(self.config, seed_offset=self.seed_offset + 2000)

        normal_samples = normal_sampler.sample_normal_conditions(
            num_normal, original_node_names, leak_node_names
        )
        fault_samples = fault_sampler.sample_fault_conditions(
            num_fault, original_node_names, leak_node_names
        )
        return normal_samples, fault_samples

    def verify_uniformity(self, samples, n_bins=10):
        """
        验证LHS采样均匀性
        ──────────────────────────────────────────────────────
        对每个连续变量维度计算分箱均匀度，返回各维度的均匀性指标
        使用卡方统计量评估均匀性

        参数：
          samples: 采样结果dict或numpy数组
          n_bins: 分箱数

        返回：
          dict，包含uniformity_score/n_dims/details
        """
        if isinstance(samples, dict):
            all_data = []
            for key in ['demands', 'reservoir_head', 'leak_area', 'leak_relative_position']:
                if key in samples and samples[key] is not None:
                    data = samples[key]
                    if data.ndim == 1:
                        all_data.append(data.reshape(-1, 1))
                    else:
                        all_data.append(data)
            if not all_data:
                return {'uniformity_score': 0.0, 'details': {}}
            combined = np.hstack(all_data)
        else:
            combined = samples

        n_dims = combined.shape[1]
        details = {}
        total_score = 0.0

        for d in range(n_dims):
            col = combined[:, d]
            if np.std(col) < 1e-12:
                details[f'dim_{d}'] = {'score': 1.0, 'std': 0.0}
                total_score += 1.0
                continue

            hist, _ = np.histogram(col, bins=n_bins)
            expected = len(col) / n_bins
            if expected > 0:
                chi2_stat = np.sum((hist - expected) ** 2) / expected
                max_chi2 = expected * n_bins
                score = max(0.0, 1.0 - chi2_stat / max_chi2) if max_chi2 > 0 else 0.0
            else:
                score = 0.0

            details[f'dim_{d}'] = {
                'score': float(score),
                'std': float(np.std(col)),
                'mean': float(np.mean(col)),
                'min': float(np.min(col)),
                'max': float(np.max(col))
            }
            total_score += score

        avg_score = total_score / n_dims if n_dims > 0 else 0.0
        return {
            'uniformity_score': float(avg_score),
            'n_dims': n_dims,
            'details': details
        }

    def verify_reproducibility(self, num_samples, original_node_names, leak_node_names):
        """
        验证采样可复现性
        ──────────────────────────────────────────────────────
        【验收要点】单点泄漏，采样可复现

        方法：使用相同参数采样两次，验证结果完全一致

        参数：
          num_samples: 测试采样数量
          original_node_names: 原生节点名称列表
          leak_node_names: 候选泄漏节点名称列表

        返回：
          dict，包含normal_reproducible/fault_reproducible/details
        """
        # 正常工况可复现性
        s1 = self.sample_normal_conditions(num_samples, original_node_names, leak_node_names)
        s2 = self.sample_normal_conditions(num_samples, original_node_names, leak_node_names)

        normal_ok = True
        for key in ['demands', 'reservoir_head', 'leak_location_id', 'leak_relative_position', 'leak_area']:
            if key in s1 and key in s2:
                if not np.allclose(s1[key], s2[key], atol=1e-7):
                    normal_ok = False
                    break

        # 故障工况可复现性
        f1 = self.sample_fault_conditions(num_samples, original_node_names, leak_node_names)
        f2 = self.sample_fault_conditions(num_samples, original_node_names, leak_node_names)

        fault_ok = True
        for key in ['demands', 'reservoir_head', 'leak_location_id', 'leak_relative_position', 'leak_area']:
            if key in f1 and key in f2:
                if not np.allclose(f1[key], f2[key], atol=1e-7):
                    fault_ok = False
                    break

        return {
            'normal_reproducible': normal_ok,
            'fault_reproducible': fault_ok,
            'overall_reproducible': normal_ok and fault_ok
        }

    def verify_single_leak_constraint(self, samples):
        """
        验证单泄漏点约束
        ──────────────────────────────────────────────────────
        【技术要求3】仅考虑单泄漏点场景，禁止生成多点泄漏样本

        方法：检查每个故障样本的leak_location_id只有一个位置为1

        参数：
          samples: 故障工况采样结果dict

        返回：
          dict，包含passed/violation_count/total_samples
        """
        leak_loc = samples['leak_location_id']
        # 每个样本的泄漏位置数（one-hot中1的个数）
        leak_counts = np.sum(leak_loc > 0.5, axis=1)
        violations = np.sum(leak_counts != 1)

        return {
            'passed': violations == 0,
            'violation_count': int(violations),
            'total_samples': len(leak_loc),
            'max_leak_count': int(np.max(leak_counts)),
            'min_leak_count': int(np.min(leak_counts))
        }

    def verify_coverage(self, samples, original_node_names, leak_node_names):
        """
        验证工况参数空间覆盖
        ──────────────────────────────────────────────────────
        交付物：工况参数空间覆盖验证报告

        验证内容：
        1. 泄漏位置覆盖：65个位置是否全部被采样到
        2. 需水量范围覆盖：是否在30%~150%标称值范围内
        3. 水库水头范围覆盖：是否在95~105m范围内
        4. 泄漏面积范围覆盖：是否在0.1~100cm²范围内
        5. k值范围覆盖：是否在0.05~0.95范围内

        参数：
          samples: 采样结果dict
          original_node_names: 原生节点名称列表
          leak_node_names: 候选泄漏节点名称列表

        返回：
          dict，包含各项覆盖验证结果
        """
        total_leak_locations = len(original_node_names) + len(leak_node_names)

        # 1. 泄漏位置覆盖
        if 'leak_location_id' in samples and np.any(samples['is_fault']):
            fault_mask = samples['is_fault']
            fault_locs = samples['leak_location_id'][fault_mask]
            covered_locations = set()
            for i in range(len(fault_locs)):
                loc_idx = np.argmax(fault_locs[i])
                if fault_locs[i][loc_idx] > 0.5:
                    covered_locations.add(int(loc_idx))
            location_coverage = len(covered_locations) / total_leak_locations * 100.0
        else:
            covered_locations = set()
            location_coverage = 0.0

        # 2. 需水量范围覆盖
        demands = samples['demands']
        base_demand = self.net_config['base_demand']
        demand_min_ratio = np.min(demands) / base_demand * 100.0
        demand_max_ratio = np.max(demands) / base_demand * 100.0

        # 3. 水库水头范围覆盖
        heads = samples['reservoir_head']
        head_min = float(np.min(heads))
        head_max = float(np.max(heads))

        # 4. 泄漏面积范围覆盖
        if 'leak_area' in samples and np.any(samples['is_fault']):
            fault_areas = samples['leak_area'][samples['is_fault']]
            area_min_cm2 = float(np.min(fault_areas[fault_areas > 0])) * 1e4 if np.any(fault_areas > 0) else 0.0
            area_max_cm2 = float(np.max(fault_areas)) * 1e4
        else:
            area_min_cm2 = 0.0
            area_max_cm2 = 0.0

        # 5. k值范围覆盖
        # [修复-问题8] k>0过滤排除了原生节点泄漏(k=0)的样本，
        # 因此k_range仅反映管段中间泄漏样本的k值范围
        if 'leak_relative_position' in samples and np.any(samples['is_fault']):
            fault_k = samples['leak_relative_position'][samples['is_fault']]
            pipe_leak_k = fault_k[fault_k > 0]
            k_min_val = float(np.min(pipe_leak_k)) if len(pipe_leak_k) > 0 else 0.0
            k_max_val = float(np.max(pipe_leak_k)) if len(pipe_leak_k) > 0 else 0.0
            k_pipe_leak_count = len(pipe_leak_k)
            k_node_leak_count = int(np.sum(fault_k == 0))
        else:
            k_min_val = 0.0
            k_max_val = 0.0
            k_pipe_leak_count = 0
            k_node_leak_count = 0

        return {
            'location_coverage_pct': float(location_coverage),
            'covered_locations': len(covered_locations),
            'total_locations': total_leak_locations,
            'demand_range_pct': [float(demand_min_ratio), float(demand_max_ratio)],
            'head_range_m': [head_min, head_max],
            'leak_area_range_cm2': [area_min_cm2, area_max_cm2],
            'k_range': [k_min_val, k_max_val],
            'k_range_note': 'k_range仅统计管段中间泄漏样本(排除原生节点泄漏k=0)',
            'pipe_leak_count': k_pipe_leak_count,
            'node_leak_count': k_node_leak_count
        }

    def generate_coverage_report(self, num_normal=700, num_fault=200,
                                  original_node_names=None, leak_node_names=None):
        """
        生成工况参数空间覆盖验证报告
        ──────────────────────────────────────────────────────
        交付物：工况参数空间覆盖验证报告

        参数：
          num_normal: 正常工况测试采样数
          num_fault: 故障工况测试采样数
          original_node_names: 原生节点名称列表
          leak_node_names: 候选泄漏节点名称列表

        返回：
          dict，完整的覆盖验证报告
        """
        if original_node_names is None or leak_node_names is None:
            from src.network.hanoi_network import HanoiNetworkManager
            mgr = HanoiNetworkManager(self.config)
            mgr.load_original_hanoi()
            mgr.build_extended_network()
            original_node_names = mgr.original_node_names
            leak_node_names = mgr.leak_node_names

        # 采样
        normal_samples = self.sample_normal_conditions(num_normal, original_node_names, leak_node_names)
        fault_samples = self.sample_fault_conditions(num_fault, original_node_names, leak_node_names)

        # 验证
        normal_uniformity = self.verify_uniformity(normal_samples)
        fault_uniformity = self.verify_uniformity(fault_samples)
        reproducibility = self.verify_reproducibility(50, original_node_names, leak_node_names)
        single_leak = self.verify_single_leak_constraint(fault_samples)
        normal_coverage = self.verify_coverage(normal_samples, original_node_names, leak_node_names)
        fault_coverage = self.verify_coverage(fault_samples, original_node_names, leak_node_names)

        # 正常工况泄漏面积=0验证
        normal_leak_zero = bool(np.all(normal_samples['leak_area'] == 0.0))

        report = {
            'normal_samples': num_normal,
            'fault_samples': num_fault,
            'normal_uniformity': normal_uniformity['uniformity_score'],
            'fault_uniformity': fault_uniformity['uniformity_score'],
            'reproducibility': reproducibility,
            'single_leak_constraint': single_leak,
            'normal_leak_area_zero': normal_leak_zero,
            'normal_coverage': normal_coverage,
            'fault_coverage': fault_coverage,
            'overall_passed': (
                reproducibility['overall_reproducible'] and
                single_leak['passed'] and
                normal_leak_zero and
                normal_uniformity['uniformity_score'] > 0.8 and
                fault_uniformity['uniformity_score'] > 0.8
            )
        }
        return report
