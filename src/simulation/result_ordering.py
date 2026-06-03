"""
WNTR 仿真结果与 PINN 拓扑顺序对齐工具。

WNTRSimulator 返回的 DataFrame 行顺序通常与 wn.node_name_list 不一致
（扩展 Hanoi 网中水库 '1' 常在结果最后一列）。若直接用 .values 或 node_heads[:, 1:]，
节点水头监督与物理关联矩阵错位，流量（尤其故障工况）难以收敛。
"""
from functools import lru_cache

import numpy as np

from src.pinn.pinn_model import build_hanoi_topology


@lru_cache(maxsize=1)
def get_pinn_node_names():
    """PINN 输出 [0:65] 对应的节点名（不含水库）。"""
    return list(build_hanoi_topology()['node_names'])


@lru_cache(maxsize=1)
def get_pinn_pipe_names():
    """PINN 输出 [65:133] 对应的管段名。"""
    return list(build_hanoi_topology()['pipe_names'])


def reorder_by_names(values, source_names, target_names):
    """按 target_names 从 values（与 source_names 同序）中抽取一维数组。"""
    name_to_val = {str(n): float(v) for n, v in zip(source_names, values)}
    return np.array([name_to_val[str(n)] for n in target_names], dtype=np.float32)


def reorder_node_matrix(node_matrix, source_names, target_names=None):
    """(N, len(source)) → (N, len(target))，按节点名对齐。"""
    target_names = target_names or get_pinn_node_names()
    name_to_col = {str(n): i for i, n in enumerate(source_names)}
    out = np.zeros((node_matrix.shape[0], len(target_names)), dtype=np.float32)
    for j, name in enumerate(target_names):
        col = name_to_col[str(name)]
        out[:, j] = node_matrix[:, col]
    return out


def reorder_link_matrix(link_matrix, source_names, target_names=None):
    """(N, len(source)) → (N, len(target))，按管段名对齐。"""
    target_names = target_names or get_pinn_pipe_names()
    name_to_col = {str(n): i for i, n in enumerate(source_names)}
    out = np.zeros((link_matrix.shape[0], len(target_names)), dtype=np.float32)
    for j, name in enumerate(target_names):
        col = name_to_col[str(name)]
        out[:, j] = link_matrix[:, col]
    return out


def extract_from_simulation(results):
    """
    从 WNTR 稳态结果提取与 PINN 拓扑一致的 65 节点 + 68 管段数组。

    返回:
        node_head, node_pressure, node_demand, link_flowrate, leak_demand,
        node_index_names, link_index_names
    """
    head_row = results.node['head'].iloc[-1]
    node_index_names = [str(n) for n in head_row.index]
    link_index_names = [str(n) for n in results.link['flowrate'].iloc[-1].index]
    pinn_nodes = get_pinn_node_names()
    pinn_pipes = get_pinn_pipe_names()

    node_head = reorder_by_names(head_row.values, node_index_names, pinn_nodes)
    node_pressure = reorder_by_names(
        results.node['pressure'].iloc[-1].values, node_index_names, pinn_nodes)
    node_demand = reorder_by_names(
        results.node['demand'].iloc[-1].values, node_index_names, pinn_nodes)
    link_flowrate = reorder_by_names(
        results.link['flowrate'].iloc[-1].values, link_index_names, pinn_pipes)

    leak_demand = None
    if 'leak_demand' in results.node:
        leak_demand = reorder_by_names(
            results.node['leak_demand'].iloc[-1].values, node_index_names, pinn_nodes)

    return {
        'node_head': node_head,
        'node_pressure': node_pressure,
        'node_demand': node_demand,
        'link_flowrate': link_flowrate,
        'leak_demand': leak_demand,
        'node_index_names': node_index_names,
        'link_index_names': link_index_names,
    }
