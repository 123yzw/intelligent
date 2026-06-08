"""M1-1: 扩展管网 leak_node_names 须按 Leak_ID 数值排序。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.network.hanoi_network import HanoiNetworkManager, _sort_leak_node_names


def _expected_leak_order(n=34):
    return [f'Leak_{i}' for i in range(1, n + 1)]


def test_sort_leak_node_names_helper():
    shuffled = ['Leak_12', 'Leak_3', 'Leak_34', 'Leak_1']
    assert _sort_leak_node_names(shuffled) == ['Leak_1', 'Leak_3', 'Leak_12', 'Leak_34']


def test_build_extended_leak_order():
    mgr = HanoiNetworkManager()
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    assert mgr.leak_node_names == _expected_leak_order()
    assert mgr.leak_node_names == sorted(
        mgr.leak_node_names, key=lambda n: int(n.replace('Leak_', ''))
    )


def test_collect_extended_params_leak_order():
    mgr = HanoiNetworkManager()
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    mgr._collect_extended_params()
    assert mgr.leak_node_names == _expected_leak_order()


def test_collect_names_from_extended_leak_order():
    mgr = HanoiNetworkManager()
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    mgr._collect_names_from_extended()
    assert mgr.leak_node_names == _expected_leak_order()


if __name__ == '__main__':
    test_sort_leak_node_names_helper()
    test_build_extended_leak_order()
    test_collect_extended_params_leak_order()
    test_collect_names_from_extended_leak_order()
    print('test_hanoi_leak_order: ALL PASS')
