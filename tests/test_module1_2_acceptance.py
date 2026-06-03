import copy
import os
import tempfile
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import wntr

# Ensure project root is importable when running tests directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import get_config
from src.network.hanoi_builder import HANOI_PIPE_DATA, create_hanoi_network
from src.network.hanoi_network import HanoiNetworkManager
from src.simulation.batch_simulator import BatchSimulator
from src.simulation.finetune_sample import FinetuneSampleGenerator
from src.simulation.lhs_sampler import LHSSampler
from src.simulation.preprocessor import (
    FinetuneDataset,
    SamplePreprocessor,
    WaterNetworkDataset,
)
from src.simulation.simulator import WNTRSimulatorEngine, compute_pdd_demand_scalar


def _cfg():
    return copy.deepcopy(get_config())



def _build_manager(config):
    mgr = HanoiNetworkManager(config)
    mgr.load_original_hanoi()
    mgr.build_extended_network()
    return mgr


def _fake_sim_result(reservoir_head):
    return {
        'node_head': np.full(66, float(reservoir_head), dtype=np.float32),
        'node_pressure': np.full(66, 20.0, dtype=np.float32),
        'node_demand': np.full(66, 0.01, dtype=np.float32),
        'link_flowrate': np.zeros(68, dtype=np.float32),
        'leak_demand': np.zeros(66, dtype=np.float32),
    }


def _build_dummy_train_npz(path, n_samples=30):
    rng = np.random.default_rng(123)
    n_nodes = 31
    n_leak = 65

    demands = rng.uniform(0.003, 0.015, size=(n_samples, n_nodes)).astype(np.float32)
    reservoir_heads = rng.uniform(95.0, 105.0, size=n_samples).astype(np.float32)
    leak_location_ids = np.zeros((n_samples, n_leak), dtype=np.float32)
    leak_relative_positions = np.zeros(n_samples, dtype=np.float32)
    leak_areas = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples // 3):
        loc = i % n_leak
        leak_location_ids[i, loc] = 1.0
        leak_areas[i] = float(rng.uniform(1e-5, 1e-2))
        if loc >= n_nodes:
            leak_relative_positions[i] = float(rng.uniform(0.05, 0.95))

    is_fault = leak_areas > 0
    node_heads = rng.uniform(90.0, 120.0, size=(n_samples, 66)).astype(np.float32)
    link_flowrates = rng.normal(0.0, 0.1, size=(n_samples, 68)).astype(np.float32)

    np.savez_compressed(
        path,
        node_heads=node_heads,
        node_pressures=node_heads - 1.0,
        link_flowrates=link_flowrates,
        demands=demands,
        reservoir_heads=reservoir_heads,
        leak_location_ids=leak_location_ids,
        leak_relative_positions=leak_relative_positions,
        leak_areas=leak_areas,
        leak_demands=np.zeros_like(node_heads, dtype=np.float32),
        is_fault=is_fault,
    )

    return {
        'node_heads': node_heads,
        'demands': demands,
        'reservoir_heads': reservoir_heads,
        'leak_location_ids': leak_location_ids,
        'leak_relative_positions': leak_relative_positions,
        'leak_areas': leak_areas,
        'is_fault': is_fault,
    }


def _build_dummy_finetune_npz(path, raw_train, config):
    monitor_nodes = config['network']['monitor_nodes']
    monitor_indices = [int(n) - 2 for n in monitor_nodes]
    monitor_heads = raw_train['node_heads'][:, 1:][:, monitor_indices]

    np.savez_compressed(
        path,
        monitor_heads=monitor_heads.astype(np.float32),
        demands=raw_train['demands'].astype(np.float32),
        reservoir_heads=raw_train['reservoir_heads'].astype(np.float32),
        leak_location_ids=raw_train['leak_location_ids'].astype(np.float32),
        leak_relative_positions=raw_train['leak_relative_positions'].astype(np.float32),
        leak_areas=raw_train['leak_areas'].astype(np.float32),
        is_fault=raw_train['is_fault'],
        node_heads=raw_train['node_heads'].astype(np.float32),
        monitor_node_names=np.array(monitor_nodes),
    )


def test_module1_original_hanoi_matches_appendix1_core_params():
    config = _cfg()
    wn = create_hanoi_network()

    assert len(HANOI_PIPE_DATA) == 34

    n_reservoirs = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Reservoir))
    n_junctions = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
    n_pipes = sum(1 for _ in wn.pipes())
    assert n_reservoirs == 1
    assert n_junctions == 31
    assert n_pipes == 34
    assert sum(1 for _ in wn.pumps()) == 0
    assert sum(1 for _ in wn.valves()) == 0

    reservoir = next(node for _, node in wn.nodes() if isinstance(node, wntr.network.Reservoir))
    assert reservoir.base_head == 100.0

    for name, node in wn.nodes():
        if isinstance(node, wntr.network.Junction):
            assert node.elevation == 0.0, name
            assert abs(node.demand_timeseries_list[0].base_value - 0.01) < 1e-12, name

    diameters_mm = sorted({round(pipe.diameter * 1000, 1) for _, pipe in wn.pipes()})
    assert diameters_mm == [304.8, 406.4, 508.0, 609.6, 762.0, 1016.0]

    for _, pipe in wn.pipes():
        assert pipe.roughness == 130

    wn.options.hydraulic.demand_model = 'PDA'
    wn.options.hydraulic.required_pressure = config['network']['required_pressure']
    wn.options.hydraulic.minimum_pressure = config['network']['minimum_pressure']
    wn.options.hydraulic.pressure_exponent = config['network']['pressure_exponent']
    sim = wntr.sim.WNTRSimulator(wn)
    results = sim.run_sim()
    assert not results.node['pressure'].empty

    g = wn.to_graph().to_undirected()
    n_loops = g.number_of_edges() - g.number_of_nodes() + 1
    assert n_loops == 3


def test_module1_extended_topology_matches_appendix3_and_k_rules():
    config = _cfg()
    mgr = _build_manager(config)
    wn = mgr.wn_extended

    n_junctions = sum(1 for _, n in wn.nodes() if isinstance(n, wntr.network.Junction))
    n_pipes = sum(1 for _ in wn.pipes())
    assert n_junctions == 65
    assert n_pipes == 68

    expected_leak_nodes = {f"Leak_{pipe_id}" for pipe_id, *_ in HANOI_PIPE_DATA}
    assert set(mgr.leak_node_names) == expected_leak_nodes

    for pipe_id, params in mgr.original_pipe_params.items():
        left_id = f"{pipe_id}_left"
        right_id = f"{pipe_id}_right"
        left = wn.get_link(left_id)
        right = wn.get_link(right_id)

        assert left.start_node_name == params['start_node']
        assert left.end_node_name == f"Leak_{pipe_id}"
        assert right.start_node_name == f"Leak_{pipe_id}"
        assert right.end_node_name == params['end_node']

        assert abs(left.diameter - params['diameter']) < 1e-12
        assert abs(right.diameter - params['diameter']) < 1e-12
        assert abs(left.roughness - params['roughness']) < 1e-12
        assert abs(right.roughness - params['roughness']) < 1e-12
        assert abs(left.minor_loss - params['minor_loss']) < 1e-12
        assert abs(right.minor_loss - params['minor_loss']) < 1e-12
        assert abs((left.length + right.length) - params['length']) < 1e-6

        leak_node = wn.get_node(f"Leak_{pipe_id}")
        assert abs(leak_node.demand_timeseries_list[0].base_value) < 1e-12
        assert leak_node.elevation == 0.0

    test_pipe = HANOI_PIPE_DATA[0][0]
    L_orig = mgr.original_pipe_params[test_pipe]['length']
    mgr.set_leak_position(test_pipe, -1.0)
    assert abs(wn.get_link(f"{test_pipe}_left").length - L_orig * config['network']['leak_k_min']) < 1e-6
    assert abs(wn.get_link(f"{test_pipe}_right").length - L_orig * (1.0 - config['network']['leak_k_min'])) < 1e-6

    mgr.set_leak_position(test_pipe, 2.0)
    assert abs(wn.get_link(f"{test_pipe}_left").length - L_orig * config['network']['leak_k_max']) < 1e-6
    assert abs(wn.get_link(f"{test_pipe}_right").length - L_orig * (1.0 - config['network']['leak_k_max'])) < 1e-6

    mgr.reset_pipe_lengths()


def test_module1_hydraulic_fidelity_under_no_leak():
    config = _cfg()
    mgr = _build_manager(config)
    result = mgr.verify_hydraulic_consistency(
        demand_multiplier=1.0,
        reservoir_head=100.0,
        k_values=[0.05, 0.5, 0.95],
    )

    assert result['passed'], result
    assert result['threshold_pct'] == 0.01
    assert result['num_junctions'] == 65
    assert result['num_pipes'] == 68
    for row in result['results_by_k']:
        assert row['max_pressure_diff_pct'] <= 0.01
        assert row['max_flow_diff_pct'] <= 0.01


def test_module1_model_io_and_topology_validation():
    config = _cfg()
    mgr = _build_manager(config)

    with _workspace_temp_dir() as tmp_path:
        inp_path = tmp_path / 'hanoi_ext.inp'
        model_path = tmp_path / 'hanoi_ext.pickle'

        mgr.export_to_inp(str(inp_path))
        assert inp_path.exists()

        loaded_inp = mgr.import_from_inp(str(inp_path))
        assert loaded_inp is not None

        sim = wntr.sim.WNTRSimulator(loaded_inp)
        results = sim.run_sim()
        assert not results.node['pressure'].empty

        mgr.save_model(str(model_path))
        assert model_path.exists()
        loaded_model = mgr.load_model(str(model_path))
        assert loaded_model is not None

        ok_val = mgr.validate_topology()
        assert len(ok_val['errors']) == 0, ok_val

    wn_no_res = wntr.network.WaterNetworkModel()
    wn_no_res.add_junction('J1', base_demand=0.01, elevation=0.0)
    wn_no_res.add_junction('J2', base_demand=0.01, elevation=0.0)
    wn_no_res.add_pipe('P1', 'J1', 'J2', length=100.0, diameter=0.3, roughness=130)

    mgr_no_res = HanoiNetworkManager(config)
    mgr_no_res.wn_extended = wn_no_res
    mgr_no_res._collect_extended_params()
    val_no_res = mgr_no_res.validate_topology()
    assert any('无水源' in e for e in val_no_res['errors'])

    wn_iso = copy.deepcopy(_build_manager(config).wn_extended)
    wn_iso.add_junction('Isolated_Node', base_demand=0.0, elevation=0.0)
    mgr_iso = HanoiNetworkManager(config)
    mgr_iso.wn_extended = wn_iso
    mgr_iso._collect_extended_params()
    val_iso = mgr_iso.validate_topology()
    assert any('Isolated_Node' in e and '孤立' in e for e in val_iso['errors'])

    baseline_mgr = _build_manager(config)
    wn_bad_len = copy.deepcopy(baseline_mgr.wn_extended)
    left_pipe = wn_bad_len.get_link('1_left')
    left_pipe._length = left_pipe._length + 100.0

    mgr_bad_len = HanoiNetworkManager(config)
    mgr_bad_len.wn_extended = wn_bad_len
    mgr_bad_len._collect_extended_params()
    mgr_bad_len.original_pipe_params['1'] = copy.deepcopy(baseline_mgr.original_pipe_params['1'])
    val_bad_len = mgr_bad_len.validate_topology()
    assert any('总长度' in e and '不符' in e for e in val_bad_len['errors'])

    wn_bad_demand = copy.deepcopy(baseline_mgr.wn_extended)
    wn_bad_demand.get_node('Leak_1').demand_timeseries_list[0].base_value = 0.005
    mgr_bad_demand = HanoiNetworkManager(config)
    mgr_bad_demand.wn_extended = wn_bad_demand
    mgr_bad_demand._collect_extended_params()
    val_bad_demand = mgr_bad_demand.validate_topology()
    assert any('base_demand' in e and '不为0' in e for e in val_bad_demand['errors'])


def test_module2_simulator_formulas_and_engine_consistency():
    config = _cfg()
    engine = WNTRSimulatorEngine(config)

    q = 0.123
    C = 130.0
    d = 0.508
    L = 850.0
    expected_hw = (10.667 * L) / (C ** 1.852 * d ** 4.871) * abs(q) ** 1.852
    assert np.isclose(
        engine.compute_hazen_williams_headloss(q, C, d, L),
        expected_hw,
        rtol=1e-12,
        atol=1e-12,
    )

    assert compute_pdd_demand_scalar(30.0, 0.01) == 0.01
    assert compute_pdd_demand_scalar(5.0, 0.01) == 0.0
    assert np.isclose(
        compute_pdd_demand_scalar(17.5, 0.01),
        0.01 * ((17.5 - 5.0) / (30.0 - 5.0)) ** (1.0 / 0.5),
        rtol=1e-12,
        atol=1e-12,
    )

    leak_q = engine.compute_leak_flow(pressure=20.0, leak_area=1e-4, discharge_coeff=0.75)
    expected_leak = 0.75 * 1e-4 * np.sqrt(2.0 * 9.81 * 20.0)
    assert np.isclose(leak_q, expected_leak, rtol=1e-12, atol=1e-12)

    mgr = _build_manager(config)
    wn = copy.deepcopy(mgr.wn_extended)

    steady = engine.run_steady_state(wn)
    assert steady is not None
    assert steady['node_head'].shape[0] == 66
    assert steady['link_flowrate'].shape[0] == 68

    pdd_report = engine.verify_pdd_accuracy(copy.deepcopy(mgr.wn_extended))
    assert pdd_report['passed'], pdd_report
    assert pdd_report['max_diff_pct'] <= 0.1

    sim_report = engine.verify_simulation_accuracy(copy.deepcopy(mgr.wn_extended))
    assert sim_report['passed'], sim_report
    assert sim_report['max_hw_headloss_diff_pct'] <= 0.1

    mass_report = engine.verify_mass_conservation(copy.deepcopy(mgr.wn_extended))
    assert mass_report['passed'], mass_report

    case_report = engine.generate_single_case_report(copy.deepcopy(mgr.wn_extended), case_name='acceptance')
    assert case_report['overall_passed'], case_report


def test_module2_lhs_sampler_constraints_reproducibility_and_coverage():
    config = _cfg()
    mgr = _build_manager(config)
    node_names = mgr.original_node_names
    leak_node_names = mgr.leak_node_names

    sampler = LHSSampler(config)
    normal = sampler.sample_normal_conditions(130, node_names, leak_node_names)
    fault = sampler.sample_fault_conditions(130, node_names, leak_node_names)

    assert normal['demands'].shape == (130, 31)
    assert normal['leak_location_id'].shape == (130, 65)
    assert np.all(normal['leak_area'] == 0.0)
    assert np.all(normal['leak_relative_position'] == 0.0)
    assert np.all(normal['leak_location_id'] == 0.0)
    assert np.all(~normal['is_fault'])

    d_low = config['network']['base_demand'] * config['simulation']['demand_range'][0]
    d_high = config['network']['base_demand'] * config['simulation']['demand_range'][1]
    h_low, h_high = config['simulation']['reservoir_head_range']
    area_low = config['simulation']['leak_area_range_cm2'][0] * 1e-4
    area_high = config['simulation']['leak_area_range_cm2'][1] * 1e-4

    assert np.all(normal['demands'] >= d_low - 1e-10)
    assert np.all(normal['demands'] <= d_high + 1e-10)
    assert np.all(normal['reservoir_head'] >= h_low - 1e-10)
    assert np.all(normal['reservoir_head'] <= h_high + 1e-10)

    single_leak = sampler.verify_single_leak_constraint(fault)
    assert single_leak['passed'], single_leak
    assert np.all(fault['is_fault'])

    assert np.all(fault['leak_area'] >= area_low - 1e-10)
    assert np.all(fault['leak_area'] <= area_high + 1e-10)

    location_indices = fault['location_indices']
    node_leak_mask = location_indices < len(node_names)
    pipe_leak_mask = ~node_leak_mask

    if np.any(node_leak_mask):
        assert np.all(fault['leak_relative_position'][node_leak_mask] == 0.0)

    if np.any(pipe_leak_mask):
        k_vals = fault['leak_relative_position'][pipe_leak_mask]
        assert np.all(k_vals >= config['network']['leak_k_min'] - 1e-10)
        assert np.all(k_vals <= config['network']['leak_k_max'] + 1e-10)

    repro = sampler.verify_reproducibility(32, node_names, leak_node_names)
    assert repro['overall_reproducible'], repro

    cov = sampler.verify_coverage(fault, node_names, leak_node_names)
    assert cov['covered_locations'] == 65
    assert cov['location_coverage_pct'] == 100.0


def test_module2_batch_split_ratio_and_deliverable_artifacts():
    config = _cfg()
    config['simulation']['num_normal_samples'] = 70
    config['simulation']['num_fault_samples'] = 20
    config['simulation']['num_test_samples'] = 10

    with _workspace_temp_dir() as tmp_path:
        bs = BatchSimulator(config)
        bs.base_model_path = str(tmp_path / 'hanoi_extend_base.pickle')
        bs.sample_dir = str(tmp_path / 'samples')
        bs.checkpoint_dir = str(Path(bs.sample_dir) / 'checkpoints')

        bs.initialize_base_model()

        def fake_batch_normal(self, base_wn, samples, node_names, num_workers=1, checkpoint_path=None):
            results = []
            for i in range(len(samples['demands'])):
                results.append({
                    'type': 'normal',
                    'demands': samples['demands'][i],
                    'reservoir_head': float(samples['reservoir_head'][i]),
                    'leak_location_id': np.zeros(samples['leak_location_id'].shape[1], dtype=np.float32),
                    'leak_relative_position': 0.0,
                    'leak_area': 0.0,
                    **_fake_sim_result(samples['reservoir_head'][i]),
                })
            return results

        def fake_batch_fault(self, base_wn, samples, node_names, leak_node_names, original_pipe_names,
                             num_workers=1, checkpoint_path=None):
            results = []
            for i in range(len(samples['demands'])):
                results.append({
                    'type': 'fault',
                    'demands': samples['demands'][i],
                    'reservoir_head': float(samples['reservoir_head'][i]),
                    'leak_location_id': samples['leak_location_id'][i],
                    'leak_relative_position': float(samples['leak_relative_position'][i]),
                    'leak_area': float(samples['leak_area'][i]),
                    **_fake_sim_result(samples['reservoir_head'][i]),
                })
            return results

        with patch.object(BatchSimulator, '_batch_simulate_normal', new=fake_batch_normal), \
                patch.object(BatchSimulator, '_batch_simulate_fault', new=fake_batch_fault):
            train_results, test_results = bs.generate_all_samples(num_workers=1)

        assert len(train_results) == 90
        assert len(test_results) == 10

        train_fault = sum(1 for r in train_results if r['type'] == 'fault')
        test_fault = sum(1 for r in test_results if r['type'] == 'fault')

        assert train_fault == 20
        assert len(train_results) - train_fault == 70
        assert test_fault == 2
        assert len(test_results) - test_fault == 8

        train_file = Path(bs.sample_dir) / 'train_samples.npz'
        test_file = Path(bs.sample_dir) / 'test_samples.npz'
        assert train_file.exists()
        assert test_file.exists()

        train_data = np.load(train_file)
        test_data = np.load(test_file)
        assert train_data['demands'].shape[0] == 90
        assert test_data['demands'].shape[0] == 10


def test_module2_batch_multiprocess_uses_ordered_imap():
    import src.simulation.batch_simulator as bs_mod

    class FakePool:
        used_imap = False
        used_imap_unordered = False

        def __init__(self, processes):
            self.processes = processes

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def imap(self, func, iterable):
            FakePool.used_imap = True
            for args in iterable:
                yield func(args)

        def imap_unordered(self, func, iterable):
            FakePool.used_imap_unordered = True
            values = [func(args) for args in iterable]
            for v in values[::-1]:
                yield v

    def fake_worker(args):
        _, _, reservoir_head, _, _ = args
        return {
            'node_head': np.array([float(reservoir_head)], dtype=np.float32),
            'node_pressure': np.array([20.0], dtype=np.float32),
            'node_demand': np.array([0.01], dtype=np.float32),
            'link_flowrate': np.array([0.0], dtype=np.float32),
            'leak_demand': np.array([0.0], dtype=np.float32),
        }

    config = _cfg()
    bs = BatchSimulator(config)
    samples = {
        'demands': np.array([[0.010], [0.011], [0.012], [0.013]], dtype=np.float32),
        'reservoir_head': np.array([111.0, 112.0, 113.0, 114.0], dtype=np.float32),
        'leak_location_id': np.zeros((4, 65), dtype=np.float32),
    }

    with patch.object(bs_mod, 'Pool', new=FakePool), \
            patch.object(bs_mod, 'cpu_count', new=lambda: 2), \
            patch.object(bs_mod, '_simulate_normal_worker', new=fake_worker):
        results = bs._batch_simulate_normal(base_wn=None, samples=samples, node_names=['2'], num_workers=2)

    assert FakePool.used_imap is True
    assert FakePool.used_imap_unordered is False
    assert [float(r['reservoir_head']) for r in results] == [111.0, 112.0, 113.0, 114.0]


def test_module2_finetune_generator_sparse_monitor_and_bias_setup():
    config = _cfg()
    config['simulation']['num_finetune_normal'] = 2
    config['simulation']['num_finetune_fault'] = 1

    gen = FinetuneSampleGenerator(config)

    with _workspace_temp_dir() as tmp_path:
        base_model_path = tmp_path / 'hanoi_extend_base.pickle'
        results = gen.generate_finetune_samples(str(base_model_path))

    assert len(results) == 3
    assert gen.MONITOR_NODES == config['network']['monitor_nodes']

    fault_count = 0
    for row in results:
        assert set(row['monitor_heads'].keys()) == set(gen.MONITOR_NODES)
        assert set(row['monitor_pressures'].keys()) == set(gen.MONITOR_NODES)
        if row['type'] == 'fault':
            fault_count += 1
            assert row['leak_area'] > 0
        else:
            assert row['leak_area'] == 0

    assert fault_count == 1


def test_module2_preprocessor_exports_pytorch_dataset():
    config = _cfg()

    with _workspace_temp_dir() as tmp_path:
        train_path = tmp_path / 'train_samples.npz'
        finetune_path = tmp_path / 'finetune_samples.npz'

        raw_train = _build_dummy_train_npz(train_path)
        _build_dummy_finetune_npz(finetune_path, raw_train, config)

        preprocessor = SamplePreprocessor(copy.deepcopy(config))

        train_ds = preprocessor.preprocess_train_samples(str(train_path))
        assert isinstance(train_ds, WaterNetworkDataset)
        x, y, is_fault = train_ds[0]
        assert x.shape[0] == 132
        assert y.shape[0] == 133
        assert isinstance(is_fault.item(), bool)

        test_ds = preprocessor.preprocess_test_samples(str(train_path))
        assert isinstance(test_ds, WaterNetworkDataset)

        finetune_ds = preprocessor.preprocess_finetune_samples(str(finetune_path))
        assert isinstance(finetune_ds, FinetuneDataset)
        x_ft, y_ft, is_fault_ft = finetune_ds[0]
        assert x_ft.shape[0] == 132
        assert y_ft.shape[0] == 6
        assert isinstance(is_fault_ft.item(), bool)

        report = preprocessor.generate_statistical_report(str(train_path))
        assert report['total_samples'] > 0
        assert report['wntr_consistency']['engine'] == 'WNTRSimulator'
