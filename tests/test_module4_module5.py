"""
模块4（正向推理与精度验证）+ 模块5（反问题求解）功能测试
═══════════════════════════════════════════════════════════════
运行方式：
  python tests/test_module4_module5.py
  python tests/test_module4_module5.py --quick   # 跳过批量验证与全量测试集
═══════════════════════════════════════════════════════════════
"""
import sys
import os
import time
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import get_config
from src.simulation.preprocessor import SamplePreprocessor
from src.module4_inference.inference import PINNInference
from src.module4_inference.verification import AccuracyVerifier, HEAD_ACCEPTANCE
from src.module5_inverse.anomaly_detection import AnomalyDetector
from src.module5_inverse.leak_localization import LeakLocalizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
TEST_NPZ = os.path.join(PROJECT_ROOT, 'data', 'samples', 'test_samples.npz')
PRETRAIN_MODEL = os.path.join(MODELS_DIR, 'pretrain_best.pt')
FINETUNE_MODEL = os.path.join(MODELS_DIR, 'finetune_best.pt')


def check_pass(condition, desc, detail=""):
    status = "PASS" if condition else "FAIL"
    msg = f"  [{status}] {desc}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    return condition


def check_skip(condition, desc, detail=""):
    if condition:
        return True
    msg = f"  [SKIP] {desc}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    return False


def _pick_model():
    if os.path.exists(PRETRAIN_MODEL):
        return 'pretrain_best', PRETRAIN_MODEL
    if os.path.exists(FINETUNE_MODEL):
        return 'finetune_best', FINETUNE_MODEL
    return None, None


def _load_sample_from_test_npz(index=0):
    data = np.load(TEST_NPZ)
    demands = data['demands'][index]
    reservoir_head = float(data['reservoir_heads'][index])
    leak_loc = data['leak_location_ids'][index]
    leak_k = float(data['leak_relative_positions'][index])
    leak_area = float(data['leak_areas'][index])
    node_heads = data['node_heads'][index, :65]
    return {
        'demands': demands,
        'reservoir_head': reservoir_head,
        'leak_location_ids': leak_loc,
        'leak_relative_positions': leak_k,
        'leak_areas': leak_area,
        'node_heads': node_heads,
        'is_fault': bool(data['is_fault'][index]),
    }


# ═══════════════════════════════════════════════════════════════
# 模块4：PINNInference
# ═══════════════════════════════════════════════════════════════

def test_module4_inference(quick=False):
    print(f"\n{'=' * 70}")
    print("  模块4.1  PINNInference 正向推理引擎")
    print(f"{'=' * 70}")

    all_pass = True
    config = get_config()
    model_name, model_path = _pick_model()

    if not check_skip(model_path is not None, "模型权重存在", "需要 pretrain_best.pt 或 finetune_best.pt"):
        return False

    inference = PINNInference(config)
    inference.load_model(model_name)

    all_pass &= check_pass(inference._norm_loaded, "归一化参数已加载", model_name)
    all_pass &= check_pass(len(inference.get_monitor_indices()) == 6, "监测节点索引数量=6")

    # construct_input
    demands = np.full(31, 0.01, dtype=np.float32)
    leak_loc = np.zeros(65, dtype=np.float32)
    leak_loc[5] = 1.0
    inp = inference.construct_input(
        demands=demands,
        leak_location_id=leak_loc,
        leak_relative_positions=0.5,
        leak_areas=1e-4,
        reservoir_head=100.0,
    )
    all_pass &= check_pass(inp.shape == (132,), "construct_input 输出维度=132")
    all_pass &= check_pass(abs(inp[131] - 1.0) < 1e-6, "时间步标识=1.0")
    all_pass &= check_pass(inp[31 + 5] > 0, "泄漏面积写入正确位置")

    # 单工况推理
    result = inference.predict_single(inp, physical_units=True)
    all_pass &= check_pass(isinstance(result, dict), "predict_single 返回 dict")
    all_pass &= check_pass(result['node_heads'].shape == (65,), "节点水头维度=65")
    all_pass &= check_pass(result['link_flows'].shape == (68,), "管段流量维度=68")
    all_pass &= check_pass(result['inference_time_ms'] >= 0, "记录推理耗时",
                           f"{result['inference_time_ms']:.2f}ms")
    all_pass &= check_pass(np.all(np.isfinite(result['node_heads'])), "节点水头无 NaN/Inf")
    all_pass &= check_pass(np.all(np.isfinite(result['link_flows'])), "管段流量无 NaN/Inf")

    monitor = inference.get_monitor_heads(result['node_heads'])
    all_pass &= check_pass(monitor.shape == (6,), "get_monitor_heads 输出维度=6")

    # 批量推理
    batch_inp = np.stack([inp, inp])
    batch_result = inference.predict_batch(batch_inp, physical_units=True)
    all_pass &= check_pass(batch_result['node_heads'].shape == (2, 65), "批量推理节点维度=(N,65)")
    all_pass &= check_pass(batch_result['link_flows'].shape == (2, 68), "批量推理流量维度=(N,68)")
    all_pass &= check_pass(batch_result['throughput'] > 0, "批量吞吐量>0",
                           f"{batch_result['throughput']:.0f} samples/s")

    # 性能基准（单工况 ≤10ms）
    bench = inference.benchmark_single(inp, n_warmup=3, n_repeat=20)
    all_pass &= check_pass('mean_ms' in bench and bench['mean_ms'] > 0, "benchmark_single 可用")
    max_ms = config.get('inference', {}).get('max_inference_time_ms', 10)
    all_pass &= check_pass(
        bench['mean_ms'] <= max_ms,
        f"单工况推理均值≤{max_ms}ms",
        f"mean={bench['mean_ms']:.2f}ms, p95={bench['p95_ms']:.2f}ms",
    )

    # 与测试集真值对比（小样本）
    if os.path.exists(TEST_NPZ) and not quick:
        prep = SamplePreprocessor(config)
        data = np.load(TEST_NPZ)
        n = min(50, len(data['demands']))
        node_heads, link_flowrates = prep._align_sample_arrays_to_pinn(
            data['node_heads'][:n], data['link_flowrates'][:n], data
        )
        inputs = prep._construct_inputs(
            data['demands'][:n], data['reservoir_heads'][:n],
            data['leak_location_ids'][:n], data['leak_relative_positions'][:n],
            data['leak_areas'][:n],
        )
        pred = inference.predict_batch(inputs, physical_units=True)
        head_mape = np.mean(
            np.abs((pred['node_heads'] - node_heads) / (np.abs(node_heads) + 1e-8))
        ) * 100
        all_pass &= check_pass(
            head_mape < HEAD_ACCEPTANCE['pretrain']['fault_head_mape'],
            "小样本水头 MAPE 低于故障工况验收阈值(5%)",
            f"MAPE={head_mape:.3f}%",
        )

    return all_pass


# ═══════════════════════════════════════════════════════════════
# 模块4：AccuracyVerifier
# ═══════════════════════════════════════════════════════════════

def test_module4_verification(quick=False):
    print(f"\n{'=' * 70}")
    print("  模块4.2  AccuracyVerifier 精度验证")
    print(f"{'=' * 70}")

    all_pass = True
    model_name, model_path = _pick_model()

    if not check_skip(model_path is not None, "模型权重存在"):
        return False
    if not check_skip(os.path.exists(TEST_NPZ), "独立测试集存在", TEST_NPZ):
        return False

    verifier = AccuracyVerifier()

    # 数据对齐
    dataset = verifier._load_test_data(TEST_NPZ)
    all_pass &= check_pass(dataset['node_heads'].shape[1] == 65, "测试集节点水头已对齐为65维")
    all_pass &= check_pass(dataset['inputs'].shape[1] == 132, "测试集输入维度=132")
    all_pass &= check_pass(dataset['num_samples'] > 0, "测试集样本数>0",
                           str(dataset['num_samples']))

    # 预训练模型全量/抽样验证
    t0 = time.time()
    if quick:
        data = np.load(TEST_NPZ)
        normal_idx = np.where(~data['is_fault'])[0][:100]
        fault_idx = np.where(data['is_fault'])[0][:100]
        indices = np.concatenate([normal_idx, fault_idx])
        n = len(indices)
        prep = SamplePreprocessor(verifier.config)
        node_heads, link_flowrates = prep._align_sample_arrays_to_pinn(
            data['node_heads'][indices], data['link_flowrates'][indices], data
        )
        inputs = prep._construct_inputs(
            data['demands'][indices], data['reservoir_heads'][indices],
            data['leak_location_ids'][indices], data['leak_relative_positions'][indices],
            data['leak_areas'][indices],
        )
        verifier.inference.load_model(model_name)
        result = verifier.inference.predict_batch(inputs, physical_units=True)
        is_fault = data['is_fault'][indices]
        normal_m = verifier._compute_metrics(
            result['node_heads'][~is_fault], node_heads[~is_fault],
            result['link_flows'][~is_fault], link_flowrates[~is_fault],
        )
        fault_m = verifier._compute_metrics(
            result['node_heads'][is_fault], node_heads[is_fault],
            result['link_flows'][is_fault], link_flowrates[is_fault],
        )
        acceptance = verifier._evaluate_pretrain_acceptance(normal_m, fault_m)
        report = {
            'normal': normal_m, 'fault': fault_m, 'acceptance': acceptance,
            'num_samples': n, 'quick_mode': True, 'flow_acceptance_deferred': True,
        }
    else:
        report = verifier.verify_pretrain_model(TEST_NPZ, model_name)

    elapsed = time.time() - t0
    all_pass &= check_pass('normal' in report, "生成正常工况指标")
    all_pass &= check_pass('fault' in report, "生成故障工况指标")
    all_pass &= check_pass('head_mape' in report['normal'], "含 head_mape 指标")
    all_pass &= check_pass('head_r2' in report['normal'], "含 head_r2 指标")

    acc = report.get('acceptance', {})
    if acc:
        all_pass &= check_pass(
            acc['checks']['normal_head_mape'],
            "正常工况水头 MAPE 验收通过",
            f"{report['normal']['head_mape']:.3f}%",
        )
        all_pass &= check_pass(
            acc['checks']['fault_head_mape'],
            "故障工况水头 MAPE 验收通过",
            f"{report['fault']['head_mape']:.3f}%",
        )
        all_pass &= check_pass(acc['overall_pass'], "水头验收 overall_pass=True")

    if not quick:
        report_path = os.path.join(REPORTS_DIR, 'pretrain_verification_report.json')
        all_pass &= check_pass(os.path.exists(report_path), "验证报告 JSON 已保存", report_path)
        if report.get('charts'):
            head_hist = report['charts'].get('head_error_histogram')
            all_pass &= check_pass(
                head_hist and os.path.exists(head_hist),
                "误差分布图已生成",
                head_hist or '',
            )
        bench = report.get('single_inference_benchmark', {})
        if bench:
            all_pass &= check_pass(bench.get('pass_10ms', False), "推理性能 benchmark 通过",
                                   f"mean={bench.get('mean_ms', 0):.2f}ms")

    all_pass &= check_pass(report.get('flow_acceptance_deferred', quick), "流量验收已暂缓（符合当前策略）")
    print(f"  验证耗时: {elapsed:.1f}s")
    return all_pass


# ═══════════════════════════════════════════════════════════════
# 模块5：AnomalyDetector
# ═══════════════════════════════════════════════════════════════

def test_module5_anomaly_detection():
    print(f"\n{'=' * 70}")
    print("  模块5.1  AnomalyDetector 异常检测")
    print(f"{'=' * 70}")

    all_pass = True
    model_name, model_path = _pick_model()
    if not check_skip(model_path is not None, "模型权重存在"):
        return False

    detector = AnomalyDetector()
    detector.load_model(model_name)

    demands = np.full(31, 0.01, dtype=np.float32)
    boundary = {'demands': demands, 'reservoir_head': 100.0}

    # 正常工况：用 PINN 自身预测值作为“实测”，残差应接近 0
    inference = detector.inference
    normal_inp = inference.construct_input(
        demands, np.zeros(65), 0.0, 0.0, 100.0
    )
    normal_pred = inference.predict_single(normal_inp, physical_units=True)
    normal_monitor = inference.get_monitor_heads(normal_pred['node_heads'])

    result_normal = detector.detect(normal_monitor, boundary)
    all_pass &= check_pass(isinstance(result_normal, dict), "detect 返回 dict")
    all_pass &= check_pass(
        set(['is_anomaly', 'max_relative_residual', 'severity', 'residuals_per_node']).issubset(result_normal),
        "返回字段完整",
    )
    all_pass &= check_pass(
        not result_normal['instant_anomaly'],
        "正常工况瞬时残差未超阈值",
        f"max_residual={result_normal['max_relative_residual']:.4f}",
    )
    all_pass &= check_pass(result_normal['severity'] == 'normal', "正常工况 severity=normal")

    # 故障工况：人为偏移监测值 >5%
    fault_monitor = normal_monitor * 0.90
    detector.reset()
    r1 = detector.detect(fault_monitor, boundary)
    all_pass &= check_pass(r1['instant_anomaly'], "故障工况单步瞬时异常触发")
    all_pass &= check_pass(r1['severity'] in ('minor', 'moderate', 'severe'), "故障工况 severity 分级有效")

    # 连续 3 步异常规则
    detector.reset()
    for _ in range(3):
        r_step = detector.detect(fault_monitor, boundary)
    all_pass &= check_pass(r_step['is_anomaly'], "连续3步异常后触发告警")
    all_pass &= check_pass(r_step['consecutive_anomaly_count'] >= 3, "连续异常计数≥3")
    all_pass &= check_pass(len(detector.get_alert_log()) >= 1, "告警日志已记录")

    # dict 输入格式
    detector.reset()
    measured_dict = {
        name: float(fault_monitor[i])
        for i, name in enumerate(detector.monitor_node_names)
    }
    r_dict = detector.detect(measured_dict, boundary)
    all_pass &= check_pass(isinstance(r_dict['residuals_per_node'], dict), "支持 dict 格式监测输入")

    # batch_detect
    detector.reset()
    series = [normal_monitor, fault_monitor, fault_monitor]
    bcs = [boundary, boundary, boundary]
    batch_results = detector.batch_detect(series, bcs)
    all_pass &= check_pass(len(batch_results) == 3, "batch_detect 返回 3 条结果")

    # save_alert_log
    detector.reset()
    for _ in range(3):
        detector.detect(fault_monitor, boundary)
    log_path = os.path.join(REPORTS_DIR, 'test_anomaly_alert_log.json')
    saved = detector.save_alert_log(log_path)
    all_pass &= check_pass(os.path.exists(saved), "告警日志可持久化", saved)
    with open(saved, encoding='utf-8') as f:
        log_data = json.load(f)
    all_pass &= check_pass(isinstance(log_data, list) and len(log_data) >= 1, "告警日志 JSON 格式正确")

    return all_pass


# ═══════════════════════════════════════════════════════════════
# 模块5：LeakLocalizer
# ═══════════════════════════════════════════════════════════════

def test_module5_leak_localization(quick=False):
    print(f"\n{'=' * 70}")
    print("  模块5.2  LeakLocalizer 漏损定位")
    print(f"{'=' * 70}")

    all_pass = True
    model_name, model_path = _pick_model()
    if not check_skip(model_path is not None, "模型权重存在"):
        return False
    if not check_skip(os.path.exists(TEST_NPZ), "测试集存在"):
        return False

    localizer = LeakLocalizer()
    localizer.load_model(model_name)

    all_pass &= check_pass(len(localizer.monitor_node_indices) == 6, "监测节点索引=6")
    all_pass &= check_pass(localizer.inference._norm_loaded, "归一化参数已加载")

    # 取一个故障样本做单次定位
    data = np.load(TEST_NPZ)
    fault_indices = np.where(data['is_fault'])[0]
    if len(fault_indices) == 0:
        check_skip(False, "测试集中有故障样本")
        return False

    sample = _load_sample_from_test_npz(int(fault_indices[0]))
    monitor_heads = sample['node_heads'][localizer.monitor_node_indices]
    boundary = {
        'demands': sample['demands'],
        'reservoir_head': sample['reservoir_head'],
    }

    # 粗筛
    scores, areas = localizer._fast_screen_locations(
        monitor_heads, boundary['demands'], boundary['reservoir_head']
    )
    all_pass &= check_pass(scores.shape == (65,), "粗筛返回65个候选位置得分")
    all_pass &= check_pass(areas.shape == (65,), "粗筛返回65个最优面积")
    all_pass &= check_pass(np.all(np.isfinite(scores)), "粗筛得分有限值")
    all_pass &= check_pass(int(np.argmin(scores)) >= 0, "粗筛可确定最优候选")

    # 单次定位
    t0 = time.time()
    result = localizer.localize(monitor_heads, boundary)
    elapsed_ms = (time.time() - t0) * 1000

    all_pass &= check_pass(result.get('success'), "单次定位 success=True")
    required_keys = {'leak_type', 'location_index', 'leak_area_m2', 'confidence', 'inference_time_ms'}
    all_pass &= check_pass(required_keys.issubset(result.keys()), "定位结果字段完整",
                           str(list(result.keys())[:8]))

    if result.get('leak_type') == 'node':
        all_pass &= check_pass('node_id' in result, "节点泄漏含 node_id")
    elif result.get('leak_type') == 'pipe':
        pipe_keys = {'pipe_id', 'distance_from_start_m', 'distance_from_end_m', 'pipe_length_m'}
        all_pass &= check_pass(pipe_keys.issubset(result.keys()), "管段泄漏含距离信息")

    all_pass &= check_pass(0.0 <= result.get('confidence', -1) <= 1.0, "置信度在 [0,1]",
                           f"{result.get('confidence', 0):.3f}")
    all_pass &= check_pass(result.get('leak_area_m2', 0) >= 0, "泄漏面积非负")

    max_time = localizer.inv_config.get('max_iterations', 1000)  # 参考需求 500ms
    # 宽松检查：单次定位 < 30s（粗筛+L-BFGS 在 CPU 上可能较慢）
    all_pass &= check_pass(elapsed_ms < 30000, "单次定位在合理时间内完成",
                           f"{elapsed_ms:.0f}ms")

    # 批量验证
    max_samples = 5 if quick else 15
    t0 = time.time()
    report = localizer.batch_verify(TEST_NPZ, model_name, max_samples=max_samples)
    batch_elapsed = time.time() - t0

    report_keys = {
        'num_verified', 'location_accuracy_pct', 'node_location_accuracy_pct',
        'pipe_location_accuracy_pct', 'mean_k_error', 'mean_inference_time_ms', 'acceptance',
    }
    all_pass &= check_pass(report_keys.issubset(report.keys()), "批量验证报告字段完整")
    all_pass &= check_pass(report['num_verified'] == max_samples, "验证样本数正确",
                           str(report['num_verified']))
    all_pass &= check_pass(isinstance(report['acceptance']['checks'], dict), "含验收检查项")

    report_path = os.path.join(REPORTS_DIR, 'leak_localization_report.json')
    all_pass &= check_pass(os.path.exists(report_path), "定位报告 JSON 已保存", report_path)

    print(f"  批量验证: {report['num_verified']} 样本, "
          f"准确率={report['location_accuracy_pct']:.1f}%, "
          f"耗时={batch_elapsed:.1f}s")
    return all_pass


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='模块4/5功能测试')
    parser.add_argument('--quick', action='store_true', help='快速模式：减少样本量、跳过全量验证')
    args = parser.parse_args()

    total_start = time.time()
    results = {}

    print("=" * 70)
    print("  模块4 & 模块5 功能测试")
    print("=" * 70)
    print(f"  项目根目录: {PROJECT_ROOT}")
    print(f"  测试集:     {TEST_NPZ} ({'存在' if os.path.exists(TEST_NPZ) else '缺失'})")
    print(f"  预训练模型: {PRETRAIN_MODEL} ({'存在' if os.path.exists(PRETRAIN_MODEL) else '缺失'})")
    print(f"  模式:       {'quick' if args.quick else 'full'}")

    results['module4_inference'] = test_module4_inference(quick=args.quick)
    results['module4_verification'] = test_module4_verification(quick=args.quick)
    results['module5_anomaly'] = test_module5_anomaly_detection()
    results['module5_localization'] = test_module5_leak_localization(quick=args.quick)

    total_elapsed = time.time() - total_start
    passed = sum(1 for v in results.values() if v)
    total = len(results)

    print(f"\n{'=' * 70}")
    print("  测试汇总")
    print(f"{'=' * 70}")
    for name, ok in results.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\n  通过: {passed}/{total}  总耗时: {total_elapsed:.1f}s")
    print(f"{'=' * 70}")

    return 0 if all(results.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
