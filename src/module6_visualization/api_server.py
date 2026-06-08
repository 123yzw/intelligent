"""
模块6：三维可视化演示模块 Flask API 服务。
提供管网拓扑、PINN 推理、WNTR 仿真对比、漏损定位等 REST 接口。
"""
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np
import os
import json

from src.network.hanoi_network import HanoiNetworkManager
from src.module4_inference.inference import PINNInference
from src.module5_inverse.anomaly_detection import AnomalyDetector
from src.module5_inverse.leak_localization import LeakLocalizer
from src.module6_visualization.visualization_service import VisualizationService
from src.config_loader import get_config


app = Flask(__name__, static_folder=None)
CORS(app)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VISUALIZATION_DIR = os.path.join(PROJECT_ROOT, 'visualization')

config = get_config()
network_mgr = HanoiNetworkManager(config)
inference_engine = None
anomaly_detector = None
leak_localizer = None
vis_service = None


def init_system():
    """初始化管网、PINN 推理引擎与可视化服务。"""
    global inference_engine, anomaly_detector, leak_localizer, network_mgr, vis_service

    network_mgr.load_original_hanoi()
    network_mgr.build_extended_network()

    inference_engine = PINNInference(config)
    anomaly_detector = AnomalyDetector(config)
    leak_localizer = LeakLocalizer(config)
    vis_service = VisualizationService(config, network_mgr, inference_engine)

    try:
        inference_engine.load_model('finetune_best')
        anomaly_detector.load_model('finetune_best')
        leak_localizer.load_model('finetune_best')
    except Exception:
        try:
            inference_engine.load_model('pretrain_best')
            anomaly_detector.load_model('pretrain_best')
            leak_localizer.load_model('pretrain_best')
        except Exception:
            try:
                inference_engine.load_model('pretrain_best')
            except Exception:
                pass


@app.route('/')
def index():
    return send_from_directory(VISUALIZATION_DIR, 'index.html')


@app.route('/css/<path:filename>')
def serve_css(filename):
    return send_from_directory(os.path.join(VISUALIZATION_DIR, 'css'), filename)


@app.route('/js/<path:filename>')
def serve_js(filename):
    return send_from_directory(os.path.join(VISUALIZATION_DIR, 'js'), filename)


@app.route('/api/network/info', methods=['GET'])
def get_network_info():
    info = network_mgr.get_network_info()
    info.update(vis_service.get_topology_meta())
    return jsonify(info)


@app.route('/api/network/coordinates', methods=['GET'])
def get_network_coordinates():
    return jsonify(network_mgr.get_node_coordinates())


@app.route('/api/network/topology', methods=['GET'])
def get_network_topology():
    return jsonify(network_mgr.get_pipe_topology())


@app.route('/api/network/validate', methods=['GET'])
def validate_network():
    return jsonify(network_mgr.validate_topology())


@app.route('/api/inference/single', methods=['POST'])
def run_inference():
    data = request.json
    try:
        input_vector = inference_engine.construct_input(
            demands=data['demands'],
            leak_location_id=np.array(data.get('leak_location_id', [0] * 65)),
            leak_relative_positions=data.get('leak_relative_position', 0.0),
            leak_areas=data.get('leak_area', 0.0),
            reservoir_head=data['reservoir_head'],
        )
        result = inference_engine.predict_single(input_vector)
        return jsonify({
            'node_heads': result['node_heads'].tolist(),
            'link_flows': result['link_flows'].tolist(),
            'inference_time_ms': result['inference_time_ms'],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/simulation/single', methods=['POST'])
def run_simulation():
    """WNTR 单工况稳态仿真。"""
    data = request.json
    try:
        result = vis_service.run_wntr_simulation(
            demands=data['demands'],
            leak_location_id=data.get('leak_location_id', [0] * 65),
            leak_relative_position=data.get('leak_relative_position', 0.0),
            leak_area=data.get('leak_area', 0.0),
            reservoir_head=data['reservoir_head'],
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/inference/compare', methods=['POST'])
def compare_inference():
    """PINN 推理与 WNTR 仿真结果对比。"""
    data = request.json
    try:
        result = vis_service.compare_pinn_wntr(
            demands=data['demands'],
            leak_location_id=data.get('leak_location_id', [0] * 65),
            leak_relative_position=data.get('leak_relative_position', 0.0),
            leak_area=data.get('leak_area', 0.0),
            reservoir_head=data['reservoir_head'],
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/anomaly/detect', methods=['POST'])
def detect_anomaly():
    data = request.json
    try:
        result = anomaly_detector.detect(
            data['measured_pressures'], data['boundary_conditions']
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/leak/localize', methods=['POST'])
def localize_leak():
    data = request.json
    try:
        measured_pressures = np.array(data['measured_pressures'])
        result = leak_localizer.localize(
            measured_pressures, data['boundary_conditions']
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/training/history', methods=['GET'])
def get_training_history():
    return jsonify(vis_service.load_training_history())


@app.route('/api/reports/accuracy', methods=['GET'])
def get_accuracy_report():
    return jsonify(vis_service.load_accuracy_report())


@app.route('/api/reports', methods=['GET'])
def get_reports():
    reports_dir = os.path.join(PROJECT_ROOT, 'reports')
    reports = []
    if os.path.exists(reports_dir):
        for f in os.listdir(reports_dir):
            if f.endswith('.json'):
                filepath = os.path.join(reports_dir, f)
                with open(filepath, 'r', encoding='utf-8') as fh:
                    reports.append({'name': f, 'data': json.load(fh)})
    return jsonify(reports)


@app.route('/api/scenarios', methods=['GET'])
def get_scenarios():
    scenarios = [
        {
            'id': 'normal',
            'name': '正常用水工况',
            'description': '所有节点正常用水，无泄漏',
            'demands': [0.01] * 31,
            'reservoir_head': 100.0,
            'leak_area': 0.0,
            'leak_location_id': [0] * 65,
            'leak_relative_position': 0.0,
        },
        {
            'id': 'peak',
            'name': '高峰用水工况',
            'description': '节点需水量增大至1.5倍',
            'demands': [0.015] * 31,
            'reservoir_head': 100.0,
            'leak_area': 0.0,
            'leak_location_id': [0] * 65,
            'leak_relative_position': 0.0,
        },
        {
            'id': 'low',
            'name': '低谷用水工况',
            'description': '节点需水量降低至0.3倍',
            'demands': [0.003] * 31,
            'reservoir_head': 100.0,
            'leak_area': 0.0,
            'leak_location_id': [0] * 65,
            'leak_relative_position': 0.0,
        },
        {
            'id': 'leak_node',
            'name': '节点泄漏工况',
            'description': 'Node10发生泄漏',
            'demands': [0.01] * 31,
            'reservoir_head': 100.0,
            'leak_area': 0.001,
            'leak_location_id': [1 if i == 9 else 0 for i in range(65)],
            'leak_relative_position': 0.0,
        },
        {
            'id': 'leak_pipe',
            'name': '管段泄漏工况',
            'description': 'Pipe5中间位置发生泄漏',
            'demands': [0.01] * 31,
            'reservoir_head': 100.0,
            'leak_area': 0.0005,
            'leak_location_id': [1 if i == 35 else 0 for i in range(65)],
            'leak_relative_position': 0.5,
        },
    ]
    return jsonify(scenarios)


def run_server(host='0.0.0.0', port=5000, debug=True):
    init_system()
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    vis_config = config.get('visualization', {})
    run_server(
        host=vis_config.get('host', '0.0.0.0'),
        port=vis_config.get('port', 5000),
        debug=vis_config.get('debug', True),
    )
