const API_BASE = '';

class App {
    constructor() {
        this.network3d = null;
        this.charts = null;
        this.coordinates = {};
        this.topology = {};
        this.networkMeta = {};
        this.currentScenario = 'normal';
        this.scenarios = {};
        this.lastHydraulicState = null;
        this.showFlowAnimation = true;
        this.showPressureColor = true;
        this.showLeakHighlight = true;
    }

    async init() {
        this.network3d = new Network3D(document.getElementById('scene-container'));
        this.charts = new ChartsPanel();

        await this.loadNetworkData();
        await this.loadScenarios();
        await this.loadTrainingCharts();
        this.bindEvents();
        this.applyScenario('normal');
        this.animate();

        window.addEventListener('resize', () => this.charts.resize());
    }

    async loadNetworkData() {
        try {
            const [coordRes, topoRes, infoRes] = await Promise.all([
                fetch(`${API_BASE}/api/network/coordinates`),
                fetch(`${API_BASE}/api/network/topology`),
                fetch(`${API_BASE}/api/network/info`),
            ]);
            this.coordinates = await coordRes.json();
            this.topology = await topoRes.json();
            this.networkMeta = await infoRes.json();
            this.network3d.buildNetwork(this.coordinates, this.topology, this.networkMeta);
            this.setStatus(true);
        } catch (e) {
            console.error('加载管网数据失败:', e);
            this.setStatus(false);
            this.loadDefaultNetwork();
        }
    }

    setStatus(online) {
        const el = document.getElementById('system-status');
        el.textContent = online ? '系统在线' : '离线演示模式';
        el.className = 'status-indicator ' + (online ? 'online' : 'offline');
    }

    loadDefaultNetwork() {
        const coords = {};
        const positions = [
            ['2', 0, 0], ['1', 0, -100], ['3', 100, 0], ['4', 200, 0],
            ['5', 300, 0], ['6', 400, 0], ['7', 500, 0], ['8', 600, 0],
            ['9', 700, 0], ['10', 800, 0], ['11', 900, 0], ['12', 1000, 0],
        ];
        positions.forEach(([name, x, y]) => { coords[name] = { x, y, z: 0 }; });
        const topo = {
            '1_left': { start_node: '2', end_node: '3', diameter: 1.0, length: 100 },
            '1_right': { start_node: '3', end_node: '4', diameter: 1.0, length: 100 },
        };
        this.coordinates = coords;
        this.topology = topo;
        this.networkMeta = { node_names: Object.keys(coords), pipe_names: Object.keys(topo), reservoir_name: '1' };
        this.network3d.buildNetwork(coords, topo, this.networkMeta);
    }

    async loadScenarios() {
        try {
            const res = await fetch(`${API_BASE}/api/scenarios`);
            const scenarios = await res.json();
            scenarios.forEach((s) => { this.scenarios[s.id] = s; });
        } catch (e) {
            console.error('加载场景数据失败:', e);
        }
    }

    async loadTrainingCharts() {
        try {
            const res = await fetch(`${API_BASE}/api/training/history`);
            const history = await res.json();
            this.charts.update(history, null);
        } catch (e) {
            console.warn('训练曲线加载失败');
        }
    }

    bindEvents() {
        document.getElementById('scenario-select').addEventListener('change', (e) => {
            this.currentScenario = e.target.value;
            this.applyScenario(this.currentScenario);
            this.runInference();
        });

        ['reservoir-head', 'demand-multiplier', 'leak-area', 'leak-position'].forEach((id) => {
            document.getElementById(id).addEventListener('input', (e) => {
                const valEl = document.getElementById(id + '-val');
                const decimals = id === 'leak-position' ? 2 : 1;
                valEl.textContent = parseFloat(e.target.value).toFixed(decimals);
            });
        });

        document.getElementById('btn-run-inference').addEventListener('click', () => this.runInference());
        document.getElementById('btn-compare').addEventListener('click', () => this.runCompare());
        document.getElementById('btn-leak-animation').addEventListener('click', () => this.playLeakAnimation());
        document.getElementById('btn-detect-anomaly').addEventListener('click', () => this.detectAnomaly());
        document.getElementById('btn-localize-leak').addEventListener('click', () => this.localizeLeak());
        document.getElementById('btn-reset-view').addEventListener('click', () => this.network3d.resetView());

        document.querySelectorAll('[data-view]').forEach((btn) => {
            btn.addEventListener('click', () => {
                if (btn.id === 'btn-fit-all') {
                    this.network3d.resetView();
                } else {
                    this.network3d.presetView(btn.dataset.view);
                }
            });
        });

        document.getElementById('show-flow-animation').addEventListener('change', (e) => {
            this.showFlowAnimation = e.target.checked;
        });
        document.getElementById('show-pressure-color').addEventListener('change', (e) => {
            this.showPressureColor = e.target.checked;
        });
        document.getElementById('show-leak-highlight').addEventListener('change', (e) => {
            this.showLeakHighlight = e.target.checked;
            if (!e.target.checked) this.network3d.clearLeakHighlight();
        });
        document.getElementById('show-grid').addEventListener('change', (e) => {
            this.network3d.toggleGrid(e.target.checked);
        });
        document.getElementById('show-axes').addEventListener('change', (e) => {
            this.network3d.toggleAxes(e.target.checked);
        });
    }

    applyScenario(scenarioId) {
        const scenario = this.scenarios[scenarioId];
        if (!scenario) return;

        document.getElementById('reservoir-head').value = scenario.reservoir_head;
        document.getElementById('reservoir-head-val').textContent = scenario.reservoir_head.toFixed(1);

        const multiplier = scenario.demands[0] / 0.01;
        document.getElementById('demand-multiplier').value = multiplier;
        document.getElementById('demand-multiplier-val').textContent = multiplier.toFixed(1);

        const leakAreaCm2 = scenario.leak_area * 10000;
        document.getElementById('leak-area').value = leakAreaCm2;
        document.getElementById('leak-area-val').textContent = leakAreaCm2.toFixed(1);

        document.getElementById('leak-position').value = scenario.leak_relative_position;
        document.getElementById('leak-position-val').textContent = scenario.leak_relative_position.toFixed(2);

        const locIdx = scenario.leak_location_id.findIndex((v) => v === 1);
        document.getElementById('leak-location-id').value = locIdx >= 0 ? locIdx : 0;
    }

    _resolveLeakNodeName(locationIndex) {
        const names = this.networkMeta.node_names;
        if (names && names[locationIndex]) {
            return String(names[locationIndex]);
        }
        if (locationIndex < 31) {
            return String(locationIndex + 2);
        }
        return `Leak_${locationIndex - 31 + 1}`;
    }

    getInferenceParams() {
        const reservoirHead = parseFloat(document.getElementById('reservoir-head').value);
        const demandMultiplier = parseFloat(document.getElementById('demand-multiplier').value);
        const leakAreaCm2 = parseFloat(document.getElementById('leak-area').value);
        const leakPosition = parseFloat(document.getElementById('leak-position').value);
        const leakLocationId = parseInt(document.getElementById('leak-location-id').value, 10);

        const demands = Array(31).fill(0.01 * demandMultiplier);
        const leakLocationIdArr = Array(65).fill(0);
        if (leakAreaCm2 > 0 && leakLocationId >= 0 && leakLocationId < 65) {
            leakLocationIdArr[leakLocationId] = 1;
        }

        return {
            demands,
            reservoir_head: reservoirHead,
            leak_location_id: leakLocationIdArr,
            leak_relative_position: leakPosition,
            leak_area: leakAreaCm2 * 1e-4,
        };
    }

    _updateMetrics(result, params) {
        document.getElementById('val-inference-time').textContent =
            (result.inference_time_ms || 0).toFixed(2) + ' ms';

        const heads = result.node_heads;
        const flows = result.link_flows;
        const avgPressure = heads.reduce((a, b) => a + b, 0) / heads.length;
        document.getElementById('val-avg-pressure').textContent = avgPressure.toFixed(2) + ' m';
        document.getElementById('val-min-pressure').textContent = Math.min(...heads).toFixed(2) + ' m';

        const totalDemandLs = params.demands.reduce((a, b) => a + b, 0) * 1000;
        const maxPipeFlowLs = Math.max(...flows.map((q) => Math.abs(q))) * 1000;
        document.getElementById('val-total-demand').textContent = totalDemandLs.toFixed(1) + ' L/s';
        document.getElementById('val-max-pipe-flow').textContent = maxPipeFlowLs.toFixed(1) + ' L/s';

        if (this.showLeakHighlight && params.leak_area > 0) {
            const locIdx = params.leak_location_id.findIndex((v) => v === 1);
            if (locIdx >= 0) {
                const nodeKey = this._resolveLeakNodeName(locIdx);
                this.network3d.highlightLeak(
                    locIdx,
                    locIdx < 31 ? 'node' : 'pipe',
                    params.leak_area,
                    nodeKey
                );
            }
        } else {
            this.network3d.clearLeakHighlight();
        }
    }

    _applyHydraulicToScene(result, nodeDemands, linkHeadloss) {
        if (this.showPressureColor) {
            this.network3d.updateHydraulicState(
                result.node_heads,
                result.link_flows,
                nodeDemands,
                linkHeadloss
            );
        } else {
            this.network3d.updateFlowColors(result.link_flows);
        }
        this.lastHydraulicState = result;
    }

    async runInference() {
        const params = this.getInferenceParams();
        try {
            const res = await fetch(`${API_BASE}/api/inference/single`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(params),
            });
            const result = await res.json();
            if (result.error) {
                console.error('推理失败:', result.error);
                this.runLocalInference(params);
                return;
            }
            this._applyHydraulicToScene(result, params.demands, null);
            this._updateMetrics(result, params);
        } catch (e) {
            console.error('推理请求失败:', e);
            this.runLocalInference(params);
        }
    }

    async runCompare() {
        const params = this.getInferenceParams();
        try {
            const res = await fetch(`${API_BASE}/api/inference/compare`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(params),
            });
            const compare = await res.json();
            if (compare.error) {
                console.error('对比失败:', compare.error);
                return;
            }

            this._applyHydraulicToScene(compare.pinn, compare.wntr.node_demands, compare.wntr.link_headloss);
            this._updateMetrics(compare.pinn, params);

            document.getElementById('val-head-rmse').textContent =
                compare.errors.head_rmse_m.toFixed(4) + ' m';
            document.getElementById('val-flow-rmse').textContent =
                compare.errors.flow_rmse_Ls.toFixed(3) + ' L/s';

            const historyRes = await fetch(`${API_BASE}/api/training/history`);
            const history = await historyRes.json();
            this.charts.update(history, compare);
        } catch (e) {
            console.error('对比请求失败:', e);
        }
    }

    async playLeakAnimation() {
        const params = this.getInferenceParams();
        if (params.leak_area <= 0) {
            alert('请先设置泄漏孔口面积 > 0');
            return;
        }

        const normalParams = { ...params, leak_area: 0, leak_location_id: Array(65).fill(0) };
        try {
            const [normalRes, leakRes] = await Promise.all([
                fetch(`${API_BASE}/api/inference/single`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(normalParams),
                }),
                fetch(`${API_BASE}/api/inference/single`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(params),
                }),
            ]);
            const from = await normalRes.json();
            const to = await leakRes.json();

            this.network3d.startLeakAnimation(from, to, 3500, () => {
                this._updateMetrics(to, params);
                if (this.showLeakHighlight) {
                    const locIdx = params.leak_location_id.findIndex((v) => v === 1);
                    if (locIdx >= 0) {
                        this.network3d.highlightLeak(locIdx, locIdx < 31 ? 'node' : 'pipe', params.leak_area);
                    }
                }
            });
        } catch (e) {
            console.error('泄漏动画失败:', e);
        }
    }

    runLocalInference(params) {
        const numNodes = 65;
        const numPipes = 68;
        const nodeHeads = Array(numNodes).fill(0).map(() => params.reservoir_head - 5 - Math.random() * 30);
        const linkFlows = Array(numPipes).fill(0).map(() => 0.005 + Math.random() * 0.01);
        const result = { node_heads: nodeHeads, link_flows: linkFlows, inference_time_ms: 5.2 };
        this._applyHydraulicToScene(result, params.demands, null);
        this._updateMetrics(result, params);
    }

    async detectAnomaly() {
        const params = this.getInferenceParams();
        try {
            const res = await fetch(`${API_BASE}/api/anomaly/detect`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    measured_pressures: { '2': 95, '5': 88, '10': 82, '15': 78, '20': 75, '30': 70 },
                    boundary_conditions: {
                        demands: params.demands,
                        reservoir_head: params.reservoir_head,
                    },
                }),
            });
            const result = await res.json();
            const statusEl = document.getElementById('val-anomaly-status');
            statusEl.textContent = result.is_anomaly ? '异常' : '正常';
            statusEl.className = 'data-value ' + (result.is_anomaly ? 'danger' : '');
            document.getElementById('val-max-residual').textContent =
                (result.max_relative_residual * 100).toFixed(2) + '%';
            document.getElementById('val-severity').textContent = result.severity || '--';
        } catch (e) {
            document.getElementById('val-anomaly-status').textContent = '检测失败';
        }
    }

    async localizeLeak() {
        const params = this.getInferenceParams();
        try {
            const res = await fetch(`${API_BASE}/api/leak/localize`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    measured_pressures: [95, 88, 82, 78, 75, 70],
                    boundary_conditions: {
                        demands: params.demands,
                        reservoir_head: params.reservoir_head,
                    },
                }),
            });
            const result = await res.json();

            if (result.success) {
                document.getElementById('val-leak-type').textContent =
                    result.leak_type === 'node' ? '原生节点泄漏' : '管段中间泄漏';
                document.getElementById('val-leak-location').textContent =
                    result.leak_type === 'node'
                        ? `节点 ${result.node_id}`
                        : `管段 ${result.pipe_id} (k=${result.leak_relative_position.toFixed(3)})`;
                document.getElementById('val-leak-area-result').textContent =
                    ((result.leak_area_m2 || 0) * 10000).toFixed(2) + ' cm²';
                document.getElementById('val-confidence').textContent =
                    (result.confidence * 100).toFixed(1) + '%';
                document.getElementById('val-inversion-error').textContent =
                    result.loss ? result.loss.toExponential(2) : '--';

                if (this.showLeakHighlight) {
                    const flow = result.estimated_leak_flow_m3s || 0.01;
                    const nodeKey = result.leak_type === 'node'
                        ? result.node_id
                        : result.leak_node_id;
                    const highlighted = this.network3d.highlightLeak(
                        result.location_index,
                        result.leak_type,
                        flow,
                        nodeKey
                    );
                    if (highlighted && nodeKey) {
                        this.network3d.focusOnLeak(nodeKey);
                    }
                }
            } else {
                document.getElementById('val-leak-type').textContent = '定位失败';
            }
        } catch (e) {
            document.getElementById('val-leak-type').textContent = '请求失败';
        }
    }

    animate() {
        const time = performance.now() * 0.001;
        if (this.showFlowAnimation) {
            this.network3d.updateFlowAnimation();
        }
        this.network3d.render(time);
        requestAnimationFrame(() => this.animate());
    }
}

window.addEventListener('DOMContentLoaded', () => {
    const app = new App();
    app.init();
});
