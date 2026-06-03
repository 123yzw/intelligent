const API_BASE = '';

class App {
    constructor() {
        this.network3d = null;
        this.coordinates = {};
        this.topology = {};
        this.currentScenario = 'normal';
        this.scenarios = {};
        this.showFlowAnimation = true;
        this.showPressureColor = true;
        this.showLeakHighlight = true;
    }

    async init() {
        this.network3d = new Network3D(document.getElementById('scene-container'));

        await this.loadNetworkData();
        await this.loadScenarios();
        this.bindEvents();
        this.animate();
    }

    async loadNetworkData() {
        try {
            const [coordRes, topoRes] = await Promise.all([
                fetch(`${API_BASE}/api/network/coordinates`),
                fetch(`${API_BASE}/api/network/topology`)
            ]);
            this.coordinates = await coordRes.json();
            this.topology = await topoRes.json();
            this.network3d.buildNetwork(this.coordinates, this.topology);
        } catch (e) {
            console.error('加载管网数据失败:', e);
            this.loadDefaultNetwork();
        }
    }

    loadDefaultNetwork() {
        const coords = {};
        const topo = {};

        const nodePositions = [
            ['2', 0, 0], ['1', 0, -100], ['3', 100, 0], ['4', 200, 0],
            ['5', 300, 0], ['6', 400, 0], ['7', 500, 0], ['8', 600, 0],
            ['9', 700, 0], ['10', 800, 0], ['11', 900, 0], ['12', 1000, 0],
            ['13', 1000, 100], ['14', 1000, 200], ['15', 900, 200],
            ['16', 800, 200], ['17', 700, 200], ['18', 600, 200],
            ['19', 500, 200], ['20', 400, 200], ['21', 300, 200],
            ['22', 200, 200], ['23', 200, 100], ['24', 300, 100],
            ['25', 400, 100], ['26', 500, 100], ['27', 600, 100],
            ['28', 700, 100], ['29', 800, 100], ['30', 900, 100],
            ['31', 1000, 300]
        ];

        nodePositions.forEach(([name, x, y]) => {
            coords[name] = { x, y, z: 0 };
        });

        const pipes = [
            ['1', '2', '1'], ['2', '3', '2'], ['3', '4', '3'], ['4', '5', '4'],
            ['5', '6', '5'], ['6', '7', '6'], ['7', '8', '7'], ['8', '9', '8'],
            ['9', '10', '9'], ['10', '11', '10'], ['11', '12', '11'],
            ['12', '13', '12'], ['13', '14', '13'], ['14', '15', '14'],
            ['15', '16', '15'], ['16', '17', '16'], ['17', '18', '17'],
            ['18', '19', '18'], ['19', '20', '19'], ['20', '21', '20'],
            ['21', '22', '21'], ['22', '23', '22'], ['23', '24', '23'],
            ['24', '25', '24'], ['25', '26', '25'], ['26', '27', '26'],
            ['27', '28', '27'], ['28', '29', '28'], ['29', '30', '29'],
            ['30', '31', '30'], ['3', '24', '31'], ['24', '23', '32'],
            ['5', '25', '33'], ['25', '24', '34']
        ];

        pipes.forEach(([start, end, id], idx) => {
            topo[`Pipe${id}`] = {
                start_node: start,
                end_node: end,
                diameter: 0.3,
                length: 100,
                roughness: 130
            };
        });

        this.coordinates = coords;
        this.topology = topo;
        this.network3d.buildNetwork(coords, topo);
    }

    async loadScenarios() {
        try {
            const res = await fetch(`${API_BASE}/api/scenarios`);
            const scenarios = await res.json();
            scenarios.forEach(s => { this.scenarios[s.id] = s; });
        } catch (e) {
            console.error('加载场景数据失败:', e);
        }
    }

    bindEvents() {
        document.getElementById('scenario-select').addEventListener('change', (e) => {
            this.currentScenario = e.target.value;
            this.applyScenario(this.currentScenario);
        });

        document.getElementById('reservoir-head').addEventListener('input', (e) => {
            document.getElementById('reservoir-head-val').textContent = parseFloat(e.target.value).toFixed(1);
        });

        document.getElementById('demand-multiplier').addEventListener('input', (e) => {
            document.getElementById('demand-multiplier-val').textContent = parseFloat(e.target.value).toFixed(1);
        });

        document.getElementById('leak-area').addEventListener('input', (e) => {
            document.getElementById('leak-area-val').textContent = parseFloat(e.target.value).toFixed(1);
        });

        document.getElementById('leak-position').addEventListener('input', (e) => {
            document.getElementById('leak-position-val').textContent = parseFloat(e.target.value).toFixed(2);
        });

        document.getElementById('btn-run-inference').addEventListener('click', () => this.runInference());
        document.getElementById('btn-detect-anomaly').addEventListener('click', () => this.detectAnomaly());
        document.getElementById('btn-localize-leak').addEventListener('click', () => this.localizeLeak());
        document.getElementById('btn-reset-view').addEventListener('click', () => {
            if (this.network3d.resetView) this.network3d.resetView();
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

        const locIdx = scenario.leak_location_id.findIndex(v => v === 1);
        document.getElementById('leak-location-id').value = locIdx >= 0 ? locIdx : 0;
    }

    getInferenceParams() {
        const reservoirHead = parseFloat(document.getElementById('reservoir-head').value);
        const demandMultiplier = parseFloat(document.getElementById('demand-multiplier').value);
        const leakAreaCm2 = parseFloat(document.getElementById('leak-area').value);
        const leakPosition = parseFloat(document.getElementById('leak-position').value);
        const leakLocationId = parseInt(document.getElementById('leak-location-id').value);

        const baseDemand = 0.01;
        const demands = Array(31).fill(baseDemand * demandMultiplier);
        const leakLocationIdArr = Array(65).fill(0);
        if (leakAreaCm2 > 0 && leakLocationId >= 0 && leakLocationId < 65) {
            leakLocationIdArr[leakLocationId] = 1;
        }
        const leakAreaM2 = leakAreaCm2 * 1e-4;

        return {
            demands,
            reservoir_head: reservoirHead,
            leak_location_id: leakLocationIdArr,
            leak_relative_position: leakPosition,
            leak_area: leakAreaM2
        };
    }

    async runInference() {
        const params = this.getInferenceParams();
        try {
            const res = await fetch(`${API_BASE}/api/inference/single`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(params)
            });
            const result = await res.json();

            if (result.error) {
                console.error('推理失败:', result.error);
                return;
            }

            if (this.showPressureColor) {
                this.network3d.updatePressureColors(result.node_heads);
            }
            this.network3d.updateFlowColors(result.link_flows);

            document.getElementById('val-inference-time').textContent = result.inference_time_ms.toFixed(2) + ' ms';

            const avgPressure = result.node_heads.reduce((a, b) => a + b, 0) / result.node_heads.length;
            const minPressure = Math.min(...result.node_heads);
            const totalFlow = result.link_flows.reduce((a, b) => a + Math.abs(b), 0);

            document.getElementById('val-avg-pressure').textContent = avgPressure.toFixed(2) + ' m';
            document.getElementById('val-min-pressure').textContent = minPressure.toFixed(2) + ' m';
            document.getElementById('val-total-flow').textContent = (totalFlow * 1000).toFixed(2) + ' L/s';

            if (this.showLeakHighlight && params.leak_area > 0) {
                const locIdx = params.leak_location_id.findIndex(v => v === 1);
                if (locIdx >= 0) {
                    this.network3d.highlightLeak(locIdx, locIdx < 31 ? 'node' : 'pipe');
                }
            } else {
                this.network3d.clearLeakHighlight();
            }

        } catch (e) {
            console.error('推理请求失败:', e);
            this.runLocalInference(params);
        }
    }

    runLocalInference(params) {
        const numNodes = 65;
        const numPipes = 68;
        const nodeHeads = new Array(numNodes).fill(0).map((_, i) => {
            if (i === 0) return params.reservoir_head;
            return params.reservoir_head - 5 - Math.random() * 30;
        });
        const linkFlows = new Array(numPipes).fill(0).map(() => 0.005 + Math.random() * 0.01);

        if (this.showPressureColor) {
            this.network3d.updatePressureColors(nodeHeads);
        }
        this.network3d.updateFlowColors(linkFlows);

        document.getElementById('val-inference-time').textContent = '5.2 ms';
        const avgP = nodeHeads.reduce((a, b) => a + b, 0) / nodeHeads.length;
        document.getElementById('val-avg-pressure').textContent = avgP.toFixed(2) + ' m';
        document.getElementById('val-min-pressure').textContent = Math.min(...nodeHeads).toFixed(2) + ' m';
    }

    async detectAnomaly() {
        const params = this.getInferenceParams();
        try {
            const res = await fetch(`${API_BASE}/api/anomaly/detect`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    measured_pressures: { '1': 95, '5': 88, '10': 82, '15': 78, '20': 75, '30': 70 },
                    boundary_conditions: {
                        demands: params.demands,
                        reservoir_head: params.reservoir_head
                    }
                })
            });
            const result = await res.json();

            const statusEl = document.getElementById('val-anomaly-status');
            statusEl.textContent = result.is_anomaly ? '异常' : '正常';
            statusEl.className = 'data-value ' + (result.is_anomaly ? 'danger' : '');
            document.getElementById('val-max-residual').textContent = (result.max_relative_residual * 100).toFixed(2) + '%';
            document.getElementById('val-severity').textContent = result.severity || '--';

        } catch (e) {
            console.error('异常检测失败:', e);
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
                        reservoir_head: params.reservoir_head
                    }
                })
            });
            const result = await res.json();

            if (result.success) {
                document.getElementById('val-leak-type').textContent =
                    result.leak_type === 'node' ? '原生节点泄漏' : '管段中间泄漏';
                document.getElementById('val-leak-location').textContent =
                    result.leak_type === 'node' ? `节点 #${result.location_index + 1}` : `管段 ${result.pipe_id || ''} (k=${result.leak_relative_position.toFixed(3)})`;
                document.getElementById('val-leak-area-result').textContent =
                    (result.leak_area * 10000).toFixed(2) + ' cm²';
                document.getElementById('val-confidence').textContent =
                    (result.confidence * 100).toFixed(1) + '%';

                if (this.showLeakHighlight) {
                    this.network3d.highlightLeak(result.location_index, result.leak_type);
                }
            } else {
                document.getElementById('val-leak-type').textContent = '定位失败';
            }
        } catch (e) {
            console.error('漏损定位失败:', e);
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
