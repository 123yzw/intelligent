/**
 * 扩展 Hanoi 管网三维场景渲染（three.js 原生实现）
 * 管道：圆柱体；节点：球体；水库/泄漏点：工业风专属模型
 */
class Network3D {
    constructor(container) {
        this.container = container;
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.networkGroup = null;
        this.flowParticles = [];
        this.leakHighlight = null;
        this.leakPulseMeshes = [];
        this.nodeMeshes = {};
        this.pipeMeshes = {};
        this.nodeNameOrder = [];
        this.pipeNameOrder = [];
        this.nodePositions = {};
        this.raycaster = new THREE.Raycaster();
        this.mouse = new THREE.Vector2();
        this.hoveredObject = null;
        this.gridHelper = null;
        this.axesHelper = null;
        this.leakBlinkHz = 2.0;
        this.animationState = null;
        this.networkBounds = { radius: 5000, center: new THREE.Vector3(), fitRadius: 12000 };
        this.defaultSpherical = null;
        this.UNIFORM_PIPE_RADIUS = 4.5;
        this._leakStyledPipes = [];

        this.init();
    }

    init() {
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;

        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x0a1628);
        this.scene.fog = new THREE.Fog(0x0a1628, 8000, 80000);

        this.camera = new THREE.PerspectiveCamera(45, width / height, 1, 30000);
        this.camera.position.set(300, 650, 750);

        this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        this.container.appendChild(this.renderer.domElement);

        this.addLights();
        this.addHelpers();
        this.networkGroup = new THREE.Group();
        this.scene.add(this.networkGroup);

        this.setupControls();
        window.addEventListener('resize', () => this.onResize());
        this.renderer.domElement.addEventListener('mousemove', (e) => this.onMouseMove(e));
    }

    addLights() {
        const ambient = new THREE.AmbientLight(0x334466, 0.55);
        this.scene.add(ambient);

        const dirLight = new THREE.DirectionalLight(0xffffff, 0.85);
        dirLight.position.set(300, 500, 400);
        dirLight.castShadow = true;
        dirLight.shadow.mapSize.set(2048, 2048);
        this.scene.add(dirLight);

        const fill = new THREE.DirectionalLight(0x00bcd4, 0.25);
        fill.position.set(-200, 200, -300);
        this.scene.add(fill);
    }

    addHelpers() {
        this.gridHelper = new THREE.GridHelper(10000, 24, 0x1a3a5c, 0x0f2040);
        this.gridHelper.position.y = -8;
        this.scene.add(this.gridHelper);

        this.axesHelper = new THREE.AxesHelper(200);
        this.axesHelper.position.set(-4500, 0, -4500);
        this.scene.add(this.axesHelper);
    }

    setupControls() {
        let isRotating = false;
        let isPanning = false;
        let previousMouse = { x: 0, y: 0 };
        this.spherical = { theta: Math.PI / 4, phi: Math.PI / 3.2, radius: 1100 };
        this.target = new THREE.Vector3(0, 0, 0);

        const updateCamera = () => {
            const s = this.spherical;
            const x = s.radius * Math.sin(s.phi) * Math.cos(s.theta);
            const y = s.radius * Math.cos(s.phi);
            const z = s.radius * Math.sin(s.phi) * Math.sin(s.theta);
            this.camera.position.set(this.target.x + x, this.target.y + y, this.target.z + z);
            this.camera.lookAt(this.target);
        };
        this._updateCamera = updateCamera;

        this.renderer.domElement.addEventListener('mousedown', (e) => {
            if (e.button === 0) isRotating = true;
            if (e.button === 2 || (e.button === 0 && e.shiftKey)) isPanning = true;
            previousMouse = { x: e.clientX, y: e.clientY };
        });

        this.renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());

        this.renderer.domElement.addEventListener('mousemove', (e) => {
            if (!isRotating && !isPanning) return;
            const dx = e.clientX - previousMouse.x;
            const dy = e.clientY - previousMouse.y;
            if (isRotating) {
                this.spherical.theta -= dx * 0.005;
                this.spherical.phi = Math.max(0.15, Math.min(Math.PI - 0.15, this.spherical.phi + dy * 0.005));
            }
            if (isPanning) {
                const panSpeed = this.spherical.radius * 0.001;
                const right = new THREE.Vector3();
                const up = new THREE.Vector3(0, 1, 0);
                this.camera.getWorldDirection(right);
                right.cross(up).normalize();
                this.target.addScaledVector(right, -dx * panSpeed);
                this.target.y += dy * panSpeed;
            }
            previousMouse = { x: e.clientX, y: e.clientY };
            updateCamera();
        });

        const endDrag = () => { isRotating = false; isPanning = false; };
        this.renderer.domElement.addEventListener('mouseup', endDrag);
        this.renderer.domElement.addEventListener('mouseleave', endDrag);

        this.renderer.domElement.addEventListener('wheel', (e) => {
            this.spherical.radius *= (1 + e.deltaY * 0.0012);
            const limits = this._getZoomLimits();
            this.spherical.radius = Math.max(limits.min, Math.min(limits.max, this.spherical.radius));
            updateCamera();
        });

        this.resetView = () => {
            if (this.defaultSpherical) {
                this.spherical = { ...this.defaultSpherical };
            } else {
                this.spherical = { theta: Math.PI / 4, phi: Math.PI / 3.2, radius: 8000 };
            }
            this.target.copy(this.networkBounds.center);
            updateCamera();
        };

        this.presetView = (name) => {
            const r = this.networkBounds.fitRadius || this.networkBounds.radius * 1.8;
            const presets = {
                top: { theta: 0, phi: 0.12, radius: r * 1.05 },
                front: { theta: 0, phi: Math.PI / 2, radius: r },
                side: { theta: Math.PI / 2, phi: Math.PI / 2.5, radius: r },
                iso: { theta: Math.PI / 4, phi: Math.PI / 3.2, radius: r },
            };
            const p = presets[name] || presets.iso;
            this.spherical = { ...p };
            this.target.copy(this.networkBounds.center);
            updateCamera();
        };

        updateCamera();
    }

    buildNetwork(coordinates, topology, meta = {}) {
        while (this.networkGroup.children.length > 0) {
            this.networkGroup.remove(this.networkGroup.children[0]);
        }
        this.nodeMeshes = {};
        this.pipeMeshes = {};
        this.topology = topology;
        this.flowParticles = [];
        this.nodeNameOrder = meta.node_names || Object.keys(coordinates);
        this.pipeNameOrder = meta.pipe_names || Object.keys(topology);

        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (const coord of Object.values(coordinates)) {
            minX = Math.min(minX, coord.x);
            maxX = Math.max(maxX, coord.x);
            minY = Math.min(minY, coord.y);
            maxY = Math.max(maxY, coord.y);
        }
        const centerX = (minX + maxX) / 2;
        const centerY = (minY + maxY) / 2;
        const scale = 2.0;

        this.nodePositions = {};
        for (const [name, coord] of Object.entries(coordinates)) {
            const x = (coord.x - centerX) * scale;
            const z = (coord.y - centerY) * scale;
            const y = (coord.z || 0) * 0.5;
            this.nodePositions[name] = new THREE.Vector3(x, y, z);
        }

        for (const [name, pos] of Object.entries(this.nodePositions)) {
            let mesh;
            if (name === '1' || name === meta.reservoir_name) {
                mesh = this._createReservoirModel(pos, name);
            } else if (name.startsWith('Leak_')) {
                mesh = this._createLeakCandidateModel(pos, name);
            } else {
                mesh = this._createJunctionModel(pos, name);
            }
            this.networkGroup.add(mesh);
            this.nodeMeshes[name] = mesh;
        }

        for (const [pipeId, pipe] of Object.entries(topology)) {
            const startPos = this.nodePositions[pipe.start_node];
            const endPos = this.nodePositions[pipe.end_node];
            if (!startPos || !endPos) continue;

            const direction = new THREE.Vector3().subVectors(endPos, startPos);
            const length = direction.length();
            if (length < 0.5) continue;
            const pipeGroup = this._createPipeMesh(pipeId, pipe, startPos, endPos, direction, length);
            this.networkGroup.add(pipeGroup);
            this.pipeMeshes[pipeId] = pipeGroup;
            this._createFlowParticles(startPos, endPos, pipeId);
        }

        this._fitSceneToNetwork();
    }

    _computeFitRadius(box) {
        const size = new THREE.Vector3();
        box.getSize(size);
        const boundingRadius = size.length() * 0.5;
        const fovRad = (this.camera.fov * Math.PI) / 180;
        const aspect = this.camera.aspect || 1;
        const fovHRad = 2 * Math.atan(Math.tan(fovRad / 2) * aspect);
        const distV = boundingRadius / Math.sin(fovRad / 2);
        const distH = boundingRadius / Math.sin(fovHRad / 2);
        return Math.max(distV, distH) * 1.12;
    }

    _getZoomLimits() {
        const fit = this.networkBounds.fitRadius || this.networkBounds.radius * 2;
        const bound = this.networkBounds.radius || fit;
        return {
            min: Math.max(80, bound * 0.06),
            max: Math.max(fit * 2.8, bound * 6),
        };
    }

    _fitSceneToNetwork() {
        const box = new THREE.Box3();
        Object.values(this.nodePositions).forEach((pos) => box.expandByPoint(pos));
        if (box.isEmpty()) return;

        const center = new THREE.Vector3();
        const size = new THREE.Vector3();
        box.getCenter(center);
        box.getSize(size);
        const boundingRadius = size.length() * 0.5;
        const fitRadius = this._computeFitRadius(box);

        this.networkBounds = {
            radius: boundingRadius,
            center: center.clone(),
            fitRadius,
        };
        this.target.copy(center);

        this.defaultSpherical = { theta: Math.PI / 4, phi: Math.PI / 3.2, radius: fitRadius };
        this.spherical = { ...this.defaultSpherical };
        if (this._updateCamera) this._updateCamera();

        const fogFar = Math.max(fitRadius * 8, boundingRadius * 12);
        this.scene.fog.near = fitRadius * 0.5;
        this.scene.fog.far = fogFar;
        this.camera.far = fogFar * 1.2;
        this.camera.near = 0.5;
        this.camera.updateProjectionMatrix();

        if (this.gridHelper) {
            this.scene.remove(this.gridHelper);
            const gridSize = Math.ceil(boundingRadius * 2.4 / 500) * 500;
            this.gridHelper = new THREE.GridHelper(gridSize, 28, 0x1a3a5c, 0x0f2040);
            this.gridHelper.position.set(center.x, -8, center.z);
            this.scene.add(this.gridHelper);
        }

        if (this.axesHelper) {
            this.axesHelper.position.set(center.x - boundingRadius, 0, center.z - boundingRadius);
        }
    }

    _createPipeMesh(pipeId, pipe, startPos, endPos, direction, length) {
        const midPoint = new THREE.Vector3().addVectors(startPos, endPos).multiplyScalar(0.5);
        const pipeRadius = this.UNIFORM_PIPE_RADIUS;

        const pipeGeo = new THREE.CylinderGeometry(pipeRadius, pipeRadius, length, 12);
        const pipeMat = new THREE.MeshPhongMaterial({
            color: 0x1e88e5,
            transparent: true,
            opacity: 0.92,
            emissive: 0x0d47a1,
            emissiveIntensity: 0.22,
            shininess: 60,
            depthWrite: true,
        });
        const pipeCore = new THREE.Mesh(pipeGeo, pipeMat);
        pipeCore.castShadow = true;
        pipeCore.receiveShadow = true;

        const shellGeo = new THREE.CylinderGeometry(pipeRadius * 1.18, pipeRadius * 1.18, length, 12);
        const shellMat = new THREE.MeshBasicMaterial({
            color: 0x4fc3f7,
            transparent: true,
            opacity: 0.14,
            depthWrite: false,
        });
        const pipeShell = new THREE.Mesh(shellGeo, shellMat);

        const edgeGeo = new THREE.EdgesGeometry(pipeGeo, 15);
        const edgeMat = new THREE.LineBasicMaterial({
            color: 0x81d4fa,
            transparent: true,
            opacity: 0.45,
        });
        const pipeEdge = new THREE.LineSegments(edgeGeo, edgeMat);

        const group = new THREE.Group();
        group.add(pipeCore);
        group.add(pipeShell);
        group.add(pipeEdge);
        group.position.copy(midPoint);

        const axis = new THREE.Vector3(0, 1, 0);
        const dir = direction.clone().normalize();
        group.setRotationFromQuaternion(new THREE.Quaternion().setFromUnitVectors(axis, dir));

        group.userData = {
            type: 'pipe',
            name: pipeId,
            flow: 0,
            headloss: 0,
            diameter: pipe.diameter,
            length: pipe.length,
            baseRadius: pipeRadius,
            coreMesh: pipeCore,
            shellMesh: pipeShell,
        };
        return group;
    }

    _createJunctionModel(pos, name) {
        const geo = new THREE.SphereGeometry(7, 16, 16);
        const mat = new THREE.MeshPhongMaterial({
            color: 0x00bcd4,
            emissive: 0x006064,
            emissiveIntensity: 0.2,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.copy(pos);
        mesh.castShadow = true;
        mesh.userData = { type: 'node', name, pressure: 0, demand: 0 };
        return mesh;
    }

    _createReservoirModel(pos, name) {
        const group = new THREE.Group();
        const tankGeo = new THREE.CylinderGeometry(14, 16, 28, 16);
        const tankMat = new THREE.MeshPhongMaterial({
            color: 0x2196f3,
            emissive: 0x0d47a1,
            emissiveIntensity: 0.35,
            metalness: 0.6,
        });
        const tank = new THREE.Mesh(tankGeo, tankMat);
        tank.position.y = 14;
        tank.castShadow = true;
        group.add(tank);

        const domeGeo = new THREE.SphereGeometry(14, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2);
        const dome = new THREE.Mesh(domeGeo, tankMat);
        dome.position.y = 28;
        group.add(dome);

        const ringGeo = new THREE.TorusGeometry(18, 1.2, 8, 24);
        const ringMat = new THREE.MeshPhongMaterial({ color: 0xe0e8f0, emissive: 0x334466 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.rotation.x = Math.PI / 2;
        ring.position.y = 4;
        group.add(ring);

        group.position.copy(pos);
        group.userData = { type: 'node', name, pressure: 0, demand: 0, isReservoir: true };
        return group;
    }

    _createLeakCandidateModel(pos, name) {
        const geo = new THREE.OctahedronGeometry(3.5, 0);
        const mat = new THREE.MeshPhongMaterial({
            color: 0xff9800,
            transparent: true,
            opacity: 0.55,
            emissive: 0xe65100,
            emissiveIntensity: 0.15,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.copy(pos);
        mesh.userData = { type: 'node', name, pressure: 0, demand: 0, isLeakCandidate: true };
        return mesh;
    }

    _createFlowParticles(start, end, pipeId) {
        const count = 6;
        for (let i = 0; i < count; i++) {
            const geo = new THREE.SphereGeometry(1.0, 6, 6);
            const mat = new THREE.MeshBasicMaterial({ color: 0x4fc3f7, transparent: true, opacity: 0.85 });
            const particle = new THREE.Mesh(geo, mat);
            particle.userData = {
                start: start.clone(),
                end: end.clone(),
                progress: i / count,
                speed: 0.004,
                pipeId,
            };
            this.networkGroup.add(particle);
            this.flowParticles.push(particle);
        }
    }

    updateHydraulicState(nodeHeads, linkFlows, nodeDemands, linkHeadloss) {
        if (!nodeHeads || nodeHeads.length === 0) return;

        const minP = Math.min(...nodeHeads);
        const maxP = Math.max(...nodeHeads);
        const range = maxP - minP || 1;

        for (let i = 0; i < this.nodeNameOrder.length && i < nodeHeads.length; i++) {
            const name = this.nodeNameOrder[i];
            const mesh = this.nodeMeshes[name];
            if (!mesh) continue;

            const pressure = nodeHeads[i];
            const ratio = (pressure - minP) / range;
            const color = new THREE.Color();
            color.setHSL(0.58 - ratio * 0.46, 0.85, 0.35 + ratio * 0.25);
            this._setMeshColor(mesh, color);
            mesh.userData.pressure = pressure;
            if (nodeDemands && nodeDemands[i] !== undefined) {
                mesh.userData.demand = nodeDemands[i];
            }
        }

        if (linkFlows && linkFlows.length > 0) {
            const maxFlow = Math.max(...linkFlows.map(Math.abs), 1e-6);
            for (let i = 0; i < this.pipeNameOrder.length && i < linkFlows.length; i++) {
                const name = this.pipeNameOrder[i];
                const mesh = this.pipeMeshes[name];
                if (!mesh) continue;

                const flow = linkFlows[i];
                const ratio = Math.abs(flow) / maxFlow;
                const color = new THREE.Color();
                color.setHSL(0.58, 0.75, 0.28 + ratio * 0.45);
                const core = mesh.userData.coreMesh || mesh;
                if (core.material) {
                    core.material.color.copy(color);
                    core.material.emissiveIntensity = 0.15 + ratio * 0.4;
                }
                mesh.userData.flow = flow;

                const baseR = mesh.userData.baseRadius || 3;
                const scaleXZ = (0.9 + ratio * 0.45);
                mesh.scale.set(scaleXZ, 1, scaleXZ);

                for (const p of this.flowParticles) {
                    if (p.userData.pipeId === name) {
                        p.userData.speed = 0.002 + ratio * 0.018;
                        p.userData.flowSign = flow >= 0 ? 1 : -1;
                        p.material.opacity = 0.4 + ratio * 0.5;
                    }
                }
            }
        }

        if (linkHeadloss) {
            for (let i = 0; i < this.pipeNameOrder.length && i < linkHeadloss.length; i++) {
                const mesh = this.pipeMeshes[this.pipeNameOrder[i]];
                if (mesh) mesh.userData.headloss = linkHeadloss[i];
            }
        }
    }

    updatePressureColors(nodeHeads) {
        this.updateHydraulicState(nodeHeads, null, null, null);
    }

    updateFlowColors(linkFlows) {
        const heads = this.nodeNameOrder.map((n) => this.nodeMeshes[n]?.userData.pressure || 0);
        this.updateHydraulicState(heads, linkFlows, null, null);
    }

    _setMeshColor(mesh, color) {
        if (mesh.userData?.coreMesh) {
            mesh.userData.coreMesh.material.color.copy(color);
            return;
        }
        if (mesh.material && mesh.material.color) {
            mesh.material.color.copy(color);
        } else if (mesh.children) {
            mesh.children.forEach((c) => {
                if (c.isMesh && c.material && c.material.color && c !== mesh.userData?.shellMesh) {
                    c.material.color.copy(color);
                }
            });
        }
    }

    _diameterToVisualRadius(diameterM) {
        const d = diameterM || 0.4;
        return Math.max(this.UNIFORM_PIPE_RADIUS * 0.75, d * 14);
    }

    _getLeakPipeDiameter(locationIndex, leakType, nodeName) {
        if (leakType === 'pipe' && locationIndex >= 31) {
            const pipeId = `${locationIndex - 31 + 1}`;
            const seg = this.topology[`${pipeId}_left`] || this.topology[`${pipeId}_right`];
            return seg?.diameter || 0.4;
        }
        let maxD = 0;
        for (const pipe of Object.values(this.topology || {})) {
            if (pipe.start_node === nodeName || pipe.end_node === nodeName) {
                maxD = Math.max(maxD, pipe.diameter || 0);
            }
        }
        return maxD > 0 ? maxD : 0.4;
    }

    _leakMarkerRadius(locationIndex, leakType, nodeName) {
        const diameterM = this._getLeakPipeDiameter(locationIndex, leakType, nodeName);
        return this._diameterToVisualRadius(diameterM);
    }

    _getNodeWorldPosition(mesh) {
        const pos = new THREE.Vector3();
        mesh.getWorldPosition(pos);
        this.networkGroup.worldToLocal(pos);
        return pos;
    }

    _setPipeLeakStyle(pipeGroup, pipeId, active) {
        const core = pipeGroup?.userData?.coreMesh;
        if (!core?.material) return;
        if (active) {
            this._leakStyledPipes.push({
                pipeId,
                color: core.material.color.clone(),
                emissive: core.material.emissive.clone(),
                intensity: core.material.emissiveIntensity,
            });
            core.material.color.setHex(0xf44336);
            core.material.emissive.setHex(0xb71c1c);
            core.material.emissiveIntensity = 0.55;
        }
    }

    _restorePipeStyles() {
        this._leakStyledPipes.forEach(({ pipeId, color, emissive, intensity }) => {
            const core = this.pipeMeshes[pipeId]?.userData?.coreMesh;
            if (!core?.material) return;
            core.material.color.copy(color);
            core.material.emissive.copy(emissive);
            core.material.emissiveIntensity = intensity;
        });
        this._leakStyledPipes = [];
    }

    highlightLeak(locationIndex, leakType, leakFlow = 0.01, nodeName = null) {
        this.clearLeakHighlight();

        const resolvedName = String(
            nodeName
            || this.nodeNameOrder[locationIndex]
            || (leakType === 'pipe' && locationIndex >= 31
                ? `Leak_${locationIndex - 31 + 1}`
                : '')
        ).trim();

        const mesh = resolvedName ? this.nodeMeshes[resolvedName] : null;
        if (!resolvedName || !mesh) {
            console.warn('[漏损高亮] 未找到节点:', resolvedName, 'index=', locationIndex);
            return false;
        }

        const pos = this._getNodeWorldPosition(mesh);
        const markerR = this._leakMarkerRadius(locationIndex, leakType, resolvedName);

        const highlightGeo = new THREE.SphereGeometry(markerR * 1.25, 16, 16);
        const highlightMat = new THREE.MeshBasicMaterial({
            color: 0xf44336,
            transparent: true,
            opacity: 0.5,
            wireframe: true,
            depthTest: true,
        });
        this.leakHighlight = new THREE.Mesh(highlightGeo, highlightMat);
        this.leakHighlight.position.copy(pos);
        this.networkGroup.add(this.leakHighlight);

        const solidGeo = new THREE.SphereGeometry(markerR * 0.65, 16, 16);
        const solidMat = new THREE.MeshPhongMaterial({
            color: 0xf44336,
            emissive: 0xff1744,
            emissiveIntensity: 0.85,
            transparent: true,
            opacity: 0.9,
            depthTest: true,
        });
        const solid = new THREE.Mesh(solidGeo, solidMat);
        solid.position.copy(pos);
        this.leakPulseMeshes.push(solid);
        this.networkGroup.add(solid);

        const ringGeo = new THREE.RingGeometry(markerR * 1.05, markerR * 1.35, 24);
        const ringMat = new THREE.MeshBasicMaterial({
            color: 0xff5252,
            transparent: true,
            opacity: 0.5,
            side: THREE.DoubleSide,
            depthTest: true,
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.copy(pos);
        ring.rotation.x = -Math.PI / 2;
        this.leakPulseMeshes.push(ring);
        this.networkGroup.add(ring);

        this.leakBlinkHz = 1.5 + Math.min(leakFlow * 500, 6);
        this._highlightedNodeName = resolvedName;
        this._lastLeakMarkerR = markerR;

        if (leakType === 'pipe' && locationIndex >= 31) {
            const pipeIdx = locationIndex - 31;
            const leftName = `${pipeIdx + 1}_left`;
            const rightName = `${pipeIdx + 1}_right`;
            [leftName, rightName].forEach((pid) => {
                this._setPipeLeakStyle(this.pipeMeshes[pid], pid, true);
            });
        }
        return true;
    }

    focusOnLeak(nodeName) {
        const mesh = this.nodeMeshes[String(nodeName)];
        if (!mesh) return;
        const pos = this._getNodeWorldPosition(mesh);
        const center = this.networkBounds.center;
        this.target.set(
            center.x + (pos.x - center.x) * 0.35,
            center.y + (pos.y - center.y) * 0.35,
            center.z + (pos.z - center.z) * 0.35
        );
        if (this.defaultSpherical) {
            this.spherical.radius = this.defaultSpherical.radius;
            this.spherical.theta = this.defaultSpherical.theta;
            this.spherical.phi = this.defaultSpherical.phi;
        }
        if (this._updateCamera) this._updateCamera();
    }

    clearLeakHighlight() {
        this._restorePipeStyles();
        if (this.leakHighlight) {
            this.networkGroup.remove(this.leakHighlight);
            this.leakHighlight.geometry?.dispose();
            this.leakHighlight.material?.dispose();
            this.leakHighlight = null;
        }
        this.leakPulseMeshes.forEach((m) => {
            this.networkGroup.remove(m);
            m.geometry?.dispose();
            m.material?.dispose();
        });
        this.leakPulseMeshes = [];
    }

    updateLeakHighlightAnimation(time) {
        const pulse = Math.abs(Math.sin(time * this.leakBlinkHz * Math.PI));
        if (this.leakHighlight) {
            const scale = 1.0 + 0.4 * pulse;
            this.leakHighlight.scale.set(scale, scale, scale);
            this.leakHighlight.material.opacity = 0.3 + 0.5 * pulse;
        }
        this.leakPulseMeshes.forEach((m, i) => {
            if (m.material.emissiveIntensity !== undefined) {
                m.material.emissiveIntensity = 0.45 + 0.55 * pulse;
            }
            if (i === 0) {
                m.scale.setScalar(1 + 0.25 * pulse);
            } else {
                m.scale.setScalar(1 + 0.35 * pulse);
                m.material.opacity = 0.35 + 0.4 * pulse;
            }
        });
    }

    startLeakAnimation(fromState, toState, durationMs = 3000, onComplete) {
        this.animationState = {
            from: fromState,
            to: toState,
            startTime: performance.now(),
            duration: durationMs,
            onComplete,
        };
    }

    _updateLeakAnimation() {
        if (!this.animationState) return;
        const { from, to, startTime, duration, onComplete } = this.animationState;
        const t = Math.min(1, (performance.now() - startTime) / duration);
        const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;

        const lerpArr = (a, b) => a.map((v, i) => v + (b[i] - v) * ease);
        const heads = lerpArr(from.node_heads, to.node_heads);
        const flows = lerpArr(from.link_flows, to.link_flows);
        this.updateHydraulicState(heads, flows, to.node_demands, to.link_headloss);

        if (t >= 1) {
            this.animationState = null;
            if (onComplete) onComplete();
        }
    }

    updateFlowAnimation() {
        for (const particle of this.flowParticles) {
            const sign = particle.userData.flowSign || 1;
            const from = sign >= 0 ? particle.userData.start : particle.userData.end;
            const to = sign >= 0 ? particle.userData.end : particle.userData.start;
            particle.userData.progress += particle.userData.speed;
            if (particle.userData.progress > 1) particle.userData.progress = 0;
            particle.position.lerpVectors(from, to, particle.userData.progress);
        }
    }

    _formatFlowDisplay(flowM3s) {
        const qLs = Math.abs(flowM3s) * 1000;
        const direction = flowM3s >= 0 ? '始→末' : '末→始';
        return { qLs, direction };
    }

    toggleGrid(visible) {
        if (this.gridHelper) this.gridHelper.visible = visible;
    }

    toggleAxes(visible) {
        if (this.axesHelper) this.axesHelper.visible = visible;
    }

    onMouseMove(event) {
        const rect = this.renderer.domElement.getBoundingClientRect();
        this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        this.raycaster.setFromCamera(this.mouse, this.camera);
        const intersects = this.raycaster.intersectObjects(this.networkGroup.children, true);

        const tooltip = document.getElementById('tooltip');
        if (intersects.length > 0) {
            let obj = intersects[0].object;
            while (obj && !obj.userData.type) obj = obj.parent;
            if (obj && obj.userData.type) {
                this.hoveredObject = obj;
                let html = '';
                if (obj.userData.type === 'node') {
                    html = `<div class="tt-title">节点 ${obj.userData.name}</div>
                        <div class="tt-row"><span class="tt-label">压力:</span><span class="tt-value">${(obj.userData.pressure || 0).toFixed(2)} m</span></div>
                        <div class="tt-row"><span class="tt-label">需水量:</span><span class="tt-value">${(obj.userData.demand || 0).toFixed(4)} m³/s</span></div>`;
                } else if (obj.userData.type === 'pipe') {
                    const { qLs, direction } = this._formatFlowDisplay(obj.userData.flow || 0);
                    html = `<div class="tt-title">管段 ${obj.userData.name}</div>
                        <div class="tt-row"><span class="tt-label">流量:</span><span class="tt-value">${qLs.toFixed(2)} L/s</span></div>
                        <div class="tt-row"><span class="tt-label">流向:</span><span class="tt-value">${direction}</span></div>
                        <div class="tt-row"><span class="tt-label">水头损失:</span><span class="tt-value">${(obj.userData.headloss || 0).toFixed(3)} m</span></div>
                        <div class="tt-row"><span class="tt-label">管径:</span><span class="tt-value">${((obj.userData.diameter || 0) * 1000).toFixed(0)} mm</span></div>
                        <div class="tt-row"><span class="tt-label">管长:</span><span class="tt-value">${(obj.userData.length || 0).toFixed(1)} m</span></div>`;
                }
                tooltip.innerHTML = html;
                tooltip.style.display = 'block';
                tooltip.style.left = (event.clientX - rect.left + 15) + 'px';
                tooltip.style.top = (event.clientY - rect.top + 15) + 'px';
                return;
            }
        }
        tooltip.style.display = 'none';
        this.hoveredObject = null;
    }

    onResize() {
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(width, height);

        if (Object.keys(this.nodePositions).length > 0) {
            const box = new THREE.Box3();
            Object.values(this.nodePositions).forEach((pos) => box.expandByPoint(pos));
            if (!box.isEmpty()) {
                const fitRadius = this._computeFitRadius(box);
                this.networkBounds.fitRadius = fitRadius;
                if (this.spherical.radius < fitRadius * 0.9) {
                    this.spherical.radius = fitRadius;
                    if (this._updateCamera) this._updateCamera();
                }
            }
        }
    }

    render(time) {
        this._updateLeakAnimation();
        this.updateFlowAnimation();
        this.updateLeakHighlightAnimation(time);
        this.renderer.render(this.scene, this.camera);
    }
}
