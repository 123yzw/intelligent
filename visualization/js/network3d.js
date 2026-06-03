class Network3D {
    constructor(container) {
        this.container = container;
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.networkGroup = null;
        this.flowParticles = [];
        this.leakHighlight = null;
        this.nodeMeshes = {};
        this.pipeMeshes = {};
        this.nodeData = {};
        this.pipeData = {};
        this.raycaster = new THREE.Raycaster();
        this.mouse = new THREE.Vector2();
        this.hoveredObject = null;

        this.init();
    }

    init() {
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;

        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x0a1628);
        this.scene.fog = new THREE.Fog(0x0a1628, 800, 2000);

        this.camera = new THREE.PerspectiveCamera(45, width / height, 1, 5000);
        this.camera.position.set(400, 500, 600);
        this.camera.lookAt(0, 0, 0);

        this.renderer = new THREE.WebGLRenderer({ antialias: true });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(window.devicePixelRatio);
        this.renderer.shadowMap.enabled = true;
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
        const ambientLight = new THREE.AmbientLight(0x334466, 0.6);
        this.scene.add(ambientLight);

        const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
        directionalLight.position.set(200, 400, 300);
        directionalLight.castShadow = true;
        this.scene.add(directionalLight);

        const pointLight = new THREE.PointLight(0x00bcd4, 0.4, 1000);
        pointLight.position.set(0, 200, 0);
        this.scene.add(pointLight);
    }

    addHelpers() {
        const gridHelper = new THREE.GridHelper(1000, 20, 0x1a3a5c, 0x0f2040);
        gridHelper.position.y = -5;
        this.scene.add(gridHelper);

        const axesHelper = new THREE.AxesHelper(100);
        axesHelper.position.set(-500, 0, -500);
        this.scene.add(axesHelper);
    }

    setupControls() {
        let isDragging = false;
        let previousMouse = { x: 0, y: 0 };
        let spherical = { theta: Math.PI / 4, phi: Math.PI / 3, radius: 900 };
        let target = new THREE.Vector3(0, 0, 0);

        const updateCamera = () => {
            const x = spherical.radius * Math.sin(spherical.phi) * Math.cos(spherical.theta);
            const y = spherical.radius * Math.cos(spherical.phi);
            const z = spherical.radius * Math.sin(spherical.phi) * Math.sin(spherical.theta);
            this.camera.position.set(target.x + x, target.y + y, target.z + z);
            this.camera.lookAt(target);
        };

        this.renderer.domElement.addEventListener('mousedown', (e) => {
            isDragging = true;
            previousMouse = { x: e.clientX, y: e.clientY };
        });

        this.renderer.domElement.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            const dx = e.clientX - previousMouse.x;
            const dy = e.clientY - previousMouse.y;
            spherical.theta -= dx * 0.005;
            spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1, spherical.phi + dy * 0.005));
            previousMouse = { x: e.clientX, y: e.clientY };
            updateCamera();
        });

        this.renderer.domElement.addEventListener('mouseup', () => { isDragging = false; });
        this.renderer.domElement.addEventListener('mouseleave', () => { isDragging = false; });

        this.renderer.domElement.addEventListener('wheel', (e) => {
            spherical.radius *= (1 + e.deltaY * 0.001);
            spherical.radius = Math.max(200, Math.min(2000, spherical.radius));
            updateCamera();
        });

        this.resetView = () => {
            spherical = { theta: Math.PI / 4, phi: Math.PI / 3, radius: 900 };
            target.set(0, 0, 0);
            updateCamera();
        };
    }

    buildNetwork(coordinates, topology) {
        while (this.networkGroup.children.length > 0) {
            this.networkGroup.remove(this.networkGroup.children[0]);
        }
        this.nodeMeshes = {};
        this.pipeMeshes = {};
        this.flowParticles = [];

        const nodePositions = {};
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;

        for (const [name, coord] of Object.entries(coordinates)) {
            minX = Math.min(minX, coord.x);
            maxX = Math.max(maxX, coord.x);
            minY = Math.min(minY, coord.y);
            maxY = Math.max(maxY, coord.y);
        }

        const centerX = (minX + maxX) / 2;
        const centerY = (minY + maxY) / 2;
        const scale = 2.0;

        for (const [name, coord] of Object.entries(coordinates)) {
            const x = (coord.x - centerX) * scale;
            const z = (coord.y - centerY) * scale;
            const y = 0;
            nodePositions[name] = new THREE.Vector3(x, y, z);
        }

        for (const [name, pos] of Object.entries(nodePositions)) {
            let sphereGeo, sphereMat, color;

            if (name.startsWith('Leak_')) {
                sphereGeo = new THREE.SphereGeometry(3, 12, 12);
                color = 0xff9800;
                sphereMat = new THREE.MeshPhongMaterial({ color, transparent: true, opacity: 0.6 });
            } else if (name === '2') {
                sphereGeo = new THREE.SphereGeometry(8, 16, 16);
                color = 0x2196f3;
                sphereMat = new THREE.MeshPhongMaterial({ color, emissive: 0x0d47a1, emissiveIntensity: 0.3 });
            } else {
                sphereGeo = new THREE.SphereGeometry(5, 16, 16);
                color = 0x00bcd4;
                sphereMat = new THREE.MeshPhongMaterial({ color, emissive: 0x006064, emissiveIntensity: 0.2 });
            }

            const mesh = new THREE.Mesh(sphereGeo, sphereMat);
            mesh.position.copy(pos);
            mesh.userData = { type: 'node', name, pressure: 0, demand: 0 };
            this.networkGroup.add(mesh);
            this.nodeMeshes[name] = mesh;
        }

        for (const [pipeId, pipe] of Object.entries(topology)) {
            const startPos = nodePositions[pipe.start_node];
            const endPos = nodePositions[pipe.end_node];

            if (!startPos || !endPos) continue;

            const direction = new THREE.Vector3().subVectors(endPos, startPos);
            const length = direction.length();
            const midPoint = new THREE.Vector3().addVectors(startPos, endPos).multiplyScalar(0.5);

            const pipeRadius = Math.max(0.8, pipe.diameter * 15);
            const pipeGeo = new THREE.CylinderGeometry(pipeRadius, pipeRadius, length, 8);
            const pipeMat = new THREE.MeshPhongMaterial({
                color: 0x1565c0,
                transparent: true,
                opacity: 0.7,
                emissive: 0x0d47a1,
                emissiveIntensity: 0.1
            });

            const pipeMesh = new THREE.Mesh(pipeGeo, pipeMat);
            pipeMesh.position.copy(midPoint);

            const axis = new THREE.Vector3(0, 1, 0);
            const dir = direction.clone().normalize();
            const quaternion = new THREE.Quaternion().setFromUnitVectors(axis, dir);
            pipeMesh.setRotationFromQuaternion(quaternion);

            pipeMesh.userData = {
                type: 'pipe',
                name: pipeId,
                flow: 0,
                headloss: 0,
                diameter: pipe.diameter,
                length: pipe.length
            };

            this.networkGroup.add(pipeMesh);
            this.pipeMeshes[pipeId] = pipeMesh;

            this.createFlowParticles(startPos, endPos, pipeId);
        }
    }

    createFlowParticles(start, end, pipeId) {
        const count = 5;
        const direction = new THREE.Vector3().subVectors(end, start);
        const length = direction.length();

        for (let i = 0; i < count; i++) {
            const particleGeo = new THREE.SphereGeometry(1.2, 6, 6);
            const particleMat = new THREE.MeshBasicMaterial({
                color: 0x4fc3f7,
                transparent: true,
                opacity: 0.8
            });
            const particle = new THREE.Mesh(particleGeo, particleMat);
            particle.userData = {
                start: start.clone(),
                end: end.clone(),
                progress: i / count,
                speed: 0.005,
                pipeId
            };
            this.networkGroup.add(particle);
            this.flowParticles.push(particle);
        }
    }

    updateFlowAnimation() {
        for (const particle of this.flowParticles) {
            particle.userData.progress += particle.userData.speed;
            if (particle.userData.progress > 1) particle.userData.progress = 0;

            const t = particle.userData.progress;
            const start = particle.userData.start;
            const end = particle.userData.end;
            particle.position.lerpVectors(start, end, t);
        }
    }

    updatePressureColors(nodeHeads) {
        if (!nodeHeads || nodeHeads.length === 0) return;

        const minPressure = Math.min(...nodeHeads);
        const maxPressure = Math.max(...nodeHeads);
        const range = maxPressure - minPressure || 1;

        const nodeNames = Object.keys(this.nodeMeshes);
        for (let i = 0; i < nodeNames.length && i < nodeHeads.length; i++) {
            const mesh = this.nodeMeshes[nodeNames[i]];
            if (!mesh) continue;

            const pressure = nodeHeads[i];
            const ratio = (pressure - minPressure) / range;

            const color = new THREE.Color();
            if (ratio > 0.5) {
                color.setHSL(0.6, 0.8, 0.3 + ratio * 0.4);
            } else {
                color.setHSL(0.12, 0.9, 0.3 + ratio * 0.5);
            }

            mesh.material.color.copy(color);
            mesh.userData.pressure = pressure;
        }
    }

    updateFlowColors(linkFlows) {
        if (!linkFlows || linkFlows.length === 0) return;

        const pipeNames = Object.keys(this.pipeMeshes);
        const maxFlow = Math.max(...linkFlows.map(Math.abs)) || 1;

        for (let i = 0; i < pipeNames.length && i < linkFlows.length; i++) {
            const mesh = this.pipeMeshes[pipeNames[i]];
            if (!mesh) continue;

            const flow = Math.abs(linkFlows[i]);
            const ratio = flow / maxFlow;

            const color = new THREE.Color();
            color.setHSL(0.58, 0.7, 0.2 + ratio * 0.5);
            mesh.material.color.copy(color);
            mesh.material.emissiveIntensity = 0.1 + ratio * 0.3;
            mesh.userData.flow = linkFlows[i];
        }
    }

    highlightLeak(locationIndex, leakType) {
        this.clearLeakHighlight();

        const nodeNames = Object.keys(this.nodeMeshes);
        if (locationIndex < nodeNames.length) {
            const nodeName = nodeNames[locationIndex];
            const mesh = this.nodeMeshes[nodeName];
            if (mesh) {
                const highlightGeo = new THREE.SphereGeometry(12, 16, 16);
                const highlightMat = new THREE.MeshBasicMaterial({
                    color: 0xf44336,
                    transparent: true,
                    opacity: 0.6,
                    wireframe: true
                });
                this.leakHighlight = new THREE.Mesh(highlightGeo, highlightMat);
                this.leakHighlight.position.copy(mesh.position);
                this.networkGroup.add(this.leakHighlight);
            }
        }
    }

    clearLeakHighlight() {
        if (this.leakHighlight) {
            this.networkGroup.remove(this.leakHighlight);
            this.leakHighlight = null;
        }
    }

    updateLeakHighlightAnimation(time) {
        if (this.leakHighlight) {
            const scale = 1.0 + 0.3 * Math.sin(time * 5);
            this.leakHighlight.scale.set(scale, scale, scale);
            this.leakHighlight.material.opacity = 0.3 + 0.4 * Math.abs(Math.sin(time * 3));
        }
    }

    onMouseMove(event) {
        const rect = this.renderer.domElement.getBoundingClientRect();
        this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        this.raycaster.setFromCamera(this.mouse, this.camera);
        const intersects = this.raycaster.intersectObjects(this.networkGroup.children);

        const tooltip = document.getElementById('tooltip');
        if (intersects.length > 0) {
            const obj = intersects[0].object;
            if (obj.userData.type) {
                this.hoveredObject = obj;
                let html = '';
                if (obj.userData.type === 'node') {
                    html = `<div class="tt-title">节点 ${obj.userData.name}</div>
                            <div class="tt-row"><span class="tt-label">压力:</span><span class="tt-value">${obj.userData.pressure.toFixed(2)} m</span></div>
                            <div class="tt-row"><span class="tt-label">需水量:</span><span class="tt-value">${obj.userData.demand.toFixed(4)} m³/s</span></div>`;
                } else if (obj.userData.type === 'pipe') {
                    html = `<div class="tt-title">管段 ${obj.userData.name}</div>
                            <div class="tt-row"><span class="tt-label">流量:</span><span class="tt-value">${(obj.userData.flow * 1000).toFixed(2)} L/s</span></div>
                            <div class="tt-row"><span class="tt-label">管径:</span><span class="tt-value">${(obj.userData.diameter * 1000).toFixed(0)} mm</span></div>
                            <div class="tt-row"><span class="tt-label">管长:</span><span class="tt-value">${obj.userData.length.toFixed(1)} m</span></div>`;
                }
                tooltip.innerHTML = html;
                tooltip.style.display = 'block';
                tooltip.style.left = (event.clientX - rect.left + 15) + 'px';
                tooltip.style.top = (event.clientY - rect.top + 15) + 'px';
            }
        } else {
            tooltip.style.display = 'none';
            this.hoveredObject = null;
        }
    }

    onResize() {
        const width = this.container.clientWidth;
        const height = this.container.clientHeight;
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(width, height);
    }

    render(time) {
        this.updateFlowAnimation();
        this.updateLeakHighlightAnimation(time);
        this.renderer.render(this.scene, this.camera);
    }
}
