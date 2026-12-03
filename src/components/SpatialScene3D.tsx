import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

interface SpatialScene3DProps {
  scrollProgress: number;
  enabled?: boolean;
}

const _camGoal = new THREE.Vector3();
const _lookGoal = new THREE.Vector3();
const _lookCurrent = new THREE.Vector3(0, 1.3, 0);
const _dummy = new THREE.Object3D();

function detectSoftwareWebGL(): boolean {
  try {
    const testCanvas = document.createElement('canvas');
    const gl = testCanvas.getContext('webgl2') || testCanvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function createGridFloorTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#090B12';
    ctx.fillRect(0, 0, 512, 512);

    // Fine subgrid
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.08)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 512; i += 32) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, 512);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i);
      ctx.lineTo(512, i);
      ctx.stroke();
    }

    // Major spatial calibration lines
    ctx.strokeStyle = 'rgba(139, 92, 246, 0.24)';
    ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, 510, 510);

    // Corner calibration ticks
    ctx.fillStyle = 'rgba(34, 211, 238, 0.35)';
    ctx.fillRect(0, 0, 14, 3);
    ctx.fillRect(0, 0, 3, 14);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(14, 14);
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(64, 64, 6, 64, 64, 60);
    grad.addColorStop(0, 'rgba(0, 0, 0, 0.72)');
    grad.addColorStop(0.6, 'rgba(0, 0, 0, 0.25)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createCrateTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#9A5B25';
    ctx.fillRect(0, 0, 256, 256);
    ctx.strokeStyle = 'rgba(40, 22, 8, 0.45)';
    ctx.lineWidth = 8;
    ctx.strokeRect(8, 8, 240, 240);
    ctx.fillStyle = 'rgba(245, 247, 250, 0.85)';
    ctx.fillRect(28, 34, 72, 26);
    ctx.fillStyle = '#11131A';
    ctx.fillRect(36, 42, 42, 4);
    ctx.fillRect(36, 50, 56, 4);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

export function SpatialScene3D({ scrollProgress, enabled = true }: SpatialScene3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const scrollRef = useRef(scrollProgress);
  const pointerRef = useRef({ x: 0, y: 0 });
  const [webglFailed, setWebglFailed] = useState(false);

  useEffect(() => {
    scrollRef.current = scrollProgress;
  }, [scrollProgress]);

  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      if (window.innerWidth <= 0 || window.innerHeight <= 0) return;
      pointerRef.current.x = (e.clientX / window.innerWidth - 0.5) * 2;
      pointerRef.current.y = (e.clientY / window.innerHeight - 0.5) * 2;
    };
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    return () => window.removeEventListener('pointermove', onPointerMove);
  }, []);

  useEffect(() => {
    if (!enabled) return;
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareWebGL();
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        alpha: false,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglFailed(true);
      return;
    }

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x08090d);
    scene.fog = new THREE.FogExp2(0x08090d, 0.042);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 120);
    camera.position.set(6.4, 3.6, 8.8);
    camera.lookAt(_lookCurrent);

    // Three-point studio rig
    const hemiLight = new THREE.HemisphereLight(0x7dd3fc, 0x1e1b4b, 0.75);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff1e0, 2.1);
    keyLight.position.set(8, 12, 7);
    if (!isSoftwareGl) {
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(1024, 1024);
      keyLight.shadow.camera.left = -10;
      keyLight.shadow.camera.right = 10;
      keyLight.shadow.camera.top = 10;
      keyLight.shadow.camera.bottom = -10;
      keyLight.shadow.bias = -0.0005;
      keyLight.shadow.normalBias = 0.02;
    }
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x22d3ee, 1.35);
    rimLight.position.set(-7, 5, -6);
    scene.add(rimLight);

    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const disposables: Array<{ dispose: () => void }> = [envTex];
    const track = <T extends { dispose: () => void }>(item: T): T => {
      disposables.push(item);
      return item;
    };

    const gridTex = track(createGridFloorTexture(maxAniso));
    const shadowTex = track(createContactShadowTexture());
    const crateTex = track(createCrateTexture(maxAniso));

    // 1. Calibrated Warehouse Floor Plane
    const floorGeo = track(new THREE.PlaneGeometry(60, 60));
    const floorMat = track(
      new THREE.MeshStandardMaterial({
        map: gridTex,
        roughness: 0.85,
        metalness: 0.15,
      }),
    );
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.rotation.x = -Math.PI / 2;
    floorMesh.receiveShadow = !isSoftwareGl;
    scene.add(floorMesh);

    // Materials library (varied roughness & metalness >= 0.25 contrast)
    const darkSteelMat = track(
      new THREE.MeshStandardMaterial({ color: 0x1f2937, roughness: 0.45, metalness: 0.65 }),
    );
    const brushedSteelMat = track(
      new THREE.MeshPhysicalMaterial({
        color: 0xcbd5e1,
        roughness: 0.18,
        metalness: 0.92,
        clearcoat: 0.35,
      }),
    );
    const violetBodyMat = track(
      new THREE.MeshStandardMaterial({ color: 0x7c3aed, roughness: 0.48, metalness: 0.28 }),
    );
    const rubberMat = track(
      new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.9, metalness: 0.05 }),
    );
    const crateMat = track(
      new THREE.MeshStandardMaterial({ map: crateTex, roughness: 0.78, metalness: 0.06 }),
    );
    const cyanLineMat = track(
      new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.85 }),
    );
    const amberLineMat = track(
      new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.8 }),
    );
    const emeraldLineMat = track(
      new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.85 }),
    );
    const shadowMat = track(
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
        opacity: 0.45,
      }),
    );

    // 2. Composite Forklift Rig Group (8 parts, grounded at y = 0)
    const forkliftGroup = new THREE.Group();
    forkliftGroup.position.set(-1.7, 0, 0.8);

    const chassisShape = new THREE.Shape();
    chassisShape.moveTo(-0.95, 0);
    chassisShape.lineTo(0.85, 0);
    chassisShape.lineTo(0.85, 0.55);
    chassisShape.lineTo(0.2, 0.62);
    chassisShape.lineTo(-0.45, 0.85);
    chassisShape.lineTo(-0.95, 0.72);
    chassisShape.closePath();
    const chassisGeo = track(
      new THREE.ExtrudeGeometry(chassisShape, {
        depth: 1.05,
        bevelEnabled: true,
        bevelThickness: 0.04,
        bevelSize: 0.04,
        bevelSegments: 2,
      }),
    );
    chassisGeo.translate(0, 0.28, -0.525);
    const chassisMesh = new THREE.Mesh(chassisGeo, violetBodyMat);
    chassisMesh.castShadow = !isSoftwareGl;
    forkliftGroup.add(chassisMesh);

    const wheelGeo = track(new THREE.CylinderGeometry(0.28, 0.28, 0.2, 20));
    wheelGeo.rotateX(Math.PI / 2);
    const rimGeo = track(new THREE.CylinderGeometry(0.14, 0.14, 0.22, 16));
    rimGeo.rotateX(Math.PI / 2);
    const wheelOffsets: Array<[number, number]> = [
      [-0.62, 0.52],
      [-0.62, -0.52],
      [0.58, 0.52],
      [0.58, -0.52],
    ];
    for (const [wx, wz] of wheelOffsets) {
      const tire = new THREE.Mesh(wheelGeo, rubberMat);
      tire.position.set(wx, 0.28, wz);
      const rim = new THREE.Mesh(rimGeo, brushedSteelMat);
      rim.position.set(wx, 0.28, wz);
      forkliftGroup.add(tire, rim);
    }

    // Safety roll cage & roof
    const postGeo = track(new THREE.BoxGeometry(0.06, 1.05, 0.06));
    const cageCorners: Array<[number, number]> = [
      [-0.45, 0.44],
      [-0.45, -0.44],
      [0.25, 0.44],
      [0.25, -0.44],
    ];
    for (const [px, pz] of cageCorners) {
      const post = new THREE.Mesh(postGeo, darkSteelMat);
      post.position.set(px, 1.25, pz);
      forkliftGroup.add(post);
    }
    const roofGeo = track(new THREE.BoxGeometry(0.82, 0.06, 0.98));
    const roofMesh = new THREE.Mesh(roofGeo, darkSteelMat);
    roofMesh.position.set(-0.1, 1.8, 0);
    forkliftGroup.add(roofMesh);

    // Mast rails & forks
    const mastGeo = track(new THREE.BoxGeometry(0.1, 2.35, 0.1));
    const mastL = new THREE.Mesh(mastGeo, darkSteelMat);
    mastL.position.set(0.95, 1.2, 0.34);
    const mastR = new THREE.Mesh(mastGeo, darkSteelMat);
    mastR.position.set(0.95, 1.2, -0.34);
    forkliftGroup.add(mastL, mastR);

    const forkTineGeo = track(new THREE.BoxGeometry(1.05, 0.06, 0.14));
    const forkTineL = new THREE.Mesh(forkTineGeo, brushedSteelMat);
    forkTineL.position.set(1.52, 0.42, 0.28);
    const forkTineR = new THREE.Mesh(forkTineGeo, brushedSteelMat);
    forkTineR.position.set(1.52, 0.42, -0.28);
    forkliftGroup.add(forkTineL, forkTineR);

    // Carried cargo box + cyan CV wireframe box
    const carriedBoxGeo = track(new THREE.BoxGeometry(0.85, 0.72, 0.85));
    const carriedBox = new THREE.Mesh(carriedBoxGeo, crateMat);
    carriedBox.position.set(1.55, 0.82, 0);
    const carriedEdgesGeo = track(new THREE.EdgesGeometry(track(new THREE.BoxGeometry(0.94, 0.8, 0.94))));
    const carriedBoxOutline = new THREE.LineSegments(carriedEdgesGeo, cyanLineMat);
    carriedBoxOutline.position.copy(carriedBox.position);
    forkliftGroup.add(carriedBox, carriedBoxOutline);

    // Whole vehicle bounding cage + contact shadow
    const forkBBoxEdges = track(new THREE.EdgesGeometry(track(new THREE.BoxGeometry(2.6, 2.45, 1.45))));
    const forkBBox = new THREE.LineSegments(forkBBoxEdges, cyanLineMat);
    forkBBox.position.set(0.18, 1.23, 0);
    forkliftGroup.add(forkBBox);

    const forkShadow = new THREE.Mesh(track(new THREE.PlaneGeometry(3.5, 2.4)), shadowMat);
    forkShadow.rotation.x = -Math.PI / 2;
    forkShadow.position.set(0.15, 0.015, 0);
    forkliftGroup.add(forkShadow);
    scene.add(forkliftGroup);

    // 3. Industrial Rack + Cargo Crates + Empty Floor Bay Zone
    const rackGroup = new THREE.Group();
    rackGroup.position.set(2.35, 0, -1.65);

    const rackPostGeo = track(new THREE.BoxGeometry(0.1, 3.1, 0.1));
    const rackPositions: Array<[number, number]> = [
      [-1.3, -0.65],
      [1.3, -0.65],
      [-1.3, 0.65],
      [1.3, 0.65],
    ];
    for (const [rx, rz] of rackPositions) {
      const p = new THREE.Mesh(rackPostGeo, brushedSteelMat);
      p.position.set(rx, 1.55, rz);
      rackGroup.add(p);
    }

    const shelfGeo = track(new THREE.BoxGeometry(2.75, 0.08, 1.4));
    for (const sy of [0.35, 1.65, 2.85]) {
      const shelf = new THREE.Mesh(shelfGeo, darkSteelMat);
      shelf.position.set(0, sy, 0);
      rackGroup.add(shelf);
    }

    const cargoGeo1 = track(new THREE.BoxGeometry(0.9, 0.85, 0.95));
    const cargo1 = new THREE.Mesh(cargoGeo1, crateMat);
    cargo1.position.set(-0.62, 0.82, 0);
    const cargo1Box = new THREE.LineSegments(
      track(new THREE.EdgesGeometry(track(new THREE.BoxGeometry(0.98, 0.92, 1.02)))),
      amberLineMat,
    );
    cargo1Box.position.copy(cargo1.position);

    const cargo2 = new THREE.Mesh(cargoGeo1, crateMat);
    cargo2.position.set(0.65, 2.12, 0);
    const cargo2Box = new THREE.LineSegments(
      track(new THREE.EdgesGeometry(track(new THREE.BoxGeometry(0.98, 0.92, 1.02)))),
      amberLineMat,
    );
    cargo2Box.position.copy(cargo2.position);
    rackGroup.add(cargo1, cargo1Box, cargo2, cargo2Box);

    // Empty Vacant Bay Highlight (Right-side slot & floor zone)
    const emptyBayWire = new THREE.LineSegments(
      track(new THREE.EdgesGeometry(track(new THREE.BoxGeometry(1.15, 1.05, 1.15)))),
      emeraldLineMat,
    );
    emptyBayWire.position.set(0.62, 0.92, 0);
    rackGroup.add(emptyBayWire);

    const floorEmptyBay = new THREE.LineSegments(
      track(new THREE.EdgesGeometry(track(new THREE.BoxGeometry(2.1, 0.04, 1.6)))),
      emeraldLineMat,
    );
    floorEmptyBay.position.set(2.45, 0.03, 1.25);
    scene.add(floorEmptyBay);

    const rackShadow = new THREE.Mesh(track(new THREE.PlaneGeometry(3.6, 2.2)), shadowMat);
    rackShadow.rotation.x = -Math.PI / 2;
    rackShadow.position.set(0, 0.015, 0);
    rackGroup.add(rackShadow);
    scene.add(rackGroup);

    // 4. Precision Overhead Vision Sensor Rig (LatheGeometry + Glass Optic + Sweep Beam)
    const sensorRig = new THREE.Group();
    sensorRig.position.set(0.4, 3.85, 0.2);

    const lathePts = [
      new THREE.Vector2(0.01, 0),
      new THREE.Vector2(0.42, 0.05),
      new THREE.Vector2(0.55, 0.25),
      new THREE.Vector2(0.48, 0.55),
      new THREE.Vector2(0.28, 0.68),
      new THREE.Vector2(0.01, 0.72),
    ];
    const shroudGeo = track(new THREE.LatheGeometry(lathePts, 28));
    const shroudMesh = new THREE.Mesh(shroudGeo, brushedSteelMat);
    sensorRig.add(shroudMesh);

    const opticGlassMat = track(
      new THREE.MeshPhysicalMaterial({
        color: 0x22d3ee,
        metalness: 0.1,
        roughness: 0.08,
        transparent: true,
        opacity: isSoftwareGl ? 0.45 : 0.72,
        clearcoat: 1,
      }),
    );
    const opticMesh = new THREE.Mesh(track(new THREE.SphereGeometry(0.28, 20, 16)), opticGlassMat);
    opticMesh.position.set(0, 0.02, 0);
    sensorRig.add(opticMesh);

    const ringGeo = track(new THREE.TorusGeometry(0.95, 0.022, 12, 48));
    ringGeo.rotateX(Math.PI / 2);
    const scanRingMat = track(
      new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.48 }),
    );
    const scanRing = new THREE.Mesh(ringGeo, scanRingMat);
    scanRing.position.set(0, 0.22, 0);
    sensorRig.add(scanRing);

    const scanConeGeo = track(new THREE.ConeGeometry(2.55, 3.6, 28, 1, true));
    const scanConeMat = track(
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.06,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    const scanCone = new THREE.Mesh(scanConeGeo, scanConeMat);
    scanCone.position.set(0, -1.85, 0);
    sensorRig.add(scanCone);
    scene.add(sensorRig);

    // 5. Instanced Spatial Calibration Nodes (120 floating markers in depth space)
    const nodeCount = 120;
    const nodeGeo = track(new THREE.OctahedronGeometry(0.055, 0));
    const nodeMat = track(
      new THREE.MeshStandardMaterial({
        color: 0x22d3ee,
        emissive: 0x164e63,
        emissiveIntensity: 0.6,
        roughness: 0.3,
        metalness: 0.7,
      }),
    );
    const instancedNodes = new THREE.InstancedMesh(nodeGeo, nodeMat, nodeCount);
    instancedNodes.frustumCulled = false;

    const nodeSeeds: Array<{ x: number; y: number; z: number; phase: number; speed: number }> = [];
    const tmpColor = new THREE.Color();
    for (let i = 0; i < nodeCount; i++) {
      const angle = i * 2.39996;
      const radius = 3.2 + (i % 9) * 1.1;
      const x = Math.cos(angle) * radius;
      const z = Math.sin(angle) * radius;
      const y = 0.6 + ((i * 7) % 19) * 0.28;
      nodeSeeds.push({ x, y, z, phase: i * 0.41, speed: 0.35 + (i % 5) * 0.1 });
      _dummy.position.set(x, y, z);
      _dummy.updateMatrix();
      instancedNodes.setMatrixAt(i, _dummy.matrix);
      tmpColor.setHex(i % 3 === 0 ? 0x8b5cf6 : i % 5 === 0 ? 0x10b981 : 0x22d3ee);
      instancedNodes.setColorAt(i, tmpColor);
    }
    instancedNodes.instanceMatrix.needsUpdate = true;
    if (instancedNodes.instanceColor) instancedNodes.instanceColor.needsUpdate = true;
    scene.add(instancedNodes);

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    const onContextLost = (e: Event) => {
      e.preventDefault();
    };
    const onContextRestored = () => {
      setWebglFailed(false);
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    // Waypoints choreographed across scrollProgress 0.0 -> 1.0
    const getScrollCameraTargets = (p: number) => {
      const clamped = Math.max(0, Math.min(1, p));
      if (clamped < 0.33) {
        const t = clamped / 0.33;
        _camGoal.set(
          THREE.MathUtils.lerp(6.4, -4.6, t),
          THREE.MathUtils.lerp(3.5, 2.7, t),
          THREE.MathUtils.lerp(8.6, 6.2, t),
        );
        _lookGoal.set(THREE.MathUtils.lerp(0.2, -0.6, t), 1.25, THREE.MathUtils.lerp(0, 0.2, t));
      } else if (clamped < 0.66) {
        const t = (clamped - 0.33) / 0.33;
        _camGoal.set(
          THREE.MathUtils.lerp(-4.6, 1.6, t),
          THREE.MathUtils.lerp(2.7, 5.2, t),
          THREE.MathUtils.lerp(6.2, -5.8, t),
        );
        _lookGoal.set(THREE.MathUtils.lerp(-0.6, 1.4, t), 1.35, THREE.MathUtils.lerp(0.2, -0.8, t));
      } else {
        const t = (clamped - 0.66) / 0.34;
        _camGoal.set(
          THREE.MathUtils.lerp(1.6, 7.6, t),
          THREE.MathUtils.lerp(5.2, 4.4, t),
          THREE.MathUtils.lerp(-5.8, 7.4, t),
        );
        _lookGoal.set(THREE.MathUtils.lerp(1.4, 0.2, t), 1.2, THREE.MathUtils.lerp(-0.8, 0, t));
      }
    };

    const clock = new THREE.Clock();
    let frameId = 0;
    let disposed = false;

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl.fenceSync) {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) return;
        const state = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 6);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 6);
    };

    const tick = () => {
      if (disposed) return;
      const delta = Math.min(clock.getDelta(), 0.1);
      const elapsed = clock.getElapsedTime();

      getScrollCameraTargets(scrollRef.current);
      const px = pointerRef.current.x * 0.55;
      const py = pointerRef.current.y * 0.32;

      camera.position.x = THREE.MathUtils.damp(camera.position.x, _camGoal.x + px, 4.2, delta);
      camera.position.y = THREE.MathUtils.damp(camera.position.y, _camGoal.y - py, 4.2, delta);
      camera.position.z = THREE.MathUtils.damp(camera.position.z, _camGoal.z, 4.2, delta);

      _lookCurrent.x = THREE.MathUtils.damp(_lookCurrent.x, _lookGoal.x, 4.2, delta);
      _lookCurrent.y = THREE.MathUtils.damp(_lookCurrent.y, _lookGoal.y, 4.2, delta);
      _lookCurrent.z = THREE.MathUtils.damp(_lookCurrent.z, _lookGoal.z, 4.2, delta);
      camera.lookAt(_lookCurrent);

      // Subtle living rig kinematics
      sensorRig.rotation.y = elapsed * 0.42;
      sensorRig.position.x = Math.sin(elapsed * 0.35 + scrollRef.current * Math.PI * 2) * 1.1;
      scanRing.rotation.z = elapsed * 0.65;
      floorEmptyBay.position.y = 0.03 + Math.sin(elapsed * 2.0) * 0.015;

      for (let i = 0; i < nodeCount; i++) {
        const s = nodeSeeds[i];
        _dummy.position.set(
          s.x,
          s.y + Math.sin(elapsed * s.speed + s.phase) * 0.16,
          s.z,
        );
        _dummy.rotation.set(elapsed * 0.35 + s.phase, elapsed * 0.45, 0);
        _dummy.updateMatrix();
        instancedNodes.setMatrixAt(i, _dummy.matrix);
      }
      instancedNodes.instanceMatrix.needsUpdate = true;

      renderer.render(scene, camera);

      if (isSoftwareGl) afterDraw(tick);
      else frameId = window.requestAnimationFrame(tick);
    };

    tick();

    return () => {
      disposed = true;
      window.cancelAnimationFrame(frameId);
      window.clearTimeout(frameId);
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      for (const item of disposables) {
        item.dispose();
      }
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [enabled]);

  if (!enabled || webglFailed) {
    return (
      <div
        className="pointer-events-none fixed inset-0 z-0 bg-[#08090D] bg-calibration-grid opacity-80"
        aria-hidden="true"
      />
    );
  }

  return (
    <div
      ref={mountRef}
      className="pointer-events-none fixed inset-0 z-0 opacity-75"
      aria-hidden="true"
    />
  );
}
