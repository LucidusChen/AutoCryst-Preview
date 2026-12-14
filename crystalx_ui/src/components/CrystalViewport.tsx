import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Camera, Layers, Maximize2, RotateCcw, Sparkles, Tag } from 'lucide-react';
import { buildIsosurfaceGeometry, type DecodedDensityGrid } from '../marchingCubes';
import type { AtomData, QPeakData, ScenePayload } from '../types';

export type RepresentationMode = 'ellipsoid' | 'ball_stick' | 'wireframe';

export interface CrystalViewportProps {
  scene: ScenePayload | null;
  theme: 'dark' | 'light';
  packingMode: 'asymmetric' | 'molecule' | 'packing';
  onPackingModeChange: (mode: 'asymmetric' | 'molecule' | 'packing') => void;
  selectedAtomIds: string[];
  selectedQPeakId: string | null;
  highlightedAtomLabels: string[];
  focusCart: [number, number, number] | null;
  onSelectAtom: (atom: AtomData, additive: boolean) => void;
  onSelectQPeak: (q: QPeakData) => void;
  onClearSelection: () => void;
  densityGrid: DecodedDensityGrid | null;
  densityMapType: 'off' | 'fofc' | '2fofc';
  onDensityMapTypeChange: (t: 'off' | 'fofc' | '2fofc') => void;
  densityLoading: boolean;
  sigmaLevel: number;
  onSigmaLevelChange: (v: number) => void;
}

function qPeakColor(cat: string): number {
  switch (cat) {
    case 'bonded_candidate':
      return 0xfbbf24; // warm gold
    case 'metal_ripple':
      return 0xa855f7; // violet
    case 'on_atom':
      return 0xf97316; // orange
    default:
      return 0x94a3b8; // slate
  }
}

function computeMeasurement(atoms: AtomData[]): { label: string; value: string } | null {
  if (atoms.length < 2) return null;
  const pts = atoms.map((a) => new THREE.Vector3(...a.cart));
  if (atoms.length === 2) {
    const d = pts[0].distanceTo(pts[1]);
    return { label: `${atoms[0].label}–${atoms[1].label}`, value: `${d.toFixed(4)} Å` };
  }
  if (atoms.length === 3) {
    const v1 = pts[0].clone().sub(pts[1]).normalize();
    const v2 = pts[2].clone().sub(pts[1]).normalize();
    const ang = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(v1.dot(v2), -1, 1)));
    return {
      label: `∠(${atoms[0].label}–${atoms[1].label}–${atoms[2].label})`,
      value: `${ang.toFixed(2)}°`,
    };
  }
  const b1 = pts[1].clone().sub(pts[0]);
  const b2 = pts[2].clone().sub(pts[1]);
  const b3 = pts[3].clone().sub(pts[2]);
  const n1 = b1.clone().cross(b2).normalize();
  const n2 = b2.clone().cross(b3).normalize();
  const m1 = n1.clone().cross(b2.clone().normalize());
  const x = n1.dot(n2);
  const y = m1.dot(n2);
  const dih = THREE.MathUtils.radToDeg(Math.atan2(y, x));
  return {
    label: `τ(${atoms[0].label}–${atoms[1].label}–${atoms[2].label}–${atoms[3].label})`,
    value: `${dih.toFixed(2)}°`,
  };
}

function makeLabelSprite(text: string, color: string, bg: string): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 160;
  canvas.height = 48;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '600 22px ui-monospace, SFMono-Regular, Menlo, monospace';
    const w = Math.min(148, ctx.measureText(text).width + 18);
    const x = (canvas.width - w) / 2;
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.roundRect(x, 8, w, 32, 8);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, canvas.width / 2, 24);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.25, 0.38, 1);
  return sprite;
}

export const CrystalViewport: React.FC<CrystalViewportProps> = ({
  scene,
  theme,
  packingMode,
  onPackingModeChange,
  selectedAtomIds,
  selectedQPeakId,
  highlightedAtomLabels,
  focusCart,
  onSelectAtom,
  onSelectQPeak,
  onClearSelection,
  densityGrid,
  densityMapType,
  onDensityMapTypeChange,
  densityLoading,
  sigmaLevel,
  onSigmaLevelChange,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const threeSceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const structureGroupRef = useRef<THREE.Group | null>(null);
  const densityGroupRef = useRef<THREE.Group | null>(null);
  const pickablesRef = useRef<THREE.Object3D[]>([]);
  const cameraGoalRef = useRef<{ target: THREE.Vector3; pos: THREE.Vector3 } | null>(null);
  const lastRunKeyRef = useRef<string>('');

  const [repMode, setRepMode] = useState<RepresentationMode>('ellipsoid');
  const [focusMode, setFocusMode] = useState<'all' | 'heavy' | 'metals'>('all');
  const [confidenceOpacity, setConfidenceOpacity] = useState<boolean>(false);
  const [showCell, setShowCell] = useState<boolean>(true);
  const [showQPeaks, setShowQPeaks] = useState<boolean>(true);
  const [showHydrogens, setShowHydrogens] = useState<boolean>(true);
  const [showLabels, setShowLabels] = useState<boolean>(false);

  // Selected atoms for measurement HUD
  const selectedAtoms = useMemo(() => {
    if (!scene) return [];
    const byId = new Map(scene.atoms.map((a) => [a.id, a]));
    return selectedAtomIds.map((id) => byId.get(id)).filter((a): a is AtomData => Boolean(a));
  }, [scene, selectedAtomIds]);

  const measurement = useMemo(() => computeMeasurement(selectedAtoms), [selectedAtoms]);

  // Initialize Three.js WebGL renderer once
  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const threeScene = new THREE.Scene();
    threeSceneRef.current = threeScene;

    const camera = new THREE.PerspectiveCamera(
      42,
      Math.max(1, mount.clientWidth) / Math.max(1, mount.clientHeight),
      0.05,
      400
    );
    camera.position.set(14, 11, 18);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(mount.clientWidth, mount.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    mount.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.85;
    controls.zoomSpeed = 1.05;
    controlsRef.current = controls;

    // Studio crystallographic 3-point lighting
    const hemi = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 0.95);
    threeScene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(18, 24, 20);
    threeScene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.55);
    rimLight.position.set(-20, -10, -18);
    threeScene.add(rimLight);

    const structureGroup = new THREE.Group();
    const densityGroup = new THREE.Group();
    threeScene.add(structureGroup);
    threeScene.add(densityGroup);
    structureGroupRef.current = structureGroup;
    densityGroupRef.current = densityGroup;

    // Resize observer
    const ro = new ResizeObserver(() => {
      if (!mount || !rendererRef.current || !cameraRef.current) return;
      const w = Math.max(1, mount.clientWidth);
      const h = Math.max(1, mount.clientHeight);
      cameraRef.current.aspect = w / h;
      cameraRef.current.updateProjectionMatrix();
      rendererRef.current.setSize(w, h);
    });
    ro.observe(mount);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      if (cameraGoalRef.current && controlsRef.current && cameraRef.current) {
        controlsRef.current.target.lerp(cameraGoalRef.current.target, 0.14);
        cameraRef.current.position.lerp(cameraGoalRef.current.pos, 0.14);
        if (
          controlsRef.current.target.distanceTo(cameraGoalRef.current.target) < 0.03 &&
          cameraRef.current.position.distanceTo(cameraGoalRef.current.pos) < 0.05
        ) {
          cameraGoalRef.current = null;
        }
      }
      controls.update();
      renderer.render(threeScene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === mount) {
        mount.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Theme background sync
  useEffect(() => {
    if (threeSceneRef.current) {
      threeSceneRef.current.background = new THREE.Color(theme === 'dark' ? '#090d16' : '#f8fafc');
    }
  }, [theme]);

  // Smooth fly-to when external focus target changes (Q-peak or checkCIF alert click)
  useEffect(() => {
    if (!focusCart || !cameraRef.current || !controlsRef.current) return;
    const target = new THREE.Vector3(...focusCart);
    const dir = cameraRef.current.position.clone().sub(controlsRef.current.target);
    if (dir.lengthSq() < 1e-4) dir.set(1, 0.8, 1);
    dir.normalize().multiplyScalar(6.5);
    cameraGoalRef.current = { target, pos: target.clone().add(dir) };
  }, [focusCart]);

  // Pointer click raycasting (distinguish drag vs click)
  useEffect(() => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    const dom = renderer.domElement;
    let downX = 0;
    let downY = 0;
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    const onDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };

    const onUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
      if (!cameraRef.current) return;
      const rect = dom.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, cameraRef.current);
      const hits = raycaster.intersectObjects(pickablesRef.current, false);
      if (hits.length === 0) {
        onClearSelection();
        return;
      }
      const ud = hits[0].object.userData;
      if (ud?.kind === 'atom' && ud.atom) {
        onSelectAtom(ud.atom as AtomData, e.shiftKey || e.metaKey || e.ctrlKey);
      } else if (ud?.kind === 'qpeak' && ud.qpeak) {
        onSelectQPeak(ud.qpeak as QPeakData);
      }
    };

    dom.addEventListener('pointerdown', onDown);
    dom.addEventListener('pointerup', onUp);
    return () => {
      dom.removeEventListener('pointerdown', onDown);
      dom.removeEventListener('pointerup', onUp);
    };
  }, [onSelectAtom, onSelectQPeak, onClearSelection]);

  // Rebuild 3D atoms, ORTEP ellipsoids, bonds, unit cell, and Q-peaks
  useEffect(() => {
    const group = structureGroupRef.current;
    if (!group) return;
    while (group.children.length > 0) {
      const child = group.children.pop()!;
      child.traverse((o) => {
        if ((o as THREE.Mesh).geometry) (o as THREE.Mesh).geometry.dispose();
        const mat = (o as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
    }
    pickablesRef.current = [];
    if (!scene) return;

    const selectedSet = new Set(selectedAtomIds);
    const highlightSet = new Set(highlightedAtomLabels.map((s) => s.toLowerCase()));
    const atomById = new Map<string, AtomData>();
    const visibleAtoms = scene.atoms.filter((a) => showHydrogens || a.element !== 'H');
    visibleAtoms.forEach((a) => atomById.set(a.id, a));

    const unitSphere = new THREE.SphereGeometry(1, 24, 18);
    const ringGeo = new THREE.TorusGeometry(1.015, 0.025, 8, 36);
    const qGeo = new THREE.OctahedronGeometry(1, 0);

    // 1. Atoms & 50%-probability ORTEP thermal ellipsoids
    const isAtomFocused = (atom: AtomData): boolean => {
      if (focusMode === 'metals') return atom.is_metal;
      if (focusMode === 'heavy') return atom.is_heavy_atom || atom.is_metal;
      return true;
    };

    for (const atom of visibleAtoms) {
      const isSelected = selectedSet.has(atom.id);
      const isHighlighted = highlightSet.has(atom.label.toLowerCase());
      const baseColor = new THREE.Color(atom.color_hex);
      const isMinorPart = atom.part >= 2;
      const focused = isAtomFocused(atom);
      const focusEmphasized = focusMode !== 'all' && focused;

      let opacity = isMinorPart ? 0.58 : atom.is_asymmetric ? 1.0 : 0.82;
      if (confidenceOpacity && atom.element !== 'H' && atom.confidence != null) {
        const p = Math.max(0.0, Math.min(1.0, atom.confidence));
        opacity *= 0.20 + 0.80 * Math.pow(p, 1.15);
      }
      if (focusMode !== 'all' && !focused && !isSelected && !isHighlighted) {
        opacity = Math.min(opacity, focusMode === 'metals' ? 0.14 : 0.18);
      }
      const isLowConf =
        confidenceOpacity && atom.element !== 'H' && atom.confidence != null && atom.confidence < 0.70;

      const mat = new THREE.MeshPhysicalMaterial({
        color: isSelected ? new THREE.Color('#38bdf8') : baseColor,
        roughness: 0.28,
        metalness: atom.atomic_number >= 21 && atom.atomic_number <= 83 ? 0.35 : 0.08,
        clearcoat: 0.25,
        transparent: opacity < 0.99,
        opacity,
        depthWrite: opacity >= 0.35,
        emissive: isHighlighted
          ? new THREE.Color('#f59e0b')
          : isSelected
          ? new THREE.Color('#0284c7')
          : focusEmphasized
          ? baseColor
          : new THREE.Color(0x000000),
        emissiveIntensity: isHighlighted ? 0.55 : isSelected ? 0.35 : focusEmphasized ? 0.32 : 0.0,
      });

      const mesh = new THREE.Mesh(unitSphere, mat);
      mesh.position.set(atom.cart[0], atom.cart[1], atom.cart[2]);
      mesh.userData = { kind: 'atom', atom };

      const useEllipsoid =
        repMode === 'ellipsoid' && atom.ellipsoid && atom.element !== 'H';

      if (useEllipsoid && atom.ellipsoid) {
        const { radii_50pct, axes, is_npd } = atom.ellipsoid;
        // Build orthonormal basis matrix whose columns are principal axes
        const rotMat = new THREE.Matrix4().set(
          axes[0][0], axes[0][1], axes[0][2], 0,
          axes[1][0], axes[1][1], axes[1][2], 0,
          axes[2][0], axes[2][1], axes[2][2], 0,
          0, 0, 0, 1
        );
        mesh.quaternion.setFromRotationMatrix(rotMat);
        const rx = Math.max(0.14, Math.min(0.95, radii_50pct[0]));
        const ry = Math.max(0.14, Math.min(0.95, radii_50pct[1]));
        const rz = Math.max(0.14, Math.min(0.95, radii_50pct[2]));
        mesh.scale.set(rx, ry, rz);

        // Crisp ORTEP principal equatorial bands on anisotropic atoms
        if (atom.is_anisotropic && opacity >= 0.35) {
          const ringColor = is_npd ? 0xef4444 : theme === 'dark' ? 0x0f172a : 0x1e293b;
          const ringMat = new THREE.MeshBasicMaterial({ color: ringColor, transparent: opacity < 0.99, opacity });
          const rXY = new THREE.Mesh(ringGeo, ringMat);
          const rXZ = new THREE.Mesh(ringGeo, ringMat);
          rXZ.rotation.x = Math.PI / 2;
          const rYZ = new THREE.Mesh(ringGeo, ringMat);
          rYZ.rotation.y = Math.PI / 2;
          mesh.add(rXY, rXZ, rYZ);
        }
        if (is_npd) {
          const npdWire = new THREE.Mesh(
            unitSphere,
            new THREE.MeshBasicMaterial({ color: 0xef4444, wireframe: true })
          );
          npdWire.scale.set(1.22, 1.22, 1.22);
          mesh.add(npdWire);
        }
      } else {
        const r = repMode === 'wireframe' ? (atom.element === 'H' ? 0.11 : 0.16) : atom.display_radius;
        mesh.scale.set(r, r, r);
      }

      if (isSelected || isHighlighted || focusEmphasized || isLowConf) {
        const haloColor = isHighlighted
          ? 0xf59e0b
          : isSelected
          ? 0x38bdf8
          : isLowConf
          ? 0xf59e0b
          : atom.is_metal
          ? 0xfbbf24
          : 0x38bdf8;
        const halo = new THREE.Mesh(
          unitSphere,
          new THREE.MeshBasicMaterial({
            color: haloColor,
            wireframe: true,
            transparent: true,
            opacity: isSelected || isHighlighted ? 0.78 : 0.45,
          })
        );
        halo.scale.set(1.28, 1.28, 1.28);
        mesh.add(halo);
      }

      group.add(mesh);
      pickablesRef.current.push(mesh);

      if ((showLabels || focusEmphasized) && atom.is_asymmetric && (atom.element !== 'H' || isSelected)) {
        const lblText =
          confidenceOpacity && atom.confidence != null
            ? `${atom.label} ${Math.round(atom.confidence * 100)}%`
            : atom.label;
        const sprite = makeLabelSprite(
          lblText,
          theme === 'dark' ? '#f8fafc' : '#0f172a',
          theme === 'dark' ? 'rgba(15, 23, 42, 0.78)' : 'rgba(255, 255, 255, 0.85)'
        );
        sprite.position.set(atom.cart[0], atom.cart[1] + 0.55, atom.cart[2]);
        group.add(sprite);
      }
    }

    // 2. Two-tone covalent & dashed metal coordination bonds
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 12, 1);
    const upVec = new THREE.Vector3(0, 1, 0);
    for (const bond of scene.bonds) {
      const a = atomById.get(bond.a);
      const b = atomById.get(bond.b);
      if (!a || !b) continue;
      const pA = new THREE.Vector3(...a.cart);
      const pB = new THREE.Vector3(...b.cart);
      const mid = pA.clone().add(pB).multiplyScalar(0.5);
      const dir = pB.clone().sub(pA);
      const len = dir.length();
      if (len < 1e-4) continue;
      const quat = new THREE.Quaternion().setFromUnitVectors(upVec, dir.clone().normalize());
      const radius = repMode === 'wireframe' ? 0.06 : bond.is_metal_coord ? 0.065 : 0.105;
      const anyFocused = isAtomFocused(a) || isAtomFocused(b);
      let bondOpacity = bond.part >= 2 ? 0.48 : bond.is_metal_coord ? 0.68 : 0.95;
      if (focusMode !== 'all' && !anyFocused) {
        bondOpacity = 0.12;
      }

      const makeHalf = (start: THREE.Vector3, end: THREE.Vector3, col: string) => {
        const halfLen = start.distanceTo(end);
        const m = new THREE.Mesh(
          cylGeo,
          new THREE.MeshStandardMaterial({
            color: new THREE.Color(col),
            roughness: 0.4,
            metalness: bond.is_metal_coord ? 0.35 : 0.05,
            transparent: bondOpacity < 0.99,
            opacity: bondOpacity,
            depthWrite: bondOpacity >= 0.35,
          })
        );
        m.position.copy(start).add(end).multiplyScalar(0.5);
        m.quaternion.copy(quat);
        m.scale.set(radius, halfLen, radius);
        group.add(m);
      };
      makeHalf(pA, mid, a.color_hex);
      makeHalf(mid, pB, b.color_hex);
    }

    // 3. Q-peak residual density markers
    if (showQPeaks) {
      for (const q of scene.q_peaks) {
        const isSel = selectedQPeakId === q.id;
        const size = Math.max(0.14, Math.min(0.36, 0.12 + q.height_e_a3 * 0.08));
        const qMesh = new THREE.Mesh(
          qGeo,
          new THREE.MeshStandardMaterial({
            color: isSel ? 0x38bdf8 : qPeakColor(q.category),
            emissive: isSel ? 0x0284c7 : qPeakColor(q.category),
            emissiveIntensity: isSel ? 0.65 : 0.35,
            roughness: 0.25,
            transparent: true,
            opacity: 0.88,
          })
        );
        qMesh.position.set(q.cart[0], q.cart[1], q.cart[2]);
        qMesh.scale.set(size, size, size);
        qMesh.userData = { kind: 'qpeak', qpeak: q };
        group.add(qMesh);
        pickablesRef.current.push(qMesh);

        if (showLabels || isSel) {
          const sp = makeLabelSprite(
            `${q.label} (${q.height_e_a3.toFixed(1)})`,
            '#fde68a',
            'rgba(30, 41, 59, 0.85)'
          );
          sp.position.set(q.cart[0], q.cart[1] + 0.42, q.cart[2]);
          group.add(sp);
        }
      }
    }

    // 4. Unit-cell wireframe & crystallographic a, b, c axis vectors
    if (showCell && scene.unit_cell.frac_to_cart) {
      const m = scene.unit_cell.frac_to_cart;
      const f2c = (fx: number, fy: number, fz: number) =>
        new THREE.Vector3(
          m[0][0] * fx + m[0][1] * fy + m[0][2] * fz,
          m[1][0] * fx + m[1][1] * fy + m[1][2] * fz,
          m[2][0] * fx + m[2][1] * fy + m[2][2] * fz
        );
      const o = f2c(0, 0, 0);
      const va = f2c(1, 0, 0);
      const vb = f2c(0, 1, 0);
      const vc = f2c(0, 0, 1);
      const vab = f2c(1, 1, 0);
      const vac = f2c(1, 0, 1);
      const vbc = f2c(0, 1, 1);
      const vabc = f2c(1, 1, 1);

      // Colored origin axes a (red), b (green), c (blue)
      const addAxis = (end: THREE.Vector3, col: number, lbl: string) => {
        const g = new THREE.BufferGeometry().setFromPoints([o, end]);
        group.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: col })));
        const sp = makeLabelSprite(lbl, `#${col.toString(16).padStart(6, '0')}`, 'rgba(15,23,42,0.75)');
        sp.scale.set(0.65, 0.35, 1);
        sp.position.copy(end).lerp(o, -0.06);
        group.add(sp);
      };
      addAxis(va, 0xef4444, 'a');
      addAxis(vb, 0x22c55e, 'b');
      addAxis(vc, 0x3b82f6, 'c');

      const boxPts = [
        va, vab, vb, vab,
        va, vac, vc, vac,
        vb, vbc, vc, vbc,
        vab, vabc, vac, vabc, vbc, vabc,
      ];
      const boxGeo = new THREE.BufferGeometry().setFromPoints(boxPts);
      const boxMat = new THREE.LineBasicMaterial({
        color: theme === 'dark' ? 0x334155 : 0x94a3b8,
        transparent: true,
        opacity: 0.72,
      });
      group.add(new THREE.LineSegments(boxGeo, boxMat));
    }

    // Auto-frame camera when loading a new run or switching packing mode
    const frameKey = `${scene.run_id}:${packingMode}`;
    if (frameKey !== lastRunKeyRef.current && visibleAtoms.length > 0 && controlsRef.current && cameraRef.current) {
      lastRunKeyRef.current = frameKey;
      const box = new THREE.Box3();
      visibleAtoms.forEach((a) => box.expandByPoint(new THREE.Vector3(...a.cart)));
      const center = new THREE.Vector3();
      const size = new THREE.Vector3();
      box.getCenter(center);
      box.getSize(size);
      const radius = Math.max(3.5, size.length() * 0.55);
      controlsRef.current.target.copy(center);
      cameraRef.current.position.copy(center).add(new THREE.Vector3(radius * 1.15, radius * 0.8, radius * 1.35));
      controlsRef.current.update();
    }
  }, [scene, repMode, focusMode, confidenceOpacity, showCell, showQPeaks, showHydrogens, showLabels, selectedAtomIds, selectedQPeakId, highlightedAtomLabels, theme, packingMode]);

  // Rebuild 3D Electron Density Marching-Tetrahedra Isosurfaces whenever grid or sigma slider updates
  useEffect(() => {
    const group = densityGroupRef.current;
    if (!group) return;
    while (group.children.length > 0) {
      const child = group.children.pop()!;
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }
    if (!densityGrid || densityMapType === 'off' || !scene) return;

    // Bounding fractional box around displayed atoms (+ margin)
    let minX = 0, minY = 0, minZ = 0, maxX = 1, maxY = 1, maxZ = 1;
    if (scene.atoms.length > 0) {
      minX = Math.min(...scene.atoms.map((a) => a.frac[0])) - 0.14;
      minY = Math.min(...scene.atoms.map((a) => a.frac[1])) - 0.14;
      minZ = Math.min(...scene.atoms.map((a) => a.frac[2])) - 0.14;
      maxX = Math.max(...scene.atoms.map((a) => a.frac[0])) + 0.14;
      maxY = Math.max(...scene.atoms.map((a) => a.frac[1])) + 0.14;
      maxZ = Math.max(...scene.atoms.map((a) => a.frac[2])) + 0.14;
    }

    const posIso = densityGrid.mean + sigmaLevel * densityGrid.sigma;
    const posGeom = buildIsosurfaceGeometry(densityGrid, posIso, {
      fracMin: [minX, minY, minZ],
      fracMax: [maxX, maxY, maxZ],
      invert: false,
    });
    const posColor = densityMapType === 'fofc' ? 0x10b981 : 0x38bdf8;
    const posMesh = new THREE.Mesh(
      posGeom,
      new THREE.MeshBasicMaterial({
        color: posColor,
        wireframe: true,
        transparent: true,
        opacity: 0.45,
      })
    );
    group.add(posMesh);

    if (densityMapType === 'fofc') {
      const negIso = densityGrid.mean - sigmaLevel * densityGrid.sigma;
      const negGeom = buildIsosurfaceGeometry(densityGrid, negIso, {
        fracMin: [minX, minY, minZ],
        fracMax: [maxX, maxY, maxZ],
        invert: true,
      });
      const negMesh = new THREE.Mesh(
        negGeom,
        new THREE.MeshBasicMaterial({
          color: 0xf43f5e,
          wireframe: true,
          transparent: true,
          opacity: 0.45,
        })
      );
      group.add(negMesh);
    }
  }, [densityGrid, densityMapType, sigmaLevel, scene]);

  const handleResetView = () => {
    if (!scene || scene.atoms.length === 0 || !controlsRef.current || !cameraRef.current) return;
    const box = new THREE.Box3();
    scene.atoms.forEach((a) => box.expandByPoint(new THREE.Vector3(...a.cart)));
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const radius = Math.max(3.5, size.length() * 0.55);
    cameraGoalRef.current = {
      target: center,
      pos: center.clone().add(new THREE.Vector3(radius * 1.15, radius * 0.8, radius * 1.35)),
    };
  };

  const handleScreenshot = () => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    const url = renderer.domElement.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = `${scene?.run_id ?? 'crystalx'}_${scene?.revision_id ?? 'view'}.png`;
    a.click();
  };

  return (
    <div className="viewport-shell">
      <div ref={mountRef} className="viewport-canvas" />

      {/* Empty state overlay */}
      {!scene && (
        <div className="viewport-empty">
          <div className="viewport-empty-card">
            <Sparkles size={28} className="accent-icon" />
            <h2>CrystalX 3D Crystallography Viewport</h2>
            <p>
              Upload an <code>.ins</code> / <code>.hkl</code> dataset or load a public COD benchmark on the left to run{' '}
              <strong>Zero-SHELXT GraPhAI-v1 (MPS)</strong> or <strong>SHELXT</strong> phasing with live ORTEP thermal ellipsoids and 3D FFT electron density maps.
            </p>
          </div>
        </div>
      )}

      {/* Top floating viewport toolbar */}
      <div className="vp-toolbar">
        <div className="vp-seg">
          {(['ellipsoid', 'ball_stick', 'wireframe'] as const).map((m) => (
            <button
              key={m}
              className={`vp-btn ${repMode === m ? 'active' : ''}`}
              onClick={() => setRepMode(m)}
              title={m === 'ellipsoid' ? '50% Probability ORTEP Thermal Ellipsoids' : m}
            >
              {m === 'ellipsoid' ? 'ORTEP 50%' : m === 'ball_stick' ? 'Ball & Stick' : 'Wireframe'}
            </button>
          ))}
        </div>

        <div className="vp-seg">
          {(['asymmetric', 'molecule', 'packing'] as const).map((pm) => (
            <button
              key={pm}
              className={`vp-btn ${packingMode === pm ? 'active' : ''}`}
              onClick={() => onPackingModeChange(pm)}
            >
              {pm === 'asymmetric' ? 'Asym Unit' : pm === 'molecule' ? 'Molecule' : 'Cell Packing'}
            </button>
          ))}
        </div>

        <div className="vp-seg">
          {(['all', 'heavy', 'metals'] as const).map((fm) => (
            <button
              key={fm}
              className={`vp-btn ${focusMode === fm ? 'active' : ''}`}
              onClick={() => setFocusMode(fm)}
              title={
                fm === 'all'
                  ? 'Show all atoms normally'
                  : fm === 'heavy'
                  ? 'Highlight metals & atoms heavier than C/N/O (Z > 8); ghost light skeleton'
                  : 'Highlight metal centers only; ghost organic skeleton'
              }
            >
              {fm === 'all' ? 'All' : fm === 'heavy' ? 'Z>8' : 'Metals'}
            </button>
          ))}
          <button
            className={`vp-btn ${confidenceOpacity ? 'active' : ''}`}
            disabled={!scene?.has_confidence}
            onClick={() => setConfidenceOpacity((v) => !v)}
            title="Scale atom opacity by CrystalX element assignment confidence (uncertain sites appear translucent with amber ring)"
          >
            Conf α
          </button>
        </div>

        <div className="vp-seg">
          <button className={`vp-btn ${showCell ? 'active' : ''}`} onClick={() => setShowCell((v) => !v)}>
            Cell
          </button>
          <button className={`vp-btn ${showQPeaks ? 'active' : ''}`} onClick={() => setShowQPeaks((v) => !v)}>
            Q-Peaks
          </button>
          <button className={`vp-btn ${showHydrogens ? 'active' : ''}`} onClick={() => setShowHydrogens((v) => !v)}>
            H
          </button>
          <button className={`vp-btn ${showLabels ? 'active' : ''}`} onClick={() => setShowLabels((v) => !v)} title="Toggle Atom Labels">
            <Tag size={13} />
          </button>
        </div>

        <div className="vp-seg">
          <button className="vp-btn" onClick={handleResetView} title="Reset Camera">
            <RotateCcw size={13} />
          </button>
          <button className="vp-btn" onClick={handleScreenshot} title="Export High-DPI PNG Figure">
            <Camera size={13} />
          </button>
        </div>
      </div>

      {/* Bottom floating Electron Density Controls & Measurement HUD */}
      {scene && (
        <div className="vp-bottom-bar">
          <div className="vp-density-bar">
            <Layers size={14} className="muted-icon" />
            <span className="vp-density-title">FFT Density</span>
            {(['off', 'fofc', '2fofc'] as const).map((dt) => (
              <button
                key={dt}
                disabled={dt !== 'off' && !scene.has_density_source}
                className={`vp-btn ${densityMapType === dt ? 'active' : ''}`}
                onClick={() => onDensityMapTypeChange(dt)}
              >
                {dt === 'off' ? 'Off' : dt === 'fofc' ? 'Fo−Fc' : '2Fo−Fc'}
              </button>
            ))}
            {densityMapType !== 'off' && (
              <label className="vp-sigma-slider">
                <span>{sigmaLevel.toFixed(1)}σ</span>
                <input
                  type="range"
                  min={1.0}
                  max={5.0}
                  step={0.1}
                  value={sigmaLevel}
                  onChange={(e) => onSigmaLevelChange(parseFloat(e.target.value))}
                />
              </label>
            )}
            {densityLoading && <span className="vp-badge-pulse">Computing FFT…</span>}
          </div>

          {measurement ? (
            <div className="vp-measure-hud">
              <Maximize2 size={13} />
              <span>{measurement.label}:</span>
              <strong>{measurement.value}</strong>
              <span className="vp-hint">(Shift+Click 2–4 atoms)</span>
            </div>
          ) : (
            <div className="vp-hint-pill">
              Click atom/Q-peak to inspect · Shift+Click 2–4 atoms to measure d / ∠ / τ
            </div>
          )}
        </div>
      )}
    </div>
  );
};
