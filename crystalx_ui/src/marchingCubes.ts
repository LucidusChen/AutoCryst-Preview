/**
 * Exact, crack-free Marching Tetrahedra 3D isosurface builder over periodic crystallographic grids.
 *
 * Maps fractional voxel coordinates (ix/nx, iy/ny, iz/nz) directly through the unit-cell
 * orthogonalization matrix M_frac_to_cart so triclinic / monoclinic / hexagonal electron density
 * contours align to sub-0.01 A accuracy with atoms and Q-peaks.
 */

import * as THREE from 'three';
import type { DensityGridPayload } from './types';

export interface DecodedDensityGrid {
  nx: number;
  ny: number;
  nz: number;
  mean: number;
  sigma: number;
  minVal: number;
  maxVal: number;
  m: number[][];
  data: Float32Array;
}

export function decodeDensityGrid(payload: DensityGridPayload): DecodedDensityGrid {
  const bin = atob(payload.values_b64_f32);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  const data = new Float32Array(bytes.buffer);
  return {
    nx: payload.nx,
    ny: payload.ny,
    nz: payload.nz,
    mean: payload.mean,
    sigma: payload.sigma,
    minVal: payload.min_val,
    maxVal: payload.max_val,
    m: payload.frac_to_cart,
    data,
  };
}

// Standard 6-tetrahedra Kuhn triangulation of the unit cube [0..7]
// Corners: 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0), 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
const TETRAHEDRA: readonly [number, number, number, number][] = [
  [0, 5, 1, 6],
  [0, 1, 2, 6],
  [0, 2, 3, 6],
  [0, 3, 7, 6],
  [0, 7, 4, 6],
  [0, 4, 5, 6],
];

const CUBE_OFFSETS: readonly [number, number, number][] = [
  [0, 0, 0],
  [1, 0, 0],
  [1, 1, 0],
  [0, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [1, 1, 1],
  [0, 1, 1],
];

function wrap(i: number, n: number): number {
  const r = i % n;
  return r < 0 ? r + n : r;
}

/**
 * Build a Three.js BufferGeometry isosurface at `isoValue` (e/A^3) across the fractional
 * bounding box `[fMin, fMax]` (periodic modulo unit cell!).
 */
export function buildIsosurfaceGeometry(
  grid: DecodedDensityGrid,
  isoValue: number,
  options?: {
    fracMin?: [number, number, number];
    fracMax?: [number, number, number];
    invert?: boolean;
  }
): THREE.BufferGeometry {
  const { nx, ny, nz, data, m } = grid;
  const fMin = options?.fracMin ?? [-0.08, -0.08, -0.08];
  const fMax = options?.fracMax ?? [1.08, 1.08, 1.08];
  const invert = options?.invert ?? false;

  const ix0 = Math.floor(fMin[0] * nx);
  const iy0 = Math.floor(fMin[1] * ny);
  const iz0 = Math.floor(fMin[2] * nz);
  const ix1 = Math.min(ix0 + nx + 14, Math.ceil(fMax[0] * nx));
  const iy1 = Math.min(iy0 + ny + 14, Math.ceil(fMax[1] * ny));
  const iz1 = Math.min(iz0 + nz + 14, Math.ceil(fMax[2] * nz));

  const m00 = m[0][0], m01 = m[0][1], m02 = m[0][2];
  const m10 = m[1][0], m11 = m[1][1], m12 = m[1][2];
  const m20 = m[2][0], m21 = m[2][1], m22 = m[2][2];

  const invNx = 1.0 / nx;
  const invNy = 1.0 / ny;
  const invNz = 1.0 / nz;

  const sample = (ix: number, iy: number, iz: number): number => {
    const wx = wrap(ix, nx);
    const wy = wrap(iy, ny);
    const wz = wrap(iz, nz);
    const v = data[(wx * ny + wy) * nz + wz];
    return invert ? -v : v;
  };
  const iso = invert ? -isoValue : isoValue;

  const positions: number[] = [];
  const cornerVal = new Float32Array(8);
  const cornerX = new Float32Array(8);
  const cornerY = new Float32Array(8);
  const cornerZ = new Float32Array(8);

  const pushInterp = (a: number, b: number) => {
    const va = cornerVal[a];
    const vb = cornerVal[b];
    const denom = vb - va;
    const t = Math.abs(denom) > 1e-8 ? Math.max(0, Math.min(1, (iso - va) / denom)) : 0.5;
    positions.push(
      cornerX[a] + t * (cornerX[b] - cornerX[a]),
      cornerY[a] + t * (cornerY[b] - cornerY[a]),
      cornerZ[a] + t * (cornerZ[b] - cornerZ[a])
    );
  };

  for (let ix = ix0; ix < ix1; ix++) {
    for (let iy = iy0; iy < iy1; iy++) {
      for (let iz = iz0; iz < iz1; iz++) {
        let aboveMask = 0;
        for (let c = 0; c < 8; c++) {
          const [dx, dy, dz] = CUBE_OFFSETS[c];
          const v = sample(ix + dx, iy + dy, iz + dz);
          cornerVal[c] = v;
          if (v >= iso) aboveMask |= 1 << c;
        }
        if (aboveMask === 0 || aboveMask === 255) continue;

        for (let c = 0; c < 8; c++) {
          const [dx, dy, dz] = CUBE_OFFSETS[c];
          const fx = (ix + dx) * invNx;
          const fy = (iy + dy) * invNy;
          const fz = (iz + dz) * invNz;
          cornerX[c] = m00 * fx + m01 * fy + m02 * fz;
          cornerY[c] = m10 * fx + m11 * fy + m12 * fz;
          cornerZ[c] = m20 * fx + m21 * fy + m22 * fz;
        }

        for (let t = 0; t < 6; t++) {
          const tet = TETRAHEDRA[t];
          const inside: number[] = [];
          const outside: number[] = [];
          for (let k = 0; k < 4; k++) {
            const idx = tet[k];
            if (cornerVal[idx] >= iso) inside.push(idx);
            else outside.push(idx);
          }
          if (inside.length === 0 || inside.length === 4) continue;
          if (inside.length === 1) {
            const a = inside[0];
            pushInterp(a, outside[0]);
            pushInterp(a, outside[1]);
            pushInterp(a, outside[2]);
          } else if (inside.length === 3) {
            const a = outside[0];
            pushInterp(a, inside[0]);
            pushInterp(a, inside[2]);
            pushInterp(a, inside[1]);
          } else {
            // 2 inside, 2 outside -> quad split into 2 triangles
            const [i0, i1] = inside;
            const [o0, o1] = outside;
            // v0 = (i0,o0), v1 = (i0,o1), v2 = (i1,o1), v3 = (i1,o0)
            pushInterp(i0, o0);
            pushInterp(i0, o1);
            pushInterp(i1, o1);

            pushInterp(i0, o0);
            pushInterp(i1, o1);
            pushInterp(i1, o0);
          }
        }
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.computeVertexNormals();
  return geom;
}
