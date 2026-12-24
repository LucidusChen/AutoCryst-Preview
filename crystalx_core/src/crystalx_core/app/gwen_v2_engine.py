"""GWEN v2 Crystallographic Physics & Chemistry Engine.

Provides modular, strictly general-purpose crystallographic phasing and chemically-guided
expansion components used by ``crystalx_core.app.gwen_phasing``:

  1. Exact Bijvoet pair extraction and Cromer-Liberman complex-F anomalous correlation
     (``compute_exact_anomalous_cc``) for absolute hand locking and heteronuclear typing.
  2. Vectorized IT92 isotropic + anisotropic structure factor calculation.
  3. Multi-heavy-atom substructure discovery via SHELXD PATS (with clean instruction set)
     and Stage A Heteronuclear Heavy-Core Lock (local U-ratio + covalent degree typing,
     primary-vs-swapped R1/CC_anom duel, chiral hand inversion, anisotropic ripple
     suppression, and 6-gate convergence diagnostics).
  4. Anchored Dual-Space VLD-CF (heavy-subtracted unknown-subspace Charge Flipping +
     Solvent Flattening) and SHELXE-style E*F sharpened phase extension.
  5. Chemically-guided expansion: metal coordination geometry (tetrahedral/octahedral cones,
     Cordero 2008 covalent radii), 1-DOF coordinated aromatic ring scan, 0-DOF planar 6-ring
     completion, and connected >=4-atom organic fragment nucleation (rejecting isolated 1-3
     atom solvent noise so voids stay honestly represented as residual electron density).

All scientific libraries (numpy, gemmi) are lazy-imported to keep ``crystalx_core``
strictly zero-dependency at package install time.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import shutil
from typing import Any, Sequence

from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.geometry.model import COVALENT_RADII
from crystalx_core.io.shelx_reader import logical_lines, read_ins_header
from crystalx_core.io.shelx_res import ResFile, read_res
from crystalx_core.refinement.cycle import METALS, refine_file
from crystalx_core.tools.runner import CancelToken

__all__ = [
    "read_bijvoet_pairs",
    "compute_exact_fc_vectorized",
    "compute_exact_anomalous_cc",
    "compute_normalized_e",
    "build_atom_exclusion_mask",
    "compute_read_weighted_maps",
    "compute_anchored_vld_cf_maps",
    "compute_shelxe_ef_maps",
    "run_shelxd_heavy_nuclei",
    "write_gwen_v2_ins",
    "stage_a_heteronuclear_lock",
    "build_covalent_bond_graph",
    "scan_aromatic_rings_1dof_and_0dof",
    "select_bonded_front_candidates",
    "extract_connected_organic_clusters",
    "prune_bad_and_isolated_light",
    "polish_werner_donors",
]


def _min_vec_and_dist(p_frac, q_frac, orth_m):
    import numpy as np

    df = p_frac - q_frac
    df -= np.round(df)
    v = orth_m @ df
    return v, float(np.linalg.norm(v))


def _sym_op_arrays(op_mats):
    import numpy as np

    if not op_mats:
        return np.eye(3, dtype=np.float64)[None, :, :], np.zeros((1, 3), dtype=np.float64)
    rs = np.asarray([op[0] for op in op_mats], dtype=np.float64)
    ts = np.asarray([op[1] for op in op_mats], dtype=np.float64)
    return rs, ts


def _min_sym_vec_and_dist(p_frac, q_frac, op_mats, orth_m):
    """Return (vec_cart_q_to_p_image, dist_a, p_best_frac) minimized across all space-group images."""
    import numpy as np

    if not op_mats:
        v, d = _min_vec_and_dist(p_frac, q_frac, orth_m)
        df = p_frac - q_frac
        df -= np.round(df)
        return v, d, (q_frac + df) % 1.0
    rs, ts = _sym_op_arrays(op_mats)
    p_imgs = (np.einsum("kij,j->ki", rs, p_frac) + ts) % 1.0
    df = p_imgs - q_frac[None, :]
    df -= np.round(df)
    carts = df @ orth_m.T
    dists = np.linalg.norm(carts, axis=1)
    idx = int(np.argmin(dists))
    return carts[idx], float(dists[idx]), (q_frac + df[idx]) % 1.0


def read_bijvoet_pairs(hkl_path: Path, cell) -> dict[str, Any]:
    """Read unmerged HKLF 4 Bijvoet pairs (h,k,l) vs (-h,-k,-l) for exact anomalous phasing."""
    import numpy as np

    pos_w: dict[tuple[int, int, int], float] = {}
    pos_wi: dict[tuple[int, int, int], float] = {}
    neg_w: dict[tuple[int, int, int], float] = {}
    neg_wi: dict[tuple[int, int, int], float] = {}
    for line in hkl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if len(line) < 20:
            continue
        try:
            h, k, l = int(line[0:4]), int(line[4:8]), int(line[8:12])
            if h == 0 and k == 0 and l == 0:
                break
            inten = float(line[12:20])
            sig = float(line[20:28]) if len(line) >= 28 and line[20:28].strip() else 1.0
        except ValueError:
            continue
        if sig <= 0.0 or not math.isfinite(inten):
            continue
        w = 1.0 / max(sig * sig, 1e-6)
        if (h > 0) or (h == 0 and k > 0) or (h == 0 and k == 0 and l > 0):
            key = (h, k, l)
            pos_w[key] = pos_w.get(key, 0.0) + w
            pos_wi[key] = pos_wi.get(key, 0.0) + w * inten
        else:
            key = (-h, -k, -l)
            neg_w[key] = neg_w.get(key, 0.0) + w
            neg_wi[key] = neg_wi.get(key, 0.0) + w * inten
    common = sorted(set(pos_w.keys()) & set(neg_w.keys()))
    if not common:
        return {"count": 0}
    hkls = np.array(common, dtype=np.int32)
    fp = np.sqrt(np.maximum([pos_wi[k] / pos_w[k] for k in common], 0.0))
    fm = np.sqrt(np.maximum([neg_wi[k] / neg_w[k] for k in common], 0.0))
    d_arr = np.array([cell.calculate_d(tuple(int(v) for v in r)) for r in hkls], dtype=np.float64)
    return {"count": len(common), "hkl": hkls, "dano": fp - fm, "d": d_arr}


def compute_exact_fc_vectorized(model: ResFile, hkl, d, cell_tuple, op_mats):
    """Exact vectorized IT92 structure factor calculation supporting both isotropic and ANIS atoms."""
    import gemmi
    import numpy as np
    from crystalx_core.app.gwen_phasing import _cell_orth_matrix

    s2 = (1.0 / (2.0 * np.maximum(d, 0.2))) ** 2
    h_f = hkl.astype(np.float64)
    orth_m = _cell_orth_matrix(cell_tuple)
    recip_lens = np.linalg.norm(np.linalg.inv(orth_m), axis=1)
    hr = h_f * recip_lens[None, :]

    fc = np.zeros(len(hkl), dtype=np.complex128)
    by_el_iso: dict[str, list] = {}
    by_el_aniso: dict[str, list] = {}
    for a in model.atoms:
        el = model.element_of(a).strip().capitalize()
        occ = max(0.005, min(1.0, float(a.occupancy)))
        f0 = np.array([float(a.x), float(a.y), float(a.z)], dtype=np.float64)
        if len(a.u_values) == 6:
            u11, u22, u33, u23, u13, u12 = (float(v) for v in a.u_values)
            u_cif = np.array([[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]], dtype=np.float64)
            for rot, trans in op_mats:
                fi = rot @ f0 + trans
                ur = rot @ u_cif @ rot.T
                by_el_aniso.setdefault(el, []).append(
                    (fi[0], fi[1], fi[2], occ, ur[0, 0], ur[1, 1], ur[2, 2], ur[1, 2], ur[0, 2], ur[0, 1])
                )
        else:
            u_iso = max(0.005, min(0.30, float(a.u_values[0]) if a.u_values else 0.05))
            for rot, trans in op_mats:
                fi = rot @ f0 + trans
                by_el_iso.setdefault(el, []).append((fi[0], fi[1], fi[2], occ, u_iso))

    f0_cache = {}
    for el in set(by_el_iso) | set(by_el_aniso):
        coef = gemmi.Element(el).it92
        f0_cache[el] = (
            np.sum(np.array(coef.a, dtype=np.float64)[:, None] * np.exp(-np.array(coef.b, dtype=np.float64)[:, None] * s2[None, :]), axis=0)
            + float(coef.c)
        )

    for el, rows in by_el_iso.items():
        arr = np.asarray(rows, dtype=np.float64)
        xyz, occ_v, u_v = arr[:, :3], arr[:, 3], arr[:, 4]
        f0_tab = f0_cache[el]
        for i0 in range(0, len(h_f), 2048):
            i1 = min(len(h_f), i0 + 2048)
            ph = 2.0 * np.pi * (h_f[i0:i1] @ xyz.T)
            dw = np.exp(-8.0 * (np.pi ** 2) * s2[i0:i1, None] * u_v[None, :])
            fc[i0:i1] += f0_tab[i0:i1] * np.sum((occ_v[None, :] * dw) * np.exp(1j * ph), axis=1)

    for el, rows in by_el_aniso.items():
        arr = np.asarray(rows, dtype=np.float64)
        xyz, occ_v = arr[:, :3], arr[:, 3]
        u11, u22, u33, u23, u13, u12 = arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 7], arr[:, 8], arr[:, 9]
        f0_tab = f0_cache[el]
        for i0 in range(0, len(h_f), 2048):
            i1 = min(len(h_f), i0 + 2048)
            ph = 2.0 * np.pi * (h_f[i0:i1] @ xyz.T)
            hx, hy, hz = hr[i0:i1, 0:1], hr[i0:i1, 1:2], hr[i0:i1, 2:3]
            q = (
                (hx * hx) * u11[None, :]
                + (hy * hy) * u22[None, :]
                + (hz * hz) * u33[None, :]
                + 2.0 * (hy * hz) * u23[None, :]
                + 2.0 * (hx * hz) * u13[None, :]
                + 2.0 * (hx * hy) * u12[None, :]
            )
            dw = np.exp(np.clip(-2.0 * (np.pi ** 2) * q, -40.0, 2.0))
            fc[i0:i1] += f0_tab[i0:i1] * np.sum((occ_v[None, :] * dw) * np.exp(1j * ph), axis=1)
    return fc


def compute_exact_anomalous_cc(
    model: ResFile,
    bijvoet: dict[str, Any],
    cell,
    op_mats,
    wavelength: float,
    *,
    d_min_a: float = 1.10,
) -> tuple[float, float, int]:
    """Compute exact complex Fc(h, f'+if'') vs Fc(-h, f'+if'') Bijvoet correlation CC_anom.

    Returns ``(cc_pos, cc_neg, best_hand)`` where ``best_hand == +1`` means the current
    coordinates match the true enantiomorph and ``-1`` indicates inversion ``x -> -x mod 1``.
    """
    import gemmi
    import numpy as np

    if bijvoet.get("count", 0) < 50:
        return 0.0, 0.0, 1
    sel = bijvoet["d"] >= d_min_a
    hkls = bijvoet["hkl"][sel]
    dano_obs = bijvoet["dano"][sel]
    d_sel = bijvoet["d"][sel]
    if len(hkls) < 50:
        return 0.0, 0.0, 1
    s2 = (1.0 / (2.0 * np.maximum(d_sel, 0.2))) ** 2
    h_f = hkls.astype(np.float64)
    energy_ev = 12398.41984 / max(float(wavelength), 0.1)

    fc_p = np.zeros(len(hkls), dtype=np.complex128)
    fc_m = np.zeros(len(hkls), dtype=np.complex128)
    by_el: dict[str, list] = {}
    for a in model.atoms:
        el = model.element_of(a).strip().capitalize()
        u_iso = (
            sum(float(v) for v in a.u_values[:3]) / 3.0
            if len(a.u_values) == 6
            else (float(a.u_values[0]) if a.u_values else 0.05)
        )
        u_iso = max(0.005, min(0.30, u_iso))
        occ = max(0.005, min(1.0, float(a.occupancy)))
        f0 = np.array([float(a.x), float(a.y), float(a.z)], dtype=np.float64)
        for rot, trans in op_mats:
            fi = rot @ f0 + trans
            by_el.setdefault(el, []).append((fi[0], fi[1], fi[2], occ, u_iso))

    for el, rows in by_el.items():
        z_num = ATOMIC_NUMBERS.get(el, 6)
        fp, fpp = gemmi.cromer_liberman(z_num, energy_ev)
        coef = gemmi.Element(el).it92
        f_real = (
            np.sum(np.array(coef.a, dtype=np.float64)[:, None] * np.exp(-np.array(coef.b, dtype=np.float64)[:, None] * s2[None, :]), axis=0)
            + float(coef.c)
            + float(fp)
        )
        f_complex = f_real + 1j * float(fpp)
        arr = np.asarray(rows, dtype=np.float64)
        xyz, occ_v, u_v = arr[:, :3], arr[:, 3], arr[:, 4]
        for i0 in range(0, len(h_f), 2048):
            i1 = min(len(h_f), i0 + 2048)
            ph = 2.0 * np.pi * (h_f[i0:i1] @ xyz.T)
            dw = np.exp(-8.0 * (np.pi ** 2) * s2[i0:i1, None] * u_v[None, :])
            w = occ_v[None, :] * dw
            fc_p[i0:i1] += f_complex[i0:i1] * np.sum(w * np.exp(1j * ph), axis=1)
            fc_m[i0:i1] += f_complex[i0:i1] * np.sum(w * np.exp(-1j * ph), axis=1)

    dano_calc = np.abs(fc_p) - np.abs(fc_m)
    std_o = float(np.std(dano_obs))
    std_c = float(np.std(dano_calc))
    if std_o < 1e-12 or std_c < 1e-12:
        return 0.0, 0.0, 1
    cc_pos = float(np.corrcoef(dano_obs, dano_calc)[0, 1])
    if not math.isfinite(cc_pos):
        return 0.0, 0.0, 1
    best_hand = 1 if cc_pos >= 0.0 else -1
    return cc_pos, -cc_pos, best_hand


def compute_normalized_e(fo, d, eps):
    """Compute normalized structure factors |E_o| across equal-count resolution shells."""
    import numpy as np

    order = np.argsort(d)
    e_arr = np.zeros_like(fo, dtype=np.float64)
    n_bins = max(1, min(12, len(order) // 30))
    for b in range(n_bins):
        i0 = b * len(order) // n_bins
        i1 = (b + 1) * len(order) // n_bins
        idx = order[i0:i1]
        if len(idx) == 0:
            continue
        mean_i = float(np.mean((fo[idx] ** 2) / np.maximum(eps[idx], 1.0))) + 1e-12
        e_arr[idx] = fo[idx] / np.sqrt(mean_i * np.maximum(eps[idx], 1.0))
    return e_arr


def build_atom_exclusion_mask(
    model: ResFile,
    shape: tuple[int, int, int],
    orth_m,
    op_mats,
    *,
    heavy_r: float = 1.30,
    light_r: float = 0.72,
):
    """Return boolean 3D grid mask (True = unknown light-atom region, False = inside known-atom spheres)."""
    import numpy as np

    nx, ny, nz = shape
    mask = np.ones((nx, ny, nz), dtype=bool)
    dx_a = float(np.linalg.norm(orth_m[:, 0])) / max(nx, 1)
    dy_a = float(np.linalg.norm(orth_m[:, 1])) / max(ny, 1)
    dz_a = float(np.linalg.norm(orth_m[:, 2])) / max(nz, 1)

    sphere_cache: dict[float, tuple] = {}
    for a in model.atoms:
        el = model.element_of(a).strip().capitalize()
        z_num = ATOMIC_NUMBERS.get(el, 6)
        rad = heavy_r if z_num >= 15 else light_r
        if rad not in sphere_cache:
            rx = int(math.ceil(rad / max(dx_a, 0.05))) + 1
            ry = int(math.ceil(rad / max(dy_a, 0.05))) + 1
            rz = int(math.ceil(rad / max(dz_a, 0.05))) + 1
            ox = np.arange(-rx, rx + 1)
            oy = np.arange(-ry, ry + 1)
            oz = np.arange(-rz, rz + 1)
            gx, gy, gz = np.meshgrid(ox, oy, oz, indexing="ij")
            df_grid = np.stack([gx / nx, gy / ny, gz / nz], axis=-1)
            cart_off = np.einsum("ij,...j->...i", orth_m, df_grid)
            rel_pts = np.argwhere(np.sum(cart_off * cart_off, axis=-1) <= rad * rad)
            sphere_cache[rad] = (rel_pts[:, 0] - rx, rel_pts[:, 1] - ry, rel_pts[:, 2] - rz)
        rel_x, rel_y, rel_z = sphere_cache[rad]
        f0 = np.array([float(a.x), float(a.y), float(a.z)], dtype=np.float64)
        for rot, trans in op_mats:
            fi = (rot @ f0 + trans) % 1.0
            cx = int(round(fi[0] * nx)) % nx
            cy = int(round(fi[1] * ny)) % ny
            cz = int(round(fi[2] * nz)) % nz
            mask[(cx + rel_x) % nx, (cy + rel_y) % ny, (cz + rel_z) % nz] = False
    return mask


def compute_anchored_vld_cf_maps(
    model: ResFile,
    refl_data: dict[str, Any],
    cell,
    op_mats,
    *,
    d_min_a: float | None = 0.88,
    max_dim: int = 128,
    cf_cycles: int = 14,
    dm_cycles: int = 8,
    top_pct: float = 4.0,
    beta_flip: float = 0.75,
) -> dict[str, Any]:
    """SIR2014-inspired Heavy-Subtracted Unknown-Subspace Charge Flipping + Solvent Flattening (VLD-CF)."""
    import numpy as np
    from crystalx_core.app.gwen_phasing import (
        _cell_orth_matrix,
        _choose_fft_grid_dims,
        _symmetrized_fourier_map,
        compute_sim_read_weights,
    )

    hkl_all, fo_all, d_all, cent_all, eps_all = (
        refl_data["hkl"], refl_data["f_obs"], refl_data["d"], refl_data["is_centric"], refl_data["epsilon"]
    )
    sel = (d_all >= d_min_a) if d_min_a is not None else np.ones(len(d_all), dtype=bool)
    if int(np.sum(sel)) < 30:
        sel = np.ones(len(d_all), dtype=bool)
    hkl, fo, d, cent, eps = hkl_all[sel], fo_all[sel], d_all[sel], cent_all[sel], eps_all[sel]

    cell_tuple = (cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
    orth_m = _cell_orth_matrix(cell_tuple)
    fc = compute_exact_fc_vectorized(model, hkl, d, cell_tuple, op_mats)
    fc_abs = np.abs(fc)
    phi_model = np.angle(fc)
    w0 = compute_sim_read_weights(fo, fc_abs, d, cent, eps)
    fo_sc, d_fac, fom0 = w0["fo_scaled"], w0["d_factor"], w0["fom"]

    eff_dmin = d_min_a if d_min_a is not None else max(0.75, float(np.min(d)))
    nx, ny, nz = _choose_fft_grid_dims(cell, d_min_a=eff_dmin, max_dim=max_dim)
    unk_mask = build_atom_exclusion_mask(model, (nx, ny, nz), orth_m, op_mats, heavy_r=1.30, light_r=0.72)
    if not np.any(unk_mask):
        unk_mask = np.ones((nx, ny, nz), dtype=bool)
    h_idx, k_idx, l_idx = hkl[:, 0] % nx, hkl[:, 1] % ny, hkl[:, 2] % nz

    raw_fofc = _symmetrized_fourier_map(hkl, w0["amp_fofc"] * np.exp(1j * phi_model), op_mats, (nx, ny, nz), cell.volume)
    u0 = raw_fofc[unk_mask]
    skew_init = float(np.mean(((u0 - float(np.mean(u0))) / max(float(np.std(u0)), 1e-12)) ** 3))

    cur_phi = phi_model.copy()
    cur_fom = fom0.copy()
    f_comb = fc.copy()
    total_cycles = max(1, cf_cycles + dm_cycles)
    fofc_accum = np.zeros((nx, ny, nz), dtype=np.float64)
    f2_accum = np.zeros((nx, ny, nz), dtype=np.float64)
    n_accum = 0

    for cyc in range(total_cycles):
        in_cf = cyc < cf_cycles
        amp_obs_use = fo_sc if in_cf else (cur_fom * fo_sc)
        sf_diff = amp_obs_use * np.exp(1j * cur_phi) - d_fac * fc
        rho_diff = _symmetrized_fourier_map(hkl, sf_diff, op_mats, (nx, ny, nz), cell.volume)
        unk_only = rho_diff[unk_mask]
        mu_u = float(np.mean(unk_only))
        sd_u = max(float(np.std(unk_only)), 1e-12)
        tau = max(float(np.percentile(unk_only, 100.0 - top_pct)), mu_u + 1.3 * sd_u)
        if in_cf:
            rho_mod = np.where(unk_mask, np.where(rho_diff > tau, rho_diff, -beta_flip * rho_diff), 0.0)
        else:
            rho_mod = np.where(unk_mask & (rho_diff > tau), rho_diff, 0.0)

        f_unk = (np.fft.ifftn(rho_mod) * float(cell.volume))[h_idx, k_idx, l_idx]
        rms_unk = float(np.sqrt(np.mean(np.abs(f_unk) ** 2))) + 1e-12
        target_rms = float(np.sqrt(np.mean(np.maximum(fo_sc - d_fac * fc_abs, 0.0) ** 2))) + 1e-12
        scale_u = min(2.0, (1.05 if in_cf else 0.90) * target_rms / rms_unk)
        f_comb = fc + scale_u * f_unk
        cur_phi = np.angle(f_comb)
        w_c = compute_sim_read_weights(fo, np.abs(f_comb), d, cent, eps)
        cur_fom = 0.4 * cur_fom + 0.6 * w_c["fom"]

        if cyc >= total_cycles - min(4, total_cycles):
            fofc_accum += _symmetrized_fourier_map(hkl, (cur_fom * fo_sc) * np.exp(1j * cur_phi) - d_fac * fc, op_mats, (nx, ny, nz), cell.volume)
            f2_accum += _symmetrized_fourier_map(hkl, (2.0 * cur_fom * fo_sc) * np.exp(1j * cur_phi) - d_fac * fc, op_mats, (nx, ny, nz), cell.volume)
            n_accum += 1

    fofc_grid = fofc_accum / max(n_accum, 1)
    f2_grid = f2_accum / max(n_accum, 1)
    unk_fofc = fofc_grid[unk_mask]
    mu_u, sd_u = float(np.mean(unk_fofc)), max(float(np.std(unk_fofc)), 1e-12)
    skew_final = float(np.mean(((unk_fofc - mu_u) / sd_u) ** 3))
    fofc_z = (fofc_grid - mu_u) / sd_u
    unk_f2 = f2_grid[unk_mask]
    f2_z = (f2_grid - float(np.mean(unk_f2))) / max(float(np.std(unk_f2)), 1e-12)
    cc_f = float(np.corrcoef(fo_sc, np.abs(f_comb))[0, 1]) if len(fo_sc) > 10 else 0.0
    return {
        "fofc_grid": fofc_grid,
        "fofc_z": fofc_z,
        "f2_z": f2_z,
        "unk_mask": unk_mask,
        "mean_fom_init": float(np.mean(fom0)),
        "mean_fom_final": float(np.mean(cur_fom)),
        "mean_sigma_a": float(w0["mean_sigma_a"]),
        "skew_init": skew_init,
        "skew_final": skew_final,
        "cc_f": cc_f,
        "grid_shape": (nx, ny, nz),
    }


def compute_shelxe_ef_maps(
    model: ResFile,
    refl_data: dict[str, Any],
    cell,
    op_mats,
    *,
    d_min_a: float | None = 0.85,
    max_dim: int = 128,
    cf_cycles: int = 28,
    dm_cycles: int = 10,
) -> dict[str, Any]:
    """SHELXE/SUPERFLIP-style E*F sharpened dual-space Charge Flipping + Solvent Flattening."""
    import numpy as np
    from crystalx_core.app.gwen_phasing import (
        _cell_orth_matrix,
        _choose_fft_grid_dims,
        _symmetrized_fourier_map,
        compute_sim_read_weights,
    )

    hkl_all, fo_all, d_all, cent_all, eps_all = (
        refl_data["hkl"], refl_data["f_obs"], refl_data["d"], refl_data["is_centric"], refl_data["epsilon"]
    )
    sel = (d_all >= d_min_a) if d_min_a is not None else np.ones(len(d_all), dtype=bool)
    if int(np.sum(sel)) < 30:
        sel = np.ones(len(d_all), dtype=bool)
    hkl, fo, d, cent, eps = hkl_all[sel], fo_all[sel], d_all[sel], cent_all[sel], eps_all[sel]

    ct = (cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
    om = _cell_orth_matrix(ct)
    fc = compute_exact_fc_vectorized(model, hkl, d, ct, op_mats)
    fc_abs, phi0 = np.abs(fc), np.angle(fc)
    w0 = compute_sim_read_weights(fo, fc_abs, d, cent, eps)
    fo_sc, fom0, dfac = w0["fo_scaled"], w0["fom"], w0["d_factor"]
    e_obs = compute_normalized_e(fo_sc, d, eps)
    ef_amp = np.sqrt(np.maximum(e_obs, 0.0) * np.maximum(fo_sc, 0.0))

    eff_dmin = d_min_a if d_min_a is not None else max(0.75, float(np.min(d)))
    nx, ny, nz = _choose_fft_grid_dims(cell, d_min_a=eff_dmin, max_dim=max_dim)
    unk_mask = build_atom_exclusion_mask(model, (nx, ny, nz), om, op_mats, heavy_r=1.30, light_r=0.72)
    if not np.any(unk_mask):
        unk_mask = np.ones((nx, ny, nz), dtype=bool)
    hi, ki, li = hkl[:, 0] % nx, hkl[:, 1] % ny, hkl[:, 2] % nz

    cur_phi = phi0.copy()
    anchor_w = np.where(fom0 > 0.70, 0.35 * fom0, 0.0)
    fofc_acc = np.zeros((nx, ny, nz), dtype=np.float64)
    f2_acc = np.zeros((nx, ny, nz), dtype=np.float64)
    n_acc = 0
    total = max(1, cf_cycles + dm_cycles)
    for cyc in range(total):
        in_cf = cyc < cf_cycles
        amp_use = ef_amp if in_cf else fo_sc
        rho = _symmetrized_fourier_map(hkl, amp_use * np.exp(1j * cur_phi), op_mats, (nx, ny, nz), cell.volume)
        u_vals = rho[unk_mask]
        delta = float(np.mean(u_vals)) + (1.15 if in_cf else 1.45) * float(np.std(u_vals))
        rho_m = np.where(rho > delta, rho, -0.85 * rho) if in_cf else np.where(rho > delta, rho, 0.0)
        f_new = (np.fft.ifftn(rho_m) * float(cell.volume))[hi, ki, li]
        phi_new = np.angle(f_new)
        if in_cf:
            cur_phi = np.angle((1.0 - anchor_w) * np.exp(1j * phi_new) + anchor_w * np.exp(1j * phi0))
        else:
            cur_phi = phi_new
        if cyc >= total - min(6, total):
            fofc_acc += _symmetrized_fourier_map(hkl, fo_sc * np.exp(1j * cur_phi) - dfac * fc, op_mats, (nx, ny, nz), cell.volume)
            f2_acc += _symmetrized_fourier_map(hkl, 2.0 * fo_sc * np.exp(1j * cur_phi) - dfac * fc, op_mats, (nx, ny, nz), cell.volume)
            n_acc += 1
    g_d = fofc_acc / max(n_acc, 1)
    g_2 = f2_acc / max(n_acc, 1)
    ud, u2 = g_d[unk_mask], g_2[unk_mask]
    fofc_z = (g_d - float(np.mean(ud))) / max(float(np.std(ud)), 1e-12)
    f2_z = (g_2 - float(np.mean(u2))) / max(float(np.std(u2)), 1e-12)
    return {"fofc_grid": g_d, "fofc_z": fofc_z, "f2_z": f2_z, "unk_mask": unk_mask, "grid_shape": (nx, ny, nz)}


def write_gwen_v2_ins(
    template_ins: Path,
    dest: Path,
    *,
    atoms: Sequence[tuple[str, str, tuple[float, float, float], float, float]],
    cycles: int = 8,
    use_cgls: bool = False,
    anis_labels: Sequence[str] = (),
    plan_peaks: int = 40,
    trailing_q_peaks: Sequence[Any] = (),
) -> Path:
    """Write a clean <=80-char SHELX .ins/.res file preserving exact cell & symmetry."""
    header = read_ins_header(template_ins)
    sfac_list: list[str] = []
    for _, el, _, _, _ in atoms:
        el_c = el.strip().capitalize()
        if el_c not in sfac_list:
            sfac_list.append(el_c)
    for el in header.sfac:
        el_c = el.strip().capitalize()
        if el_c not in sfac_list:
            sfac_list.append(el_c)
    sfac_idx = {el: i + 1 for i, el in enumerate(sfac_list)}
    counts = Counter(el.strip().capitalize() for _, el, _, _, _ in atoms)

    hdr_lines: list[str] = []
    for ll in logical_lines(template_ins):
        kw = ll.instruction
        if kw in {"TITL", "CELL", "ZERR", "LATT", "SYMM", "DISP", "OMIT", "SHEL", "MERG"}:
            # Compact whitespace so vendor CELL lines never exceed SHELXL's 80-char limit!
            compact = " ".join(ll.text.split())
            if len(compact) > 78 and kw == "TITL":
                compact = compact[:78]
            hdr_lines.append(compact)

    out = list(hdr_lines)
    out.append("SFAC " + " ".join(sfac_list))
    out.append("UNIT " + " ".join(str(max(1, counts.get(e, 1))) for e in sfac_list))
    out.append(f"CGLS {cycles}" if use_cgls else f"L.S. {cycles}")
    out.append("FMAP 2")
    out.append(f"PLAN {plan_peaks}")
    out.append("FVAR 1.00000")
    if anis_labels:
        chunk: list[str] = []
        for lbl in anis_labels:
            if sum(len(x) + 1 for x in chunk) + len(lbl) > 62:
                out.append("ANIS " + " ".join(chunk))
                chunk = [lbl]
            else:
                chunk.append(lbl)
        if chunk:
            out.append("ANIS " + " ".join(chunk))
    for lbl, el, (x, y, z), occ, u_iso in atoms:
        idx = sfac_idx[el.strip().capitalize()]
        out.append(f"{lbl:<6s} {idx:2d} {x:10.6f} {y:10.6f} {z:10.6f} {occ:10.5f} {u_iso:9.5f}")
    out.append("HKLF 4")
    out.append("END")
    for qi, q in enumerate(trailing_q_peaks[:30], 1):
        out.append(
            f"Q{qi:<5d}  1 {q.frac[0]:9.5f} {q.frac[1]:9.5f} {q.frac[2]:9.5f} 11.00000  0.0500 {q.height_e_a3:6.2f}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest


def _special_position_sof(frac, op_mats, orth_m, *, tol_a: float = 0.35) -> float:
    """Compute exact SHELX site-occupancy factor (10 + 1/multiplicity) for special positions.

    Returns 11.0 for general positions (mult=1), 10.5 for mult=2 (inversion center / 2-fold),
    10.33333 for mult=3, 10.25 for mult=4, etc., preventing double-counting in SHELXL.
    """
    import numpy as np

    if not op_mats:
        return 11.0
    f = np.asarray(frac, dtype=np.float64) % 1.0
    rs, ts = _sym_op_arrays(op_mats)
    imgs = (np.einsum("kij,j->ki", rs, f) + ts) % 1.0
    df = imgs - f[None, :]
    df -= np.round(df)
    dists = np.linalg.norm(df @ orth_m.T, axis=1)
    mult = max(1, int(np.sum(dists <= tol_a)))
    return round(10.0 + (1.0 / float(mult)), 5)


def _is_aniso_npd(atom, *, min_eig_tol: float = 0.0005) -> bool:
    """Return True if a SHELX anisotropic atom (U11, U22, U33, U23, U13, U12) is non-positive-definite."""
    import numpy as np

    if len(atom.u_values) != 6:
        return False
    u11, u22, u33, u23, u13, u12 = (float(v) for v in atom.u_values)
    mat = np.array(
        [[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(mat)):
        return True
    eigs = np.linalg.eigvalsh(mat)
    return bool(float(eigs[0]) <= min_eig_tol or float(eigs[2]) <= 0.0)


def _atom_u_eq(atom) -> float:
    if len(atom.u_values) == 6:
        return sum(float(v) for v in atom.u_values[:3]) / 3.0
    return float(atom.u_values[0]) if atom.u_values else 0.05


def run_shelxd_heavy_nuclei(
    ins_path: Path,
    hkl_path: Path,
    work_dir: Path,
    shelxd_adapter,
    *,
    heavy_elements: Sequence[str],
    n_find: int,
    timeout_s: float,
    cancel: CancelToken,
    op_mats=None,
    orth_m=None,
) -> list[tuple[str, tuple[float, float, float], float, float]] | None:
    """Run clean multi-threaded SHELXD PATS heavy-atom substructure discovery (zero invalid L.S. cards)."""
    sub_dir = work_dir / "shelxd_nuclei"
    sub_dir.mkdir(parents=True, exist_ok=True)
    header = read_ins_header(ins_path)
    if header.cell is None:
        return None
    wl = float(header.wavelength_a or 0.71073)
    cell_line = (
        f"CELL {wl:.5f} {header.cell.a:.4f} {header.cell.b:.4f} {header.cell.c:.4f} "
        f"{header.cell.alpha:.3f} {header.cell.beta:.3f} {header.cell.gamma:.3f}"
    )
    est_find = max(4, min(48, int(n_find)))
    heavy_list = [e.strip().capitalize() for e in heavy_elements] or ["Fe"]
    lines = [
        "TITL gwen2_shelxd_sub",
        cell_line,
        "ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01",
        f"LATT {header.latt if header.latt is not None else -1}",
        *(f"SYMM {s}" for s in header.symm),
        "SFAC " + " ".join(heavy_list),
        "UNIT " + " ".join(str(est_find) for _ in heavy_list),
        f"FIND {est_find}",
        "MIND -2.1 0.1",
        "NTRY 80",
        "PATS",
        "HKLF 4",
        "END",
    ]
    (sub_dir / "sub.ins").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy2(hkl_path, sub_dir / "sub.hkl")
    plan = shelxd_adapter.build_plan(
        args=("sub",),
        cwd=sub_dir,
        timeout_s=min(90.0, timeout_s),
        declared_inputs=("sub.ins", "sub.hkl"),
        expected_outputs=("sub.res",),
        label="gwen2-shelxd",
    )
    outcome, _ = shelxd_adapter.invoke(plan, log_dir=sub_dir, cancel=cancel)
    res_p = sub_dir / "sub.res"
    if not outcome.succeeded or not res_p.is_file():
        return None
    try:
        parsed = read_res(res_p)
    except Exception:
        return None
    if not parsed.atoms:
        return None
    max_occ = max(float(a.occupancy) for a in parsed.atoms)
    heaviest = heavy_list[0]
    nuclei = []
    max_keep = max(est_find + 8, 36)
    for a in parsed.atoms:
        if float(a.occupancy) >= 0.13 * max_occ:
            frac = (float(a.x) % 1.0, float(a.y) % 1.0, float(a.z) % 1.0)
            sof = _special_position_sof(frac, op_mats, orth_m) if (op_mats is not None and orth_m is not None) else 11.0
            nuclei.append((heaviest, frac, sof, float(a.occupancy)))
        if len(nuclei) >= max_keep:
            break
    return nuclei if nuclei else None


def stage_a_heteronuclear_lock(
    *,
    ins_path: Path,
    hkl_path: Path,
    work_dir: Path,
    nuclei_raw: Sequence[tuple[str, tuple[float, float, float], float, float]],
    heavy_elements: Sequence[str],
    shelxl_adapter,
    bijvoet: dict[str, Any],
    cell,
    op_mats,
    orth_m,
    wavelength: float,
    is_centrosymmetric: bool,
    anisotropic_nuclei: bool,
    n_reflections: int,
    cycles: int,
    timeout_s: float,
    cancel: CancelToken,
) -> tuple[Path, ResFile, float | None, float | None, dict[str, Any]]:
    """Stage A (Audited v2.5): Lock heteronuclear heavy core via:
      A1. Uniform refinement with exact special-position site occupancies
      A2. High-U noise prune (never pruning negative/collapsed-U real metals)
      A3. Symmetry-aware bonded vs isolated pre-typing filter
      A4. 4-hypothesis heteronuclear typing duel (topo_hub_lighter, topo_hub_heavier,
          u_gap_split, uniform_heaviest) judged jointly by R1 + |CC_anom| (+ optional 3rd heavy)
      A4b. Tight post-typing isolated-ghost pruning (removes disordered solvent halos)
      A4c. Iterative heavy-core completion from standout residual Q-peaks (strict R1 + U check)
      A5. Exact Bijvoet complex-Fc absolute hand lock
      A6/A6b. Anisotropic heavy-core polish with NPD eigenvalue guard & post-ANIS outlier audit
    """
    import numpy as np
    from crystalx_core.app.gwen_phasing import _min_sym_distance

    stage_dir = work_dir / "shell-00-nuclei"
    stage_dir.mkdir(parents=True, exist_ok=True)
    heavy_list = [e.strip().capitalize() for e in heavy_elements] or ["Fe"]
    heaviest_el = heavy_list[0]
    metals_h = [e for e in heavy_list if e in METALS]
    nonmetals_h = [e for e in heavy_list if e not in METALS]
    use_anom = (not is_centrosymmetric) and int(bijvoet.get("count", 0)) >= 200

    # Step A1: Refine all candidate heavy sites uniformly as heaviest element with exact special-pos SOF
    init_atoms = []
    for i, (_el, frac, occ, _sc) in enumerate(nuclei_raw, 1):
        exact_sof = _special_position_sof(frac, op_mats, orth_m)
        use_occ = exact_sof if abs(float(occ) - 11.0) < 0.01 else float(occ)
        init_atoms.append((f"H{i}", heaviest_el, frac, use_occ, 0.035))
    s0_ins = write_gwen_v2_ins(ins_path, stage_dir / "stageA_iso.ins", atoms=init_atoms, cycles=cycles)
    ref_iso = refine_file(
        model_path=s0_ins,
        hkl_path=hkl_path,
        directory=stage_dir / "shelxl",
        adapter=shelxl_adapter,
        cycles=cycles,
        isotropic=True,
        fourier_map=2,
        cancel=cancel,
        timeout_s=timeout_s,
    )
    m_iso = read_res(ref_iso.model_path)
    cur_path = ref_iso.model_path
    cur_r1, cur_wr2 = ref_iso.r1, ref_iso.wr2

    # Step A2: Prune obvious high-U noise/light sites when >1 site exists (U >= 0.36 as heaviest element).
    # NEVER prune negative/collapsed-U sites (u <= 0.001): collapsed U means a site is MORE
    # electron-dense than the average (e.g. the real metal M when mixed with lighter P/S/Cl)!
    if len(m_iso.atoms) > 1:
        surv = [
            a for a in m_iso.atoms
            if a.u_values and float(a.u_values[0]) < 0.36
        ]
        if surv and len(surv) < len(m_iso.atoms):
            surv_t = [(a.label, heaviest_el, (a.x, a.y, a.z), a.occupancy_code, max(0.01, float(a.u_values[0]))) for a in surv]
            s1_ins = write_gwen_v2_ins(ins_path, stage_dir / "stageA_clean.ins", atoms=surv_t, cycles=cycles)
            ref_c = refine_file(
                model_path=s1_ins,
                hkl_path=hkl_path,
                directory=stage_dir / "shelxl_clean",
                adapter=shelxl_adapter,
                cycles=cycles,
                isotropic=True,
                fourier_map=2,
                cancel=cancel,
                timeout_s=timeout_s,
            )
            m_clean = read_res(ref_c.model_path)
            cur_path, cur_r1, cur_wr2 = ref_c.model_path, ref_c.r1, ref_c.wr2
        else:
            m_clean = m_iso
    else:
        m_clean = m_iso

    def _heavy_nbr_map(model_obj: ResFile) -> dict[str, list[tuple[str, float]]]:
        pos = {a.label: (float(a.x), float(a.y), float(a.z)) for a in model_obj.atoms}
        return {
            a.label: [
                (b.label, _min_sym_distance(pos[a.label], pos[b.label], op_mats, orth_m))
                for b in model_obj.atoms
                if b.label != a.label and 2.00 <= _min_sym_distance(pos[a.label], pos[b.label], op_mats, orth_m) <= 3.25
            ]
            for a in model_obj.atoms
        }

    # Step A3: Defer isolated high-U stray sites (e.g., stray solvent Cl in an I+Zn cell)
    u_clean = {a.label: _atom_u_eq(a) for a in m_clean.atoms}
    pos_clean = {a.label: (float(a.x), float(a.y), float(a.z)) for a in m_clean.atoms}
    nbr_map = _heavy_nbr_map(m_clean)
    bonded_us = [u_clean[a.label] for a in m_clean.atoms if len(nbr_map[a.label]) >= 1]
    med_bonded_u = float(np.median([max(u, 0.01) for u in bonded_us])) if bonded_us else float(np.median([max(u, 0.01) for u in u_clean.values()] or [0.05]))
    iso_u_cutoff = max(0.26, 1.90 * max(med_bonded_u, 0.02)) if len(bonded_us) >= 2 else 0.36
    core_atoms = [
        a for a in m_clean.atoms
        if len(nbr_map[a.label]) >= 1 or u_clean[a.label] <= iso_u_cutoff
    ]
    if not core_atoms:
        core_atoms = list(m_clean.atoms)
    isolated_pruned = len(m_clean.atoms) - len(core_atoms)

    # Step A4: Multi-hypothesis heteronuclear typing duel (4 physically distinct hypotheses + CC_anom!)
    best_m = m_clean
    best_hand = 1
    cc_anom_final = 0.0
    hand_inverted = False
    duel_winner = "single_heavy"
    need_hetero = len(heavy_list) >= 2 and len(core_atoms) >= 2 and (
        (bool(metals_h) and bool(nonmetals_h))
        or (ATOMIC_NUMBERS[heavy_list[0]] - ATOMIC_NUMBERS[heavy_list[1]] >= 8)
    )

    if need_hetero:
        top_el, sec_el = heavy_list[0], heavy_list[1]
        u_med_all = float(np.median([max(u_clean[a.label], 0.005) for a in core_atoms]))
        core_set = {c.label for c in core_atoms}

        def _tuples_from_flags(is_lighter_map: dict[str, bool]):
            typed, cnt = [], Counter()
            for a in core_atoms:
                chosen = sec_el if is_lighter_map[a.label] else top_el
                cnt[chosen] += 1
                u_init = max(0.015, min(0.06, max(u_clean[a.label], 0.02) * 0.6))
                typed.append((f"{chosen}{cnt[chosen]}", chosen, pos_clean[a.label], a.occupancy_code, u_init))
            return typed

        # Hypothesis 1: hub is lighter (e.g. ZnI2, CuI, FeBr2)
        flags_hub_light: dict[str, bool] = {}
        # Hypothesis 2: hub is heavier (e.g. CdCl2, MnCl4, CoP2, PtCl4)
        flags_hub_heavy: dict[str, bool] = {}
        for a in core_atoms:
            u = u_clean[a.label]
            nbrs = [nl for nl, _ in nbr_map[a.label] if nl in core_set]
            nbr_us = [max(u_clean[nl], 0.005) for nl in nbrs]
            if nbr_us:
                local_ratio = max(u, 0.001) / max(float(np.median(nbr_us)), 0.005)
                flags_hub_light[a.label] = (local_ratio >= 1.15) or (len(nbrs) >= 2 and local_ratio >= 0.95)
                flags_hub_heavy[a.label] = (local_ratio >= 1.15) and not (len(nbrs) >= 2 and local_ratio <= 1.25)
            else:
                # Isolated sites: ALWAYS judge by scattering power U vs median (never blindly inverted!)
                is_lt_iso = u > 1.30 * max(u_med_all, 0.015)
                flags_hub_light[a.label] = is_lt_iso
                flags_hub_heavy[a.label] = is_lt_iso

        # Hypothesis 3: pure scattering-power bimodal U-gap split (handles disconnected heteronuclear cores!)
        sorted_core = sorted(core_atoms, key=lambda a: u_clean[a.label])
        best_gap_ratio, split_idx = 0.0, 0
        for idx_s in range(1, len(sorted_core)):
            u_lo = max(u_clean[sorted_core[idx_s - 1].label], 0.005)
            u_hi = max(u_clean[sorted_core[idx_s].label], 0.005)
            ratio = u_hi / u_lo
            if ratio > best_gap_ratio:
                best_gap_ratio = ratio
                split_idx = idx_s
        flags_u_gap = {a.label: False for a in core_atoms}
        if best_gap_ratio >= 1.25 and 0 < split_idx < len(sorted_core):
            for a in sorted_core[split_idx:]:
                flags_u_gap[a.label] = True

        # Deduplicate distinct element assignments before running SHELXL
        raw_hyps = [
            ("topo_hub_lighter", _tuples_from_flags(flags_hub_light)),
            ("topo_hub_heavier", _tuples_from_flags(flags_hub_heavy)),
            ("u_gap_split", _tuples_from_flags(flags_u_gap)),
            ("topo_swapped", _tuples_from_flags({k: (not v) for k, v in flags_hub_light.items()})),
        ]
        cand_list: list[tuple[str, list]] = []
        seen_sigs: set[tuple[str, ...]] = set()
        for tag, cand_t in raw_hyps:
            if len({t[1] for t in cand_t}) < 2:
                continue
            sig = tuple(t[1] for t in cand_t)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            cand_list.append((tag, cand_t))
        if len(core_atoms) < len(m_clean.atoms):
            unif_t = [
                (f"{heaviest_el}{i}", heaviest_el, pos_clean[a.label], a.occupancy_code, max(0.015, min(0.08, max(u_clean[a.label], 0.015))))
                for i, a in enumerate(core_atoms, 1)
            ]
            cand_list.append(("uniform_heaviest", unif_t))

        base_cc = 0.0
        if use_anom and len(core_atoms) == len(m_clean.atoms):
            cp0, _, _ = compute_exact_anomalous_cc(m_clean, bijvoet, cell, op_mats, wavelength)
            base_cc = abs(cp0)
        best_eff_score = (
            (cur_r1 - 0.12 * base_cc)
            if (len(core_atoms) == len(m_clean.atoms) and cur_r1 is not None)
            else 9.9
        )
        for tag, cand_t in cand_list:
            try:
                c_ins = write_gwen_v2_ins(ins_path, stage_dir / f"stageA_{tag}.ins", atoms=cand_t, cycles=cycles)
                c_ref = refine_file(
                    model_path=c_ins,
                    hkl_path=hkl_path,
                    directory=stage_dir / f"shelxl_{tag}",
                    adapter=shelxl_adapter,
                    cycles=cycles,
                    isotropic=True,
                    fourier_map=2,
                    cancel=cancel,
                    timeout_s=timeout_s,
                )
                c_m = read_res(c_ref.model_path)
                if c_ref.r1 is None:
                    continue
                c_cc = 0.0
                if use_anom:
                    cp_c, _, _ = compute_exact_anomalous_cc(c_m, bijvoet, cell, op_mats, wavelength)
                    c_cc = abs(cp_c)
                eff_sc = c_ref.r1 - 0.12 * c_cc
                if eff_sc + 0.002 < best_eff_score:
                    best_eff_score = eff_sc
                    best_m = c_m
                    cur_path, cur_r1, cur_wr2 = c_ref.model_path, c_ref.r1, c_ref.wr2
                    duel_winner = tag
            except Exception:
                continue

        # Optional 3rd heavy element pass (e.g. I + Zn + Cl or Au + Ag + S)
        if len(heavy_list) >= 3 and cur_r1 is not None:
            ter_el = heavy_list[2]
            if ATOMIC_NUMBERS[sec_el] - ATOMIC_NUMBERS[ter_el] >= 8:
                sec_us = [_atom_u_eq(a) for a in best_m.atoms if best_m.element_of(a).strip().capitalize() == sec_el]
                if len(sec_us) >= 2:
                    med_sec = float(np.median([max(u, 0.01) for u in sec_us]))
                    demote_3 = {
                        a.label
                        for a in best_m.atoms
                        if best_m.element_of(a).strip().capitalize() == sec_el
                        and 1.85 * max(med_sec, 0.015) < _atom_u_eq(a) < 0.36
                    }
                    if demote_3 and len(demote_3) < len(sec_us):
                        t3, cnt3 = [], Counter()
                        for a in best_m.atoms:
                            el3 = ter_el if a.label in demote_3 else best_m.element_of(a).strip().capitalize()
                            cnt3[el3] += 1
                            t3.append((f"{el3}{cnt3[el3]}", el3, (float(a.x), float(a.y), float(a.z)), float(a.occupancy_code), max(0.015, min(0.08, _atom_u_eq(a) * 0.6))))
                        try:
                            c3_ins = write_gwen_v2_ins(ins_path, stage_dir / "stageA_ternary.ins", atoms=t3, cycles=cycles)
                            c3_ref = refine_file(
                                model_path=c3_ins,
                                hkl_path=hkl_path,
                                directory=stage_dir / "shelxl_ternary",
                                adapter=shelxl_adapter,
                                cycles=cycles,
                                isotropic=True,
                                fourier_map=2,
                                cancel=cancel,
                                timeout_s=timeout_s,
                            )
                            if c3_ref.r1 is not None and c3_ref.r1 + 0.003 < cur_r1:
                                best_m = read_res(c3_ref.model_path)
                                cur_path, cur_r1, cur_wr2 = c3_ref.model_path, c3_ref.r1, c3_ref.wr2
                                duel_winner = f"{duel_winner}+ternary_{ter_el}"
                        except Exception:
                            pass
    elif len(core_atoms) < len(m_clean.atoms):
        unif_t = [
            (f"{heaviest_el}{i}", heaviest_el, pos_clean[a.label], a.occupancy_code, max(0.015, min(0.08, max(u_clean[a.label], 0.015))))
            for i, a in enumerate(core_atoms, 1)
        ]
        c_ins = write_gwen_v2_ins(ins_path, stage_dir / "stageA_core.ins", atoms=unif_t, cycles=cycles)
        c_ref = refine_file(
            model_path=c_ins,
            hkl_path=hkl_path,
            directory=stage_dir / "shelxl_core",
            adapter=shelxl_adapter,
            cycles=cycles,
            isotropic=True,
            fourier_map=2,
            cancel=cancel,
            timeout_s=timeout_s,
        )
        best_m = read_res(c_ref.model_path)
        cur_path, cur_r1, cur_wr2 = c_ref.model_path, c_ref.r1, c_ref.wr2

    # Step A4b: Post-typing isolated-ghost & exploded-site pruning (eliminates disordered solvent halos
    # like isolated Cl impersonating Zn at U = 0.35-0.58 while preserving real bonded heavy atoms!)
    if len(best_m.atoms) > 1:
        nb_b = _heavy_nbr_map(best_m)
        u_b = {a.label: _atom_u_eq(a) for a in best_m.atoms}
        bonded_u_b = [max(u_b[a.label], 0.01) for a in best_m.atoms if len(nb_b[a.label]) >= 1]
        u_med_b = float(np.median(bonded_u_b)) if len(bonded_u_b) >= 2 else float(np.median([max(u, 0.01) for u in u_b.values()]))
        u_cut_bonded = max(0.34, 3.2 * max(u_med_b, 0.02))
        u_cut_iso = max(0.24, 1.95 * max(u_med_b, 0.02)) if len(bonded_u_b) >= 2 else u_cut_bonded
        kept_b = [
            a for a in best_m.atoms
            if u_b[a.label] <= (u_cut_bonded if len(nb_b[a.label]) >= 1 else u_cut_iso)
        ]
        if kept_b and len(kept_b) < len(best_m.atoms):
            isolated_pruned += len(best_m.atoms) - len(kept_b)
            cnt_p: Counter[str] = Counter()
            t_p = []
            for a in kept_b:
                el_p = best_m.element_of(a).strip().capitalize()
                cnt_p[el_p] += 1
                t_p.append((f"{el_p}{cnt_p[el_p]}", el_p, (float(a.x), float(a.y), float(a.z)), float(a.occupancy_code), max(0.01, min(0.22, u_b[a.label]))))
            try:
                p_ins = write_gwen_v2_ins(ins_path, stage_dir / "stageA_pruned.ins", atoms=t_p, cycles=cycles)
                p_ref = refine_file(
                    model_path=p_ins,
                    hkl_path=hkl_path,
                    directory=stage_dir / "shelxl_pruned",
                    adapter=shelxl_adapter,
                    cycles=cycles,
                    isotropic=True,
                    fourier_map=2,
                    cancel=cancel,
                    timeout_s=timeout_s,
                )
                if p_ref.r1 is not None and (cur_r1 is None or p_ref.r1 <= cur_r1 + 0.012):
                    best_m = read_res(p_ref.model_path)
                    cur_path, cur_r1, cur_wr2 = p_ref.model_path, p_ref.r1, p_ref.wr2
            except Exception:
                pass

    # Step A4c: Iterative Heavy-Core Completion from Standout Residual Q-Peaks (up to 2 rounds).
    # Recovers any missing peripheral heavy atom (e.g. 12th I at 2.4-2.8 A from Zn6) while strictly
    # rejecting light atoms via both R1 improvement (>= 0.004) AND heavy-consistent refined U_iso!
    completed_from_qpeaks = 0
    if cur_r1 is not None:
        sec_el_try = heavy_list[1] if len(heavy_list) >= 2 else heaviest_el
        try_els = [heaviest_el, sec_el_try] if sec_el_try != heaviest_el else [heaviest_el]
        for q_round in range(1, 3):
            if not best_m.q_peaks:
                break
            q_heights = [float(q.height) for q in best_m.q_peaks]
            q_bg = float(np.median(q_heights[3:10])) if len(q_heights) >= 6 else (q_heights[-1] if q_heights else 2.0)
            ex_pos = [(float(a.x), float(a.y), float(a.z)) for a in best_m.atoms]
            med_u_cur = float(np.median([max(_atom_u_eq(a), 0.01) for a in best_m.atoms])) if best_m.atoms else 0.05

            standout_q = None
            for q in best_m.q_peaks[:8]:
                qf = (float(q.x) % 1.0, float(q.y) % 1.0, float(q.z) % 1.0)
                d_min = min((_min_sym_distance(qf, ep, op_mats, orth_m) for ep in ex_pos), default=99.0)
                if d_min < 2.00:
                    continue
                is_bonded_heavy_cand = (2.10 <= d_min <= 3.25) and float(q.height) >= max(2.6, 1.50 * q_bg)
                is_standout_heavy_cand = float(q.height) >= max(5.0, 2.0 * q_bg)
                if is_bonded_heavy_cand or is_standout_heavy_cand:
                    standout_q = (qf, float(q.height), d_min)
                    break
            if standout_q is None:
                break

            qf, _qh, _qd = standout_q
            sof_q = _special_position_sof(qf, op_mats, orth_m)
            base_tuples = [
                (a.label, best_m.element_of(a).strip().capitalize(), (float(a.x), float(a.y), float(a.z)), float(a.occupancy_code), max(0.01, min(0.25, _atom_u_eq(a))))
                for a in best_m.atoms
            ]
            used_l = {t[0].casefold() for t in base_tuples}
            best_q_cand = None
            for el_try in try_els:
                lbl_q = f"{el_try}Q{q_round}"
                while lbl_q.casefold() in used_l:
                    lbl_q += "x"
                trial_t = base_tuples + [(lbl_q, el_try, qf, sof_q, max(0.02, min(0.12, med_u_cur)))]
                try:
                    q_ins = write_gwen_v2_ins(ins_path, stage_dir / f"stageA_qcomp_{q_round}_{el_try}.ins", atoms=trial_t, cycles=cycles)
                    q_ref = refine_file(
                        model_path=q_ins,
                        hkl_path=hkl_path,
                        directory=stage_dir / f"shelxl_qcomp_{q_round}_{el_try}",
                        adapter=shelxl_adapter,
                        cycles=cycles,
                        isotropic=True,
                        fourier_map=2,
                        cancel=cancel,
                        timeout_s=timeout_s,
                    )
                    if q_ref.r1 is None or (cur_r1 - q_ref.r1) < 0.004:
                        continue
                    q_m = read_res(q_ref.model_path)
                    added_atom = next((a for a in q_m.atoms if a.label.casefold() == lbl_q.casefold()), None)
                    if added_atom is None:
                        continue
                    u_new = _atom_u_eq(added_atom)
                    # Physical heavy-scattering gate: light atoms refined as heavy explode in U!
                    if u_new > max(0.32, 2.25 * max(med_u_cur, 0.02)):
                        continue
                    if best_q_cand is None or q_ref.r1 < best_q_cand[0]:
                        best_q_cand = (q_ref.r1, q_ref.wr2, q_ref.model_path, q_m)
                except Exception:
                    continue
            if best_q_cand is None:
                break
            cur_r1, cur_wr2, cur_path, best_m = best_q_cand
            completed_from_qpeaks += 1

    r1_iso_before_anis = cur_r1

    # Step A5: Exact Bijvoet Complex-Fc Absolute Hand Lock (non-centrosymmetric with Friedel pairs)
    if use_anom:
        cc_p, _cc_n, h_sign = compute_exact_anomalous_cc(best_m, bijvoet, cell, op_mats, wavelength)
        cc_anom_final = abs(cc_p)
        if h_sign < 0 and cc_p < -0.02:
            best_hand = -1
            hand_inverted = True

    def _clean_locked_tuples(model_obj: ResFile, invert: bool = False):
        el_cnt: Counter[str] = Counter()
        out_t = []
        for a in model_obj.atoms:
            el_c = model_obj.element_of(a).strip().capitalize()
            el_cnt[el_c] += 1
            lbl_c = f"{el_c}{el_cnt[el_c]}"
            fr = (
                ((-float(a.x)) % 1.0, (-float(a.y)) % 1.0, (-float(a.z)) % 1.0)
                if invert
                else (float(a.x), float(a.y), float(a.z))
            )
            out_t.append((lbl_c, el_c, fr, float(a.occupancy_code), max(0.01, min(0.22, _atom_u_eq(a)))))
        return out_t

    locked_tuples = _clean_locked_tuples(best_m, invert=hand_inverted)
    heavy_labels = [t[0] for t in locked_tuples]

    # Step A6 + A6b: Anisotropic Heavy-Core Polish + NPD Eigenvalue Guard + Post-ANIS Ghost Audit
    can_anis = anisotropic_nuclei and n_reflections >= max(60, 10 * 9 * len(locked_tuples))
    anis_accepted = False
    anis_locked_labels: list[str] = []
    npd_count = 0
    labels_changed = any(a.label != t[0] for a, t in zip(best_m.atoms, locked_tuples))

    if can_anis:
        anis_ins = write_gwen_v2_ins(
            ins_path,
            stage_dir / "model_anis.ins",
            atoms=locked_tuples,
            cycles=cycles,
            anis_labels=heavy_labels,
        )
        try:
            ref_a = refine_file(
                model_path=anis_ins,
                hkl_path=hkl_path,
                directory=stage_dir / "shelxl_anis",
                adapter=shelxl_adapter,
                cycles=cycles,
                isotropic=False,
                fourier_map=2,
                cancel=cancel,
                timeout_s=timeout_s,
            )
            if ref_a.r1 is not None and (cur_r1 is None or ref_a.r1 <= cur_r1 + 0.015 or hand_inverted):
                m_a = read_res(ref_a.model_path)
                npd_atoms = [a.label for a in m_a.atoms if _is_aniso_npd(a)]
                npd_count = len(npd_atoms)

                # Check post-ANIS isolated U_eq blowups (when >=2 bonded heavy atoms exist)
                nb_a = _heavy_nbr_map(m_a)
                u_a = {a.label: _atom_u_eq(a) for a in m_a.atoms}
                bonded_ua = [max(u_a[a.label], 0.01) for a in m_a.atoms if len(nb_a[a.label]) >= 1]
                med_ua = float(np.median(bonded_ua)) if len(bonded_ua) >= 2 else 0.0
                iso_blowups = (
                    {a.label for a in m_a.atoms if len(nb_a[a.label]) == 0 and u_a[a.label] > max(0.35, 2.4 * max(med_ua, 0.02))}
                    if len(bonded_ua) >= 2
                    else set()
                )

                if npd_count == 0 and not iso_blowups:
                    cur_path, cur_r1, cur_wr2 = ref_a.model_path, ref_a.r1, ref_a.wr2
                    best_m = m_a
                    anis_accepted = True
                    anis_locked_labels = [a.label for a in best_m.atoms]
                elif len(m_a.atoms) - len(iso_blowups) > len(npd_atoms) and (len(m_a.atoms) - len(iso_blowups)) >= 1:
                    # Drop any post-ANIS isolated ghost and keep only healthy non-NPD atoms ANIS!
                    isolated_pruned += len(iso_blowups)
                    surv_a = [a for a in m_a.atoms if a.label not in iso_blowups]
                    npd_set = set(npd_atoms)
                    cnt_s: Counter[str] = Counter()
                    t_s, anis_s = [], []
                    for a in surv_a:
                        el_s = m_a.element_of(a).strip().capitalize()
                        cnt_s[el_s] += 1
                        lbl_s = f"{el_s}{cnt_s[el_s]}"
                        t_s.append((lbl_s, el_s, (float(a.x), float(a.y), float(a.z)), float(a.occupancy_code), max(0.01, min(0.22, u_a[a.label]))))
                        if a.label not in npd_set:
                            anis_s.append(lbl_s)
                    fix_ins = write_gwen_v2_ins(
                        ins_path,
                        stage_dir / "model_anis_clean.ins",
                        atoms=t_s,
                        cycles=cycles,
                        anis_labels=anis_s,
                    )
                    ref_f = refine_file(
                        model_path=fix_ins,
                        hkl_path=hkl_path,
                        directory=stage_dir / "shelxl_anis_clean",
                        adapter=shelxl_adapter,
                        cycles=cycles,
                        isotropic=not bool(anis_s),
                        fourier_map=2,
                        cancel=cancel,
                        timeout_s=timeout_s,
                    )
                    if ref_f.r1 is not None and (cur_r1 is None or ref_f.r1 <= cur_r1 + 0.015 or hand_inverted):
                        cur_path, cur_r1, cur_wr2 = ref_f.model_path, ref_f.r1, ref_f.wr2
                        best_m = read_res(cur_path)
                        anis_accepted = bool(anis_s)
                        anis_locked_labels = list(anis_s)
                        npd_count = sum(1 for a in best_m.atoms if _is_aniso_npd(a))
        except Exception:
            anis_accepted = False

    if (not anis_accepted) and (hand_inverted or labels_changed):
        iso_clean = write_gwen_v2_ins(ins_path, stage_dir / "model_locked_iso.ins", atoms=locked_tuples, cycles=cycles)
        try:
            ref_i = refine_file(
                model_path=iso_clean,
                hkl_path=hkl_path,
                directory=stage_dir / "shelxl_locked_iso",
                adapter=shelxl_adapter,
                cycles=cycles,
                isotropic=True,
                fourier_map=2,
                cancel=cancel,
                timeout_s=timeout_s,
            )
            if ref_i.r1 is not None:
                cur_path, cur_r1, cur_wr2 = ref_i.model_path, ref_i.r1, ref_i.wr2
                best_m = read_res(cur_path)
        except Exception:
            pass

    # Re-verify final CC_anom after hand lock
    heavy_labels = [a.label for a in best_m.atoms]
    if use_anom:
        cc_post, _, _ = compute_exact_anomalous_cc(best_m, bijvoet, cell, op_mats, wavelength)
        cc_anom_final = cc_post

    u_eqs = [_atom_u_eq(a) for a in best_m.atoms]
    el_counts = dict(Counter(best_m.element_of(a).strip().capitalize() for a in best_m.atoms))
    conv_report = {
        "heavy_core_converged": bool(best_m.atoms) and (cur_r1 is None or cur_r1 < 0.55) and npd_count == 0,
        "n_heavy_core": len(best_m.atoms),
        "element_counts": el_counts,
        "typing_duel_winner": duel_winner,
        "r1_iso_before_anis": r1_iso_before_anis,
        "r1_heavy_locked": cur_r1,
        "wr2_heavy_locked": cur_wr2,
        "anisotropic_locked": anis_accepted,
        "anisotropic_labels": anis_locked_labels if anis_accepted else [],
        "npd_count": npd_count,
        "completed_from_qpeaks": completed_from_qpeaks,
        "isolated_pruned": isolated_pruned,
        "bijvoet_pairs": int(bijvoet.get("count", 0)),
        "cc_anom": round(float(cc_anom_final), 4),
        "hand_inverted": hand_inverted,
        "heavy_u_eq_median": round(float(np.median(u_eqs)), 4) if u_eqs else None,
        "heavy_u_eq_max": round(float(max(u_eqs)), 4) if u_eqs else None,
        "heavy_labels": heavy_labels,
    }
    return cur_path, best_m, cur_r1, cur_wr2, conv_report


def compute_read_weighted_maps(
    model: ResFile,
    refl_data: dict[str, Any],
    cell,
    op_mats,
    *,
    d_min_a: float | None = None,
    max_dim: int = 128,
) -> dict[str, Any]:
    """Exact Read (1986) sigma_A weighted (mFo-DFc) and (2mFo-DFc) maps without destructive
    charge flipping — optimal for dense small-molecule unit cells (V <= 2500 A^3) where atoms
    occupy 25-35% of the cell volume.
    """
    import numpy as np
    from crystalx_core.app.gwen_phasing import (
        _cell_orth_matrix,
        _choose_fft_grid_dims,
        _symmetrized_fourier_map,
        compute_sim_read_weights,
    )

    hkl_all, fo_all, d_all, cent_all, eps_all = (
        refl_data["hkl"], refl_data["f_obs"], refl_data["d"], refl_data["is_centric"], refl_data["epsilon"]
    )
    sel = (d_all >= d_min_a) if d_min_a is not None else np.ones(len(d_all), dtype=bool)
    if int(np.sum(sel)) < 30:
        sel = np.ones(len(d_all), dtype=bool)
    hkl, fo, d, cent, eps = hkl_all[sel], fo_all[sel], d_all[sel], cent_all[sel], eps_all[sel]

    ct = (cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
    om = _cell_orth_matrix(ct)
    fc = compute_exact_fc_vectorized(model, hkl, d, ct, op_mats)
    fc_abs, phi = np.abs(fc), np.angle(fc)
    w0 = compute_sim_read_weights(fo, fc_abs, d, cent, eps)
    eff_dmin = d_min_a if d_min_a is not None else max(0.75, float(np.min(d)))
    nx, ny, nz = _choose_fft_grid_dims(cell, d_min_a=eff_dmin, max_dim=max_dim)
    unk_mask = build_atom_exclusion_mask(model, (nx, ny, nz), om, op_mats, heavy_r=1.30, light_r=0.72)
    if not np.any(unk_mask):
        unk_mask = np.ones((nx, ny, nz), dtype=bool)

    fofc_grid = _symmetrized_fourier_map(hkl, w0["amp_fofc"] * np.exp(1j * phi), op_mats, (nx, ny, nz), cell.volume)
    f2_grid = _symmetrized_fourier_map(hkl, w0["amp_2fofc"] * np.exp(1j * phi), op_mats, (nx, ny, nz), cell.volume)
    u_d = fofc_grid[unk_mask]
    u_2 = f2_grid[unk_mask]
    fofc_z = (fofc_grid - float(np.mean(u_d))) / max(float(np.std(u_d)), 1e-12)
    f2_z = (f2_grid - float(np.mean(u_2))) / max(float(np.std(u_2)), 1e-12)
    return {
        "fofc_grid": fofc_grid,
        "fofc_z": fofc_z,
        "f2_z": f2_z,
        "unk_mask": unk_mask,
        "mean_fom_init": float(w0["mean_fom"]),
        "mean_fom_final": float(w0["mean_fom"]),
        "mean_sigma_a": float(w0["mean_sigma_a"]),
        "grid_shape": (nx, ny, nz),
    }


def build_covalent_bond_graph(model: ResFile, orth_m, op_mats=None):
    """Build full space-group symmetry-aware covalent/coordination adjacency list (Cordero 2008 radii)."""
    import numpy as np

    atoms = model.atoms
    n = len(atoms)
    fracs = {a.label: np.array([float(a.x), float(a.y), float(a.z)], dtype=np.float64) for a in atoms}
    els = {a.label: model.element_of(a).strip().capitalize() for a in atoms}
    adj: dict[str, list[tuple[str, float, Any]]] = {a.label: [] for a in atoms}
    if n == 0:
        return fracs, els, adj

    rs, ts = _sym_op_arrays(op_mats)
    f_arr = np.array([fracs[a.label] for a in atoms], dtype=np.float64)
    radii = [COVALENT_RADII.get(els[a.label], 0.76) for a in atoms]
    is_metal = [els[a.label] in METALS for a in atoms]
    labels = [a.label for a in atoms]

    # Expand all atoms by all symops once: (K, N, 3)
    f_imgs = (np.einsum("kij,nj->kni", rs, f_arr) + ts[:, None, :]) % 1.0

    for i in range(n):
        fi, li, ri, mi = f_arr[i], labels[i], radii[i], is_metal[i]
        df = f_imgs - fi[None, None, :]
        df -= np.round(df)
        carts = df @ orth_m.T
        dists = np.linalg.norm(carts, axis=2)
        for j in range(n):
            rmax = (ri + radii[j]) * (1.28 if (mi or is_metal[j]) else 1.25)
            d_hi = max(1.72, rmax)
            valid_k = np.where((dists[:, j] >= 1.00) & (dists[:, j] <= d_hi))[0]
            if len(valid_k) == 0:
                continue
            lj = labels[j]
            seen_u: list[tuple[float, Any]] = []
            for k in valid_k:
                dist = float(dists[k, j])
                u = carts[k, j] / dist
                if any(abs(dist - pd) < 0.05 and float(np.dot(u, pu)) > 0.995 for pd, pu in seen_u):
                    continue
                seen_u.append((dist, u))
                adj[li].append((lj, dist, u))
    return fracs, els, adj


def scan_aromatic_rings_1dof_and_0dof(
    model: ResFile,
    maps: dict[str, Any],
    orth_m,
    orth_inv,
    op_mats,
    *,
    c_start: int,
    ring_threshold: float = 1.50,
    used_labels: set[str] | None = None,
) -> tuple[list[tuple[str, str, tuple[float, float, float], float, float]], int]:
    """1-DOF rotational aromatic ring scan around M-N/O bonds + 0-DOF planar 6-ring completion."""
    import numpy as np
    from crystalx_core.app.gwen_phasing import _min_sym_distance, _sample_periodic_grid

    fracs, els, adj = build_covalent_bond_graph(model, orth_m, op_mats=op_mats)
    ex_fracs = [(a.label, fracs[a.label]) for a in model.atoms]
    used = set(used_labels or ()) | {a.label.casefold() for a in model.atoms}
    added = []
    c_idx = c_start

    def _next_c_label() -> str:
        nonlocal c_idx
        while True:
            lbl = f"C{c_idx}"
            c_idx += 1
            if lbl.casefold() not in used:
                used.add(lbl.casefold())
                return lbl

    # Part 1: 1-DOF planar 6-membered coordinated aromatic ring (pyridine-like) around M->N/O
    ring_local_2d = [(0.68, +1.17), (0.68, -1.17), (2.07, +1.19), (2.07, -1.19), (2.76, 0.00)]
    for a in model.atoms:
        el = els[a.label]
        if el not in {"N", "O"}:
            continue
        m_nbrs = [(nl, d, u) for nl, d, u in adj[a.label] if els[nl] in METALS and 1.70 <= d <= 2.45]
        l_nbrs = [(nl, d, u) for nl, d, u in adj[a.label] if ATOMIC_NUMBERS.get(els[nl], 6) < 15]
        if not m_nbrs or len(l_nbrs) >= 2:
            continue
        z_ax = -m_nbrs[0][2]  # M -> donor unit vector
        nf = fracs[a.label]
        ref_v = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(z_ax, ref_v)
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-12)
        v_ax = np.cross(z_ax, u_ax)

        best_sc, best_pts = -1e9, None
        for deg in range(0, 180, 4):
            rad = math.radians(deg)
            p_ax = math.cos(rad) * u_ax + math.sin(rad) * v_ax
            pts_f, scs, clash = [], [], False
            for z_off, x_off in ring_local_2d:
                f_pt = (nf + orth_inv @ (z_off * z_ax + x_off * p_ax)) % 1.0
                if any(_min_sym_distance(f_pt, ef, op_mats, orth_m) < 1.05 for _, ef in ex_fracs):
                    clash = True
                    break
                scs.append(_sample_periodic_grid(maps["fofc_z"], f_pt) + 0.55 * _sample_periodic_grid(maps["f2_z"], f_pt))
                pts_f.append(tuple(float(v) for v in f_pt))
            if clash:
                continue
            msc = float(np.mean(scs))
            if sum(1 for s in scs if s > 0.7) >= 4 and msc > best_sc:
                best_sc, best_pts = msc, pts_f
        if best_pts is not None and best_sc >= ring_threshold:
            for f_pt in best_pts:
                clbl = _next_c_label()
                added.append((clbl, "C", f_pt, 11.0, 0.06))
                ex_fracs.append((clbl, np.array(f_pt)))

    # Part 2: 0-DOF planar 6-membered aromatic ring completion from any open A-B-C ~120 deg arc
    r_hex = 1.39
    light_atoms = [a for a in model.atoms if ATOMIC_NUMBERS.get(els[a.label], 6) < 15]
    for b in light_atoms:
        bn = [(nl, d, u) for nl, d, u in adj[b.label] if ATOMIC_NUMBERS.get(els[nl], 6) < 15 and 1.24 <= d <= 1.52]
        if len(bn) < 2 or len(bn) > 3:
            continue
        bf = fracs[b.label]
        for i in range(len(bn)):
            for j in range(i + 1, len(bn)):
                _, _d1, u1 = bn[i]
                _, _d2, u2 = bn[j]
                ang = math.degrees(math.acos(float(np.clip(np.dot(u1, u2), -1.0, 1.0))))
                if not (112.0 <= ang <= 128.0):
                    continue
                bis = u1 + u2
                bnorm = float(np.linalg.norm(bis))
                if bnorm < 0.2:
                    continue
                bis_u = bis / bnorm
                cand_pts = [
                    (bf + orth_inv @ (r_hex * (u1 + bis_u))) % 1.0,
                    (bf + orth_inv @ (2.0 * r_hex * bis_u)) % 1.0,
                    (bf + orth_inv @ (r_hex * (u2 + bis_u))) % 1.0,
                ]
                missing_pts, clash = [], False
                for f_pt in cand_pts:
                    dmin = min(_min_sym_distance(f_pt, ef, op_mats, orth_m) for _, ef in ex_fracs)
                    if dmin < 0.55:
                        continue
                    if dmin < 1.08:
                        clash = True
                        break
                    missing_pts.append(tuple(float(v) for v in f_pt))
                if clash or not missing_pts:
                    continue
                new_scs = [
                    _sample_periodic_grid(maps["fofc_z"], fp) + 0.55 * _sample_periodic_grid(maps["f2_z"], fp)
                    for fp in missing_pts
                ]
                if float(np.mean(new_scs)) >= 2.15 and min(new_scs) >= 1.1:
                    for f_pt in missing_pts:
                        clbl = _next_c_label()
                        added.append((clbl, "C", f_pt, 11.0, 0.06))
                        ex_fracs.append((clbl, np.array(f_pt)))
    return added, c_idx


def select_bonded_front_candidates(
    model: ResFile,
    maps: dict[str, Any],
    cell_tuple,
    orth_m,
    op_mats,
    *,
    donor_el: str,
    light_el: str,
    heavy_set: set[str],
    existing_extra_fracs: Sequence[Any],
    sc_cut: float,
    max_add: int,
    n_start: int,
    c_start: int,
    used_labels: set[str],
) -> tuple[list[tuple[str, str, tuple[float, float, float], float, float]], int, int]:
    """Select chemically bonded metal-coordination & organic-skeleton peaks using full space-group symmetry.

    Automatically aligns each selected peak to the exact symmetry image directly bonded to its
    parent atom in the asymmetric unit so ligands grow as contiguous connected molecules.
    """
    import numpy as np
    from crystalx_core.app.gwen_phasing import _extract_3d_peaks, _min_sym_distance, _sample_periodic_grid

    peaks_map, _, _ = _extract_3d_peaks(
        maps["fofc_z"], cell_tuple=cell_tuple, op_mats=op_mats, min_sigma=1.90, max_peaks=900, dedup_angstrom=0.85
    )
    fracs, els, adj = build_covalent_bond_graph(model, orth_m, op_mats=op_mats)
    used = set(used_labels) | {a.label.casefold() for a in model.atoms}

    atoms = model.atoms
    if not atoms:
        return [], n_start, c_start

    rs, ts = _sym_op_arrays(op_mats)
    atom_fracs = np.array([fracs[a.label] for a in atoms], dtype=np.float64)
    atom_labels = [a.label for a in atoms]
    atom_els = [els[a.label] for a in atoms]
    atom_zs = [ATOMIC_NUMBERS.get(el, 6) for el in atom_els]
    atom_is_metal = [el in METALS for el in atom_els]

    cands = []
    for p_frac, p_sig, _ in peaks_map:
        pf = np.array(p_frac, dtype=np.float64)
        if any(_min_sym_distance(p_frac, rf, op_mats, orth_m) < 1.05 for rf in existing_extra_fracs):
            continue

        # Vectorized full space-group distance check from ALL images of peak pf to ALL model atoms
        p_imgs = (np.einsum("kij,j->ki", rs, pf) + ts) % 1.0
        df = p_imgs[:, None, :] - atom_fracs[None, :, :]
        df -= np.round(df)
        carts = df @ orth_m.T
        dists = np.linalg.norm(carts, axis=2)
        best_k = np.argmin(dists, axis=0)
        min_dists = dists[best_k, np.arange(len(atoms))]

        min_m, min_hnm, min_l = 99.0, 99.0, 99.0
        valid_parents = []
        for j in range(len(atoms)):
            dist = float(min_dists[j])
            al, ael, az = atom_labels[j], atom_els[j], atom_zs[j]
            if az >= 15:
                if atom_is_metal[j]:
                    if dist < min_m:
                        min_m = dist
                    if dist > 3.50:
                        continue
                    r_m = COVALENT_RADII.get(ael, 1.25)
                    # Exact Cordero covalent scaling: supports both transition metals (1.8-2.6 A)
                    # and large alkali/alkaline-earth/lanthanide metals like Rb/Ba/Cs (2.5-3.45 A)!
                    d_lo = max(1.75, r_m + 0.45)
                    d_hi = min(3.45, r_m + 1.25)
                    max_coord = 8 if r_m >= 1.75 else 6
                    if d_lo <= dist <= d_hi and len(adj[al]) < max_coord:
                        kb = int(best_k[j])
                        u = carts[kb, j] / dist
                        min_ang = 60.0 if r_m >= 1.75 else 72.0
                        if all(math.degrees(math.acos(float(np.clip(np.dot(u, bv), -1.0, 1.0)))) >= min_ang for _, _, bv in adj[al]):
                            p_al = tuple(float(v) for v in ((atom_fracs[j] + df[kb, j]) % 1.0))
                            valid_parents.append((al, ael, dist, u, True, p_al))
                else:
                    if dist < min_hnm:
                        min_hnm = dist
                    if dist > 2.20:
                        continue
                    # Heavy non-metal covalent bond to light atom: terminal halides (Cl/Br/I)
                    # only grow if unbonded (e.g. C-Cl), while multivalent P/S/Si/As/Se grow up to 4.
                    r_h = COVALENT_RADII.get(ael, 1.05)
                    is_halide = ael in {"Cl", "Br", "I"}
                    max_h_val = 1 if is_halide else 4
                    d_lo_h = max(1.50, r_h + 0.45) if is_halide else max(1.34, r_h + 0.30)
                    if d_lo_h <= dist <= min(2.15, r_h + 1.00) and len(adj[al]) < max_h_val:
                        kb = int(best_k[j])
                        u = carts[kb, j] / dist
                        if all(math.degrees(math.acos(float(np.clip(np.dot(u, bv), -1.0, 1.0)))) >= 82.0 for _, _, bv in adj[al]):
                            p_al = tuple(float(v) for v in ((atom_fracs[j] + df[kb, j]) % 1.0))
                            valid_parents.append((al, ael, dist, u, False, p_al))
            else:
                if dist < min_l:
                    min_l = dist
                if dist > 1.75:
                    continue
                max_val = 4 if ael == "C" else (3 if ael == "N" else 2)
                if 1.14 <= dist <= 1.72 and len(adj[al]) < max_val:
                    kb = int(best_k[j])
                    u = carts[kb, j] / dist
                    angs = [math.degrees(math.acos(float(np.clip(np.dot(u, bv), -1.0, 1.0)))) for _, _, bv in adj[al]]
                    if all((84.0 <= ang <= 148.0) or (ang >= 160.0) for ang in angs):
                        p_al = tuple(float(v) for v in ((atom_fracs[j] + df[kb, j]) % 1.0))
                        valid_parents.append((al, ael, dist, u, False, p_al))
        if min_l < 1.05 or min_m < 1.65 or min_hnm < 1.32 or not valid_parents:
            continue
        f2_s = _sample_periodic_grid(maps["f2_z"], p_frac)
        if f2_s < 0.70:
            continue
        bridge_bon = 2.0 if len(valid_parents) >= 2 else 0.0
        best_p = min(valid_parents, key=lambda t: t[2])
        metal_bon = 1.5 if best_p[4] else 0.0
        if best_p[4]:
            m_vecs = [bv for _, _, bv in adj[best_p[0]]]
            if len(m_vecs) == 2:
                bis = -(m_vecs[0] + m_vecs[1])
                if float(np.linalg.norm(bis)) > 0.1:
                    bis /= float(np.linalg.norm(bis))
                    ab = math.degrees(math.acos(float(np.clip(np.dot(best_p[3], bis), -1.0, 1.0))))
                    if 30.0 <= ab <= 80.0:
                        metal_bon += 1.0
        dist_bon = 0.6 if (not best_p[4] and 1.24 <= best_p[2] <= 1.56) else 0.0
        sc = p_sig + 0.55 * f2_s + bridge_bon + metal_bon + dist_bon
        new_el = donor_el if best_p[4] else light_el
        cands.append((sc, best_p[5], new_el, best_p[0]))

    cands.sort(key=lambda t: -t[0])
    chosen, chosen_fracs = [], list(existing_extra_fracs)
    parent_adds: Counter[str] = Counter()
    n_idx, c_idx = n_start, c_start

    for sc, p_aligned, new_el, par_lbl in cands:
        if sc < sc_cut:
            break
        if parent_adds[par_lbl] >= 2:
            continue
        if any(_min_sym_distance(p_aligned, cf, op_mats, orth_m) < 1.15 for cf in chosen_fracs):
            continue
        if new_el == donor_el and par_lbl in heavy_set:
            while True:
                lbl = f"{donor_el}{n_idx}"
                n_idx += 1
                if lbl.casefold() not in used:
                    used.add(lbl.casefold())
                    break
        else:
            while True:
                lbl = f"{new_el}{c_idx}"
                c_idx += 1
                if lbl.casefold() not in used:
                    used.add(lbl.casefold())
                    break
        chosen.append((lbl, new_el, p_aligned, 11.0, 0.055))
        chosen_fracs.append(np.array(p_aligned, dtype=np.float64))
        parent_adds[par_lbl] += 1
        if len(chosen) >= max_add:
            break
    return chosen, n_idx, c_idx


def extract_connected_organic_clusters(
    model: ResFile,
    maps: dict[str, Any],
    cell_tuple,
    orth_m,
    op_mats,
    *,
    light_el: str,
    c_start: int,
    existing_extra_fracs: Sequence[Any],
    used_labels: set[str],
    min_cluster_size: int = 4,
    max_cluster_atoms: int = 90,
    min_peak_sigma: float = 1.85,
) -> tuple[list[tuple[str, str, tuple[float, float, float], float, float]], int]:
    """Promote connected >=min_cluster_size covalent organic clusters (rings/chains across weak linkers
    or discrete counter-ions) using full space-group symmetry, assembling each fragment into one
    contiguous symmetry-aligned molecule while rejecting isolated 1-3 atom solvent/noise blips.
    """
    import numpy as np
    from crystalx_core.app.gwen_phasing import _extract_3d_peaks, _min_sym_distance, _sample_periodic_grid

    peaks, _, _ = _extract_3d_peaks(
        maps["fofc_z"], cell_tuple=cell_tuple, op_mats=op_mats, min_sigma=min_peak_sigma, max_peaks=650, dedup_angstrom=0.88
    )
    rs, ts = _sym_op_arrays(op_mats)
    ex_fracs = np.array([[float(a.x), float(a.y), float(a.z)] for a in model.atoms], dtype=np.float64) if model.atoms else np.zeros((0, 3))
    ex_cut = np.array([1.55 if ATOMIC_NUMBERS.get(model.element_of(a).strip().capitalize(), 6) >= 15 else 1.05 for a in model.atoms], dtype=np.float64)
    used = set(used_labels) | {a.label.casefold() for a in model.atoms}

    clean_pks = []
    for pf, sig, _ in peaks:
        p = np.array(pf, dtype=np.float64)
        if len(ex_fracs) > 0:
            p_imgs = (np.einsum("kij,j->ki", rs, p) + ts) % 1.0
            df = p_imgs[:, None, :] - ex_fracs[None, :, :]
            df -= np.round(df)
            md = np.min(np.linalg.norm(df @ orth_m.T, axis=2), axis=0)
            if np.any(md < ex_cut):
                continue
        if any(_min_sym_distance(pf, ef, op_mats, orth_m) < 1.05 for ef in existing_extra_fracs):
            continue
        f2s = _sample_periodic_grid(maps["f2_z"], pf)
        if f2s < 0.75:
            continue
        clean_pks.append((pf, p, float(sig), float(f2s)))

    n = len(clean_pks)
    if n < min_cluster_size:
        return [], c_start

    # Symmetry-aware vectorized covalent peak-to-peak adjacency graph
    pk_arr = np.array([row[1] for row in clean_pks], dtype=np.float64)
    pk_imgs = (np.einsum("kij,nj->kni", rs, pk_arr) + ts[:, None, :]) % 1.0
    adj: list[list[tuple[int, Any]]] = [[] for _ in range(n)]
    for i in range(n):
        pi = pk_arr[i]
        df = pk_imgs - pi[None, None, :]
        df -= np.round(df)
        carts = df @ orth_m.T
        dists = np.linalg.norm(carts, axis=2)
        best_k = np.argmin(dists, axis=0)
        md = dists[best_k, np.arange(n)]
        nbrs_j = np.where((md >= 1.15) & (md <= 1.65))[0]
        for j in nbrs_j:
            if j == i:
                continue
            kb = int(best_k[j])
            dist = float(md[j])
            u = carts[kb, j] / dist
            adj[i].append((int(j), u))

    valid_node = [False] * n
    for i in range(n):
        deg = len(adj[i])
        if deg < 1 or deg > 4:
            continue
        vecs = [u for _, u in adj[i]]
        bad_ang = False
        for a in range(len(vecs)):
            for b in range(a + 1, len(vecs)):
                ang = math.degrees(math.acos(float(np.clip(np.dot(vecs[a], vecs[b]), -1.0, 1.0))))
                if ang < 80.0:
                    bad_ang = True
                    break
            if bad_ang:
                break
        if not bad_ang:
            valid_node[i] = True

    vis = [False] * n
    comps = []
    for i in range(n):
        if not valid_node[i] or vis[i]:
            continue
        comp, q = [], [i]
        vis[i] = True
        placed: dict[int, Any] = {i: pk_arr[i].copy()}
        while q:
            u = q.pop(0)
            comp.append(u)
            for nb, _ in adj[u]:
                if valid_node[nb] and not vis[nb]:
                    vis[nb] = True
                    _, _, nb_al = _min_sym_vec_and_dist(pk_arr[nb], placed[u], op_mats, orth_m)
                    placed[nb] = nb_al
                    q.append(nb)
        if len(comp) >= min_cluster_size:
            mean_sig = float(np.mean([clean_pks[idx][2] + 0.5 * clean_pks[idx][3] for idx in comp]))
            if mean_sig >= 2.65:
                comps.append((mean_sig * math.sqrt(len(comp)), mean_sig, comp, placed))

    comps.sort(key=lambda t: -t[0])
    added = []
    c_idx = c_start
    chosen_fracs = list(existing_extra_fracs)
    for _, _ms, comp, placed in comps:
        if len(added) + len(comp) > max_cluster_atoms and added:
            continue
        for idx in comp:
            pf_arr = placed[idx]
            pf = (float(pf_arr[0]), float(pf_arr[1]), float(pf_arr[2]))
            if any(_min_sym_distance(pf, cf, op_mats, orth_m) < 1.05 for cf in chosen_fracs):
                continue
            while True:
                lbl = f"{light_el}{c_idx}"
                c_idx += 1
                if lbl.casefold() not in used:
                    used.add(lbl.casefold())
                    break
            added.append((lbl, light_el, pf, 11.0, 0.06))
            chosen_fracs.append(np.array(pf, dtype=np.float64))
        if len(added) >= max_cluster_atoms:
            break
    return added, c_idx


def prune_bad_and_isolated_light(
    model: ResFile,
    heavy_set: set[str],
    orth_m,
    *,
    u_max: float = 0.22,
    sfac_elements: Sequence[str] = (),
    op_mats=None,
) -> tuple[set[str], dict[str, str]]:
    """Identify exploded/isolated light atoms to prune AND collapsed-U bonded light atoms to upgrade.

    Uses full space-group symmetry connectivity so atoms bonded across symmetry centers (P-1, P21/c,
    C2/c, etc.) are never misclassified as isolated. If a bonded light atom refines to U <= 0.002
    (severely under-assigned in Z, e.g., P/S/Cl placed as C/N), upgrades it to the lightest heavier
    period-3 non-metal in SFAC instead of deleting a genuine heavier ligand atom.
    """
    _, els, adj = build_covalent_bond_graph(model, orth_m, op_mats=op_mats)
    period3_nonmetals = sorted(
        (
            e.strip().capitalize()
            for e in sfac_elements
            if e.strip().capitalize() not in METALS
            and 14 <= ATOMIC_NUMBERS.get(e.strip().capitalize(), 0) <= 18
        ),
        key=lambda e: ATOMIC_NUMBERS[e],
    )
    bad: set[str] = set()
    upgrades: dict[str, str] = {}
    for a in model.atoms:
        if a.label in heavy_set:
            continue
        u = (
            sum(float(v) for v in a.u_values[:3]) / 3.0
            if len(a.u_values) == 6
            else (float(a.u_values[0]) if a.u_values else 0.5)
        )
        n_bonds = len(adj.get(a.label, ()))
        cur_el = els[a.label]
        cur_z = ATOMIC_NUMBERS.get(cur_el, 6)
        if u > u_max:
            bad.add(a.label)
        elif u <= 0.002:
            if n_bonds >= 1 and period3_nonmetals and cur_z < 14:
                upgrades[a.label] = period3_nonmetals[0]
            else:
                bad.add(a.label)
        elif n_bonds == 0:
            bad.add(a.label)
    return bad, upgrades


_WERNER_METALS = frozenset(("Zn", "Cd", "Hg", "Cu", "Ni", "Co", "Fe", "Mn", "Ag", "Cr"))


def polish_werner_donors(
    model: ResFile,
    orth_m,
    op_mats,
    *,
    sfac_elements: Sequence[str],
) -> list[tuple[str, str, tuple[float, float, float], float, float]]:
    """Chemically polish metal-coordinated light atoms before isotropic handoff to CrystalX.

    Any light atom ("C") directly coordinated to a Werner metal (1.82-2.42 A) with planar
    sp2 2-neighbor organic geometry (108-130 deg, exterior bisector aligned with M-X) is typed
    as N (when N in SFAC); terminal/1-bonded metal donors (0-1 organic neighbor) are typed as O
    (when O in SFAC) or N (when N in SFAC). Returns clean isotropic atom tuples.
    """
    import numpy as np

    sfac_cap = {e.strip().capitalize() for e in sfac_elements}
    _, els, adj = build_covalent_bond_graph(model, orth_m, op_mats=op_mats)
    used_labels = {a.label.casefold() for a in model.atoms}
    el_counters: Counter[str] = Counter()
    out: list[tuple[str, str, tuple[float, float, float], float, float]] = []

    for a in model.atoms:
        el = els[a.label]
        u = _atom_u_eq(a)
        new_el = el
        if el == "C" and (("N" in sfac_cap) or ("O" in sfac_cap)):
            nbrs = adj.get(a.label, ())
            m_nbrs = [
                (nl, d, u_vec)
                for nl, d, u_vec in nbrs
                if els.get(nl) in _WERNER_METALS and 1.82 <= d <= 2.42
            ]
            org_nbrs = [
                (nl, d, u_vec)
                for nl, d, u_vec in nbrs
                if ATOMIC_NUMBERS.get(els.get(nl, "C"), 6) <= 10 and 1.18 <= d <= 1.60
            ]
            if m_nbrs:
                if len(org_nbrs) == 2 and "N" in sfac_cap:
                    u1, u2 = org_nbrs[0][2], org_nbrs[1][2]
                    ang = math.degrees(math.acos(float(np.clip(np.dot(u1, u2), -1.0, 1.0))))
                    bis = -(u1 + u2)
                    bn = float(np.linalg.norm(bis))
                    if 106.0 <= ang <= 132.0 and bn > 0.2:
                        bis /= bn
                        m_ang = math.degrees(math.acos(float(np.clip(np.dot(m_nbrs[0][2], bis), -1.0, 1.0))))
                        if m_ang <= 34.0:
                            new_el = "N"
                elif len(org_nbrs) <= 1:
                    if "O" in sfac_cap:
                        new_el = "O"
                    elif "N" in sfac_cap:
                        new_el = "N"

        lbl = a.label
        if new_el != el:
            while True:
                el_counters[new_el] += 1
                cand = f"{new_el}D{el_counters[new_el]}"
                if cand.casefold() not in used_labels:
                    used_labels.add(cand.casefold())
                    lbl = cand
                    break
        out.append((lbl, new_el, (float(a.x), float(a.y), float(a.z)), float(a.occupancy_code), max(0.01, min(0.25, u))))
    return out

