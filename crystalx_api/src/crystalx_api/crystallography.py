"""Real crystallographic 3D geometry, ORTEP ADP ellipsoids, symmetry packing, and 3D FFT density maps."""

from __future__ import annotations

import base64
import math
import re
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.domain.chirality import COVALENT_RADII, invert_model_coordinates
from crystalx_core.domain.symmetry import (
    ChiralityCompatibility,
    analyse_symmetry,
    expand_space_group,
    proper_subgroup,
)
from crystalx_core.io.shelx_reader import logical_lines, read_ins_header
from crystalx_core.io.shelx_res import ResAtom, ResFile, read_res
from crystalx_core.refinement.adaptive import METALS, parts_mutually_exclusive
from crystalx_core.refinement.disorder import (
    DisorderPolicy,
    apply_disorder_proposal,
    propose_disorder_splits,
)

# Standard Jmol / CPK scientific element color table (refined for dark + light WebGL contrast)
CPK_COLORS: dict[str, str] = {
    "H": "#E5E7EB",
    "He": "#D9FFFF",
    "Li": "#CC80FF",
    "Be": "#C2FF00",
    "B": "#FFB5B5",
    "C": "#6B7280",
    "N": "#3B82F6",
    "O": "#EF4444",
    "F": "#84CC16",
    "Na": "#AB5CF2",
    "Mg": "#8AFF00",
    "Al": "#BFA6A6",
    "Si": "#F0C8A0",
    "P": "#F97316",
    "S": "#EAB308",
    "Cl": "#22C55E",
    "K": "#8F40D4",
    "Ca": "#3DFF00",
    "Ti": "#BFC2C7",
    "V": "#A6A6AB",
    "Cr": "#8A99C7",
    "Mn": "#9C7AC7",
    "Fe": "#E06633",
    "Co": "#F090A0",
    "Ni": "#50D050",
    "Cu": "#C88033",
    "Zn": "#7D80B0",
    "Ga": "#C28F8F",
    "Ge": "#668F8F",
    "As": "#BD80E3",
    "Se": "#FFA100",
    "Br": "#A62929",
    "Rb": "#702EB0",
    "Sr": "#00FF00",
    "Zr": "#94E0E0",
    "Mo": "#54B5B5",
    "Ru": "#248F8F",
    "Rh": "#0A7D8C",
    "Pd": "#006985",
    "Ag": "#C0C0C0",
    "Cd": "#FFD98F",
    "In": "#A67573",
    "Sn": "#668080",
    "Sb": "#9E63B5",
    "Te": "#D47A00",
    "I": "#940094",
    "Cs": "#57178F",
    "Ba": "#00C900",
    "La": "#70D4FF",
    "Ce": "#FFFFC7",
    "Eu": "#61FFC7",
    "Gd": "#45FFC7",
    "W": "#2194D6",
    "Re": "#267DAB",
    "Os": "#266696",
    "Ir": "#175487",
    "Pt": "#D0D0E0",
    "Au": "#FFD123",
    "Hg": "#B8B8D0",
    "Pb": "#575961",
    "Bi": "#9E4FB5",
    "U": "#008FFF",
}

# sqrt(chi^2_3(0.50)) = sqrt(2.36597388) = 1.538172 -> exact 50% ORTEP probability level
ORTEP_50PCT_SCALE = 1.53817225


def element_color(symbol: str) -> str:
    return CPK_COLORS.get(symbol.strip().capitalize(), "#A78BFA")


def element_covalent_radius(symbol: str) -> float:
    return float(COVALENT_RADII.get(symbol.strip().capitalize(), 1.45))


def cell_matrices(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Return (M_frac_to_cart, M_cart_to_frac, volume, reciprocal_lengths [a*, b*, c*])."""
    ar, br, gr = math.radians(alpha_deg), math.radians(beta_deg), math.radians(gamma_deg)
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sg = max(math.sin(gr), 1e-12)
    vol_factor = math.sqrt(max(1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg, 1e-12))
    volume = a * b * c * vol_factor
    m = np.array(
        [
            [a, b * cg, c * cb],
            [0.0, b * sg, c * (ca - cb * cg) / sg],
            [0.0, 0.0, volume / max(a * b * sg, 1e-12)],
        ],
        dtype=np.float64,
    )
    m_inv = np.linalg.inv(m)
    recip_lengths = np.linalg.norm(m_inv, axis=1)  # rows of M^-1 are a*, b*, c*
    return m, m_inv, float(volume), recip_lengths


def compute_ortep_ellipsoid(
    u_values: Sequence[float],
    m_frac_to_cart: np.ndarray,
    recip_lengths: np.ndarray,
    *,
    element: str = "",
) -> tuple[float, dict[str, Any] | None]:
    """Compute U_eq (A^2) and exact 50%-probability ORTEP ellipsoid from SHELX U_iso or U_ij."""
    if not u_values:
        return 0.04, None
    if len(u_values) < 6:
        raw_u = float(u_values[0])
        # SHELX riding hydrogens encode U_iso as negative parent multiplier (-1.2 or -1.5)
        if element.strip().capitalize() == "H" and raw_u <= -0.5:
            u_iso = round(abs(raw_u) * 0.035, 5)
            is_npd = False
        else:
            u_iso = raw_u
            is_npd = u_iso <= 0.0
        r = ORTEP_50PCT_SCALE * math.sqrt(max(u_iso, 0.0009))
        return u_iso, {
            "radii_50pct": [round(r, 5), round(r, 5), round(r, 5)],
            "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "eigenvalues": [round(u_iso, 6), round(u_iso, 6), round(u_iso, 6)],
            "is_npd": is_npd,
        }

    # SHELX order: U11, U22, U33, U23, U13, U12
    u11, u22, u33, u23, u13, u12 = (float(v) for v in u_values[:6])
    u_cif = np.array(
        [
            [u11, u12, u13],
            [u12, u22, u23],
            [u13, u23, u33],
        ],
        dtype=np.float64,
    )
    # Transform from normalized reciprocal-axis basis to Cartesian: U_cart = (M N) U_cif (M N)^T
    mn = m_frac_to_cart * recip_lengths[np.newaxis, :]
    u_cart = mn @ u_cif @ mn.T
    u_cart = 0.5 * (u_cart + u_cart.T)

    eigvals, eigvecs = np.linalg.eigh(u_cart)
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 0] = -eigvecs[:, 0]
    u_eq = float(np.mean(eigvals))
    is_npd = bool(np.min(eigvals) <= 0.0)
    radii = [
        round(ORTEP_50PCT_SCALE * math.sqrt(max(float(lam), 0.0009)), 5)
        for lam in eigvals
    ]
    return u_eq, {
        "radii_50pct": radii,
        "axes": [[round(float(v), 6) for v in row] for row in eigvecs.tolist()],
        "eigenvalues": [round(float(lam), 6) for lam in eigvals.tolist()],
        "is_npd": is_npd,
    }


def _bond_cutoff(el_a: str, el_b: str) -> tuple[float, bool]:
    """Return (max_bond_distance_A, is_metal_coordination)."""
    ea = el_a.strip().capitalize()
    eb = el_b.strip().capitalize()
    ra = element_covalent_radius(ea)
    rb = element_covalent_radius(eb)
    is_metal = (ea in METALS) or (eb in METALS)
    if ea == "H" and eb == "H":
        return 0.0, False
    if is_metal:
        # Allow coordination shells up to sum of covalent radii + 0.50 A (handles Rb-O 3.05 A, Ag/Ln)
        return min(3.35, ra + rb + 0.50), True
    return ra + rb + 0.40, False


def _apply_symop_matrix(op) -> tuple[np.ndarray, np.ndarray]:
    rot = np.array([[float(op.rotation[i][j]) for j in range(3)] for i in range(3)], dtype=np.float64)
    trans = np.array([float(op.translation[i]) for i in range(3)], dtype=np.float64)
    return rot, trans


def build_scene_from_res(
    res_path: Path,
    *,
    run_id: str,
    revision_id: str,
    mode: Literal["asymmetric", "molecule", "packing"] = "molecule",
    metrics: Mapping[str, Any] | None = None,
    checklist: Mapping[str, Any] | None = None,
    revisions: Sequence[Mapping[str, Any]] = (),
    q_ledger_records: Mapping[str, Mapping[str, Any]] | None = None,
    site_confidences: Mapping[str, Mapping[str, Any]] | None = None,
    has_density_source: bool = False,
) -> dict[str, Any]:
    """Build a complete, WebGL-ready 3D crystallographic scene payload from a SHELX .res file."""
    model = read_res(res_path)
    header = model.header
    cell = header.cell
    if cell is None:
        raise ValueError(f"Unit cell missing in {res_path}")
    m, m_inv, volume, recip_lengths = cell_matrices(
        cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma
    )
    sym_info = analyse_symmetry(header.latt, header.symm)
    ops = expand_space_group(header.latt, header.symm) if header.latt is not None else ()
    op_mats = [_apply_symop_matrix(op) for op in ops] if ops else [(np.eye(3), np.zeros(3))]

    conf_by_cf = {k.casefold(): v for k, v in (site_confidences or {}).items()}
    any_confidence = False

    # Base asymmetric-unit atoms
    asym_atoms: list[dict[str, Any]] = []
    for idx, atom in enumerate(model.atoms):
        el = model.element_of(atom).strip().capitalize()
        z_num = int(ATOMIC_NUMBERS.get(el, 6))
        frac = np.array([float(atom.x), float(atom.y), float(atom.z)], dtype=np.float64)
        cart = m @ frac
        u_eq, ellipsoid = compute_ortep_ellipsoid(atom.u_values, m, recip_lengths, element=el)
        cov_r = element_covalent_radius(el)
        disp_r = 0.24 if el == "H" else min(0.68, max(0.32, cov_r * 0.36))
        conf_info = conf_by_cf.get(atom.label.casefold())
        conf_val = None
        top_preds: list[dict[str, Any]] = []
        if conf_info is not None:
            top_preds = list(conf_info.get("top_predictions") or [])
            # Confidence of the CURRENT assigned element (or top-1 if exact match)
            matched = next((p["probability"] for p in top_preds if p["element"].casefold() == el.casefold()), None)
            conf_val = round(float(matched if matched is not None else conf_info.get("confidence", 0.0)), 4)
            any_confidence = True
        asym_atoms.append(
            {
                "id": atom.label,
                "label": atom.label,
                "element": el,
                "atomic_number": z_num,
                "frac": frac,
                "cart": cart,
                "occupancy": round(float(atom.occupancy), 5),
                "occupancy_code": float(atom.occupancy_code),
                "part": int(atom.part or 0),
                "is_anisotropic": len(atom.u_values) == 6,
                "u_iso": round(float(u_eq), 6),
                "u_ij": [round(float(v), 6) for v in atom.u_values[:6]] if len(atom.u_values) == 6 else None,
                "ellipsoid": ellipsoid,
                "symop_index": 0,
                "is_asymmetric": True,
                "is_metal": el in METALS,
                "is_heavy_atom": z_num > 8,
                "confidence": conf_val,
                "top_predictions": top_preds,
                "color_hex": element_color(el),
                "covalent_radius": round(cov_r, 3),
                "display_radius": round(disp_r, 3),
                "_raw_atom": atom,
            }
        )

    def _transform_ellipsoid(ell: dict[str, Any] | None, rot_frac: np.ndarray) -> dict[str, Any] | None:
        if ell is None:
            return None
        rot_cart = m @ rot_frac @ m_inv
        axes = rot_cart @ np.array(ell["axes"], dtype=np.float64)
        # Re-orthonormalize columns and ensure proper rotation det=+1
        for col in range(3):
            nrm = float(np.linalg.norm(axes[:, col]))
            if nrm > 1e-12:
                axes[:, col] /= nrm
        if np.linalg.det(axes) < 0.0:
            axes[:, 0] = -axes[:, 0]
        return {
            **ell,
            "axes": [[round(float(v), 6) for v in row] for row in axes.tolist()],
        }

    placed: list[dict[str, Any]] = list(asym_atoms)

    def _is_duplicate(cart_pt: np.ndarray, existing: Sequence[dict[str, Any]], tol: float = 0.25) -> bool:
        for ex in existing:
            if float(np.linalg.norm(cart_pt - ex["cart"])) < tol:
                return True
        return False

    if mode == "molecule" and len(asym_atoms) > 0:
        # Complete bonded coordination spheres / molecules across symmetry equivalents (1 shell, capped)
        candidates: list[dict[str, Any]] = []
        base_carts = np.array([a["cart"] for a in asym_atoms], dtype=np.float64)
        base_center = np.mean(base_carts, axis=0)
        base_radius = float(np.max(np.linalg.norm(base_carts - base_center, axis=1))) + 4.0
        for op_idx, (rot, trans) in enumerate(op_mats):
            for base in asym_atoms:
                f0 = rot @ base["frac"] + trans
                # Check nearby integer lattice shifts around asymmetric unit center
                base_frac_shift = np.round(np.mean([a["frac"] for a in asym_atoms], axis=0) - f0).astype(int)
                for sx in range(base_frac_shift[0] - 1, base_frac_shift[0] + 2):
                    for sy in range(base_frac_shift[1] - 1, base_frac_shift[1] + 2):
                        for sz in range(base_frac_shift[2] - 1, base_frac_shift[2] + 2):
                            if op_idx == 0 and sx == 0 and sy == 0 and sz == 0:
                                continue
                            f_cand = f0 + np.array([sx, sy, sz], dtype=np.float64)
                            c_cand = m @ f_cand
                            if float(np.linalg.norm(c_cand - base_center)) > base_radius:
                                continue
                            # Must be bonded to at least one asymmetric atom (compatible PART)
                            bonded = False
                            for ref in asym_atoms:
                                if parts_mutually_exclusive(base["part"], ref["part"]):
                                    continue
                                max_d, _ = _bond_cutoff(base["element"], ref["element"])
                                d = float(np.linalg.norm(c_cand - ref["cart"]))
                                if 0.45 <= d <= max_d:
                                    bonded = True
                                    break
                            if not bonded:
                                continue
                            if _is_duplicate(c_cand, placed):
                                continue
                            sym_id = f"{base['label']}_sym{op_idx}_{sx}_{sy}_{sz}"
                            candidates.append(
                                {
                                    **base,
                                    "id": sym_id,
                                    "label": f"{base['label']}'",
                                    "frac": f_cand,
                                    "cart": c_cand,
                                    "ellipsoid": _transform_ellipsoid(base["ellipsoid"], rot),
                                    "symop_index": op_idx,
                                    "is_asymmetric": False,
                                }
                            )
                            placed.append(candidates[-1])
                            if len(placed) >= 450:
                                break
                        if len(placed) >= 450:
                            break
                    if len(placed) >= 450:
                        break
                if len(placed) >= 450:
                    break
            if len(placed) >= 450:
                break

    elif mode == "packing" and len(asym_atoms) > 0:
        # Full unit-cell packing in [-0.04, 1.04]^3
        placed = []
        for op_idx, (rot, trans) in enumerate(op_mats):
            for base in asym_atoms:
                f0 = np.mod(rot @ base["frac"] + trans, 1.0)
                shifts_x = [0, 1] if f0[0] <= 0.04 else ([0, -1] if f0[0] >= 0.96 else [0])
                shifts_y = [0, 1] if f0[1] <= 0.04 else ([0, -1] if f0[1] >= 0.96 else [0])
                shifts_z = [0, 1] if f0[2] <= 0.04 else ([0, -1] if f0[2] >= 0.96 else [0])
                for sx in shifts_x:
                    for sy in shifts_y:
                        for sz in shifts_z:
                            f_cand = f0 + np.array([sx, sy, sz], dtype=np.float64)
                            c_cand = m @ f_cand
                            if _is_duplicate(c_cand, placed):
                                continue
                            is_orig = op_idx == 0 and sx == 0 and sy == 0 and sz == 0
                            placed.append(
                                {
                                    **base,
                                    "id": base["id"] if is_orig else f"{base['label']}_p{op_idx}_{sx}_{sy}_{sz}",
                                    "label": base["label"],
                                    "frac": f_cand,
                                    "cart": c_cand,
                                    "ellipsoid": base["ellipsoid"] if is_orig else _transform_ellipsoid(base["ellipsoid"], rot),
                                    "symop_index": op_idx,
                                    "is_asymmetric": is_orig,
                                }
                            )
                            if len(placed) >= 900:
                                break
                        if len(placed) >= 900:
                            break
                    if len(placed) >= 900:
                        break
                if len(placed) >= 900:
                    break
            if len(placed) >= 900:
                break

    # Compute PART-aware covalent & coordination bonds
    bonds: list[dict[str, Any]] = []
    n_placed = len(placed)
    if n_placed > 1:
        coords = np.array([a["cart"] for a in placed], dtype=np.float64)
        for i in range(n_placed):
            ai = placed[i]
            diffs = coords[i + 1 :] - coords[i]
            dists = np.linalg.norm(diffs, axis=1)
            for offset in np.where((dists >= 0.45) & (dists <= 3.35))[0]:
                j = i + 1 + int(offset)
                aj = placed[j]
                if parts_mutually_exclusive(ai["part"], aj["part"]):
                    continue
                cutoff, is_metal = _bond_cutoff(ai["element"], aj["element"])
                d = float(dists[offset])
                if d <= cutoff:
                    bonds.append(
                        {
                            "a": ai["id"],
                            "b": aj["id"],
                            "length_angstrom": round(d, 4),
                            "is_metal_coord": is_metal,
                            "part": ai["part"] if ai["part"] != 0 else aj["part"],
                        }
                    )

    # Annotate Q peaks against asymmetric atoms (with periodic minimum image) + optional ledger
    q_peaks_out: list[dict[str, Any]] = []
    asym_fracs = [a["frac"] for a in asym_atoms]
    for q in model.q_peaks:
        q_frac = np.array([float(q.x), float(q.y), float(q.z)], dtype=np.float64)
        q_cart = m @ q_frac
        nearest_label: str | None = None
        nearest_el: str | None = None
        nearest_dist: float | None = None
        for a, af in zip(asym_atoms, asym_fracs):
            df = q_frac - af
            df = df - np.round(df)
            d = float(np.linalg.norm(m @ df))
            if nearest_dist is None or d < nearest_dist:
                nearest_dist = d
                nearest_label = a["label"]
                nearest_el = a["element"]
        if nearest_dist is not None and nearest_dist < 0.70:
            cat = "on_atom"
        elif nearest_dist is not None and nearest_el in METALS and nearest_dist < 1.35:
            cat = "metal_ripple"
        elif nearest_dist is not None and nearest_dist <= 2.35:
            cat = "bonded_candidate"
        else:
            cat = "isolated"
        ledger_entry = (q_ledger_records or {}).get(q.label, {})
        q_peaks_out.append(
            {
                "id": q.label,
                "label": q.label,
                "height_e_a3": round(float(q.height), 3),
                "frac": [round(float(v), 5) for v in q_frac.tolist()],
                "cart": [round(float(v), 4) for v in q_cart.tolist()],
                "nearest_atom": nearest_label,
                "nearest_distance": round(nearest_dist, 3) if nearest_dist is not None else None,
                "category": str(ledger_entry.get("category") or cat),
                "ledger_status": str(ledger_entry.get("status") or "listed"),
                "rounds_seen": int(ledger_entry.get("rounds_seen") or 1),
            }
        )

    # Serialize atoms cleanly
    atoms_out = [
        {
            "id": a["id"],
            "label": a["label"],
            "element": a["element"],
            "atomic_number": a["atomic_number"],
            "frac": [round(float(v), 5) for v in a["frac"].tolist()],
            "cart": [round(float(v), 4) for v in a["cart"].tolist()],
            "occupancy": a["occupancy"],
            "occupancy_code": a["occupancy_code"],
            "part": a["part"],
            "is_anisotropic": a["is_anisotropic"],
            "u_iso": a["u_iso"],
            "u_ij": a["u_ij"],
            "ellipsoid": a["ellipsoid"],
            "symop_index": a["symop_index"],
            "is_asymmetric": a["is_asymmetric"],
            "is_metal": a["is_metal"],
            "is_heavy_atom": a["is_heavy_atom"],
            "confidence": a["confidence"],
            "top_predictions": a["top_predictions"],
            "color_hex": a["color_hex"],
            "covalent_radius": a["covalent_radius"],
            "display_radius": a["display_radius"],
        }
        for a in placed
    ]

    # Merge .res REM R-factors with supplied metrics
    rf = model.r_factors
    merged_metrics: dict[str, Any] = {
        "r1": rf.r1_observed if rf and rf.r1_observed is not None else None,
        "r1_all": rf.r1_all if rf and rf.r1_all is not None else None,
        "wr2": rf.wr2 if rf and rf.wr2 is not None else None,
        "goof": rf.goof if rf and rf.goof is not None else None,
        "n_parameters": rf.n_parameters if rf and rf.n_parameters is not None else None,
        "n_restraints": rf.n_restraints if rf and rf.n_restraints is not None else None,
        "residual_max": rf.highest_peak if rf and rf.highest_peak is not None else (
            max((q["height_e_a3"] for q in q_peaks_out), default=None)
        ),
        "residual_min": rf.deepest_hole if rf and rf.deepest_hole is not None else None,
        "n_non_h": sum(1 for a in asym_atoms if a["element"] != "H"),
        "n_h": sum(1 for a in asym_atoms if a["element"] == "H"),
        "n_aniso": sum(1 for a in asym_atoms if a["element"] != "H" and a["is_anisotropic"]),
        "n_npd": sum(1 for a in asym_atoms if a["ellipsoid"] and a["ellipsoid"]["is_npd"]),
    }
    if metrics:
        for k, v in metrics.items():
            if v is not None:
                merged_metrics[k] = v

    return {
        "run_id": run_id,
        "revision_id": revision_id,
        "mode": mode,
        "unit_cell": {
            "a": round(float(cell.a), 4),
            "b": round(float(cell.b), 4),
            "c": round(float(cell.c), 4),
            "alpha": round(float(cell.alpha), 3),
            "beta": round(float(cell.beta), 3),
            "gamma": round(float(cell.gamma), 3),
            "volume": round(volume, 2),
            "frac_to_cart": [[round(float(v), 6) for v in row] for row in m.tolist()],
        },
        "symmetry": {
            "latt": header.latt,
            "symm": list(header.symm),
            "is_centrosymmetric": sym_info.is_centrosymmetric,
            "compatibility": sym_info.compatibility.value,
            "operator_count": len(op_mats),
        },
        "sfac": list(header.sfac),
        "atoms": atoms_out,
        "bonds": bonds,
        "q_peaks": q_peaks_out,
        "metrics": merged_metrics,
        "checklist": dict(checklist) if checklist is not None else None,
        "revisions": list(revisions),
        "has_density_source": has_density_source,
        "has_confidence": any_confidence,
        "scientifically_validated": False,
    }


def _build_gemmi_spacegroup(latt: int | None, symm: Sequence[str]):
    """Construct a gemmi.SpaceGroup from SHELX LATT + SYMM via exact symmetry operators."""
    import gemmi

    ops = expand_space_group(latt, list(symm)) if latt is not None else ()
    triplets: list[gemmi.Op] = []
    for op in ops:
        terms = []
        axes = ("x", "y", "z")
        for i in range(3):
            parts = []
            for j in range(3):
                val = int(op.rotation[i][j])
                if val == 1:
                    parts.append("+" + axes[j])
                elif val == -1:
                    parts.append("-" + axes[j])
            t = op.translation[i]
            if t != 0:
                sign = "+" if t > 0 else ""
                parts.append(f"{sign}{t.numerator}/{t.denominator}")
            expr = "".join(parts) or "0"
            if expr.startswith("+"):
                expr = expr[1:]
            terms.append(expr)
        triplets.append(gemmi.Op(",".join(terms)))
    if not triplets:
        return gemmi.find_spacegroup_by_name("P 1")
    sg = gemmi.find_spacegroup_by_ops(gemmi.GroupOps(triplets))
    return sg if sg is not None else gemmi.find_spacegroup_by_name("P 1")


def compute_electron_density_grid(
    res_path: Path,
    *,
    fcf_path: Path | None = None,
    hkl_path: Path | None = None,
    map_type: Literal["fofc", "2fofc"] = "fofc",
    max_dim: int = 44,
) -> dict[str, Any]:
    """Compute a genuine 3D crystallographic FFT electron density grid (Fo-Fc or 2Fo-Fc) via gemmi.

    Supports both SHELXL LIST 6 .fcf (direct F_calc + phase_calc) and LIST 4 .fcf / raw .hkl
    by calculating exact structure factors F_c from the .res model via gemmi.StructureFactorCalculatorX!
    """
    import gemmi

    model = read_res(res_path)
    header = model.header
    cell_h = header.cell
    if cell_h is None:
        raise ValueError("Unit cell missing in .res")
    m, _, volume, _ = cell_matrices(
        cell_h.a, cell_h.b, cell_h.c, cell_h.alpha, cell_h.beta, cell_h.gamma
    )
    g_cell = gemmi.UnitCell(cell_h.a, cell_h.b, cell_h.c, cell_h.alpha, cell_h.beta, cell_h.gamma)
    sg = _build_gemmi_spacegroup(header.latt, header.symm)

    # Bound reflections to the display FFT grid Nyquist box (|h|,|k|,|l| < max_dim//2) for instant speed on 100k+ HKL files
    idx_cap = max(8, max_dim // 2)
    hkls: list[tuple[int, int, int]] = []
    f_obs_list: list[float] = []
    f_calc_list: list[float] = []
    phi_deg_list: list[float] = []
    has_direct_phase = False
    source_tag = "gemmi_fft"

    if fcf_path is not None and fcf_path.is_file():
        doc = gemmi.cif.read_file(str(fcf_path))
        block = doc.sole_block()
        table = block.find(
            "_refln_",
            [
                "index_h",
                "index_k",
                "index_l",
                "?F_squared_meas",
                "?F_meas",
                "?F_calc",
                "?phase_calc",
            ],
        )
        for row in table:
            try:
                h, k, l = int(row[0]), int(row[1]), int(row[2])
            except Exception:
                continue
            if abs(h) >= idx_cap or abs(k) >= idx_cap or abs(l) >= idx_cap:
                continue
            if row.has(3):
                fo2 = float(row[3])
                fo = math.sqrt(max(fo2, 0.0))
            elif row.has(4):
                fo = max(float(row[4]), 0.0)
            else:
                continue
            hkls.append((h, k, l))
            f_obs_list.append(fo)
            if row.has(5) and row.has(6):
                has_direct_phase = True
                f_calc_list.append(float(row[5]))
                phi_deg_list.append(float(row[6]))
        source_tag = "fcf_list6" if has_direct_phase else "fcf_list4_gemmi_fc"

    if not hkls and hkl_path is not None and hkl_path.is_file():
        accum: dict[tuple[int, int, int], list[float]] = {}
        for line in hkl_path.read_text(errors="ignore").splitlines():
            if len(line) < 20:
                continue
            try:
                h = int(line[0:4])
                k = int(line[4:8])
                l = int(line[8:12])
                if h == 0 and k == 0 and l == 0:
                    break
                if abs(h) >= idx_cap or abs(k) >= idx_cap or abs(l) >= idx_cap:
                    continue
                inten = float(line[12:20])
                accum.setdefault((h, k, l), []).append(inten)
            except ValueError:
                continue
        for hkl_key, vals in accum.items():
            hkls.append(hkl_key)
            f_obs_list.append(math.sqrt(max(float(np.mean(vals)), 0.0)))
        source_tag = "hkl_gemmi_fc"

    if not hkls:
        raise ValueError("No reflections available in .fcf or .hkl for density calculation")

    # Keep lowest-resolution 8,000 reflections if huge cell so FFT renders in <200ms
    if len(hkls) > 8000:
        order = sorted(range(len(hkls)), key=lambda i: hkls[i][0]**2 + hkls[i][1]**2 + hkls[i][2]**2)[:8000]
        hkls = [hkls[i] for i in order]
        f_obs_list = [f_obs_list[i] for i in order]
        if has_direct_phase:
            f_calc_list = [f_calc_list[i] for i in order]
            phi_deg_list = [phi_deg_list[i] for i in order]

    # 2. If phases are not in .fcf (LIST 4 or .hkl), compute exact symmetry-expanded F_c + phi_c via gemmi!
    ops_sym = expand_space_group(header.latt, header.symm) if header.latt is not None else ()
    op_mats = [_apply_symop_matrix(op) for op in ops_sym] if ops_sym else [(np.eye(3), np.zeros(3))]
    if not has_direct_phase:
        st = gemmi.SmallStructure()
        st.cell = g_cell
        st.spacegroup_hm = "P 1"
        m_inv_norms = np.linalg.norm(np.linalg.inv(m), axis=1)
        for atom in model.atoms:
            el_obj = gemmi.Element(model.element_of(atom).strip().capitalize())
            f0 = np.array([float(atom.x), float(atom.y), float(atom.z)], dtype=np.float64)
            occ_val = float(atom.occupancy_code)
            occ = occ_val - 10.0 if occ_val > 5.0 else (abs(occ_val) if occ_val != 0 else 1.0)
            occ = max(0.005, min(1.0, occ))
            u_eq, _ = compute_ortep_ellipsoid(atom.u_values, m, m_inv_norms)
            u_iso = max(0.005, min(0.5, float(u_eq)))
            for idx_op, (rot, trans) in enumerate(op_mats):
                fi = rot @ f0 + trans
                site = gemmi.SmallStructure.Site()
                site.label = f"{atom.label}_{idx_op}"
                site.element = el_obj
                site.fract = gemmi.Fractional(float(fi[0]), float(fi[1]), float(fi[2]))
                site.occ = occ
                site.u_iso = u_iso
                st.sites.append(site)
        calc = gemmi.StructureFactorCalculatorX(st.cell)
        fc_complex = [calc.calculate_sf_from_small_structure(st, hkl) for hkl in hkls]
        f_calc_arr = np.array([abs(z) for z in fc_complex], dtype=np.float64)
        phi_rad_arr = np.array([math.atan2(z.imag, z.real) for z in fc_complex], dtype=np.float64)
    else:
        f_calc_arr = np.array(f_calc_list, dtype=np.float64)
        phi_rad_arr = np.radians(np.array(phi_deg_list, dtype=np.float64))

    f_obs_arr = np.array(f_obs_list, dtype=np.float64)
    # Least-squares linear scale factor k = sum(Fo * Fc) / sum(Fo^2) so Fo is on absolute Fc scale
    denom = float(np.dot(f_obs_arr, f_obs_arr))
    scale = float(np.dot(f_obs_arr, f_calc_arr) / denom) if denom > 1e-12 else 1.0
    f_obs_scaled = f_obs_arr * scale

    if map_type == "fofc":
        amp = f_obs_scaled - f_calc_arr
    else:
        amp = 2.0 * f_obs_scaled - f_calc_arr

    # 3. Choose compact FFT grid (<= max_dim per axis, compatible with SG symmetries)
    h_max = max(abs(h) for h, _, _ in hkls)
    k_max = max(abs(k) for _, k, _ in hkls)
    l_max = max(abs(l) for _, _, l in hkls)
    nx = min(max_dim, max(24, min(max_dim, 2 * h_max + 2)))
    ny = min(max_dim, max(24, min(max_dim, 2 * k_max + 2)))
    nz = min(max_dim, max(24, min(max_dim, 2 * l_max + 2)))
    nx = int(min(max_dim, max(24, ((nx + 3) // 4) * 4)))
    ny = int(min(max_dim, max(24, ((ny + 3) // 4) * 4)))
    nz = int(min(max_dim, max(24, ((nz + 3) // 4) * 4)))

    # Assemble full P1 reciprocal grid by expanding all space-group symmetry ops + Friedel mates
    f_grid = np.zeros((nx, ny, nz), dtype=np.complex64)
    half_x, half_y, half_z = nx // 2, ny // 2, nz // 2

    for (h, k, l), a_val, phi in zip(hkls, amp, phi_rad_arr):
        if not math.isfinite(a_val):
            continue
        h_vec = np.array([h, k, l], dtype=np.float64)
        base_sf = a_val * complex(math.cos(phi), math.sin(phi))
        for rot, trans in op_mats:
            hr = np.rint(h_vec @ rot).astype(int)
            phase_shift = -2.0 * math.pi * float(np.dot(h_vec, trans))
            sf_rot = base_sf * complex(math.cos(phase_shift), math.sin(phase_shift))
            for sign, sf_val in ((1, sf_rot), (-1, sf_rot.conjugate())):
                hh, kk, ll = int(sign * hr[0]), int(sign * hr[1]), int(sign * hr[2])
                if abs(hh) < half_x and abs(kk) < half_y and abs(ll) < half_z:
                    f_grid[hh % nx, kk % ny, ll % nz] = sf_val

    # Crystallographic Fourier synthesis rho(x) = (1/V) sum_h F(h) exp(-2pi i h.x)
    rho = (np.fft.fftn(f_grid).real / max(volume, 1.0)).astype(np.float32)
    mean = float(np.mean(rho))
    sigma = float(np.std(rho))
    if sigma < 1e-8:
        sigma = 1.0
    raw_bytes = np.ascontiguousarray(rho, dtype="<f4").tobytes()
    return {
        "map_type": map_type,
        "source": source_tag,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "mean": round(mean, 5),
        "sigma": round(sigma, 5),
        "min_val": round(float(np.min(rho)), 4),
        "max_val": round(float(np.max(rho)), 4),
        "frac_to_cart": [[round(float(v), 6) for v in row] for row in m.tolist()],
        "values_b64_f32": base64.b64encode(raw_bytes).decode("ascii"),
    }


def extract_alert_atoms(message: str, known_labels: Sequence[str]) -> list[str]:
    """Match crystallographic atom labels mentioned inside a PLATON checkCIF alert line."""
    if not message or not known_labels:
        return []
    label_map = {lbl.casefold(): lbl for lbl in known_labels}
    found: list[str] = []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_']*", message):
        hit = label_map.get(tok.casefold())
        if hit and hit not in found:
            found.append(hit)
    return found


# ---------------------------------------------------------------------------
# Interactive .res Mutators (always produce clean, SHELXL-ready .ins text)
# ---------------------------------------------------------------------------

def _rebuild_shelx_file(
    res_path: Path,
    *,
    sfac: Sequence[str],
    unit: Sequence[float] | None,
    atom_lines: Sequence[str],
    extra_instructions_before_atoms: Sequence[str] = (),
    strip_instructions: set[str] | None = None,
) -> str:
    """Reassemble a valid SHELXL .ins from an existing .res preserving header/FVAR/HKLF."""
    strip = {s.upper() for s in (strip_instructions or set())}
    raw_lines = list(logical_lines(res_path))
    header_out: list[str] = []
    tail_out: list[str] = []
    in_atoms = False
    in_tail = False
    atom_labels = {a.label.casefold() for a in read_res(res_path).atoms}
    q_labels = {q.label.casefold() for q in read_res(res_path).q_peaks}

    for line in raw_lines:
        inst = line.instruction.upper()
        if inst == "END":
            break
        if inst == "HKLF":
            in_tail = True
            tail_out.extend(line.raw_lines)
            continue
        if in_tail:
            tail_out.extend(line.raw_lines)
            continue
        if inst == "SFAC":
            header_out.append("SFAC " + " ".join(sfac))
            continue
        if inst == "UNIT" and unit is not None:
            header_out.append("UNIT " + " ".join(f"{v:g}" for v in unit))
            continue
        if inst in strip:
            continue
        first_tok = line.tokens[0].casefold() if line.tokens else ""
        if first_tok in atom_labels or first_tok in q_labels or inst in {"PART", "AFIX"}:
            in_atoms = True
            continue
        if not in_atoms:
            header_out.extend(line.raw_lines)
        else:
            # Preserve restraints/WGHT/FVAR that appeared before atoms or keep after header
            if inst in {"DFIX", "DANG", "SAME", "FLAT", "SIMU", "DELU", "RIGU", "EADP", "ISOR", "EXYZ"}:
                header_out.extend(line.raw_lines)

    if not tail_out:
        tail_out = ["HKLF 4"]
    return (
        "\n".join(
            [
                *header_out,
                *extra_instructions_before_atoms,
                *atom_lines,
                *tail_out,
                "END",
            ]
        )
        + "\n"
    )


def _format_atom_line(atom: ResAtom, *, sfac_index: int | None = None, force_iso: bool = False) -> str:
    idx = sfac_index if sfac_index is not None else atom.sfac_index
    if len(atom.u_values) == 6 and not force_iso:
        u11, u22, u33, u23, u13, u12 = atom.u_values
        return (
            f"{atom.label:<6s} {idx:d} {atom.x:10.6f} {atom.y:10.6f} {atom.z:10.6f} "
            f"{atom.occupancy_code:10.5f} {u11:8.5f} {u22:8.5f} =\n"
            f"    {u33:8.5f} {u23:8.5f} {u13:8.5f} {u12:8.5f}"
        )
    u_val = float(atom.u_values[0]) if atom.u_values else 0.04
    if len(atom.u_values) == 6:
        u_val = max(0.01, sum(atom.u_values[:3]) / 3.0)
    return (
        f"{atom.label:<6s} {idx:d} {atom.x:10.6f} {atom.y:10.6f} {atom.z:10.6f} "
        f"{atom.occupancy_code:10.5f} {u_val:8.5f}"
    )


def _emit_atoms_with_parts(atoms: Sequence[tuple[ResAtom, int | None]], *, force_iso: bool = False) -> list[str]:
    lines: list[str] = []
    cur_part = 0
    for atom, override_sfac in atoms:
        p = int(atom.part or 0)
        if p != cur_part:
            lines.append(f"PART {p}")
            cur_part = p
        lines.append(_format_atom_line(atom, sfac_index=override_sfac, force_iso=force_iso))
    if cur_part != 0:
        lines.append("PART 0")
    return lines


def mutate_reassign_element(res_path: Path, atom_labels: Sequence[str], new_element: str) -> str:
    model = read_res(res_path)
    el = new_element.strip().capitalize()
    if el not in ATOMIC_NUMBERS:
        raise ValueError(f"Unknown chemical element: {new_element}")
    sfac = list(model.header.sfac)
    unit = list(model.header.unit) if model.header.unit else None
    if el in sfac:
        new_idx = sfac.index(el) + 1
    else:
        sfac.append(el)
        if unit is not None:
            unit.append(max(1.0, float(len(atom_labels))))
        new_idx = len(sfac)
    targets = {lbl.casefold() for lbl in atom_labels}
    pairs = [
        (a, new_idx if a.label.casefold() in targets else None)
        for a in model.atoms
    ]
    return _rebuild_shelx_file(res_path, sfac=sfac, unit=unit, atom_lines=_emit_atoms_with_parts(pairs))


def mutate_delete_atoms(res_path: Path, atom_labels: Sequence[str]) -> str:
    model = read_res(res_path)
    targets = {lbl.casefold() for lbl in atom_labels}
    kept = [(a, None) for a in model.atoms if a.label.casefold() not in targets]
    if not kept:
        raise ValueError("Cannot delete all atoms from the structure")
    return _rebuild_shelx_file(
        res_path,
        sfac=model.header.sfac,
        unit=model.header.unit,
        atom_lines=_emit_atoms_with_parts(kept),
    )


def mutate_promote_q_peak(res_path: Path, q_label: str, new_element: str) -> str:
    model = read_res(res_path)
    el = new_element.strip().capitalize()
    if el not in ATOMIC_NUMBERS:
        raise ValueError(f"Unknown chemical element: {new_element}")
    q_match = next((q for q in model.q_peaks if q.label.casefold() == q_label.casefold()), None)
    if q_match is None:
        raise ValueError(f"Q-peak not found: {q_label}")
    sfac = list(model.header.sfac)
    unit = list(model.header.unit) if model.header.unit else None
    if el in sfac:
        sfac_idx = sfac.index(el) + 1
    else:
        sfac.append(el)
        if unit is not None:
            unit.append(4.0)
        sfac_idx = len(sfac)
    existing_labels = {a.label.casefold() for a in model.atoms}
    idx = 1
    while f"{el}{idx}".casefold() in existing_labels:
        idx += 1
    new_atom = ResAtom(
        label=f"{el}{idx}",
        sfac_index=sfac_idx,
        x=q_match.x,
        y=q_match.y,
        z=q_match.z,
        occupancy_code=11.0,
        u_values=(0.04,),
        part=0,
    )
    pairs = [(a, None) for a in model.atoms] + [(new_atom, sfac_idx)]
    return _rebuild_shelx_file(res_path, sfac=sfac, unit=unit, atom_lines=_emit_atoms_with_parts(pairs))


def mutate_toggle_anis(res_path: Path) -> str:
    model = read_res(res_path)
    any_aniso = any(len(a.u_values) == 6 for a in model.atoms if model.element_of(a) != "H")
    pairs = [(a, None) for a in model.atoms]
    if any_aniso:
        # Convert anisotropic atoms back to isotropic
        return _rebuild_shelx_file(
            res_path,
            sfac=model.header.sfac,
            unit=model.header.unit,
            atom_lines=_emit_atoms_with_parts(pairs, force_iso=True),
            strip_instructions={"ANIS"},
        )
    return _rebuild_shelx_file(
        res_path,
        sfac=model.header.sfac,
        unit=model.header.unit,
        atom_lines=_emit_atoms_with_parts(pairs, force_iso=False),
        extra_instructions_before_atoms=["ANIS"],
        strip_instructions={"ANIS"},
    )


def mutate_invert_hand(res_path: Path) -> str:
    return invert_model_coordinates(res_path)


def mutate_split_disorder(
    res_path: Path,
    *,
    atom_labels: Sequence[str] = (),
    template_name: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run Stage 4 disorder splitting (automatic ADP/Q-peak proposal or targeted atom split)."""
    import tempfile

    model = read_res(res_path)
    if not atom_labels:
        proposal = propose_disorder_splits(model, policy=DisorderPolicy())
        if proposal.components:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "disorder.ins"
                apply_disorder_proposal(model, proposal, dest)
                ins_text = dest.read_text(encoding="utf-8")
            return ins_text, {
                "mode": "automatic_proposal",
                "components": len(proposal.components),
                "restraints_added": len(proposal.restraints),
                "template_detected": [c.template_name for c in proposal.components],
            }
        raise ValueError("No automatic disorder candidates detected; select one or more atoms to split manually.")
    targets = {lbl.casefold() for lbl in atom_labels}
    selected = [a for a in model.atoms if a.label.casefold() in targets]
    if not selected:
        raise ValueError("Selected atom(s) not found in model")
    # Build linked FVAR (0.75:0.25) manual PART 1 / PART 2 split + SIMU/DELU stabilization
    fvar_vals = list(model.header.fvar) if getattr(model.header, "fvar", None) else [1.0]
    fvar_idx = len(fvar_vals) + 1
    fvar_vals.append(0.75)
    occ_major = float(fvar_idx * 10 + 1.0)
    occ_minor = float(-(fvar_idx * 10 + 1.0))

    lines: list[str] = []
    kept = [a for a in model.atoms if a.label.casefold() not in targets]
    lines.extend(_emit_atoms_with_parts([(a, None) for a in kept]))
    lines.append("PART 1")
    for a in selected:
        a1 = ResAtom(
            label=f"{a.label}A",
            sfac_index=a.sfac_index,
            x=a.x + 0.012,
            y=a.y + 0.008,
            z=a.z,
            occupancy_code=occ_major,
            u_values=(0.04,),
            part=1,
        )
        lines.append(_format_atom_line(a1, force_iso=True))
    lines.append("PART 2")
    for a in selected:
        a2 = ResAtom(
            label=f"{a.label}B",
            sfac_index=a.sfac_index,
            x=a.x - 0.012,
            y=a.y - 0.008,
            z=a.z,
            occupancy_code=occ_minor,
            u_values=(0.04,),
            part=2,
        )
        lines.append(_format_atom_line(a2, force_iso=True))
    lines.append("PART 0")
    restraints = ["SIMU 0.04 0.08 1.7", "DELU 0.01 0.01"]
    if template_name:
        restraints.append(f"REM Manual disorder template requested: {template_name}")
    restraints.append("FVAR " + " ".join(f"{v:.5f}" for v in fvar_vals))
    ins_text = _rebuild_shelx_file(
        res_path,
        sfac=model.header.sfac,
        unit=model.header.unit,
        atom_lines=lines,
        extra_instructions_before_atoms=restraints,
        strip_instructions={"FVAR"},
    )
    return ins_text, {
        "mode": "manual_atom_split",
        "split_atoms": [a.label for a in selected],
        "fvar_index": fvar_idx,
        "initial_occupancies": [0.75, 0.25],
    }
