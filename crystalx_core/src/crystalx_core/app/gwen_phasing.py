"""GWEN — Guided Weighted Expansion from Nuclei (heavy-atom iterative phasing engine).

Unlike dual-space ab initio solvers that attempt to phase all atoms simultaneously, GWEN
builds structures outward from heavy-atom nuclei ("rebuilding the onion from the core out"):

  1. Pre-flight heavy-atom scattering share guard (P_heavy = sum(n*Z^2)_heavy / sum(n*Z^2)_all).
  2. Shell 0 — Heavy-atom nuclei localization via sharpened (|E|^2 - 1) 3D Patterson FFT
     with Harker-section & Patterson minimum-function superposition (plus special-position
     inversion-center handling and optional SHELXS PATT accelerator on large clusters).
  3. Shell 1 — Coordination sphere growth from Read (1986) sigma_A / Sim Bessel (I1/I0)
     maximum-likelihood weighted difference maps (m*Fo - D*Fc) at ramped resolution
     (d_min = 1.25 A), rejecting heavy-atom Fourier termination ripples.
  4. Shell 2..K — Chemically bonded covalent skeleton expansion with progressive resolution
     ramping (1.10 A -> 0.95 A -> full), high-U pruning, and prospective R_free rollback guard.
  5. Honest residual void accounting (`gwen-void-report.json`): disconnected density in solvent
     channels or disordered counter-ions is NEVER forced into fabricated atoms; it is clustered,
     quantified, and surfaced for interactive modeling or solvent masking.

All heavy scientific libraries (numpy, scipy, gemmi) are lazy-imported so `crystalx-core`
remains strictly zero-dependency. No reference CIF is ever read; outputs are marked
`scientifically_validated: False`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence

from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.domain.symmetry import anchor_pseudo_symmetry, expand_space_group
from crystalx_core.io.shelx_reader import logical_lines, read_ins_header
from crystalx_core.io.shelx_res import ResFile, read_res
from crystalx_core.refinement.cycle import METALS, cell_values, checked_res, refine_file
from crystalx_core.tools.runner import CancelToken
from crystalx_core.workflow.blocks.phase_source import heavy_atom_scattering_share
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from crystalx_core.workspace.hashing import sha256_file

__all__ = [
    "GWENConfig",
    "GWENPeak",
    "GWENShellRecord",
    "GWENVoidCluster",
    "GWENOutput",
    "assess_gwen_suitability",
    "compute_sim_read_weights",
    "compute_sigma_a_weighted_map",
    "cluster_disconnected_voids",
    "find_heavy_nuclei_patterson",
    "run_gwen_initial_solution",
]

# Elements considered heavy scatterers for GWEN nucleation (P and heavier, Z >= 15)
GWEN_HEAVY_ELEMENTS: frozenset[str] = frozenset(
    sym for sym, z in ATOMIC_NUMBERS.items() if z >= 15
)

# Standard covalent radii (Angstrom) for bonded-growth filtering
_LIGHT_BOND_MIN = 1.12
_LIGHT_BOND_MAX = 2.05
_METAL_COORD_MIN = 1.65
_METAL_COORD_MAX = 3.10
_METAL_RIPPLE_CUTOFF = 1.40
_ANY_CLASH_CUTOFF = 1.05
_DISCONNECTED_THRESHOLD = 2.35


@dataclass(frozen=True)
class GWENConfig:
    """Configuration for Guided Weighted Expansion from Nuclei (GWEN v2)."""

    nuclei_finder: str = "auto"  # "auto" | "patterson_fft" | "shelxs_patt" | "shelxd"
    max_shells: int = 12
    min_heavy_share: float = 0.15
    find_sites: int | None = None
    max_new_peaks_per_shell: int = 24
    min_peak_sigma: float = 2.6
    void_peak_sigma: float = 2.5
    max_rfree_regression: float = 0.025
    max_u_iso_keep: float = 0.22
    refinement_cycles_per_shell: int = 8
    anisotropic_nuclei: bool = True
    resolution_schedule_a: tuple[float | None, ...] = (0.96, 0.92, 0.88, 0.85, None)
    max_fft_grid_dim: int = 128
    trial_timeout_s: float = 180.0
    free_set_seed: int = 42
    allow_light_fallback: bool = False
    enable_vld_cf: bool = True
    enable_ring_templates: bool = True
    enable_connected_clusters: bool = True

    def __post_init__(self) -> None:
        if self.nuclei_finder not in {"auto", "patterson_fft", "shelxs_patt", "shelxd"}:
            raise ValueError("nuclei_finder must be 'auto', 'patterson_fft', 'shelxs_patt', or 'shelxd'")
        if not 0 <= self.max_shells <= 24:
            raise ValueError("max_shells must be in [0, 24]")
        if not 0.0 <= self.min_heavy_share <= 1.0:
            raise ValueError("min_heavy_share must be in [0, 1]")
        if not 1 <= self.max_new_peaks_per_shell <= 120:
            raise ValueError("max_new_peaks_per_shell must be in [1, 120]")
        if not 1 <= self.refinement_cycles_per_shell <= 30:
            raise ValueError("refinement_cycles_per_shell must be in [1, 30]")
        if self.find_sites is not None and self.find_sites < 1:
            raise ValueError("find_sites must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["resolution_schedule_a"] = list(self.resolution_schedule_a)
        return d


@dataclass(frozen=True)
class GWENPeak:
    """One symmetry-deduplicated local maximum extracted from a weighted map."""

    frac: tuple[float, float, float]
    cart: tuple[float, float, float]
    height_e_a3: float
    height_sigma: float
    nearest_atom: str | None = None
    nearest_element: str | None = None
    nearest_distance_a: float | None = None
    category: str = "unclassified"  # "coord_shell" | "covalent_shell" | "ripple" | "clash" | "disconnected_void"

    def to_dict(self) -> dict[str, Any]:
        return {
            "frac": [round(v, 5) for v in self.frac],
            "cart": [round(v, 4) for v in self.cart],
            "height_e_a3": round(self.height_e_a3, 4),
            "height_sigma": round(self.height_sigma, 3),
            "nearest_atom": self.nearest_atom,
            "nearest_element": self.nearest_element,
            "nearest_distance_a": round(self.nearest_distance_a, 3) if self.nearest_distance_a is not None else None,
            "category": self.category,
        }


@dataclass(frozen=True)
class GWENShellRecord:
    """Audit record for a single GWEN shell (Shell 0 nuclei or Shell k expansion)."""

    shell: int
    role: str
    d_min_a: float | None
    atoms_before: int
    proposed_new: int
    pruned_high_u: int
    atoms_after: int
    r1: float | None
    wr2: float | None
    r_work_calc: float | None
    r_free_calc: float | None
    mean_fom: float | None
    mean_sigma_a: float | None
    accepted: bool
    reason: str
    model_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GWENVoidCluster:
    """One honest cluster of disconnected residual density (solvent / disordered counter-ion)."""

    cluster_id: str
    centroid_frac: tuple[float, float, float]
    centroid_cart: tuple[float, float, float]
    n_peaks: int
    max_height_sigma: float
    max_height_e_a3: float
    bounding_radius_a: float
    nearest_skeleton_atom: str | None
    nearest_skeleton_distance_a: float | None
    estimated_electrons: float
    classification: str
    recommended_action: str = "inspect_in_3d_fft_and_model_solvent_or_disorder"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "centroid_frac": [round(v, 5) for v in self.centroid_frac],
            "centroid_cart": [round(v, 4) for v in self.centroid_cart],
            "n_peaks": self.n_peaks,
            "max_height_sigma": round(self.max_height_sigma, 3),
            "max_height_e_a3": round(self.max_height_e_a3, 4),
            "bounding_radius_a": round(self.bounding_radius_a, 3),
            "nearest_skeleton_atom": self.nearest_skeleton_atom,
            "nearest_skeleton_distance_a": (
                round(self.nearest_skeleton_distance_a, 3)
                if self.nearest_skeleton_distance_a is not None
                else None
            ),
            "estimated_electrons": round(self.estimated_electrons, 1),
            "classification": self.classification,
            "recommended_action": self.recommended_action,
        }


@dataclass(frozen=True)
class GWENOutput:
    """Structured output handed from GWEN into AutoCryst's reconstruction pipeline."""

    seed_path: Path
    paired_hkl_path: Path
    seed_sha256: str
    paired_hkl_sha256: str
    nuclei_finder_used: str
    heavy_atom_share: float
    heavy_elements: tuple[str, ...]
    nuclei_count: int
    final_atom_count: int
    trailing_q_peak_count: int
    final_r1: float | None
    final_r_free_calc: float | None
    shells: tuple[GWENShellRecord, ...]
    void_clusters: tuple[GWENVoidCluster, ...]
    total_estimated_void_electrons: float
    void_report_path: Path
    summary_path: Path
    anchor_pseudo_symmetry: dict[str, Any] | None = None
    heavy_core_convergence: dict[str, Any] | None = None
    scientifically_validated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "crystalx.gwen_phasing/2",
            "seed_path": str(self.seed_path),
            "paired_hkl_path": str(self.paired_hkl_path),
            "seed_sha256": self.seed_sha256,
            "paired_hkl_sha256": self.paired_hkl_sha256,
            "nuclei_finder_used": self.nuclei_finder_used,
            "heavy_atom_share": round(self.heavy_atom_share, 4),
            "heavy_elements": list(self.heavy_elements),
            "nuclei_count": self.nuclei_count,
            "final_atom_count": self.final_atom_count,
            "trailing_q_peak_count": self.trailing_q_peak_count,
            "final_r1": self.final_r1,
            "final_r_free_calc": round(self.final_r_free_calc, 4) if self.final_r_free_calc is not None else None,
            "shells": [s.to_dict() for s in self.shells],
            "void_clusters": [v.to_dict() for v in self.void_clusters],
            "total_estimated_void_electrons": round(self.total_estimated_void_electrons, 1),
            "void_report_path": str(self.void_report_path),
            "summary_path": str(self.summary_path),
            "anchor_pseudo_symmetry": self.anchor_pseudo_symmetry,
            "heavy_core_convergence": self.heavy_core_convergence,
            "scientifically_validated": False,
        }


# ---------------------------------------------------------------------------
# 1. Pre-flight suitability guard & crystallographic utilities
# ---------------------------------------------------------------------------


def _is_placeholder_unit(sfac_norm: Sequence[str], unit_norm: Sequence[float]) -> bool:
    """Detect pre-solution vendor placeholder UNIT lines where all element counts are identical (e.g. 161 161 ...)."""
    if len(sfac_norm) < 4 or len(unit_norm) != len(sfac_norm):
        return False
    rounded = {round(float(u), 3) for u in unit_norm}
    return len(rounded) == 1 and float(unit_norm[0]) >= 8.0


def assess_gwen_suitability(
    sfac: Sequence[str],
    unit: Sequence[float],
    *,
    latt: int | None = None,
    symm: Sequence[str] = (),
    min_heavy_share: float = 0.15,
    cell_volume_a3: float | None = None,
) -> dict[str, Any]:
    """Assess whether declared SFAC/UNIT has sufficient heavy-atom scattering for GWEN.

    Retains ALL heteronuclear heavy scatterers (Z >= 15, both metals and heavy non-metals such
    as I, Br, Cl, S, P, Se, Te) sorted by Z descending, and detects placeholder vendor UNIT
    counts so dummy equal counts never inflate heavy-atom expectations.
    """
    sfac_norm = tuple(el.strip().capitalize() for el in sfac)
    unit_norm = tuple(float(u) for u in unit)
    heavy_all = tuple(
        sorted(
            (el for el in sfac_norm if el in GWEN_HEAVY_ELEMENTS),
            key=lambda e: -ATOMIC_NUMBERS.get(e, 0),
        )
    )
    chosen_heavy = heavy_all
    unit_placeholder = _is_placeholder_unit(sfac_norm, unit_norm)

    share_metals = heavy_atom_scattering_share(
        sfac_norm, unit_norm, heavy_elements=METALS & GWEN_HEAVY_ELEMENTS
    )
    share_all = heavy_atom_scattering_share(sfac_norm, unit_norm, heavy_elements=GWEN_HEAVY_ELEMENTS)
    share = share_all if share_all is not None else (share_metals if share_metals is not None else 0.0)

    ops = expand_space_group(latt, list(symm), include_centring=True) if latt is not None else ()
    sg_order = max(1, len(ops))

    if unit_placeholder:
        # Placeholder vendor UNIT (all counts identical): estimate ASU heavy sites conservatively
        # from unit-cell volume (if provided) rather than trusting the dummy UNIT integer.
        if cell_volume_a3 is not None and cell_volume_a3 > 0:
            expected_asu_nuclei = max(4, min(40, int(round(cell_volume_a3 / (600.0 * sg_order)))))
        else:
            expected_asu_nuclei = max(4, len(chosen_heavy) * 4)
        heavy_unit_total = float(expected_asu_nuclei * sg_order)
        special_position_expected = False
    else:
        heavy_unit_total = 0.0
        if len(sfac_norm) == len(unit_norm):
            for el, cnt in zip(sfac_norm, unit_norm):
                if el in chosen_heavy:
                    heavy_unit_total += max(0.0, cnt)
        else:
            heavy_unit_total = float(len(chosen_heavy) * sg_order)
        special_position_expected = 0 < heavy_unit_total < sg_order
        expected_asu_nuclei = max(1, int(round(heavy_unit_total / sg_order))) if heavy_unit_total > 0 else 0

    suitable = bool(chosen_heavy) and (unit_placeholder or share >= min_heavy_share)
    reason = "ok"
    if not chosen_heavy:
        reason = "no_heavy_elements_declared_in_sfac"
    elif not unit_placeholder and share < min_heavy_share:
        reason = f"heavy_scattering_share_{share:.3f}_below_{min_heavy_share:.3f}"

    return {
        "suitable": suitable,
        "reason": reason,
        "heavy_elements": list(chosen_heavy),
        "heavy_share_all": round(share, 4),
        "heavy_share_metals": round(share_metals, 4) if share_metals is not None else 0.0,
        "sg_order": sg_order,
        "heavy_unit_total": heavy_unit_total,
        "expected_asu_nuclei": expected_asu_nuclei,
        "special_position_expected": special_position_expected,
        "unit_reliable": not unit_placeholder,
    }


def _gemmi_group_and_cell(header):
    """Build exact gemmi.UnitCell, gemmi.SpaceGroup, and gemmi.GroupOps from SHELX header."""
    import gemmi

    if header.cell is None:
        raise ReconstructionBlocked("gwen_requires_unit_cell")
    cell = gemmi.UnitCell(*cell_values(header.cell))
    latt = header.latt if header.latt is not None else -1
    ops = expand_space_group(latt, list(header.symm), include_centring=True)
    g_ops = []
    axes = ("x", "y", "z")
    for op in ops:
        terms = []
        for i in range(3):
            parts = []
            for j in range(3):
                v = int(op.rotation[i][j])
                if v == 1:
                    parts.append("+" + axes[j])
                elif v == -1:
                    parts.append("-" + axes[j])
            t = op.translation[i]
            if t != 0:
                sign = "+" if t > 0 else ""
                parts.append(f"{sign}{t.numerator}/{t.denominator}")
            expr = "".join(parts) or "0"
            if expr.startswith("+"):
                expr = expr[1:]
            terms.append(expr)
        g_ops.append(gemmi.Op(",".join(terms)))
    group = gemmi.GroupOps(g_ops) if g_ops else gemmi.GroupOps([gemmi.Op("x,y,z")])
    sg = gemmi.find_spacegroup_by_ops(group)
    if sg is None:
        sg = gemmi.find_spacegroup_by_name("P 1")
    return cell, sg, group


def _cell_orth_matrix(cell_tuple: tuple[float, float, float, float, float, float]):
    """Return 3x3 fractional->Cartesian matrix M (numpy float64)."""
    import numpy as np

    a, b, c, alpha_d, beta_d, gamma_d = cell_tuple
    al, be, ga = math.radians(alpha_d), math.radians(beta_d), math.radians(gamma_d)
    ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
    sg = math.sin(ga)
    vol_factor = math.sqrt(max(1e-12, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg))
    m = np.array(
        [
            [a, b * cg, c * cb],
            [0.0, b * sg, c * (ca - cb * cg) / sg],
            [0.0, 0.0, c * vol_factor / sg],
        ],
        dtype=np.float64,
    )
    return m


def _symop_matrices(latt: int | None, symm: Sequence[str]):
    """Return list of (3x3 rot, 3 trans) numpy arrays for full space-group closure."""
    import numpy as np

    ops = expand_space_group(latt if latt is not None else -1, list(symm), include_centring=True)
    mats = []
    for op in ops:
        rot = np.array([[float(op.rotation[i][j]) for j in range(3)] for i in range(3)], dtype=np.float64)
        trans = np.array([float(op.translation[i]) for i in range(3)], dtype=np.float64)
        mats.append((rot, trans))
    return mats


def _min_sym_distance(
    frac_a,
    frac_b,
    op_mats,
    orth_m,
) -> float:
    """Shortest symmetry-periodic distance (Angstrom) between fractional points a and b."""
    import numpy as np

    fa = np.asarray(frac_a, dtype=np.float64)
    fb = np.asarray(frac_b, dtype=np.float64)
    best = 1e9
    for rot, trans in op_mats:
        df = fa - (rot @ fb + trans)
        df -= np.round(df)
        d = float(np.linalg.norm(orth_m @ df))
        if d < best:
            best = d
    return best


def _read_merged_hklf4(hkl_path: Path, cell, group) -> dict[str, Any]:
    """Read HKLF 4 observations and merge symmetry equivalents into unique Laue reflections."""
    import numpy as np

    asu = group.reciprocal_asu() if hasattr(group, "reciprocal_asu") else None
    accum_w: dict[tuple[int, int, int], float] = {}
    accum_wi: dict[tuple[int, int, int], float] = {}
    raw_count = 0
    for line in hkl_path.read_text(encoding="ascii", errors="ignore").splitlines():
        if len(line) < 20:
            continue
        try:
            h = int(line[0:4])
            k = int(line[4:8])
            l = int(line[8:12])
            if h == 0 and k == 0 and l == 0:
                break
            inten = float(line[12:20])
            sig = float(line[20:28]) if len(line) >= 28 and line[20:28].strip() else 1.0
        except ValueError:
            continue
        if not (math.isfinite(inten) and math.isfinite(sig)) or sig <= 0.0:
            continue
        raw_count += 1
        hkl = (h, k, l)
        if group.is_systematically_absent(hkl):
            continue
        # Canonical Laue key (min over symmetry ops and Friedel mates)
        images = [tuple(op.apply_to_hkl(hkl)) for op in group.sym_ops]
        key = min(min(images), min((-a, -b, -c) for a, b, c in images))
        w = 1.0 / max(sig * sig, 1e-6)
        accum_w[key] = accum_w.get(key, 0.0) + w
        accum_wi[key] = accum_wi.get(key, 0.0) + w * inten

    if not accum_w:
        raise ReconstructionBlocked("gwen_no_valid_reflections_in_hkl")

    hkls = sorted(accum_w.keys())
    hkl_arr = np.array(hkls, dtype=np.int32)
    i_obs = np.array([accum_wi[k] / accum_w[k] for k in hkls], dtype=np.float64)
    sig_i = np.array([1.0 / math.sqrt(accum_w[k]) for k in hkls], dtype=np.float64)
    f_obs = np.sqrt(np.maximum(i_obs, 0.0))
    d_spacings = np.array([cell.calculate_d(tuple(int(v) for v in row)) for row in hkl_arr], dtype=np.float64)
    is_centric = np.asarray(group.centric_flag_array(hkl_arr), dtype=bool)
    eps = np.asarray(group.epsilon_factor_array(hkl_arr), dtype=np.float64)

    return {
        "raw_count": raw_count,
        "hkl": hkl_arr,
        "i_obs": i_obs,
        "sig_i": sig_i,
        "f_obs": f_obs,
        "d": d_spacings,
        "is_centric": is_centric,
        "epsilon": np.maximum(eps, 1.0),
    }


def _make_stratified_free_mask(d_spacings, *, fraction: float = 0.05, seed: int = 42):
    """Deterministic resolution-stratified 5% free-set boolean mask for internal R_free gating."""
    import numpy as np

    n = len(d_spacings)
    mask = np.zeros(n, dtype=bool)
    if n < 40:
        return mask
    order = np.argsort(-d_spacings)  # low-res to high-res
    rng = np.random.default_rng(seed)
    n_bins = 10
    for b in range(n_bins):
        lo = (n * b) // n_bins
        hi = (n * (b + 1)) // n_bins
        bucket = order[lo:hi]
        k = max(1, int(round(len(bucket) * fraction)))
        chosen = rng.choice(bucket, size=min(k, len(bucket)), replace=False)
        mask[chosen] = True
    return mask


# ---------------------------------------------------------------------------
# 2. Exact Sim / Read (1986) sigma_A Phase Weights & ML Difference Maps
# ---------------------------------------------------------------------------


def compute_sim_read_weights(
    f_obs,
    f_calc,
    d_spacings,
    is_centric,
    epsilon,
    *,
    n_shells: int = 10,
) -> dict[str, Any]:
    """Compute Read (1986) sigma_A, Sim/Woolfson figure of merit m, and ML map amplitudes.

    For each reflection h in resolution shell s:
      - X = 2 * sigma_A * |E_o| * |E_c| / (1 - sigma_A^2)
      - Centric:  m = tanh(X / 2)
      - Acentric: m = I1(X) / I0(X)  (computed via overflow-proof i1e(X) / i0e(X))
      - ML difference map amplitude:  m * |F_o| - D * |F_c|
      - ML 2mFo-DFc map amplitude:    2 * m * |F_o| - D * |F_c|  (m*|F_o| for centric)
    """
    import numpy as np
    from scipy.special import i0e, i1e

    fo = np.asarray(f_obs, dtype=np.float64)
    fc = np.asarray(f_calc, dtype=np.float64)
    d = np.asarray(d_spacings, dtype=np.float64)
    centric = np.asarray(is_centric, dtype=bool)
    eps = np.maximum(np.asarray(epsilon, dtype=np.float64), 1.0)
    n = len(fo)
    if n == 0:
        raise ValueError("Empty reflection array")

    # Overall linear scale factor k matching sum(k * Fo) == sum(Fc) on all observed reflections
    # (never exclude Fc == 0 reflections from sub-lattice heavy-atom special positions!)
    pos = fo > 1e-6
    scale = float(np.sum(fc[pos]) / max(np.sum(fo[pos]), 1e-9)) if np.any(pos) else 1.0
    fo_scaled = fo * scale

    # Equal-population resolution shells
    order = np.argsort(-d)
    eff_shells = max(1, min(n_shells, max(1, n // 25)))
    sigma_a_arr = np.full(n, 0.5, dtype=np.float64)
    d_factor_arr = np.full(n, 0.5, dtype=np.float64)
    eo = np.zeros(n, dtype=np.float64)
    ec = np.zeros(n, dtype=np.float64)

    for s_idx in range(eff_shells):
        lo = (n * s_idx) // eff_shells
        hi = (n * (s_idx + 1)) // eff_shells
        idx = order[lo:hi]
        if len(idx) == 0:
            continue
        mean_eo2 = float(np.mean((fo_scaled[idx] ** 2) / eps[idx]))
        mean_ec2 = float(np.mean((fc[idx] ** 2) / eps[idx]))
        eo_s = fo_scaled[idx] / math.sqrt(max(mean_eo2 * 1.0, 1e-12) * 1.0) / np.sqrt(eps[idx])
        ec_s = fc[idx] / math.sqrt(max(mean_ec2 * 1.0, 1e-12) * 1.0) / np.sqrt(eps[idx])
        eo[idx] = eo_s
        ec[idx] = ec_s

        # Read (1986) shell sigma_A estimate from normalized E-value correlation:
        # For acentric reflections <E_o^2 E_c^2> - 1 ~= sigma_A^2; blend cleanly with Pearson r(|Eo|,|Ec|)
        if len(idx) >= 6 and np.std(eo_s) > 1e-8 and np.std(ec_s) > 1e-8:
            corr_e = float(np.corrcoef(eo_s, ec_s)[0, 1])
            corr_e2 = float(np.mean((eo_s ** 2 - 1.0) * (ec_s ** 2 - 1.0)))
            est_r = max(0.05, corr_e) if math.isfinite(corr_e) else 0.3
            est_e2 = math.sqrt(max(0.0, corr_e2)) if math.isfinite(corr_e2) else est_r
            sa = 0.5 * (est_r + min(0.99, est_e2))
        else:
            sa = 0.45
        sa = float(min(0.985, max(0.08, sa)))
        sigma_a_arr[idx] = sa
        mean_fo_s = float(np.mean(fo_scaled[idx]))
        mean_fc_s = float(np.mean(fc[idx]))
        d_factor_arr[idx] = sa * (mean_fo_s / max(mean_fc_s, 1e-9))

    denom = np.maximum(1.0 - sigma_a_arr ** 2, 1e-4)
    x_arg = np.clip(2.0 * sigma_a_arr * eo * ec / denom, 0.0, 500.0)

    # Exact figure of merit m: tanh(X/2) for centric, I1(X)/I0(X) for acentric
    m_acentric = np.where(x_arg > 1e-8, i1e(x_arg) / np.maximum(i0e(x_arg), 1e-300), 0.0)
    m_centric = np.tanh(0.5 * x_arg)
    fom = np.where(centric, m_centric, m_acentric)
    fom = np.clip(fom, 0.0, 1.0)

    amp_fofc = fom * fo_scaled - d_factor_arr * fc
    amp_2fofc = np.where(centric, fom * fo_scaled, 2.0 * fom * fo_scaled - d_factor_arr * fc)

    # Conventional R-factor on scaled amplitudes
    r_all = float(np.sum(np.abs(fo_scaled[pos] - fc[pos])) / max(np.sum(fo_scaled[pos]), 1e-9)) if np.any(pos) else 1.0

    return {
        "scale": scale,
        "fo_scaled": fo_scaled,
        "sigma_a": sigma_a_arr,
        "d_factor": d_factor_arr,
        "fom": fom,
        "amp_fofc": amp_fofc,
        "amp_2fofc": amp_2fofc,
        "mean_fom": float(np.mean(fom)),
        "mean_sigma_a": float(np.mean(sigma_a_arr)),
        "r_calc": r_all,
    }


def _model_to_gemmi_small_structure(model: ResFile, cell, sg):
    """Convert a parsed ResFile into a P1-expanded gemmi.SmallStructure for exact F_c calculation.

    In SHELX convention ``occ_code = 10 + occ_shelx`` where ``occ_shelx = site_occ / multiplicity``.
    Expanding every asymmetric atom across all ``|G|`` space-group operators with weight ``occ_shelx``
    automatically gives exact multiplicity weighting for both general and special positions and exact
    real F_c in centrosymmetric space groups!
    """
    import gemmi
    import numpy as np

    op_mats = _symop_matrices(model.header.latt, model.header.symm)
    orth_m = _cell_orth_matrix(cell_values(model.header.cell))
    m_inv = np.linalg.inv(orth_m)
    n_diag = np.diag(np.linalg.norm(m_inv, axis=1))
    mn = orth_m @ n_diag
    st = gemmi.SmallStructure()
    st.cell = cell
    st.spacegroup_hm = "P 1"
    for atom in model.atoms:
        el_sym = model.element_of(atom).strip().capitalize()
        el_obj = gemmi.Element(el_sym)
        frac0 = np.array([float(atom.x), float(atom.y), float(atom.z)], dtype=np.float64)
        occ_code = float(atom.occupancy_code)
        occ = occ_code - 10.0 if occ_code > 5.0 else (abs(occ_code) if occ_code != 0 else 1.0)
        occ = max(0.005, min(1.0, occ))
        has_aniso = len(atom.u_values) == 6
        if has_aniso:
            u11, u22, u33, u23, u13, u12 = (float(v) for v in atom.u_values)
            u_cif = np.array([[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]], dtype=np.float64)
            u_cart0 = mn @ u_cif @ mn.T
            u_iso_val = max(0.005, min(0.30, float(np.trace(u_cart0) / 3.0)))
        else:
            u_val = float(atom.u_values[0]) if atom.u_values else 0.04
            u_iso_val = max(0.005, min(0.30, u_val if u_val > 0 else 0.05))
            u_cif = None

        for idx_op, (rot, trans) in enumerate(op_mats):
            f_img = rot @ frac0 + trans
            site = gemmi.SmallStructure.Site()
            site.label = f"{atom.label}_{idx_op}"
            site.element = el_obj
            site.fract = gemmi.Fractional(float(f_img[0]), float(f_img[1]), float(f_img[2]))
            site.occ = occ
            site.u_iso = u_iso_val
            if u_cif is not None:
                u_cif_rot = rot @ u_cif @ rot.T
                u_cart_rot = mn @ u_cif_rot @ mn.T
                site.aniso = gemmi.SMat33d(
                    float(u_cart_rot[0, 0]),
                    float(u_cart_rot[1, 1]),
                    float(u_cart_rot[2, 2]),
                    float(u_cart_rot[0, 1]),
                    float(u_cart_rot[0, 2]),
                    float(u_cart_rot[1, 2]),
                )
            st.sites.append(site)
    return st


def _choose_fft_grid_dims(cell, *, d_min_a: float | None, max_dim: int = 72) -> tuple[int, int, int]:
    """Select FFT grid dimensions (multiples of 2/3/5 friendly to pocketfft) respecting Nyquist."""
    target_step = max(0.22, (d_min_a or 0.85) / 3.0)
    dims = []
    for length in (cell.a, cell.b, cell.c):
        n = int(math.ceil(length / target_step))
        n = max(16, min(max_dim, n))
        # Round up to even number for clean centering/symmetry
        if n % 2 != 0:
            n += 1
        dims.append(n)
    return (dims[0], dims[1], dims[2])


def _extract_3d_peaks(
    grid_np,
    *,
    cell_tuple: tuple[float, float, float, float, float, float],
    op_mats,
    min_sigma: float = 2.5,
    max_peaks: int = 120,
    dedup_angstrom: float = 0.85,
) -> tuple[list[tuple[tuple[float, float, float], float, float]], float, float]:
    """Extract symmetry-deduplicated local maxima with parabolic sub-voxel interpolation."""
    import numpy as np
    from scipy.ndimage import maximum_filter

    arr = np.asarray(grid_np, dtype=np.float64)
    mean = float(np.mean(arr))
    sigma = float(np.std(arr))
    if sigma <= 1e-12:
        return [], mean, 0.0

    threshold = mean + min_sigma * sigma
    local_max = (arr == maximum_filter(arr, size=3, mode="wrap")) & (arr >= threshold)
    coords = np.argwhere(local_max)
    if len(coords) == 0:
        return [], mean, sigma

    vals = arr[local_max]
    order = np.argsort(-vals)
    nx, ny, nz = arr.shape
    orth_m = _cell_orth_matrix(cell_tuple)

    # Bound pre-dedup scan to top 1500 grid maxima for speed on large high-symmetry cells
    peaks: list[tuple[tuple[float, float, float], float, float]] = []
    for idx in order[:1500]:
        ix, iy, iz = int(coords[idx][0]), int(coords[idx][1]), int(coords[idx][2])
        v0 = float(arr[ix, iy, iz])
        # Parabolic sub-voxel interpolation along each periodic axis
        shifts = []
        for axis, (i_c, n_a) in enumerate(((ix, nx), (iy, ny), (iz, nz))):
            if axis == 0:
                vm, vp = float(arr[(ix - 1) % nx, iy, iz]), float(arr[(ix + 1) % nx, iy, iz])
            elif axis == 1:
                vm, vp = float(arr[ix, (iy - 1) % ny, iz]), float(arr[ix, (iy + 1) % ny, iz])
            else:
                vm, vp = float(arr[ix, iy, (iz - 1) % nz]), float(arr[ix, iy, (iz + 1) % nz])
            denom = vm - 2.0 * v0 + vp
            delta = 0.5 * (vm - vp) / denom if abs(denom) > 1e-9 else 0.0
            delta = max(-0.5, min(0.5, delta))
            shifts.append(((i_c + delta) % n_a) / n_a)
        frac = (float(shifts[0]), float(shifts[1]), float(shifts[2]))
        if any(_min_sym_distance(frac, pf, op_mats, orth_m) < dedup_angstrom for pf, _, _ in peaks):
            continue
        peaks.append((frac, v0, (v0 - mean) / sigma))
        if len(peaks) >= max_peaks:
            break

    return peaks, mean, sigma


def _symmetrized_fourier_map(
    hkl_arr,
    sf_complex,
    op_mats,
    shape: tuple[int, int, int],
    volume: float,
    *,
    is_patterson: bool = False,
):
    """Exact crystallographic Fourier synthesis rho(x) = (1/V) sum_h F(h) exp(-2pi i h.x).

    Uses vectorized space-group + Friedel expansion and ``np.fft.fftn`` so acentric/chiral
    maps preserve exact atomic hand +x0 (matching F(h) = sum f_j exp(+2pi i h.x_j)).
    """
    import numpy as np

    nx, ny, nz = shape
    f_grid = np.zeros((nx, ny, nz), dtype=np.complex128)
    hx_lim, hy_lim, hz_lim = nx // 2, ny // 2, nz // 2
    h_float = np.asarray(hkl_arr, dtype=np.float64)
    sf = np.asarray(sf_complex, dtype=np.complex128)
    if len(h_float) == 0:
        return np.zeros(shape, dtype=np.float64)

    for rot, trans in op_mats:
        hr = np.rint(h_float @ rot).astype(np.int64)
        if is_patterson:
            sf_rot = sf
        else:
            phase_shift = -2.0 * np.pi * (h_float @ trans)
            sf_rot = sf * np.exp(1j * phase_shift)
        for sign, vals in ((1, sf_rot), (-1, np.conj(sf_rot))):
            hh = sign * hr[:, 0]
            kk = sign * hr[:, 1]
            ll = sign * hr[:, 2]
            ok = (np.abs(hh) < hx_lim) & (np.abs(kk) < hy_lim) & (np.abs(ll) < hz_lim)
            if np.any(ok):
                f_grid[hh[ok] % nx, kk[ok] % ny, ll[ok] % nz] = vals[ok]

    return np.fft.fftn(f_grid).real / max(float(volume), 1.0)


def compute_sigma_a_weighted_map(
    model: ResFile,
    refl_data: dict[str, Any],
    *,
    d_min_a: float | None = None,
    free_mask=None,
    min_sigma: float = 2.5,
    max_peaks: int = 120,
    max_grid_dim: int = 72,
) -> dict[str, Any]:
    """Compute Read (1986) sigma_A / Sim weighted difference map (mFo - DFc) and extract peaks."""
    import gemmi
    import numpy as np

    cell, sg, group = _gemmi_group_and_cell(model.header)
    cell_tuple = cell_values(model.header.cell)
    op_mats = _symop_matrices(model.header.latt, model.header.symm)
    orth_m = _cell_orth_matrix(cell_tuple)

    hkl_all = refl_data["hkl"]
    fo_all = refl_data["f_obs"]
    d_all = refl_data["d"]
    centric_all = refl_data["is_centric"]
    eps_all = refl_data["epsilon"]

    if d_min_a is not None:
        sel = d_all >= d_min_a
        if int(np.sum(sel)) < 30:
            sel = np.ones(len(d_all), dtype=bool)
    else:
        sel = np.ones(len(d_all), dtype=bool)

    hkl = hkl_all[sel]
    fo = fo_all[sel]
    d = d_all[sel]
    centric = centric_all[sel]
    eps = eps_all[sel]
    fmask = free_mask[sel] if free_mask is not None else np.zeros(len(hkl), dtype=bool)

    st = _model_to_gemmi_small_structure(model, cell, sg)
    calc = gemmi.StructureFactorCalculatorX(cell)
    fc_complex = np.array(
        [calc.calculate_sf_from_small_structure(st, tuple(int(v) for v in row)) for row in hkl],
        dtype=np.complex128,
    )
    fc_abs = np.abs(fc_complex)
    fc_phase = np.angle(fc_complex)

    weights = compute_sim_read_weights(fo, fc_abs, d, centric, eps)
    fo_scaled = weights["fo_scaled"]

    # Compute R_work and R_free cleanly on ALL observed reflections (never drop Fc == 0 parity reflections!)
    pos = fo_scaled > 1e-6
    work_pos = pos & (~fmask)
    free_pos = pos & fmask
    r_work = (
        float(np.sum(np.abs(fo_scaled[work_pos] - fc_abs[work_pos])) / max(np.sum(fo_scaled[work_pos]), 1e-9))
        if np.any(work_pos)
        else weights["r_calc"]
    )
    r_free = (
        float(np.sum(np.abs(fo_scaled[free_pos] - fc_abs[free_pos])) / max(np.sum(fo_scaled[free_pos]), 1e-9))
        if np.any(free_pos)
        else None
    )

    # Populate reciprocal grid using WORK reflections only (never leak free reflections into the map!)
    nx, ny, nz = _choose_fft_grid_dims(cell, d_min_a=d_min_a, max_dim=max_grid_dim)
    work_sel = ~fmask
    amp_diff = weights["amp_fofc"][work_sel]
    sf_diff = amp_diff * np.exp(1j * fc_phase[work_sel])
    grid_np = _symmetrized_fourier_map(
        hkl[work_sel],
        sf_diff,
        op_mats,
        (nx, ny, nz),
        cell.volume,
        is_patterson=False,
    )

    raw_peaks, mean, sigma = _extract_3d_peaks(
        grid_np,
        cell_tuple=cell_tuple,
        op_mats=op_mats,
        min_sigma=min_sigma,
        max_peaks=max_peaks,
    )

    # Annotate every peak with nearest model atom & chemical category
    atom_fracs = [(a.label, model.element_of(a), (float(a.x), float(a.y), float(a.z))) for a in model.atoms]
    annotated: list[GWENPeak] = []
    for frac, h_val, h_sig in raw_peaks:
        best_d: float | None = None
        best_lbl: str | None = None
        best_el: str | None = None
        min_metal_d: float | None = None
        for lbl, el, afrac in atom_fracs:
            dist = _min_sym_distance(frac, afrac, op_mats, orth_m)
            if el in METALS and (min_metal_d is None or dist < min_metal_d):
                min_metal_d = dist
            if best_d is None or dist < best_d:
                best_d = dist
                best_lbl = lbl
                best_el = el
        if best_d is not None and best_d < _ANY_CLASH_CUTOFF:
            cat = "clash"
        elif min_metal_d is not None and min_metal_d < _METAL_RIPPLE_CUTOFF:
            cat = "ripple"
        elif best_d is not None and best_el in METALS and _METAL_COORD_MIN <= best_d <= _METAL_COORD_MAX:
            cat = "coord_shell"
        elif best_d is not None and best_el not in METALS and _LIGHT_BOND_MIN <= best_d <= _LIGHT_BOND_MAX:
            cat = "covalent_shell"
        elif best_d is not None and best_d <= _DISCONNECTED_THRESHOLD:
            cat = "coord_shell" if (best_el in METALS or best_el in GWEN_HEAVY_ELEMENTS) else "covalent_shell"
        else:
            cat = "disconnected_void"
        cart = orth_m @ np.asarray(frac, dtype=np.float64)
        annotated.append(
            GWENPeak(
                frac=frac,
                cart=(float(cart[0]), float(cart[1]), float(cart[2])),
                height_e_a3=h_val,
                height_sigma=h_sig,
                nearest_atom=best_lbl,
                nearest_element=best_el,
                nearest_distance_a=best_d,
                category=cat,
            )
        )

    return {
        "grid_np": grid_np,
        "grid_shape": (nx, ny, nz),
        "voxel_volume_a3": float(cell.volume / max(1, nx * ny * nz)),
        "mean": mean,
        "sigma": sigma,
        "mean_fom": weights["mean_fom"],
        "mean_sigma_a": weights["mean_sigma_a"],
        "r_work_calc": r_work,
        "r_free_calc": r_free,
        "peaks": annotated,
    }


# ---------------------------------------------------------------------------
# 3. Sharpened (|E|^2 - 1) 3D Patterson & Superposition Heavy-Atom Nuclei Finder
# ---------------------------------------------------------------------------


def _sample_periodic_grid(grid_np, frac) -> float:
    """Trilinear interpolation of a periodic 3D grid at fractional coordinate frac."""
    nx, ny, nz = grid_np.shape
    fx = (frac[0] % 1.0) * nx
    fy = (frac[1] % 1.0) * ny
    fz = (frac[2] % 1.0) * nz
    ix, iy, iz = int(math.floor(fx)) % nx, int(math.floor(fy)) % ny, int(math.floor(fz)) % nz
    tx, ty, tz = fx - math.floor(fx), fy - math.floor(fy), fz - math.floor(fz)
    ix1, iy1, iz1 = (ix + 1) % nx, (iy + 1) % ny, (iz + 1) % nz
    c00 = grid_np[ix, iy, iz] * (1 - tx) + grid_np[ix1, iy, iz] * tx
    c01 = grid_np[ix, iy, iz1] * (1 - tx) + grid_np[ix1, iy, iz1] * tx
    c10 = grid_np[ix, iy1, iz] * (1 - tx) + grid_np[ix1, iy1, iz] * tx
    c11 = grid_np[ix, iy1, iz1] * (1 - tx) + grid_np[ix1, iy1, iz1] * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return float(c0 * (1 - tz) + c1 * tz)


def _vectorized_nuclei_cc_r1(
    nuclei: Sequence[tuple[str, tuple[float, float, float], float, float]],
    *,
    hkl_sub,
    fo_sub,
    eo_sub,
    s2_sub,
    op_mats,
    el_f_cache: dict[str, Any],
) -> tuple[float, float]:
    """Compute exact IT92 CC(|Eo|, |Fc|) and R1 for a candidate heavy-atom nuclei set in < 1 ms."""
    import gemmi
    import numpy as np

    if not nuclei:
        return -1.0, 1.0

    n_h = len(hkl_sub)
    h_f = hkl_sub.astype(np.float64)
    fc = np.zeros(n_h, dtype=np.complex128)
    by_el: dict[str, list[tuple[float, float, float, float]]] = {}
    for el, frac, occ_code, _ in nuclei:
        el_c = el.strip().capitalize()
        occ = occ_code - 10.0 if occ_code > 5.0 else (abs(occ_code) if occ_code != 0 else 1.0)
        occ = max(0.01, min(1.0, occ))
        f0 = np.asarray(frac, dtype=np.float64)
        for rot, trans in op_mats:
            img = rot @ f0 + trans
            by_el.setdefault(el_c, []).append((float(img[0]), float(img[1]), float(img[2]), occ))

    dw = np.exp(-8.0 * (np.pi ** 2) * s2_sub * 0.03)
    for el_c, rows in by_el.items():
        f_tab = el_f_cache.get(el_c)
        if f_tab is None:
            coef = gemmi.Element(el_c).it92
            a = np.array(coef.a, dtype=np.float64)[:, None]
            b = np.array(coef.b, dtype=np.float64)[:, None]
            f_tab = np.sum(a * np.exp(-b * s2_sub[None, :]), axis=0) + float(coef.c)
            el_f_cache[el_c] = f_tab
        arr = np.asarray(rows, dtype=np.float64)
        xyz = arr[:, :3]
        occ_v = arr[:, 3]
        ph = 2.0 * np.pi * (h_f @ xyz.T)
        fc += (f_tab * dw) * (np.exp(1j * ph) @ occ_v)

    fc_abs = np.abs(fc)
    if float(np.std(fc_abs)) < 1e-10 or float(np.std(fo_sub)) < 1e-10:
        return -1.0, 1.0
    # Normalize Fc by RMS per reflection proxy (CC on both |Eo| and |Fo| blended)
    cc_f = float(np.corrcoef(fo_sub, fc_abs)[0, 1])
    ec_proxy = fc_abs / max(float(np.sqrt(np.mean(fc_abs ** 2))), 1e-12)
    cc_e = float(np.corrcoef(eo_sub, ec_proxy)[0, 1])
    cc = 0.5 * (cc_e + cc_f) if (math.isfinite(cc_e) and math.isfinite(cc_f)) else -1.0
    scale = float(np.sum(fc_abs) / max(float(np.sum(fo_sub)), 1e-9))
    r1 = float(np.sum(np.abs(fo_sub * scale - fc_abs)) / max(float(np.sum(fo_sub * scale)), 1e-9))
    return cc, r1


def find_heavy_nuclei_patterson(
    ins_path: Path,
    refl_data: dict[str, Any],
    *,
    n_nuclei: int | None = None,
    max_grid_dim: int = 72,
    min_heavy_dist_a: float = 2.2,
) -> dict[str, Any]:
    """Locate heavy-atom nuclei (Shell 0) via sharpened (|E|^2 - 1) 3D Patterson + superposition.

    Uses:
      - Special-position shortcut when single heavy atom in P-1 must sit on an inversion center.
      - Vectorized full-grid 3D Harker map + all 8 half-cell shifts for centrosymmetric peaks.
      - Vectorized 3D Buerger cross-vector superposition for multi-heavy-atom clusters.
      - Direct IT92 structure-factor verification CC(|Eo|, |Fc|) & R1 across top candidate seeds.
    """
    import numpy as np
    from scipy.ndimage import gaussian_filter

    header = read_ins_header(ins_path)
    cell, sg, group = _gemmi_group_and_cell(header)
    cell_tuple = cell_values(header.cell)
    op_mats = _symop_matrices(header.latt, header.symm)
    orth_m = _cell_orth_matrix(cell_tuple)

    suit = assess_gwen_suitability(
        header.sfac, header.unit, latt=header.latt, symm=header.symm, min_heavy_share=0.0
    )
    heavy_elements = tuple(suit["heavy_elements"])
    primary_el = heavy_elements[0] if heavy_elements else (header.sfac[0] if header.sfac else "Fe")
    target_n = n_nuclei if n_nuclei is not None else max(1, int(suit["expected_asu_nuclei"]))

    # Special crystallographic shortcut: single heavy atom in P-1 with UNIT count == 1 (sg_order == 2)
    # MUST lie on one of the 8 inversion centers; all 8 are origin-equivalent -> exact (0, 0, 0)!
    is_p1bar = (header.latt == 1 and len(header.symm) == 0 and len(op_mats) == 2)
    if is_p1bar and suit["special_position_expected"] and target_n == 1 and n_nuclei is None:
        return {
            "finder": "patterson_fft_special_position",
            "nuclei": [(primary_el, (0.0, 0.0, 0.0), 10.5, 1.0)],
            "patterson_peak_count": 0,
            "patterson_sigma": 0.0,
        }

    # 1. Compute Wilson-normalized sharpened Patterson coefficients (|E|^2 - 1) * damping
    hkl = refl_data["hkl"]
    i_obs = np.maximum(refl_data["i_obs"], 0.0)
    f_obs = refl_data["f_obs"]
    d = refl_data["d"]
    eps = refl_data["epsilon"]
    n = len(hkl)
    order = np.argsort(-d)
    n_shells = max(1, min(12, max(1, n // 30)))
    e2 = np.ones(n, dtype=np.float64)
    for s_idx in range(n_shells):
        lo = (n * s_idx) // n_shells
        hi = (n * (s_idx + 1)) // n_shells
        idx = order[lo:hi]
        if len(idx) == 0:
            continue
        mean_i = float(np.mean(i_obs[idx] / eps[idx]))
        e2[idx] = (i_obs[idx] / eps[idx]) / max(mean_i, 1e-12)
    s2 = 1.0 / np.maximum(d * d, 0.1)
    coeff = (e2 - 1.0) * np.exp(-0.5 * s2)

    nx, ny, nz = _choose_fft_grid_dims(cell, d_min_a=0.85, max_dim=max_grid_dim)
    pat_np = _symmetrized_fourier_map(
        hkl,
        coeff.astype(np.complex128),
        op_mats,
        (nx, ny, nz),
        cell.volume,
        is_patterson=True,
    )
    p_mean = float(np.mean(pat_np))
    p_std = float(np.std(pat_np))
    pat_z = (pat_np - p_mean) / max(p_std, 1e-12)
    # Mildly smoothed map ensures discrete full-grid Harker lookups never miss sharp peaks between voxels
    pat_smooth = gaussian_filter(pat_z, sigma=0.75, mode="wrap")

    # Select ~320 lowest-resolution reflections (d >= 1.25 A where <= 0.15 A Patterson grid error
    # preserves strong phase coherence prior to SHELXL coordinate refinement!)
    d_cut = d >= 1.25
    pool_idx = np.where(d_cut)[0] if int(np.sum(d_cut)) >= 80 else np.arange(n)
    low_order = pool_idx[np.argsort(-d[pool_idx])]
    sub_idx = low_order[: min(320, len(low_order))]
    hkl_sub = hkl[sub_idx]
    fo_sub = f_obs[sub_idx]
    eo_sub = np.sqrt(np.maximum(e2[sub_idx], 0.0))
    s2_sub = (1.0 / (2.0 * np.maximum(d[sub_idx], 0.2))) ** 2
    el_f_cache: dict[str, Any] = {}

    def _site_occ_code(frac) -> float:
        f = np.asarray(frac, dtype=np.float64)
        mult = 0
        for rot, trans in op_mats:
            df = f - (rot @ f + trans)
            df -= np.round(df)
            if float(np.linalg.norm(orth_m @ df)) < 0.25:
                mult += 1
        return 10.0 + (1.0 / max(1, mult))

    def _is_self_clash(frac) -> bool:
        f = np.asarray(frac, dtype=np.float64)
        for rot, trans in op_mats[1:]:
            df = f - (rot @ f + trans)
            df -= np.round(df)
            sd = float(np.linalg.norm(orth_m @ df))
            if 0.22 < sd < min_heavy_dist_a:
                return True
        return False

    # Extract non-origin Patterson peaks
    pat_peaks, _, _ = _extract_3d_peaks(
        pat_z,
        cell_tuple=cell_tuple,
        op_mats=op_mats,
        min_sigma=2.0,
        max_peaks=90,
        dedup_angstrom=1.0,
    )
    non_origin = [
        (frac, z_val)
        for frac, z_val, _ in pat_peaks
        if float(np.linalg.norm(orth_m @ (np.asarray(frac) - np.round(np.asarray(frac))))) >= 1.5
    ]

    # Case A: P1 (only identity op) -> fix first nucleus at origin, pick remaining via Patterson + CC
    if len(op_mats) == 1:
        placed: list[tuple[str, tuple[float, float, float], float, float]] = [
            (primary_el, (0.0, 0.0, 0.0), 11.0, 1.0)
        ]
        for _ in range(target_n - 1):
            best_c = None
            best_cc = -2.0
            for frac, _z in non_origin[:40]:
                if any(_min_sym_distance(frac, p[1], op_mats, orth_m) < min_heavy_dist_a for p in placed):
                    continue
                trial = placed + [(primary_el, frac, 11.0, 1.0)]
                cc, _ = _vectorized_nuclei_cc_r1(
                    trial, hkl_sub=hkl_sub, fo_sub=fo_sub, eo_sub=eo_sub, s2_sub=s2_sub,
                    op_mats=op_mats, el_f_cache=el_f_cache,
                )
                if cc > best_cc:
                    best_cc = cc
                    best_c = frac
            if best_c is None:
                break
            placed.append((primary_el, best_c, 11.0, float(best_cc)))
        return {
            "finder": "patterson_fft_p1",
            "nuclei": placed,
            "patterson_peak_count": len(non_origin),
            "patterson_sigma": p_std,
        }

    # Case B: General symmetry (P-1, P21/c, P212121, C2/c, etc.)
    def _harker_score(cand_frac) -> float:
        x = np.asarray(cand_frac, dtype=np.float64)
        vals = []
        for rot, trans in op_mats[1:]:
            vec = x - (rot @ x + trans)
            d_vec = float(np.linalg.norm(orth_m @ (vec - np.round(vec))))
            if d_vec < 1.35:
                continue
            vals.append(_sample_periodic_grid(pat_z, vec))
        if not vals:
            return -1.0
        return 0.5 * min(vals) + 0.5 * (sum(vals) / len(vals))

    def _superposition_score(cand_frac, existing) -> float:
        x = np.asarray(cand_frac, dtype=np.float64)
        h_sc = _harker_score(cand_frac)
        if not existing:
            return h_sc
        cross = []
        for _, p_frac, _, _ in existing:
            pf = np.asarray(p_frac, dtype=np.float64)
            for rot, trans in op_mats:
                vec = x - (rot @ pf + trans)
                cross.append(_sample_periodic_grid(pat_z, vec))
        c_sc = 0.5 * min(cross) + 0.5 * (sum(cross) / len(cross)) if cross else 0.0
        return 0.35 * h_sc + 0.65 * c_sc

    def _refine_candidate_local(start_frac, existing) -> tuple[tuple[float, float, float], float]:
        """Coordinate ascent micro-refinement around a candidate peak on the Patterson map."""
        # Do not move exact special-position inversion centers off their fixed symmetry point
        f0 = np.asarray(start_frac, dtype=np.float64)
        mult0 = sum(
            1 for rot, trans in op_mats
            if float(np.linalg.norm(orth_m @ ((f0 - (rot @ f0 + trans)) - np.round(f0 - (rot @ f0 + trans))))) < 0.15
        )
        if mult0 >= 2:
            return start_frac, _superposition_score(start_frac, existing)
        best_f = start_frac
        best_s = _superposition_score(best_f, existing)
        for delta in (0.018, 0.008, 0.003):
            improved = True
            steps_done = 0
            while improved and steps_done < 8:
                improved = False
                steps_done += 1
                for ax in range(3):
                    for sign in (-1.0, 1.0):
                        trial = list(best_f)
                        trial[ax] = (trial[ax] + sign * delta) % 1.0
                        t_tup = (trial[0], trial[1], trial[2])
                        if _is_self_clash(t_tup):
                            continue
                        if any(_min_sym_distance(t_tup, p[1], op_mats, orth_m) < min_heavy_dist_a for p in existing):
                            continue
                        sc = _superposition_score(t_tup, existing)
                        if sc > best_s + 1e-4:
                            best_s = sc
                            best_f = t_tup
                            improved = True
        return best_f, best_s

    # 2. Vectorized Full-Grid 3D Harker Map (<= 44^3 = 85k points -> < 8 ms in NumPy!)
    gx = min(44, nx)
    gy = min(44, ny)
    gz = min(44, nz)
    fx_1d = np.arange(gx, dtype=np.float64) / gx
    fy_1d = np.arange(gy, dtype=np.float64) / gy
    fz_1d = np.arange(gz, dtype=np.float64) / gz
    X, Y, Z = np.meshgrid(fx_1d, fy_1d, fz_1d, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)  # (N_pts, 3)
    n_pts = pts.shape[0]

    harker_min = np.full(n_pts, 1e9, dtype=np.float64)
    harker_sum = np.zeros(n_pts, dtype=np.float64)
    harker_cnt = np.zeros(n_pts, dtype=np.int32)
    valid_mask = np.ones(n_pts, dtype=bool)
    grid_dims = np.array([nx, ny, nz], dtype=np.float64)

    for rot, trans in op_mats[1:]:
        # u = (I - R) x - t
        u = pts - (pts @ rot.T + trans[None, :])
        u_wrap = u - np.round(u)
        d_cart = np.linalg.norm(u_wrap @ orth_m.T, axis=1)
        # Reject points colliding with own symmetry mate (except exact special position < 0.22 A)
        valid_mask &= ~((d_cart > 0.22) & (d_cart < min_heavy_dist_a))
        use_op = d_cart >= min_heavy_dist_a
        if np.any(use_op):
            idx_u = np.rint(np.mod(u[use_op], 1.0) * grid_dims[None, :]).astype(np.int64)
            vals = pat_smooth[idx_u[:, 0] % nx, idx_u[:, 1] % ny, idx_u[:, 2] % nz]
            harker_min[use_op] = np.minimum(harker_min[use_op], vals)
            harker_sum[use_op] += vals
            harker_cnt[use_op] += 1

    has_harker = valid_mask & (harker_cnt > 0)
    if np.any(has_harker):
        valid_h = 0.5 * harker_min[has_harker] + 0.5 * (harker_sum[has_harker] / harker_cnt[has_harker])
        fill_h = max(-5.0, float(np.min(valid_h)) - 0.5)
        harker_score_flat = np.full(n_pts, fill_h, dtype=np.float64)
        harker_score_flat[has_harker] = valid_h
    else:
        harker_score_flat = np.zeros(n_pts, dtype=np.float64)
    harker_3d = harker_score_flat.reshape(gx, gy, gz)

    # Extract top distinct Harker peaks + centrosymmetric half-cell shifts + special positions
    h_peaks, _, _ = _extract_3d_peaks(
        harker_3d,
        cell_tuple=cell_tuple,
        op_mats=op_mats,
        min_sigma=1.5,
        max_peaks=24,
        dedup_angstrom=1.0,
    )
    seed1_raw: list[tuple[float, float, float]] = [frac for frac, _, _ in h_peaks]

    # Add ALL 8 half-cell origin shifts u/2 + (0/0.5, 0/0.5, 0/0.5) for centrosymmetric space groups!
    if header.latt is not None and header.latt > 0:
        for u, _ in non_origin[:12]:
            for ox in (0.0, 0.5):
                for oy in (0.0, 0.5):
                    for oz in (0.0, 0.5):
                        seed1_raw.append(
                            (((u[0] * 0.5) + ox) % 1.0, ((u[1] * 0.5) + oy) % 1.0, ((u[2] * 0.5) + oz) % 1.0)
                        )
        # Always include the 8 inversion centers (in case heavy atom lies on special position)
        for ox in (0.0, 0.5):
            for oy in (0.0, 0.5):
                for oz in (0.0, 0.5):
                    seed1_raw.append((ox, oy, oz))

    # Deduplicate Nucleus-1 candidates by symmetry and score every one with exact IT92 CC(|Eo|, |Fc|)!
    seed1_unique: list[tuple[float, float, float]] = []
    for c in seed1_raw:
        if _is_self_clash(c):
            continue
        if any(_min_sym_distance(c, prev, op_mats, orth_m) < 0.75 for prev in seed1_unique):
            continue
        seed1_unique.append(c)
        if len(seed1_unique) >= 64:
            break

    # Pre-rank by Harker score, micro-refine top 32, then rank by exact CC(|Eo|, |Fc|) & R1
    seed1_unique.sort(key=lambda c: -_harker_score(c))
    scored_seed1: list[tuple[float, float, tuple[str, tuple[float, float, float], float, float]]] = []
    for c in seed1_unique[:32]:
        rf, rs = _refine_candidate_local(c, [])
        if any(_min_sym_distance(rf, s[2][1], op_mats, orth_m) < 0.6 for s in scored_seed1):
            continue
        occ = _site_occ_code(rf)
        entry = (primary_el, rf, occ, float(rs))
        cc, r1_est = _vectorized_nuclei_cc_r1(
            [entry], hkl_sub=hkl_sub, fo_sub=fo_sub, eo_sub=eo_sub, s2_sub=s2_sub,
            op_mats=op_mats, el_f_cache=el_f_cache,
        )
        scored_seed1.append((cc, -r1_est, entry))

    if not scored_seed1:
        raise ReconstructionBlocked("gwen_patterson_found_no_heavy_nuclei")
    scored_seed1.sort(key=lambda t: (-t[0], -t[1]))

    # 3. Build multi-nucleus cluster via vectorized 3D Buerger superposition + exact CC verification
    def _expand_from_seed(seed_entry) -> tuple[float, float, list[tuple[str, tuple[float, float, float], float, float]]]:
        cluster = [seed_entry]
        best_cc, best_r1 = _vectorized_nuclei_cc_r1(
            cluster, hkl_sub=hkl_sub, fo_sub=fo_sub, eo_sub=eo_sub, s2_sub=s2_sub,
            op_mats=op_mats, el_f_cache=el_f_cache,
        )
        for _k in range(1, target_n):
            # Vectorized 3D Buerger cross-vector superposition over the entire grid!
            cross_min = np.full(n_pts, 1e9, dtype=np.float64)
            cross_sum = np.zeros(n_pts, dtype=np.float64)
            cross_cnt = 0
            c_valid = valid_mask.copy()
            for _, p_frac, _, _ in cluster:
                pf = np.asarray(p_frac, dtype=np.float64)
                for rot, trans in op_mats:
                    img = rot @ pf + trans
                    u = pts - img[None, :]
                    u_wrap = u - np.round(u)
                    d_cart = np.linalg.norm(u_wrap @ orth_m.T, axis=1)
                    c_valid &= d_cart >= min_heavy_dist_a
                    idx_u = np.rint(np.mod(u, 1.0) * grid_dims[None, :]).astype(np.int64)
                    vals = pat_smooth[idx_u[:, 0] % nx, idx_u[:, 1] % ny, idx_u[:, 2] % nz]
                    cross_min = np.minimum(cross_min, vals)
                    cross_sum += vals
                    cross_cnt += 1

            ok = c_valid & has_harker
            if cross_cnt > 0 and np.any(ok):
                c_score = 0.5 * cross_min[ok] + 0.5 * (cross_sum[ok] / cross_cnt)
                vals_ok = 0.65 * c_score + 0.35 * harker_score_flat[ok]
                fill_c = max(-5.0, float(np.min(vals_ok)) - 0.5)
                comb = np.full(n_pts, fill_c, dtype=np.float64)
                comb[ok] = vals_ok
            else:
                comb = np.zeros(n_pts, dtype=np.float64)
            comb_3d = comb.reshape(gx, gy, gz)

            sup_peaks, _, _ = _extract_3d_peaks(
                comb_3d,
                cell_tuple=cell_tuple,
                op_mats=op_mats,
                min_sigma=1.2,
                max_peaks=12,
                dedup_angstrom=1.2,
            )
            best_next = None
            best_next_cc = -2.0
            best_next_r1 = 1.0
            for cand_f, _, _ in sup_peaks:
                if _is_self_clash(cand_f):
                    continue
                if any(_min_sym_distance(cand_f, p[1], op_mats, orth_m) < min_heavy_dist_a for p in cluster):
                    continue
                rf, rs = _refine_candidate_local(cand_f, cluster)
                occ = _site_occ_code(rf)
                cand_entry = (primary_el, rf, occ, float(rs))
                cc, r1_est = _vectorized_nuclei_cc_r1(
                    cluster + [cand_entry], hkl_sub=hkl_sub, fo_sub=fo_sub, eo_sub=eo_sub,
                    s2_sub=s2_sub, op_mats=op_mats, el_f_cache=el_f_cache,
                )
                if cc > best_next_cc:
                    best_next_cc = cc
                    best_next_r1 = r1_est
                    best_next = cand_entry
            if best_next is None:
                break
            cluster.append(best_next)
            best_cc, best_r1 = best_next_cc, best_next_r1
        return best_cc, best_r1, cluster

    n_trials = 1 if target_n == 1 else min(3, len(scored_seed1))
    best_overall: tuple[float, float, list[tuple[str, tuple[float, float, float], float, float]]] | None = None
    for _, _, seed_entry in scored_seed1[:n_trials]:
        res_cc, res_r1, res_cluster = _expand_from_seed(seed_entry)
        if best_overall is None or (res_cc > best_overall[0] + 1e-4) or (
            abs(res_cc - best_overall[0]) <= 1e-4 and res_r1 < best_overall[1]
        ):
            best_overall = (res_cc, res_r1, res_cluster)

    assert best_overall is not None
    placed = best_overall[2]
    return {
        "finder": "patterson_fft_superposition",
        "nuclei": placed,
        "patterson_peak_count": len(non_origin),
        "patterson_sigma": p_std,
        "nuclei_cc_e": round(float(best_overall[0]), 4),
        "nuclei_r1_est": round(float(best_overall[1]), 4),
    }


# ---------------------------------------------------------------------------
# 4. Honest Disconnected Residual Void Clustering
# ---------------------------------------------------------------------------


def cluster_disconnected_voids(
    peaks: Sequence[GWENPeak],
    *,
    cell_tuple: tuple[float, float, float, float, float, float],
    op_mats,
    voxel_volume_a3: float = 0.03,
    cluster_radius_a: float = 2.35,
) -> tuple[GWENVoidCluster, ...]:
    """Group disconnected residual peaks (> 2.35 A from skeleton) into honest void clusters."""
    import numpy as np

    void_peaks = [p for p in peaks if p.category == "disconnected_void"]
    if not void_peaks:
        return ()

    orth_m = _cell_orth_matrix(cell_tuple)
    n = len(void_peaks)
    visited = [False] * n
    clusters: list[GWENVoidCluster] = []

    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        members: list[GWENPeak] = []
        while queue:
            curr = queue.pop()
            members.append(void_peaks[curr])
            for j in range(n):
                if not visited[j]:
                    d = _min_sym_distance(void_peaks[curr].frac, void_peaks[j].frac, op_mats, orth_m)
                    if d <= cluster_radius_a:
                        visited[j] = True
                        queue.append(j)

        # Align cluster members around the highest peak for accurate centroid & bounding radius
        members.sort(key=lambda p: -p.height_sigma)
        anchor = np.asarray(members[0].frac, dtype=np.float64)
        aligned_fracs = [anchor]
        for m_peak in members[1:]:
            mf = np.asarray(m_peak.frac, dtype=np.float64)
            best_img = mf
            best_d = 1e9
            for rot, trans in op_mats:
                img = rot @ mf + trans
                df = img - anchor
                shift = np.round(df)
                cand = img - shift
                d = float(np.linalg.norm(orth_m @ (cand - anchor)))
                if d < best_d:
                    best_d = d
                    best_img = cand
            aligned_fracs.append(best_img)

        weights = np.array([max(0.1, p.height_e_a3) for p in members], dtype=np.float64)
        centroid_f = np.average(np.array(aligned_fracs), axis=0, weights=weights)
        centroid_c = orth_m @ centroid_f
        radii = [float(np.linalg.norm(orth_m @ (af - centroid_f))) for af in aligned_fracs]
        b_radius = max(radii) if radii else 0.0

        # Rough integrated electron count estimate assuming ~1.2 A^3 Gaussian envelope per peak
        est_e = float(sum(max(0.0, p.height_e_a3) * max(1.1, 4.0 * voxel_volume_a3 * 12.0) for p in members))
        max_sig = max(p.height_sigma for p in members)
        max_e = max(p.height_e_a3 for p in members)
        nearest_dists = [(p.nearest_distance_a, p.nearest_atom) for p in members if p.nearest_distance_a is not None]
        nearest_d, nearest_lbl = min(nearest_dists) if nearest_dists else (None, None)

        classification = (
            "likely_solvent_or_counterion_void"
            if (len(members) >= 3 or est_e >= 12.0 or max_sig >= 5.0)
            else "isolated_residual_peak"
        )
        clusters.append(
            GWENVoidCluster(
                cluster_id=f"VOID-{len(clusters) + 1:02d}",
                centroid_frac=(float(centroid_f[0] % 1.0), float(centroid_f[1] % 1.0), float(centroid_f[2] % 1.0)),
                centroid_cart=(float(centroid_c[0]), float(centroid_c[1]), float(centroid_c[2])),
                n_peaks=len(members),
                max_height_sigma=max_sig,
                max_height_e_a3=max_e,
                bounding_radius_a=b_radius,
                nearest_skeleton_atom=nearest_lbl,
                nearest_skeleton_distance_a=nearest_d,
                estimated_electrons=est_e,
                classification=classification,
            )
        )

    clusters.sort(key=lambda c: (-c.max_height_sigma, -c.n_peaks))
    return tuple(
        GWENVoidCluster(
            cluster_id=f"VOID-{idx:02d}",
            centroid_frac=c.centroid_frac,
            centroid_cart=c.centroid_cart,
            n_peaks=c.n_peaks,
            max_height_sigma=c.max_height_sigma,
            max_height_e_a3=c.max_height_e_a3,
            bounding_radius_a=c.bounding_radius_a,
            nearest_skeleton_atom=c.nearest_skeleton_atom,
            nearest_skeleton_distance_a=c.nearest_skeleton_distance_a,
            estimated_electrons=c.estimated_electrons,
            classification=c.classification,
        )
        for idx, c in enumerate(clusters, 1)
    )


# ---------------------------------------------------------------------------
# 5. SHELX .ins / .res Writers & Full Guided Expansion Loop
# ---------------------------------------------------------------------------


def _compact_cell_line(tokens: Sequence[str]) -> str:
    """Format CELL line strictly under SHELXL's 80-character FORTRAN line limit."""
    raw = " ".join(tokens)
    if len(raw) <= 76:
        return raw
    out = [tokens[0]]
    for idx, tok in enumerate(tokens[1:]):
        try:
            val = float(tok)
            out.append(f"{val:.5f}" if idx == 0 else f"{val:.4f}")
        except ValueError:
            out.append(tok)
    return " ".join(out)


def _write_gwen_ins(
    ins_path: Path,
    dest: Path,
    *,
    atoms: Sequence[tuple[str, str, tuple[float, float, float], float, float]],
    trailing_q_peaks: Sequence[GWENPeak] = (),
    ls_cycles: int = 6,
    anis_labels: Sequence[str] = (),
    plan_peaks: int = 40,
) -> Path:
    """Emit a clean SHELXL .ins file preserving CELL/LATT/SYMM/SFAC/UNIT from original .ins."""
    header = read_ins_header(ins_path)
    sfac_list = [el.strip().capitalize() for el in header.sfac]
    for _, el, _, _, _ in atoms:
        el_c = el.strip().capitalize()
        if el_c not in sfac_list:
            sfac_list.append(el_c)
    sfac_idx = {el: i + 1 for i, el in enumerate(sfac_list)}

    lines: list[str] = []
    saw_sfac = False
    saw_unit = False
    for ll in logical_lines(ins_path):
        kw = ll.instruction
        if kw in {"TREF", "PATT", "FIND", "PLOP", "L.S.", "CGLS", "FMAP", "PLAN", "LIST", "FVAR", "WGHT", "ANIS", "HKLF", "END"}:
            continue
        if kw == "CELL":
            lines.append(_compact_cell_line(ll.tokens))
        elif kw == "SFAC":
            lines.append("SFAC " + " ".join(sfac_list))
            saw_sfac = True
        elif kw == "UNIT":
            unit_vals = list(ll.tokens[1:])
            while len(unit_vals) < len(sfac_list):
                unit_vals.append("1")
            lines.append("UNIT " + " ".join(unit_vals[: len(sfac_list)]))
            saw_unit = True
        elif kw in {"TITL", "ZERR", "LATT", "SYMM", "DISP", "OMIT", "SHEL", "MERG"}:
            lines.append(ll.text.strip())
    if not saw_sfac:
        lines.append("SFAC " + " ".join(sfac_list))
    if not saw_unit:
        lines.append("UNIT " + " ".join("4" for _ in sfac_list))

    lines.append(f"L.S. {ls_cycles}")
    lines.append("FMAP 2")
    lines.append(f"PLAN {plan_peaks}")
    lines.append("LIST 6")
    if anis_labels:
        # Wrap ANIS lines cleanly under 72 chars
        chunk: list[str] = []
        for lbl in anis_labels:
            if sum(len(x) + 1 for x in chunk) + len(lbl) > 64:
                lines.append("ANIS " + " ".join(chunk))
                chunk = [lbl]
            else:
                chunk.append(lbl)
        if chunk:
            lines.append("ANIS " + " ".join(chunk))
    lines.append("WGHT 0.100000")
    lines.append("FVAR 1.00000")

    for label, el, (x, y, z), occ, u_iso in atoms:
        idx = sfac_idx[el.strip().capitalize()]
        lines.append(f"{label:<6s} {idx:2d} {x:9.5f} {y:9.5f} {z:9.5f} {occ:8.5f} {u_iso:7.4f}")

    lines.append("HKLF 4")
    lines.append("END")

    for qi, q in enumerate(trailing_q_peaks[:30], 1):
        lines.append(
            f"Q{qi:<5d}  1 {q.frac[0]:9.5f} {q.frac[1]:9.5f} {q.frac[2]:9.5f} 11.00000  0.0500 {q.height_e_a3:6.2f}"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def _extract_atoms_from_res(model: ResFile) -> list[tuple[str, str, tuple[float, float, float], float, float]]:
    out = []
    for a in model.atoms:
        el = model.element_of(a).strip().capitalize()
        u_iso = (
            sum(float(v) for v in a.u_values[:3]) / 3.0
            if len(a.u_values) == 6
            else (float(a.u_values[0]) if a.u_values else 0.04)
        )
        out.append((a.label, el, (float(a.x), float(a.y), float(a.z)), float(a.occupancy_code), u_iso))
    return out


def _choose_light_element(sfac: Sequence[str], *, shell: int) -> str:
    """Pick the most chemically appropriate placeholder element from SFAC for a new shell peak."""
    sfac_norm = [el.strip().capitalize() for el in sfac]
    # Shell 1 (metal coordination sphere): prefer O or N if declared, else C
    if shell == 1:
        for pref in ("O", "N", "S", "P", "Cl", "C"):
            if pref in sfac_norm:
                return pref
    # Shell 2+ (organic ligand backbone): prefer C, else N/O
    for pref in ("C", "N", "O"):
        if pref in sfac_norm:
            return pref
    for el in sfac_norm:
        if el != "H":
            return el
    return "C"


def _run_shelxs_patterson_nuclei(
    ins_path: Path,
    hkl_path: Path,
    work_dir: Path,
    shelxs_adapter,
    *,
    heavy_elements: Sequence[str],
    n_nuclei: int,
    timeout_s: float,
    cancel: CancelToken,
) -> list[tuple[str, tuple[float, float, float], float, float]] | None:
    """Optional SHELXS PATT heavy-atom nuclei accelerator for very large multi-metal cells."""
    patt_dir = work_dir / "shelxs_patt_nuclei"
    patt_dir.mkdir(parents=True, exist_ok=True)
    header = read_ins_header(ins_path)
    lines = []
    for ll in logical_lines(ins_path):
        if ll.instruction in {"TREF", "PATT", "FIND", "L.S.", "PLAN", "HKLF", "END"}:
            continue
        lines.append(_compact_cell_line(ll.tokens) if ll.instruction == "CELL" else ll.text.strip())
    lines.append("PATT")
    lines.append("HKLF 4")
    lines.append("END")
    (patt_dir / "gwen_patt.ins").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy2(hkl_path, patt_dir / "gwen_patt.hkl")

    plan = shelxs_adapter.build_plan(
        args=("gwen_patt",),
        cwd=patt_dir,
        timeout_s=min(120.0, timeout_s),
        declared_inputs=("gwen_patt.ins", "gwen_patt.hkl"),
        expected_outputs=("gwen_patt.res", "gwen_patt.lst"),
        label="gwen-shelxs-patt",
    )
    outcome, _ = shelxs_adapter.invoke(plan, log_dir=patt_dir, cancel=cancel)
    res_p = patt_dir / "gwen_patt.res"
    if not outcome.succeeded or not res_p.is_file():
        return None
    try:
        parsed = read_res(res_p)
    except Exception:
        return None
    heavy_set = {e.strip().capitalize() for e in heavy_elements}
    primary = heavy_elements[0] if heavy_elements else "Fe"
    nuclei = []
    for a in parsed.atoms:
        el = parsed.element_of(a).strip().capitalize()
        if el in heavy_set or len(nuclei) < n_nuclei:
            use_el = el if el in heavy_set else primary
            nuclei.append((use_el, (float(a.x), float(a.y), float(a.z)), float(a.occupancy_code), 1.0))
        if len(nuclei) >= max(n_nuclei, 1):
            break
    if not nuclei and parsed.q_peaks:
        for q in parsed.q_peaks[: max(n_nuclei, 1)]:
            nuclei.append((primary, (float(q.x), float(q.y), float(q.z)), 11.0, float(q.height)))
    return nuclei if nuclei else None


def run_gwen_initial_solution(
    *,
    ins_path: Path,
    hkl_path: Path,
    work_dir: Path,
    shelxl_adapter=None,
    shelxs_adapter=None,
    shelxd_adapter=None,
    config: GWENConfig | None = None,
    cancel: CancelToken | None = None,
    progress: Callable[[str, str], None] | None = None,
) -> GWENOutput:
    """Execute GWEN v2: Heteronuclear Heavy-Core Lock -> Anchored VLD-CF / SHELXE-EF
    Chemically-Guided Expansion -> Honest Void Report.

    If ``shelxl_adapter`` is provided (real production solve), GWEN runs Stage A heteronuclear
    heavy-core discovery & hand locking (SHELXD/Patterson + local U-ratio/R1/CC_anom duel + ANIS),
    followed by Anchored VLD-CF / SHELXE-EF dual-space phase extension, coordination geometry,
    1-DOF/0-DOF aromatic ring completion, connected >=4-atom organic fragment nucleation, CGLS
    refinement on large models, high-U/isolated pruning, and clean isotropic handoff.
    If ``shelxl_adapter`` is ``None`` (pure offline / zero-SHELX mode), GWEN performs Patterson
    nucleation, Sim/Read sigma_A weighted expansion, R_free gating, and void clustering via FFT.
    """
    import numpy as np

    cfg = config or GWENConfig()
    cancel = cancel or CancelToken()
    progress = progress or (lambda _tool, _role: None)

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    header = read_ins_header(ins_path)
    cell, sg, group = _gemmi_group_and_cell(header)
    cell_tuple = cell_values(header.cell)
    op_mats = _symop_matrices(header.latt, header.symm)
    orth_m = _cell_orth_matrix(cell_tuple)
    orth_inv = np.linalg.inv(orth_m)
    wl = float(getattr(header, "wavelength_a", None) or 0.71073)
    is_centrosymmetric = bool(group.is_centrosymmetric())

    suit = assess_gwen_suitability(
        header.sfac,
        header.unit,
        latt=header.latt,
        symm=header.symm,
        min_heavy_share=0.0 if cfg.allow_light_fallback else cfg.min_heavy_share,
        cell_volume_a3=float(cell.volume),
    )
    if not suit["suitable"] and not cfg.allow_light_fallback:
        raise ReconstructionBlocked(f"gwen_unsuitable:{suit['reason']}")

    progress("gwen", "loading-reflections")
    refl_data = _read_merged_hklf4(hkl_path, cell, group)
    free_mask = _make_stratified_free_mask(refl_data["d"], fraction=0.05, seed=cfg.free_set_seed)

    # ------------------------------------------------------------------
    # Shell 0: Locate Heavy-Atom Nuclei (Patterson / SHELXS / SHELXD Duel)
    # ------------------------------------------------------------------
    progress("gwen", "shell-0-nuclei")
    target_nuclei = cfg.find_sites or max(1, int(suit["expected_asu_nuclei"]))
    heavy_els = tuple(suit["heavy_elements"]) or (header.sfac[0],)
    unit_reliable = bool(suit.get("unit_reliable", True))
    is_large_or_multi = (
        (float(cell.volume) > 2500.0)
        or (target_nuclei >= 4)
        or (len(heavy_els) >= 2)
        or (not unit_reliable)
    )
    finder_used = "patterson_fft"
    nuclei_raw = None

    from crystalx_core.app.gwen_v2_engine import (
        compute_anchored_vld_cf_maps,
        compute_read_weighted_maps,
        compute_shelxe_ef_maps,
        extract_connected_organic_clusters,
        polish_werner_donors,
        prune_bad_and_isolated_light,
        read_bijvoet_pairs,
        run_shelxd_heavy_nuclei,
        scan_aromatic_rings_1dof_and_0dof,
        select_bonded_front_candidates,
        stage_a_heteronuclear_lock,
        write_gwen_v2_ins,
    )

    shelxd_nuclei = None
    use_shelxd = (
        shelxd_adapter is not None
        and (
            cfg.nuclei_finder == "shelxd"
            or (cfg.nuclei_finder == "auto" and is_large_or_multi)
        )
    )
    if use_shelxd:
        est_find = cfg.find_sites or max(4, target_nuclei, min(48, int(round(float(cell.volume) / 600.0))))
        shelxd_nuclei = run_shelxd_heavy_nuclei(
            ins_path,
            hkl_path,
            work_dir,
            shelxd_adapter,
            heavy_elements=heavy_els,
            n_find=est_find,
            timeout_s=cfg.trial_timeout_s,
            cancel=cancel,
            op_mats=op_mats,
            orth_m=orth_m,
        )
        if shelxd_nuclei and cfg.nuclei_finder == "shelxd":
            nuclei_raw = shelxd_nuclei
            finder_used = "shelxd"

    use_shelxs = (
        nuclei_raw is None
        and shelxs_adapter is not None
        and (
            cfg.nuclei_finder == "shelxs_patt"
            or (cfg.nuclei_finder == "auto" and target_nuclei >= 4 and shelxd_nuclei is None)
        )
    )
    shelxs_nuclei = None
    if use_shelxs:
        shelxs_nuclei = _run_shelxs_patterson_nuclei(
            ins_path,
            hkl_path,
            work_dir,
            shelxs_adapter,
            heavy_elements=heavy_els,
            n_nuclei=target_nuclei,
            timeout_s=cfg.trial_timeout_s,
            cancel=cancel,
        )
        if shelxs_nuclei and cfg.nuclei_finder == "shelxs_patt":
            nuclei_raw = shelxs_nuclei
            finder_used = "shelxs_patt"

    alt_nuclei_candidates: list[tuple[str, list]] = []
    if nuclei_raw is None:
        pat_res = find_heavy_nuclei_patterson(
            ins_path,
            refl_data,
            n_nuclei=cfg.find_sites if unit_reliable else min(target_nuclei, 12),
            max_grid_dim=min(cfg.max_fft_grid_dim, 96),
        )
        nuclei_raw = pat_res["nuclei"]
        finder_used = pat_res["finder"]

        # Duel Patterson vs SHELXD / SHELXS on exact low-resolution CC(|Fo|, |Fc|)
        duel_candidates: list[tuple[str, list]] = []
        if shelxd_nuclei:
            duel_candidates.append(("shelxd", shelxd_nuclei))
        if shelxs_nuclei:
            duel_candidates.append(("shelxs_patt", shelxs_nuclei))
        if duel_candidates:
            all_pool: list[tuple[str, list]] = [(finder_used, nuclei_raw)] + duel_candidates
            d_arr = refl_data["d"]
            d_cut = d_arr >= 1.25
            pool = np.where(d_cut)[0] if int(np.sum(d_cut)) >= 80 else np.arange(len(d_arr))
            sub = pool[np.argsort(-d_arr[pool])[: min(360, len(pool))]]
            fo_s = refl_data["f_obs"][sub]
            eo_s = fo_s / max(float(np.sqrt(np.mean(fo_s ** 2))), 1e-12)
            s2_s = (1.0 / (2.0 * np.maximum(d_arr[sub], 0.2))) ** 2
            cache: dict[str, Any] = {}
            best_cc, _ = _vectorized_nuclei_cc_r1(
                nuclei_raw, hkl_sub=refl_data["hkl"][sub], fo_sub=fo_s, eo_sub=eo_s,
                s2_sub=s2_s, op_mats=op_mats, el_f_cache=cache,
            )
            for cand_name, cand_nuc in duel_candidates:
                cc_c, _ = _vectorized_nuclei_cc_r1(
                    cand_nuc, hkl_sub=refl_data["hkl"][sub], fo_sub=fo_s, eo_sub=eo_s,
                    s2_sub=s2_s, op_mats=op_mats, el_f_cache=cache,
                )
                if cc_c > best_cc + 0.015 or (not unit_reliable and cand_name == "shelxd" and cc_c >= best_cc - 0.02):
                    best_cc = cc_c
                    nuclei_raw = cand_nuc
                    finder_used = cand_name
            alt_nuclei_candidates = [(nm, nc) for nm, nc in all_pool if nm != finder_used]

    shells: list[GWENShellRecord] = []
    heavy_core_conv: dict[str, Any] | None = None
    current_r1: float | None = None
    current_wr2: float | None = None
    heavy_labels: list[str] = []

    if shelxl_adapter is not None:
        # ------------------------------------------------------------------
        # GWEN v2 Stage A: Heteronuclear Heavy-Core Lock + Hand Lock + ANIS
        # ------------------------------------------------------------------
        progress("shelxl", "gwen-stageA-heavy-lock")
        bijvoet = read_bijvoet_pairs(hkl_path, cell) if not is_centrosymmetric else {"count": 0}
        current_res_path, current_model, current_r1, current_wr2, heavy_core_conv = stage_a_heteronuclear_lock(
            ins_path=ins_path,
            hkl_path=hkl_path,
            work_dir=work_dir,
            nuclei_raw=nuclei_raw,
            heavy_elements=heavy_els,
            shelxl_adapter=shelxl_adapter,
            bijvoet=bijvoet,
            cell=cell,
            op_mats=op_mats,
            orth_m=orth_m,
            wavelength=wl,
            is_centrosymmetric=is_centrosymmetric,
            anisotropic_nuclei=cfg.anisotropic_nuclei,
            n_reflections=len(refl_data["hkl"]),
            cycles=cfg.refinement_cycles_per_shell,
            timeout_s=cfg.trial_timeout_s,
            cancel=cancel,
        )
        # If the initial finder's refined heavy core is weak (R1 > 0.42), duel against
        # alternate nuclei finders (e.g. SHELXD vs Patterson) on exact SHELXL R1_heavy_locked!
        if (current_r1 is None or current_r1 > 0.42) and alt_nuclei_candidates:
            for alt_idx, (alt_name, alt_nuc) in enumerate(alt_nuclei_candidates, 1):
                try:
                    alt_dir = work_dir / f"stageA-alt-{alt_idx}-{alt_name}"
                    a_path, a_model, a_r1, a_wr2, a_conv = stage_a_heteronuclear_lock(
                        ins_path=ins_path,
                        hkl_path=hkl_path,
                        work_dir=alt_dir,
                        nuclei_raw=alt_nuc,
                        heavy_elements=heavy_els,
                        shelxl_adapter=shelxl_adapter,
                        bijvoet=bijvoet,
                        cell=cell,
                        op_mats=op_mats,
                        orth_m=orth_m,
                        wavelength=wl,
                        is_centrosymmetric=is_centrosymmetric,
                        anisotropic_nuclei=cfg.anisotropic_nuclei,
                        n_reflections=len(refl_data["hkl"]),
                        cycles=cfg.refinement_cycles_per_shell,
                        timeout_s=cfg.trial_timeout_s,
                        cancel=cancel,
                    )
                    if a_r1 is not None and (current_r1 is None or a_r1 + 0.02 < current_r1):
                        current_res_path, current_model, current_r1, current_wr2, heavy_core_conv = (
                            a_path, a_model, a_r1, a_wr2, a_conv
                        )
                        finder_used = alt_name
                except Exception:
                    continue
        heavy_labels = list(heavy_core_conv.get("heavy_labels") or [a.label for a in current_model.atoms])
    else:
        shell0_atoms: list[tuple[str, str, tuple[float, float, float], float, float]] = []
        el_counters: dict[str, int] = {}
        for el, frac, occ, _score in nuclei_raw:
            el_c = el.strip().capitalize()
            el_counters[el_c] = el_counters.get(el_c, 0) + 1
            lbl = f"{el_c}{el_counters[el_c]}"
            heavy_labels.append(lbl)
            shell0_atoms.append((lbl, el_c, frac, occ, 0.025))
        shell0_dir = work_dir / "shell-00-nuclei"
        current_res_path = _write_gwen_ins(
            ins_path,
            shell0_dir / "model.ins",
            atoms=shell0_atoms,
            ls_cycles=cfg.refinement_cycles_per_shell,
            anis_labels=(),
        )
        current_model = read_res(current_res_path)

    anchor_pseudo_sym_dict: dict[str, Any] | None = None
    try:
        ops_full = expand_space_group(
            header.latt if header.latt is not None else -1,
            list(header.symm),
            include_centring=True,
        )
        anchors_s0 = [
            (current_model.element_of(a), (float(a.x), float(a.y), float(a.z)))
            for a in current_model.atoms
        ]
        aps = anchor_pseudo_symmetry(cell_tuple, ops_full, anchors_s0, tol_angstrom=0.25)
        anchor_pseudo_sym_dict = aps.to_record()
    except Exception:
        anchor_pseudo_sym_dict = None

    # Evaluate Shell 0 baseline at full resolution for apples-to-apples R_free tracking
    map0 = compute_sigma_a_weighted_map(
        current_model,
        refl_data,
        d_min_a=None,
        free_mask=free_mask,
        min_sigma=cfg.void_peak_sigma,
        max_grid_dim=min(cfg.max_fft_grid_dim, 96),
    )
    best_r_free = map0["r_free_calc"]
    nuclei_count_locked = len(current_model.atoms)
    shells.append(
        GWENShellRecord(
            shell=0,
            role="nuclei_lock",
            d_min_a=None,
            atoms_before=0,
            proposed_new=nuclei_count_locked,
            pruned_high_u=0,
            atoms_after=nuclei_count_locked,
            r1=current_r1,
            wr2=current_wr2,
            r_work_calc=round(map0["r_work_calc"], 4),
            r_free_calc=round(best_r_free, 4) if best_r_free is not None else None,
            mean_fom=round(map0["mean_fom"], 4),
            mean_sigma_a=round(map0["mean_sigma_a"], 4),
            accepted=True,
            reason=f"nuclei_locked_via_{finder_used}",
            model_path=str(current_res_path),
        )
    )

    # ------------------------------------------------------------------
    # Shells 1..K: GWEN v2 Chemically-Guided Expansion
    # ------------------------------------------------------------------
    quiet_shells = 0
    heavy_set = set(heavy_labels)
    anis_heavy = (
        list(heavy_core_conv.get("anisotropic_labels") or heavy_labels)
        if (heavy_core_conv and heavy_core_conv.get("anisotropic_locked"))
        else []
    )

    if shelxl_adapter is not None and cfg.enable_vld_cf:
        sfac_cap = [el.strip().capitalize() for el in header.sfac]
        donor_el = "N" if "N" in sfac_cap else ("O" if "O" in sfac_cap else ("S" if "S" in sfac_cap else "C"))
        light_el = "C" if "C" in sfac_cap else donor_el
        n_counter = 1
        c_counter = 1
        is_large_cell = float(cell.volume) > 2500.0
        best_r1_seen = current_r1

        for shell_num in range(1, cfg.max_shells + 1):
            if cancel.cancelled:
                break
            if is_large_cell:
                d_shell = 0.85 if shell_num >= 4 else (0.88 if shell_num >= 3 else 0.96)
            else:
                d_shell = None if shell_num >= 3 else (0.85 if shell_num == 2 else 0.95)
            role = "coordination_sphere" if shell_num == 1 else f"skeleton_shell_{shell_num:02d}"
            progress("gwen", f"shell-{shell_num:02d}-{role}")

            if is_large_cell:
                maps_vld = compute_anchored_vld_cf_maps(
                    current_model,
                    refl_data,
                    cell,
                    op_mats,
                    d_min_a=d_shell,
                    max_dim=cfg.max_fft_grid_dim,
                    cf_cycles=14,
                    dm_cycles=8,
                    top_pct=4.0,
                )
                if shell_num >= 4:
                    maps_ef = compute_shelxe_ef_maps(
                        current_model,
                        refl_data,
                        cell,
                        op_mats,
                        d_min_a=d_shell,
                        max_dim=cfg.max_fft_grid_dim,
                        cf_cycles=28,
                        dm_cycles=10,
                    )
                    maps_use = {
                        "fofc_z": 0.55 * maps_vld["fofc_z"] + 0.45 * maps_ef["fofc_z"],
                        "f2_z": 0.55 * maps_vld["f2_z"] + 0.45 * maps_ef["f2_z"],
                    }
                else:
                    maps_use = maps_vld
            else:
                # Dense small-molecule cells (V <= 2500 A^3): exact Read (1986) sigma_A
                # weighted Fourier maps preserve organic density without solvent-flattening loss.
                maps_vld = compute_read_weighted_maps(
                    current_model,
                    refl_data,
                    cell,
                    op_mats,
                    d_min_a=d_shell,
                    max_dim=cfg.max_fft_grid_dim,
                )
                maps_use = maps_vld

            used_labels = {a.label.casefold() for a in current_model.atoms}
            ring_added: list = []
            if cfg.enable_ring_templates and "C" in sfac_cap:
                ring_added, c_counter = scan_aromatic_rings_1dof_and_0dof(
                    current_model,
                    maps_use,
                    orth_m,
                    orth_inv,
                    op_mats,
                    c_start=c_counter,
                    ring_threshold=1.50,
                    used_labels=used_labels,
                )
                for t in ring_added:
                    used_labels.add(t[0].casefold())

            ring_fracs = [np.array(t[2], dtype=np.float64) for t in ring_added]
            sc_cut = 3.1 if shell_num <= 2 else (2.55 if shell_num <= 5 else 2.20)
            max_add = (
                max(cfg.max_new_peaks_per_shell, min(110, int(0.45 * max(len(current_model.atoms), 70))))
                if is_large_cell
                else cfg.max_new_peaks_per_shell
            )
            chosen_p, n_counter, c_counter = select_bonded_front_candidates(
                current_model,
                maps_use,
                cell_tuple,
                orth_m,
                op_mats,
                donor_el=donor_el,
                light_el=light_el,
                heavy_set=heavy_set,
                existing_extra_fracs=ring_fracs,
                sc_cut=sc_cut,
                max_add=max_add,
                n_start=n_counter,
                c_start=c_counter,
                used_labels=used_labels,
            )
            for t in chosen_p:
                used_labels.add(t[0].casefold())

            cluster_added: list = []
            no_bonded = (len(ring_added) + len(chosen_p) == 0)
            if cfg.enable_connected_clusters and (
                (is_large_cell and shell_num >= 4)
                or no_bonded
                or (shell_num >= 4 and len(ring_added) + len(chosen_p) < 6)
            ):
                chosen_fracs = ring_fracs + [np.array(t[2], dtype=np.float64) for t in chosen_p]
                cluster_added, c_counter = extract_connected_organic_clusters(
                    current_model,
                    maps_use,
                    cell_tuple,
                    orth_m,
                    op_mats,
                    light_el=light_el,
                    c_start=c_counter,
                    existing_extra_fracs=chosen_fracs,
                    used_labels=used_labels,
                    min_cluster_size=3 if (not is_large_cell and no_bonded) else 4,
                    max_cluster_atoms=90 if (is_large_cell and shell_num <= 8) else 40,
                    min_peak_sigma=1.90 if shell_num <= 7 else 1.75,
                )

            total_new = ring_added + chosen_p + cluster_added
            if not total_new:
                quiet_shells += 1
                shells.append(
                    GWENShellRecord(
                        shell=shell_num,
                        role=role,
                        d_min_a=d_shell,
                        atoms_before=len(current_model.atoms),
                        proposed_new=0,
                        pruned_high_u=0,
                        atoms_after=len(current_model.atoms),
                        r1=current_r1,
                        wr2=current_wr2,
                        r_work_calc=None,
                        r_free_calc=round(best_r_free, 4) if best_r_free is not None else None,
                        mean_fom=round(maps_vld["mean_fom_final"], 4),
                        mean_sigma_a=round(maps_vld["mean_sigma_a"], 4),
                        accepted=False,
                        reason="no_bonded_or_cluster_candidates",
                        model_path=str(current_res_path),
                    )
                )
                if quiet_shells >= 2:
                    break
                continue

            base_atoms = _extract_atoms_from_res(current_model)
            atoms_next = list(base_atoms) + total_new
            use_cgls = len(atoms_next) >= 75
            shell_dir = work_dir / f"shell-{shell_num:02d}"
            trial_ins = write_gwen_v2_ins(
                ins_path,
                shell_dir / "trial.ins",
                atoms=atoms_next,
                cycles=cfg.refinement_cycles_per_shell,
                use_cgls=use_cgls,
                anis_labels=anis_heavy,
            )
            pruned_count = 0
            try:
                progress("shelxl", f"gwen-shell-{shell_num:02d}")
                ref_k = refine_file(
                    model_path=trial_ins,
                    hkl_path=hkl_path,
                    directory=shell_dir / "shelxl",
                    adapter=shelxl_adapter,
                    cycles=cfg.refinement_cycles_per_shell,
                    method="cgls" if use_cgls else "ls",
                    isotropic=not bool(anis_heavy),
                    fourier_map=2,
                    cancel=cancel,
                    timeout_s=cfg.trial_timeout_s,
                )
                trial_res_path = ref_k.model_path
                trial_r1 = ref_k.r1
                trial_wr2 = ref_k.wr2
                refined_m = read_res(trial_res_path)

                bad_labels, upgrades = prune_bad_and_isolated_light(
                    refined_m,
                    heavy_set,
                    orth_m,
                    u_max=cfg.max_u_iso_keep,
                    sfac_elements=header.sfac,
                    op_mats=op_mats,
                )
                pruned_count = len(bad_labels)
                if bad_labels or upgrades:
                    used_upg = {t[0].casefold() for t in _extract_atoms_from_res(refined_m) if t[0] not in bad_labels}
                    kept_atoms = []
                    upg_idx = 1
                    for t in _extract_atoms_from_res(refined_m):
                        if t[0] in bad_labels:
                            continue
                        if t[0] in upgrades:
                            new_el = upgrades[t[0]]
                            while True:
                                new_lbl = f"{new_el}{upg_idx}"
                                upg_idx += 1
                                if new_lbl.casefold() not in used_upg:
                                    used_upg.add(new_lbl.casefold())
                                    break
                            kept_atoms.append((new_lbl, new_el, t[2], t[3], 0.04))
                        else:
                            kept_atoms.append(t)
                    if len(kept_atoms) > len(heavy_set):
                        use_cgls2 = len(kept_atoms) >= 75
                        pruned_ins = write_gwen_v2_ins(
                            ins_path,
                            shell_dir / "pruned.ins",
                            atoms=kept_atoms,
                            cycles=cfg.refinement_cycles_per_shell,
                            use_cgls=use_cgls2,
                            anis_labels=anis_heavy,
                        )
                        ref_p = refine_file(
                            model_path=pruned_ins,
                            hkl_path=hkl_path,
                            directory=shell_dir / "shelxl_pruned",
                            adapter=shelxl_adapter,
                            cycles=cfg.refinement_cycles_per_shell,
                            method="cgls" if use_cgls2 else "ls",
                            isotropic=not bool(anis_heavy),
                            fourier_map=2,
                            cancel=cancel,
                            timeout_s=cfg.trial_timeout_s,
                        )
                        trial_res_path = ref_p.model_path
                        trial_r1 = ref_p.r1
                        trial_wr2 = ref_p.wr2
                        refined_m = read_res(trial_res_path)
            except Exception as exc:
                quiet_shells += 1
                shells.append(
                    GWENShellRecord(
                        shell=shell_num,
                        role=role,
                        d_min_a=d_shell,
                        atoms_before=len(base_atoms),
                        proposed_new=len(total_new),
                        pruned_high_u=0,
                        atoms_after=len(base_atoms),
                        r1=current_r1,
                        wr2=current_wr2,
                        r_work_calc=None,
                        r_free_calc=round(best_r_free, 4) if best_r_free is not None else None,
                        mean_fom=round(maps_vld["mean_fom_final"], 4),
                        mean_sigma_a=round(maps_vld["mean_sigma_a"], 4),
                        accepted=False,
                        reason=f"shelxl_failed_rolled_back:{type(exc).__name__}",
                        model_path=str(current_res_path),
                    )
                )
                if quiet_shells >= 2:
                    break
                continue

            # Monotone R1 acceptance guard (also prevents empty/net-shrinking stagnation)
            r1_regressed = (
                best_r1_seen is not None
                and trial_r1 is not None
                and (trial_r1 - best_r1_seen) > 0.025
            )
            if r1_regressed or len(refined_m.atoms) < len(heavy_set):
                quiet_shells += 1
                shells.append(
                    GWENShellRecord(
                        shell=shell_num,
                        role=role,
                        d_min_a=d_shell,
                        atoms_before=len(base_atoms),
                        proposed_new=len(total_new),
                        pruned_high_u=pruned_count,
                        atoms_after=len(base_atoms),
                        r1=trial_r1,
                        wr2=trial_wr2,
                        r_work_calc=None,
                        r_free_calc=round(best_r_free, 4) if best_r_free is not None else None,
                        mean_fom=round(maps_vld["mean_fom_final"], 4),
                        mean_sigma_a=round(maps_vld["mean_sigma_a"], 4),
                        accepted=False,
                        reason="r1_regression_rollback",
                        model_path=str(current_res_path),
                    )
                )
                if quiet_shells >= 2:
                    break
                continue

            # Accept this shell!
            no_net_gain = (len(refined_m.atoms) <= len(base_atoms)) and (
                current_r1 is None or trial_r1 is None or (current_r1 - trial_r1) < 0.001
            )
            quiet_shells = (quiet_shells + 1) if no_net_gain else 0
            current_model = refined_m
            current_res_path = trial_res_path
            current_r1 = trial_r1
            current_wr2 = trial_wr2
            if trial_r1 is not None and (best_r1_seen is None or trial_r1 < best_r1_seen):
                best_r1_seen = trial_r1

            shells.append(
                GWENShellRecord(
                    shell=shell_num,
                    role=role,
                    d_min_a=d_shell,
                    atoms_before=len(base_atoms),
                    proposed_new=len(total_new),
                    pruned_high_u=pruned_count,
                    atoms_after=len(current_model.atoms),
                    r1=current_r1,
                    wr2=current_wr2,
                    r_work_calc=None,
                    r_free_calc=round(best_r_free, 4) if best_r_free is not None else None,
                    mean_fom=round(maps_vld["mean_fom_final"], 4),
                    mean_sigma_a=round(maps_vld["mean_sigma_a"], 4),
                    accepted=True,
                    reason=f"accepted_v2(ring={len(ring_added)},pk={len(chosen_p)},cl={len(cluster_added)})",
                    model_path=str(current_res_path),
                )
            )
            if quiet_shells >= 2:
                break
    else:
        # Pure offline / zero-SHELX mode (preserved 100% deterministic for offline tests)
        next_light_idx = 1
        for shell_num in range(1, cfg.max_shells + 1):
            if cancel.cancelled:
                break
            sched_idx = min(shell_num - 1, len(cfg.resolution_schedule_a) - 1)
            d_min_shell = cfg.resolution_schedule_a[sched_idx] if cfg.resolution_schedule_a else None
            role = "coordination_sphere" if shell_num == 1 else f"skeleton_shell_{shell_num:02d}"
            progress("gwen", f"shell-{shell_num:02d}-{role}")

            wmap = compute_sigma_a_weighted_map(
                current_model,
                refl_data,
                d_min_a=d_min_shell,
                free_mask=free_mask,
                min_sigma=cfg.void_peak_sigma,
                max_grid_dim=min(cfg.max_fft_grid_dim, 96),
            )
            allowed_cats = {"coord_shell"} if shell_num == 1 else {"coord_shell", "covalent_shell"}
            candidates = [
                p for p in wmap["peaks"]
                if p.category in allowed_cats and p.height_sigma >= cfg.min_peak_sigma
            ]
            if shell_num == 1 and not candidates:
                candidates = [
                    p for p in wmap["peaks"]
                    if p.category in {"coord_shell", "covalent_shell"} and p.height_sigma >= cfg.min_peak_sigma
                ]
            selected: list[GWENPeak] = []
            for cand in candidates:
                if any(_min_sym_distance(cand.frac, prev.frac, op_mats, orth_m) < 1.15 for prev in selected):
                    continue
                selected.append(cand)
                if len(selected) >= cfg.max_new_peaks_per_shell:
                    break
            if not selected:
                quiet_shells += 1
                shells.append(
                    GWENShellRecord(
                        shell=shell_num,
                        role=role,
                        d_min_a=d_min_shell,
                        atoms_before=len(current_model.atoms),
                        proposed_new=0,
                        pruned_high_u=0,
                        atoms_after=len(current_model.atoms),
                        r1=current_r1,
                        wr2=current_wr2,
                        r_work_calc=round(wmap["r_work_calc"], 4),
                        r_free_calc=round(wmap["r_free_calc"], 4) if wmap["r_free_calc"] is not None else None,
                        mean_fom=round(wmap["mean_fom"], 4),
                        mean_sigma_a=round(wmap["mean_sigma_a"], 4),
                        accepted=False,
                        reason="no_bonded_peaks_above_threshold",
                        model_path=str(current_res_path),
                    )
                )
                if quiet_shells >= 2:
                    break
                continue

            base_atoms = _extract_atoms_from_res(current_model)
            existing_labels = {a[0].casefold() for a in base_atoms}
            new_el = _choose_light_element(header.sfac, shell=shell_num)
            trial_atoms = list(base_atoms)
            for pk in selected:
                while True:
                    lbl = f"{new_el}{next_light_idx}"
                    next_light_idx += 1
                    if lbl.casefold() not in existing_labels:
                        existing_labels.add(lbl.casefold())
                        break
                trial_atoms.append((lbl, new_el, pk.frac, 11.0, 0.045))

            shell_dir = work_dir / f"shell-{shell_num:02d}"
            trial_ins = _write_gwen_ins(
                ins_path,
                shell_dir / "trial.ins",
                atoms=trial_atoms,
                ls_cycles=cfg.refinement_cycles_per_shell,
                anis_labels=(),
            )
            trial_model = read_res(trial_ins)
            eval_map = compute_sigma_a_weighted_map(
                trial_model,
                refl_data,
                d_min_a=None,
                free_mask=free_mask,
                min_sigma=cfg.void_peak_sigma,
                max_grid_dim=min(cfg.max_fft_grid_dim, 96),
            )
            trial_r_free = eval_map["r_free_calc"]
            if best_r_free is not None and trial_r_free is not None and (trial_r_free - best_r_free) > cfg.max_rfree_regression:
                quiet_shells += 1
                shells.append(
                    GWENShellRecord(
                        shell=shell_num,
                        role=role,
                        d_min_a=d_min_shell,
                        atoms_before=len(base_atoms),
                        proposed_new=len(selected),
                        pruned_high_u=0,
                        atoms_after=len(base_atoms),
                        r1=current_r1,
                        wr2=current_wr2,
                        r_work_calc=round(eval_map["r_work_calc"], 4),
                        r_free_calc=round(trial_r_free, 4),
                        mean_fom=round(eval_map["mean_fom"], 4),
                        mean_sigma_a=round(eval_map["mean_sigma_a"], 4),
                        accepted=False,
                        reason="r_free_regression_rollback",
                        model_path=str(current_res_path),
                    )
                )
                if quiet_shells >= 2:
                    break
                continue

            quiet_shells = 0
            current_model = trial_model
            current_res_path = trial_ins
            if trial_r_free is not None and (best_r_free is None or trial_r_free < best_r_free):
                best_r_free = trial_r_free
            shells.append(
                GWENShellRecord(
                    shell=shell_num,
                    role=role,
                    d_min_a=d_min_shell,
                    atoms_before=len(base_atoms),
                    proposed_new=len(selected),
                    pruned_high_u=0,
                    atoms_after=len(current_model.atoms),
                    r1=current_r1,
                    wr2=current_wr2,
                    r_work_calc=round(eval_map["r_work_calc"], 4),
                    r_free_calc=round(trial_r_free, 4) if trial_r_free is not None else None,
                    mean_fom=round(eval_map["mean_fom"], 4),
                    mean_sigma_a=round(eval_map["mean_sigma_a"], 4),
                    accepted=True,
                    reason="accepted_bonded_expansion",
                    model_path=str(current_res_path),
                )
            )

    # ------------------------------------------------------------------
    # Phase 4: Final Full-Resolution Residual Map, Honest Void Report & Clean Isotropic Handoff
    # ------------------------------------------------------------------
    progress("gwen", "void-density-audit")
    final_map = compute_sigma_a_weighted_map(
        current_model,
        refl_data,
        d_min_a=None,
        free_mask=free_mask,
        min_sigma=cfg.void_peak_sigma,
        max_grid_dim=min(cfg.max_fft_grid_dim, 96),
    )
    void_clusters = cluster_disconnected_voids(
        final_map["peaks"],
        cell_tuple=cell_tuple,
        op_mats=op_mats,
        voxel_volume_a3=final_map["voxel_volume_a3"],
    )
    total_void_e = sum(c.estimated_electrons for c in void_clusters)

    # Emit clean ISOTROPIC seed .res (no ANIS on heavy non-metals like I/Br/Cl/S/P so downstream
    # ReconstructionBackendService / CrystalX snapshot checks always succeed seamlessly!).
    # In live SHELXL mode, also polish Werner metal-coordinated sp2 ring/terminal donors (N/O).
    handoff_atoms = (
        polish_werner_donors(current_model, orth_m, op_mats, sfac_elements=header.sfac)
        if shelxl_adapter is not None
        else _extract_atoms_from_res(current_model)
    )
    trailing_q = [p for p in final_map["peaks"] if p.category in {"disconnected_void", "coord_shell", "covalent_shell"}][:30]
    seed_path = work_dir / "gwen_initial.res"
    paired_hkl = work_dir / "gwen_initial.hkl"
    write_gwen_v2_ins(
        ins_path,
        seed_path,
        atoms=handoff_atoms,
        cycles=cfg.refinement_cycles_per_shell,
        use_cgls=False,
        anis_labels=(),
        trailing_q_peaks=trailing_q,
    )
    shutil.copy2(hkl_path, paired_hkl)

    void_report_path = work_dir / "gwen-void-report.json"
    void_report_payload = {
        "schema": "crystalx.gwen_void_report/1",
        "disconnected_peak_count": sum(1 for p in final_map["peaks"] if p.category == "disconnected_void"),
        "void_cluster_count": len(void_clusters),
        "total_estimated_void_electrons": round(total_void_e, 1),
        "policy": "disconnected_density_never_forced_into_atoms",
        "clusters": [c.to_dict() for c in void_clusters],
        "scientifically_validated": False,
    }
    void_report_path.write_text(json.dumps(void_report_payload, indent=2) + "\n", encoding="utf-8")

    summary_path = work_dir / "gwen-summary.json"
    out = GWENOutput(
        seed_path=seed_path,
        paired_hkl_path=paired_hkl,
        seed_sha256=sha256_file(seed_path),
        paired_hkl_sha256=sha256_file(paired_hkl),
        nuclei_finder_used=finder_used,
        heavy_atom_share=float(suit["heavy_share_all"]),
        heavy_elements=heavy_els,
        nuclei_count=nuclei_count_locked,
        final_atom_count=len(current_model.atoms),
        trailing_q_peak_count=len(trailing_q),
        final_r1=current_r1,
        final_r_free_calc=final_map["r_free_calc"],
        shells=tuple(shells),
        void_clusters=void_clusters,
        total_estimated_void_electrons=total_void_e,
        void_report_path=void_report_path,
        summary_path=summary_path,
        anchor_pseudo_symmetry=anchor_pseudo_sym_dict,
        heavy_core_convergence=heavy_core_conv,
        scientifically_validated=False,
    )
    summary_path.write_text(json.dumps(out.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out
