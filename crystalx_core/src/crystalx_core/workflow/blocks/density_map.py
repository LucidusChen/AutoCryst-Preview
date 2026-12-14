"""Block 2: Symmetry- and periodic-aware density-map peak classification.

All distance calculations expand declared LATT/SYMM symmetry operations and
complete periodic lattice translations in Cartesian coordinates. On-atom
residual peaks (<0.5 A) become atom-level evidence for Block 4 rather than
new-site proposals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import math
from pathlib import Path
from typing import Sequence

from crystalx_core.domain.symmetry import PseudoSymmetryOp
from crystalx_core.geometry.model import COVALENT_RADII, orthogonalisation_matrix
from crystalx_core.io.shelx_res import ResFile
from crystalx_core.refinement.adaptive import AdaptivePolicy, _symmetry_fractional
from crystalx_core.refinement.cycle import METALS, cell_values
from crystalx_core.workflow.reconstruction import ReconstructionBlocked

__all__ = [
    "HEAVY_NONMETALS",
    "MapPolicy",
    "SymContact",
    "BondVector",
    "ClassifiedPeak",
    "AtomDensityFeedback",
    "GhostPairDiagnostic",
    "GhostRatioMeasurement",
    "DensityMapSummary",
    "element_covalent_radius",
    "metal_first_shell_window",
    "light_bond_window",
    "sym_periodic_distance",
    "compute_mirror_pair_diagnostic",
    "compute_ghost_ratio",
    "extract_density_map",
]

HEAVY_NONMETALS = frozenset(("Si", "P", "S", "Cl", "As", "Se", "Br", "Te", "I"))
_MAP_NAMES = {2: "Fo-Fc", 3: "Fo", 4: "2Fo-Fc"}


@dataclass(frozen=True)
class MapPolicy:
    """Explicit geometric classification boundaries for Block 2."""

    on_atom_radius_angstrom: float = 0.50
    metal_ripple_radius_angstrom: float = 1.20
    split_candidate_radius_angstrom: float = 1.00
    first_shell_min_angstrom: float = 1.75
    first_shell_max_angstrom: float = 2.65
    light_bond_min_angstrom: float = 1.15
    light_bond_max_angstrom: float = 1.75
    heavy_nonmetal_bond_max_angstrom: float = 2.15
    covalent_radius_scale: float = 1.25
    existing_bond_min_angstrom: float = 0.90
    existing_bond_max_angstrom: float = 2.40
    existing_metal_bond_max_angstrom: float = 3.00
    max_sites: int = 20_000
    max_image_candidates: int = 2_000_000

    def __post_init__(self) -> None:
        for name in (
            "on_atom_radius_angstrom",
            "split_candidate_radius_angstrom",
            "first_shell_min_angstrom",
            "first_shell_max_angstrom",
            "light_bond_min_angstrom",
            "light_bond_max_angstrom",
            "heavy_nonmetal_bond_max_angstrom",
            "covalent_radius_scale",
            "existing_bond_min_angstrom",
            "existing_bond_max_angstrom",
            "existing_metal_bond_max_angstrom",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(self.metal_ripple_radius_angstrom, bool)
            or not math.isfinite(self.metal_ripple_radius_angstrom)
            or self.metal_ripple_radius_angstrom < 0
        ):
            raise ValueError("metal_ripple_radius_angstrom must be finite and nonnegative")
        if not (
            self.on_atom_radius_angstrom
            < self.split_candidate_radius_angstrom
            <= self.light_bond_min_angstrom
            < self.light_bond_max_angstrom
            <= self.heavy_nonmetal_bond_max_angstrom
        ):
            raise ValueError("MapPolicy distance thresholds must be ordered")
        if self.first_shell_min_angstrom >= self.first_shell_max_angstrom:
            raise ValueError("first_shell_min_angstrom must be below first_shell_max_angstrom")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SymContact:
    """One symmetry-periodic contact from an existing atom to a density peak.

    ``local_vector_cart`` is the Cartesian vector from the ASU parent atom to
    the symmetry-mapped peak image, rotated back into the parent's ASU frame so
    exact bond angles can be computed directly against the parent's bonded
    neighbor vectors.
    """

    site_id: str
    element: str
    distance_angstrom: float
    local_vector_cart: tuple[float, float, float]
    is_metal: bool
    window_min_angstrom: float
    window_max_angstrom: float

    def to_dict(self) -> dict:
        return {
            "site_id": self.site_id,
            "element": self.element,
            "distance_angstrom": round(self.distance_angstrom, 5),
            "is_metal": self.is_metal,
            "window_min_angstrom": round(self.window_min_angstrom, 4),
            "window_max_angstrom": round(self.window_max_angstrom, 4),
        }


@dataclass(frozen=True)
class BondVector:
    """One existing symmetry-periodic bond vector originating at an ASU atom."""

    neighbor_site_id: str
    neighbor_element: str
    vector_cart: tuple[float, float, float]
    distance_angstrom: float


@dataclass(frozen=True)
class ClassifiedPeak:
    """One observed density peak with full symmetry-periodic classification."""

    raw_label: str
    fractional: tuple[float, float, float]
    cartesian: tuple[float, float, float]
    height: float
    sigma_ratio: float | None
    category: str
    nearest_atom_id: str | None
    nearest_atom_element: str | None
    nearest_atom_distance_angstrom: float | None
    nearest_metal_id: str | None
    nearest_metal_distance_angstrom: float | None
    contacts: tuple[SymContact, ...] = ()
    ghost_partner_labels: tuple[str, ...] = ()
    ghost_of_atom_id: str | None = None
    on_pseudo_symmetry_locus: bool = False

    def to_dict(self) -> dict:
        return {
            "raw_label": self.raw_label,
            "fractional": [round(v, 6) for v in self.fractional],
            "height": self.height,
            "sigma_ratio": self.sigma_ratio,
            "category": self.category,
            "nearest_atom_id": self.nearest_atom_id,
            "nearest_atom_element": self.nearest_atom_element,
            "nearest_atom_distance_angstrom": (
                round(self.nearest_atom_distance_angstrom, 5)
                if self.nearest_atom_distance_angstrom is not None
                else None
            ),
            "nearest_metal_id": self.nearest_metal_id,
            "nearest_metal_distance_angstrom": (
                round(self.nearest_metal_distance_angstrom, 5)
                if self.nearest_metal_distance_angstrom is not None
                else None
            ),
            "contacts": [c.to_dict() for c in self.contacts],
            "ghost_partner_labels": list(self.ghost_partner_labels),
            "ghost_of_atom_id": self.ghost_of_atom_id,
            "on_pseudo_symmetry_locus": self.on_pseudo_symmetry_locus,
        }


@dataclass(frozen=True)
class AtomDensityFeedback:
    """Near-atom residual (<0.5 A) attached as evidence about an existing atom."""

    site_id: str
    element: str
    peak_labels: tuple[str, ...]
    max_on_atom_height: float
    min_distance_angstrom: float
    suggested_direction: str = "heavier_or_adp_check"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GhostPairDiagnostic:
    """Mirror/inversion-pair fraction on non-anchor atoms and peaks vs shifted-locus control."""

    operation_label: str
    operation_kind: str
    sites_tested: int
    sites_excluded_near_locus: int
    paired_sites: int
    mirror_pair_fraction: float | None
    control_mirror_pair_fraction: float | None
    excess_over_control: float | None
    peaks_tested: int
    peak_mirror_pair_fraction: float | None
    peak_control_fraction: float | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GhostRatioMeasurement:
    """Quantification of residual density at pseudo-symmetry ghost positions ``h(a)``."""

    exact_map_ghost_ratio: float | None
    q_peak_ghost_presence_fraction: float | None
    q_peak_ghost_mean_height: float | None
    evaluated_atom_count: int
    method: str  # "fcf_fo_map" | "q_peak_proxy" | "insufficient_atoms"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DensityMapSummary:
    """Structured Block 2 output passed to Blocks 3, 4 and 6."""

    map_type: str
    fourier_map_code: int
    max_peak_e_a3: float | None
    min_hole_e_a3: float | None
    one_sigma_e_a3: float | None
    features: tuple[ClassifiedPeak, ...]
    atom_feedback: dict[str, AtomDensityFeedback]
    atom_bond_vectors: dict[str, tuple[BondVector, ...]]
    source_model_sha256: str
    symmetry_operation_count: int
    policy: MapPolicy
    ghost_diagnostics: tuple[GhostPairDiagnostic, ...] = ()

    def to_record(self) -> dict:
        counts: dict[str, int] = {}
        for peak in self.features:
            counts[peak.category] = counts.get(peak.category, 0) + 1
        return {
            "map_type": self.map_type,
            "fourier_map_code": self.fourier_map_code,
            "max_peak_e_a3": self.max_peak_e_a3,
            "min_hole_e_a3": self.min_hole_e_a3,
            "one_sigma_e_a3": self.one_sigma_e_a3,
            "feature_count": len(self.features),
            "category_counts": counts,
            "atom_feedback": {k: v.to_dict() for k, v in sorted(self.atom_feedback.items())},
            "features": [peak.to_dict() for peak in self.features],
            "ghost_diagnostics": [d.to_dict() for d in self.ghost_diagnostics],
            "source_model_sha256": self.source_model_sha256,
            "symmetry_operation_count": self.symmetry_operation_count,
            "policy": self.policy.to_dict(),
            "non_difference_map_caveat": (
                None if self.fourier_map_code == 2 else f"peak heights come from {self.map_type} (FMAP {self.fourier_map_code}), not Fo-Fc"
            ),
        }

    def to_dict(self) -> dict:
        return self.to_record()


def element_covalent_radius(symbol: str, *, gemmi_module=None) -> float:
    """Covalent radius in Angstrom using Gemmi with Cordero-table fallback."""
    canonical = symbol.strip().capitalize()
    if gemmi_module is None:
        try:
            import gemmi as gemmi_module  # type: ignore[no-redef]
        except ImportError:
            gemmi_module = None
    if gemmi_module is not None:
        try:
            radius = float(gemmi_module.Element(canonical).covalent_r)
            if math.isfinite(radius) and radius > 0:
                return radius
        except Exception:
            pass
    return COVALENT_RADII.get(canonical, 1.40)


def metal_first_shell_window(
    metal_element: str,
    *,
    policy: MapPolicy | None = None,
    gemmi_module=None,
) -> tuple[float, float]:
    """Element-aware metal-to-donor first coordination shell window.

    Uses the metal's covalent radius against typical N/O/C/S/P/halide donor
    radii (0.66..1.05 A) so transition metals stay near the 1.75..2.65 A
    baseline while smaller metals (Li, Be) and larger alkali/alkaline-earth/
    lanthanide cations (K, Rb, Cs, Ba) receive physically accurate windows.
    """
    policy = policy or MapPolicy()
    r_m = element_covalent_radius(metal_element, gemmi_module=gemmi_module)
    if r_m <= 1.30:  # Li, Be, Mg-like small metals
        lo = max(1.50, r_m + 0.66 - 0.35)
        hi = max(policy.first_shell_max_angstrom, r_m + 1.05 + 0.35)
        return (min(lo, policy.first_shell_min_angstrom), min(hi, 2.75))
    if r_m >= 1.75:  # K, Ca, Rb, Sr, Cs, Ba, lanthanides
        lo = max(policy.first_shell_min_angstrom, r_m + 0.66 - 0.55)
        hi = min(3.40, max(policy.first_shell_max_angstrom, r_m + 1.05 + 0.35))
        return (lo, hi)
    # Ordinary transition / post-transition metals (Ag, Cu, Zn, Fe, Co, Ni, Cd, Pt, Au, ...)
    lo = min(policy.first_shell_min_angstrom, max(1.65, r_m + 0.66 - 0.40))
    hi = max(policy.first_shell_max_angstrom, min(2.85, r_m + 1.05 + 0.35))
    return (lo, hi)


def light_bond_window(
    parent_element: str,
    *,
    policy: MapPolicy | None = None,
    candidate_elements: tuple[str, ...] = (),
) -> tuple[float, float]:
    """Covalent bond window for growing a new light/non-metal site from ``parent_element``."""
    policy = policy or MapPolicy()
    canonical = parent_element.strip().capitalize()
    has_heavy_nonmetal = canonical in HEAVY_NONMETALS or any(
        e.strip().capitalize() in HEAVY_NONMETALS for e in candidate_elements
    )
    upper = policy.heavy_nonmetal_bond_max_angstrom if has_heavy_nonmetal else policy.light_bond_max_angstrom
    return (policy.light_bond_min_angstrom, upper)


def _symmetry_index(model: ResFile, policy: MapPolicy, radius: float) -> dict:
    try:
        import gemmi
        import numpy as np
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise ReconstructionBlocked("adaptive_geometry_provider_unavailable") from exc

    n = len(model.atoms)
    if not 1 <= n <= policy.max_sites or model.header.cell is None:
        raise ReconstructionBlocked("adaptive_geometry_site_or_cell_bound_exceeded")
    try:
        matrix = np.asarray(orthogonalisation_matrix(cell_values(model.header.cell)), dtype=float)
        inverse = np.linalg.inv(matrix)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ReconstructionBlocked("adaptive_geometry_metric_invalid") from exc
    if not bool(np.isfinite(matrix).all() and np.isfinite(inverse).all()):
        raise ReconstructionBlocked("adaptive_geometry_metric_nonfinite")

    operations = _symmetry_fractional(model, gemmi)
    metric = matrix.T @ matrix
    tolerance = np.sqrt(np.outer(np.diag(metric), np.diag(metric))) * 1e-6
    inv_rotations = []
    for op in operations:
        rot = np.asarray(op.rot, dtype=float) / op.DEN
        if bool(np.any(np.abs(rot.T @ metric @ rot - metric) > tolerance + 1e-10)):
            raise ReconstructionBlocked("adaptive_symmetry_incompatible_with_cell_metric")
        inv_rotations.append(np.linalg.inv(rot))

    # Both wrapped query and wrapped image lie in [0, 1)^3, so |df_i| < 1;
    # adding 1 guarantees complete coverage for every skew cell.
    extents = tuple(max(1, math.ceil(1.0 + radius * float(np.linalg.norm(row)))) for row in inverse)
    translation_count = math.prod(2 * e + 1 for e in extents)
    image_count = n * len(operations) * translation_count
    if image_count > policy.max_image_candidates:
        raise ReconstructionBlocked("adaptive_geometry_image_budget_exceeded")

    translations = tuple(product(*(range(-e, e + 1) for e in extents)))
    original = np.asarray([(atom.x, atom.y, atom.z) for atom in model.atoms], dtype=float)
    if not bool(np.isfinite(original).all()):
        raise ReconstructionBlocked("adaptive_geometry_coordinates_nonfinite")
    wrapped = original % 1.0

    positions = []
    atom_indices: list[int] = []
    op_indices: list[int] = []
    for op_idx, op in enumerate(operations):
        transformed = np.asarray([op.apply_to_xyz(pt.tolist()) for pt in wrapped], dtype=float) % 1.0
        for translation in translations:
            shift = np.asarray(translation, dtype=float)
            positions.append((transformed + shift) @ matrix.T)
            atom_indices.extend(range(n))
            op_indices.extend([op_idx] * n)

    images = np.concatenate(positions, axis=0)
    radii = [element_covalent_radius(model.element_of(atom), gemmi_module=gemmi) for atom in model.atoms]
    return {
        "gemmi": gemmi,
        "np": np,
        "tree": cKDTree(images),
        "images": images,
        "atom_indices": atom_indices,
        "op_indices": op_indices,
        "base": wrapped @ matrix.T,
        "matrix": matrix,
        "inverse": inverse,
        "operations": operations,
        "inv_rotations": inv_rotations,
        "radii": radii,
        "extents": extents,
    }


def sym_periodic_distance(
    cell: tuple[float, float, float, float, float, float],
    operations,
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> float:
    """Exact minimum Cartesian distance between ``first`` and any symmetry-periodic image of ``second``."""
    from crystalx_core.refinement.cycle import periodic_distance

    best = math.inf
    for op in operations:
        image = tuple(op.apply_to_xyz(list(second)))
        dist = periodic_distance(cell, first, image)
        if dist < best:
            best = dist
    return best


def _local_bond_vectors(
    model: ResFile,
    index: dict,
    policy: MapPolicy,
    *,
    metal_windows: dict[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[BondVector, ...]]:
    """Compute symmetry-periodic bonded neighbor vectors for every ASU atom."""
    np = index["np"]
    tree = index["tree"]
    images = index["images"]
    atom_indices = index["atom_indices"]
    radii = index["radii"]
    elements = [model.element_of(atom) for atom in model.atoms]
    max_metal_window = max((hi for _, hi in (metal_windows or {}).values()), default=0.0)
    search_r = max(
        policy.existing_bond_max_angstrom,
        policy.existing_metal_bond_max_angstrom,
        max_metal_window,
    )
    result: dict[str, tuple[BondVector, ...]] = {}

    for i, pos in enumerate(index["base"]):
        atom = model.atoms[i]
        vectors: list[BondVector] = []
        for img_idx in tree.query_ball_point(pos, search_r):
            j = atom_indices[img_idx]
            diff = images[img_idx] - pos
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                continue
            if elements[i] in METALS or elements[j] in METALS:
                m_hi = policy.existing_metal_bond_max_angstrom
                if metal_windows:
                    if elements[i] in metal_windows:
                        m_hi = max(m_hi, metal_windows[elements[i]][1])
                    if elements[j] in metal_windows:
                        m_hi = max(m_hi, metal_windows[elements[j]][1])
                cap = m_hi
            else:
                cap = policy.existing_bond_max_angstrom
            upper = min(cap, (radii[i] + radii[j]) * policy.covalent_radius_scale)
            if policy.existing_bond_min_angstrom <= dist <= upper:
                vectors.append(
                    BondVector(
                        neighbor_site_id=model.atoms[j].label,
                        neighbor_element=elements[j],
                        vector_cart=(float(diff[0]), float(diff[1]), float(diff[2])),
                        distance_angstrom=dist,
                    )
                )
        vectors.sort(key=lambda b: (b.distance_angstrom, b.neighbor_site_id))
        result[atom.label] = tuple(vectors)
    return result


def _control_shift_vector(op: PseudoSymmetryOp, offset: float) -> tuple[float, float, float]:
    if op.normal_axis is not None:
        return (
            offset * float(op.normal_axis[0]),
            offset * float(op.normal_axis[1]),
            offset * float(op.normal_axis[2]),
        )
    # Incommensurate 3D diagonal shift for pure inversion centres (P1) so control avoids special fractions.
    return (offset, (0.71 * offset) % 1.0, (0.43 * offset) % 1.0)


def _pair_counts_for_op(
    cell: tuple[float, float, float, float, float, float],
    operations,
    points: Sequence[tuple[str, tuple[float, float, float]]],
    op: PseudoSymmetryOp,
    *,
    pair_tol: float,
    self_excl: float,
) -> tuple[int, int, int]:
    """Return ``(tested, excluded_near_locus, paired)`` among ``points`` under ``op``."""
    tested = 0
    excluded = 0
    paired = 0
    for i, (_lbl, frac) in enumerate(points):
        ghost = op.apply(frac)
        if sym_periodic_distance(cell, operations, frac, ghost) < self_excl:
            excluded += 1
            continue
        tested += 1
        if any(
            j != i and sym_periodic_distance(cell, operations, ghost, other_frac) <= pair_tol
            for j, (_olbl, other_frac) in enumerate(points)
        ):
            paired += 1
    return tested, excluded, paired


def compute_mirror_pair_diagnostic(
    model: ResFile,
    *,
    pseudo_ops: Sequence[PseudoSymmetryOp],
    anchor_site_ids: Sequence[str] = (),
    pair_tol_angstrom: float = 0.50,
    self_ghost_exclusion_angstrom: float = 0.80,
    control_offsets: tuple[float, ...] = (0.07, 0.13, 0.19, 0.31, 0.37, 0.43),
    top_q_peaks: int = 20,
) -> tuple[GhostPairDiagnostic, ...]:
    """Measure mirror/inversion-pair fraction on non-anchor sites and top Q peaks vs shifted controls."""
    if not pseudo_ops or not model.header.cell:
        return ()
    import gemmi

    cell = cell_values(model.header.cell)
    operations = _symmetry_fractional(model, gemmi)
    anchor_cf = {s.casefold() for s in anchor_site_ids}
    non_anchors = [
        (a.label, (a.x, a.y, a.z))
        for a in model.atoms
        if a.label.casefold() not in anchor_cf and model.element_of(a) != "H"
    ]
    peaks = [
        (p.label, (p.x, p.y, p.z))
        for p in sorted(model.q_peaks, key=lambda q: (-q.height, q.label))[:top_q_peaks]
    ]

    # Evaluate one representative per coset (prefer mirror, then inversion, then glide).
    rank = {"mirror": 0, "inversion": 1, "glide": 2, "rotoinversion": 3}
    by_coset: dict[int, PseudoSymmetryOp] = {}
    for op in pseudo_ops:
        prev = by_coset.get(op.coset_id)
        if prev is None or (rank.get(op.kind, 9), op.max_deviation_angstrom) < (
            rank.get(prev.kind, 9),
            prev.max_deviation_angstrom,
        ):
            by_coset[op.coset_id] = op

    results: list[GhostPairDiagnostic] = []
    for cid in sorted(by_coset):
        op = by_coset[cid]
        s_tested, s_excl, s_paired = _pair_counts_for_op(
            cell, operations, non_anchors, op, pair_tol=pair_tol_angstrom, self_excl=self_ghost_exclusion_angstrom
        )
        ctrl_s_tested = ctrl_s_paired = 0
        for off in control_offsets:
            shifted_op = op.shifted(_control_shift_vector(op, off))
            ct, _ce, cp = _pair_counts_for_op(
                cell,
                operations,
                non_anchors,
                shifted_op,
                pair_tol=pair_tol_angstrom,
                self_excl=self_ghost_exclusion_angstrom,
            )
            ctrl_s_tested += ct
            ctrl_s_paired += cp

        mpf = (s_paired / s_tested) if s_tested > 0 else None
        cmpf = (ctrl_s_paired / ctrl_s_tested) if ctrl_s_tested > 0 else None
        excess = (mpf - cmpf) if (mpf is not None and cmpf is not None) else None

        p_tested, _p_excl, p_paired = _pair_counts_for_op(
            cell, operations, peaks, op, pair_tol=pair_tol_angstrom, self_excl=self_ghost_exclusion_angstrom
        )
        ctrl_p_tested = ctrl_p_paired = 0
        for off in control_offsets:
            shifted_op = op.shifted(_control_shift_vector(op, off))
            ct, _ce, cp = _pair_counts_for_op(
                cell,
                operations,
                peaks,
                shifted_op,
                pair_tol=pair_tol_angstrom,
                self_excl=self_ghost_exclusion_angstrom,
            )
            ctrl_p_tested += ct
            ctrl_p_paired += cp
        p_mpf = (p_paired / p_tested) if p_tested > 0 else None
        p_cmpf = (ctrl_p_paired / ctrl_p_tested) if ctrl_p_tested > 0 else None

        results.append(
            GhostPairDiagnostic(
                operation_label=op.label,
                operation_kind=op.kind,
                sites_tested=s_tested,
                sites_excluded_near_locus=s_excl,
                paired_sites=s_paired,
                mirror_pair_fraction=round(mpf, 4) if mpf is not None else None,
                control_mirror_pair_fraction=round(cmpf, 4) if cmpf is not None else None,
                excess_over_control=round(excess, 4) if excess is not None else None,
                peaks_tested=p_tested,
                peak_mirror_pair_fraction=round(p_mpf, 4) if p_mpf is not None else None,
                peak_control_fraction=round(p_cmpf, 4) if p_cmpf is not None else None,
            )
        )
    return tuple(results)


def compute_ghost_ratio(
    model: ResFile,
    *,
    pseudo_ops: Sequence[PseudoSymmetryOp],
    anchor_site_ids: Sequence[str] = (),
    fcf_path: Path | None = None,
    pair_tol_angstrom: float = 0.50,
    self_ghost_exclusion_angstrom: float = 0.80,
) -> GhostRatioMeasurement:
    """Measure residual density at pseudo-symmetry ghost positions ``h(a)``.

    Uses exact FFT map sampling from ``fcf_path`` (when LIST 6/phased FCF is readable via Gemmi)
    and falls back cleanly to the ``Fo-Fc`` Q-peak presence/height proxy when FCF map coefficients
    are unavailable.
    """
    if not pseudo_ops or not model.header.cell:
        return GhostRatioMeasurement(None, None, None, 0, "insufficient_atoms")
    import gemmi

    cell = cell_values(model.header.cell)
    operations = _symmetry_fractional(model, gemmi)
    anchor_cf = {s.casefold() for s in anchor_site_ids}
    non_anchors = [
        a
        for a in model.atoms
        if a.label.casefold() not in anchor_cf and model.element_of(a) != "H"
    ]
    if not non_anchors:
        return GhostRatioMeasurement(None, None, None, 0, "insufficient_atoms")

    # Select one canonical op per coset.
    rank = {"mirror": 0, "inversion": 1, "glide": 2, "rotoinversion": 3}
    by_coset: dict[int, PseudoSymmetryOp] = {}
    for op in pseudo_ops:
        prev = by_coset.get(op.coset_id)
        if prev is None or (rank.get(op.kind, 9), op.max_deviation_angstrom) < (
            rank.get(prev.kind, 9),
            prev.max_deviation_angstrom,
        ):
            by_coset[op.coset_id] = op
    primary_ops = [by_coset[k] for k in sorted(by_coset)]

    eval_pairs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for atom in non_anchors:
        frac = (atom.x, atom.y, atom.z)
        for op in primary_ops:
            ghost = op.apply(frac)
            if sym_periodic_distance(cell, operations, frac, ghost) >= self_ghost_exclusion_angstrom:
                eval_pairs.append((frac, ghost))

    if not eval_pairs:
        return GhostRatioMeasurement(None, None, None, 0, "insufficient_atoms")

    # Attempt exact Fo FFT map ratio when phased FCF (LIST 6: F_meas + phase_calc) is provided.
    exact_ratio: float | None = None
    if fcf_path is not None and fcf_path.is_file():
        try:
            doc = gemmi.cif.read_file(str(fcf_path))
            block = doc.sole_block()
            rblocks = gemmi.as_refln_blocks(doc)
            if rblocks:
                rb = rblocks[0]
                if rb.find_column_index("F_meas") >= 0 and rb.find_column_index("phase_calc") >= 0:
                    grid = rb.transform_f_phi_to_map("F_meas", "phase_calc", sample_rate=3.0)
                    atom_vals = [grid.interpolate_value(gemmi.Fractional(*f)) for f, _g in eval_pairs]
                    ghost_vals = [grid.interpolate_value(gemmi.Fractional(*g)) for _f, g in eval_pairs]
                    mean_a = sum(atom_vals) / len(atom_vals)
                    mean_g = sum(ghost_vals) / len(ghost_vals)
                    if mean_a > 1e-6:
                        exact_ratio = max(0.0, float(mean_g / mean_a))
        except Exception:
            exact_ratio = None

    # Q-peak proxy: fraction of off-locus non-anchor atoms whose ghost image lands on a Q peak or another atom.
    q_hits = 0
    q_heights: list[float] = []
    peaks = list(model.q_peaks)
    for _frac, ghost in eval_pairs:
        best_h = 0.0
        for p in peaks:
            if sym_periodic_distance(cell, operations, ghost, (p.x, p.y, p.z)) <= pair_tol_angstrom:
                best_h = max(best_h, float(p.height))
        if best_h > 0.0:
            q_hits += 1
            q_heights.append(best_h)

    presence = q_hits / len(eval_pairs)
    mean_h = (sum(q_heights) / len(q_heights)) if q_heights else 0.0
    return GhostRatioMeasurement(
        exact_map_ghost_ratio=round(exact_ratio, 4) if exact_ratio is not None else None,
        q_peak_ghost_presence_fraction=round(presence, 4),
        q_peak_ghost_mean_height=round(mean_h, 4),
        evaluated_atom_count=len(eval_pairs),
        method="fcf_fo_map" if exact_ratio is not None else "q_peak_proxy",
    )


def extract_density_map(
    model: ResFile,
    *,
    fourier_map: int = 2,
    policy: MapPolicy | None = None,
    candidate_elements: tuple[str, ...] = (),
    adaptive_policy: AdaptivePolicy | None = None,
    pseudo_ops: Sequence[PseudoSymmetryOp] = (),
    anchor_site_ids: Sequence[str] = (),
    ghost_pair_tol_angstrom: float = 0.50,
    self_ghost_exclusion_angstrom: float = 0.80,
) -> DensityMapSummary:
    """Classify all Q peaks of ``model`` using full symmetry and periodic images."""
    if fourier_map not in _MAP_NAMES:
        raise ValueError("fourier_map must be 2, 3 or 4")
    policy = policy or MapPolicy()
    if adaptive_policy is not None:
        policy = MapPolicy(
            on_atom_radius_angstrom=policy.on_atom_radius_angstrom,
            metal_ripple_radius_angstrom=policy.metal_ripple_radius_angstrom,
            split_candidate_radius_angstrom=policy.split_candidate_radius_angstrom,
            first_shell_min_angstrom=policy.first_shell_min_angstrom,
            first_shell_max_angstrom=policy.first_shell_max_angstrom,
            light_bond_min_angstrom=policy.light_bond_min_angstrom,
            light_bond_max_angstrom=policy.light_bond_max_angstrom,
            heavy_nonmetal_bond_max_angstrom=policy.heavy_nonmetal_bond_max_angstrom,
            covalent_radius_scale=adaptive_policy.covalent_radius_scale,
            existing_bond_min_angstrom=adaptive_policy.minimum_bond_distance_angstrom,
            existing_bond_max_angstrom=adaptive_policy.maximum_bond_distance_angstrom,
            existing_metal_bond_max_angstrom=adaptive_policy.maximum_metal_bond_distance_angstrom,
            max_sites=adaptive_policy.max_sites,
            max_image_candidates=adaptive_policy.max_image_candidates,
        )

    if len(model.q_peaks) > policy.max_sites:
        raise ReconstructionBlocked("adaptive_growth_peak_budget_exceeded")
    for peak in model.q_peaks:
        if any(not math.isfinite(v) for v in (peak.x, peak.y, peak.z, peak.height)):
            raise ReconstructionBlocked("adaptive_growth_peak_nonfinite")

    # Compute tight upper search radius across all atoms in this model.
    max_window = max(
        policy.metal_ripple_radius_angstrom,
        policy.first_shell_max_angstrom,
        policy.heavy_nonmetal_bond_max_angstrom,
        policy.existing_metal_bond_max_angstrom,
    )
    for atom in model.atoms:
        elem = model.element_of(atom)
        if elem in METALS:
            _, hi = metal_first_shell_window(elem, policy=policy)
            max_window = max(max_window, hi)

    index = _symmetry_index(model, policy, max_window)
    np = index["np"]
    gemmi = index["gemmi"]
    tree = index["tree"]
    images = index["images"]
    atom_indices = index["atom_indices"]
    op_indices = index["op_indices"]
    matrix = index["matrix"]
    inverse = index["inverse"]
    inv_rotations = index["inv_rotations"]

    elements = [model.element_of(atom) for atom in model.atoms]
    metal_windows = {
        elem: metal_first_shell_window(elem, policy=policy, gemmi_module=gemmi)
        for elem in set(elements)
        if elem in METALS
    }
    light_windows = {
        elem: light_bond_window(elem, policy=policy, candidate_elements=candidate_elements)
        for elem in set(elements)
        if elem not in METALS and elem != "H"
    }

    bond_vectors = _local_bond_vectors(model, index, policy, metal_windows=metal_windows)
    one_sigma = model.r_factors.one_sigma_level

    features: list[ClassifiedPeak] = []
    on_atom_hits: dict[str, list[tuple[str, float, float]]] = {}

    for peak in sorted(model.q_peaks, key=lambda p: (-p.height, p.label)):
        frac = np.asarray((peak.x, peak.y, peak.z), dtype=float)
        wrapped_frac = frac % 1.0
        cart = wrapped_frac @ matrix.T

        nearest_atom: tuple[float, str, str] | None = None
        nearest_metal: tuple[float, str] | None = None
        contacts_by_parent: dict[tuple[str, int], SymContact] = {}

        for img_idx in tree.query_ball_point(cart, max_window):
            j = atom_indices[img_idx]
            op_idx = op_indices[img_idx]
            atom = model.atoms[j]
            elem = elements[j]
            vec_cart = cart - images[img_idx]
            dist = float(np.linalg.norm(vec_cart))

            if nearest_atom is None or (dist, atom.label) < (nearest_atom[0], nearest_atom[1]):
                nearest_atom = (dist, atom.label, elem)
            if elem in METALS:
                if nearest_metal is None or (dist, atom.label) < (nearest_metal[0], nearest_metal[1]):
                    nearest_metal = (dist, atom.label)
                lo, hi = metal_windows[elem]
            elif elem != "H":
                lo, hi = light_windows[elem]
            else:
                continue

            if lo <= dist <= hi:
                # Rotate vector back into parent atom j's ASU Cartesian frame.
                df_img = inverse @ vec_cart
                df_local = inv_rotations[op_idx] @ df_img
                local_cart = matrix @ df_local
                contact = SymContact(
                    site_id=atom.label,
                    element=elem,
                    distance_angstrom=dist,
                    local_vector_cart=(float(local_cart[0]), float(local_cart[1]), float(local_cart[2])),
                    is_metal=elem in METALS,
                    window_min_angstrom=lo,
                    window_max_angstrom=hi,
                )
                key = (atom.label, op_idx)
                prev = contacts_by_parent.get(key)
                if prev is None or dist < prev.distance_angstrom:
                    contacts_by_parent[key] = contact

        contacts = tuple(
            sorted(contacts_by_parent.values(), key=lambda c: (c.distance_angstrom, c.site_id))
        )

        # Deterministic physical classification priority:
        # 1) on-atom (<0.5 A) -> atom feedback, never a new site
        # 2) metal ripple (<metal_ripple_radius_angstrom) -> ripple suspect
        # 3) close non-metal (<1.0 A) -> disorder split candidate
        # 4) bonded first-shell / light-shell candidate
        # 5) void peak -> stays UNEXPLAINED_Q
        if nearest_atom is not None and nearest_atom[0] < policy.on_atom_radius_angstrom:
            category = "on_atom_residual"
            on_atom_hits.setdefault(nearest_atom[1], []).append(
                (peak.label, float(peak.height), nearest_atom[0])
            )
        elif (
            policy.metal_ripple_radius_angstrom > 0
            and nearest_metal is not None
            and nearest_metal[0] < policy.metal_ripple_radius_angstrom
        ):
            category = "metal_ripple"
        elif nearest_atom is not None and nearest_atom[0] < policy.split_candidate_radius_angstrom:
            category = "too_close_split_candidate"
        elif any(c.is_metal for c in contacts):
            category = "first_shell_candidate"
        elif contacts:
            category = "light_shell_candidate"
        else:
            category = "void_peak"

        sigma_ratio = (
            float(peak.height) / one_sigma
            if one_sigma is not None and math.isfinite(one_sigma) and one_sigma > 0
            else None
        )
        features.append(
            ClassifiedPeak(
                raw_label=peak.label,
                fractional=(float(peak.x), float(peak.y), float(peak.z)),
                cartesian=(float(cart[0]), float(cart[1]), float(cart[2])),
                height=float(peak.height),
                sigma_ratio=sigma_ratio,
                category=category,
                nearest_atom_id=nearest_atom[1] if nearest_atom else None,
                nearest_atom_element=nearest_atom[2] if nearest_atom else None,
                nearest_atom_distance_angstrom=nearest_atom[0] if nearest_atom else None,
                nearest_metal_id=nearest_metal[1] if nearest_metal else None,
                nearest_metal_distance_angstrom=nearest_metal[0] if nearest_metal else None,
                contacts=contacts,
            )
        )

    # Annotate pseudo-symmetry ghost relations when pseudo_ops are active.
    ghost_diagnostics: tuple[GhostPairDiagnostic, ...] = ()
    if pseudo_ops and model.header.cell:
        from dataclasses import replace as _dc_replace

        cell = cell_values(model.header.cell)
        operations = index["operations"]
        anchor_cf = {s.casefold() for s in anchor_site_ids}
        non_anchor_atoms = [
            a
            for a in model.atoms
            if a.label.casefold() not in anchor_cf and model.element_of(a) != "H"
        ]
        # Use one representative per coset for ghost lookup.
        rank = {"mirror": 0, "inversion": 1, "glide": 2, "rotoinversion": 3}
        by_coset: dict[int, PseudoSymmetryOp] = {}
        for op in pseudo_ops:
            prev = by_coset.get(op.coset_id)
            if prev is None or (rank.get(op.kind, 9), op.max_deviation_angstrom) < (
                rank.get(prev.kind, 9),
                prev.max_deviation_angstrom,
            ):
                by_coset[op.coset_id] = op
        coset_ops = [by_coset[k] for k in sorted(by_coset)]

        annotated: list[ClassifiedPeak] = []
        for idx_p, feat in enumerate(features):
            on_locus = any(
                sym_periodic_distance(cell, operations, feat.fractional, op.apply(feat.fractional))
                < self_ghost_exclusion_angstrom
                for op in coset_ops
            )
            ghost_of_atom: str | None = None
            partners: list[str] = []
            if not on_locus:
                for op in coset_ops:
                    g_pos = op.apply(feat.fractional)
                    if ghost_of_atom is None:
                        for atom in non_anchor_atoms:
                            a_frac = (atom.x, atom.y, atom.z)
                            if (
                                sym_periodic_distance(cell, operations, a_frac, op.apply(a_frac))
                                < self_ghost_exclusion_angstrom
                            ):
                                continue
                            if (
                                sym_periodic_distance(cell, operations, g_pos, a_frac)
                                <= ghost_pair_tol_angstrom
                            ):
                                ghost_of_atom = atom.label
                                break
                    for idx_o, other in enumerate(features):
                        if idx_o == idx_p:
                            continue
                        if (
                            sym_periodic_distance(cell, operations, g_pos, other.fractional)
                            <= ghost_pair_tol_angstrom
                            and other.raw_label not in partners
                        ):
                            partners.append(other.raw_label)
            annotated.append(
                _dc_replace(
                    feat,
                    ghost_partner_labels=tuple(partners),
                    ghost_of_atom_id=ghost_of_atom,
                    on_pseudo_symmetry_locus=on_locus,
                )
            )
        features = annotated
        ghost_diagnostics = compute_mirror_pair_diagnostic(
            model,
            pseudo_ops=pseudo_ops,
            anchor_site_ids=anchor_site_ids,
            pair_tol_angstrom=ghost_pair_tol_angstrom,
            self_ghost_exclusion_angstrom=self_ghost_exclusion_angstrom,
        )

    atom_by_id = {atom.label: atom for atom in model.atoms}
    atom_feedback = {
        site_id: AtomDensityFeedback(
            site_id=site_id,
            element=model.element_of(atom_by_id[site_id]),
            peak_labels=tuple(label for label, _, _ in rows),
            max_on_atom_height=max(h for _, h, _ in rows),
            min_distance_angstrom=min(d for _, _, d in rows),
        )
        for site_id, rows in sorted(on_atom_hits.items())
    }

    return DensityMapSummary(
        map_type=_MAP_NAMES[fourier_map],
        fourier_map_code=fourier_map,
        max_peak_e_a3=model.r_factors.highest_peak,
        min_hole_e_a3=model.r_factors.deepest_hole,
        one_sigma_e_a3=one_sigma,
        features=tuple(features),
        atom_feedback=atom_feedback,
        atom_bond_vectors=bond_vectors,
        source_model_sha256=model.sha256,
        symmetry_operation_count=len(index["operations"]),
        policy=policy,
        ghost_diagnostics=ghost_diagnostics,
    )
