"""SHELXL positional disorder modeling: PART 1/2 splitting, linked FVAR, and chemical restraints.

Pure-Python module (zero mandatory third-party imports) supporting:
- Split-site detection from difference-map ``DISORDER_PART_CANDIDATE`` peaks and elongated ADPs
- Connected-component clustering so each disordered group shares one linked ``FVAR`` (initialized
  at ``0.75:0.25``, never ``0.50:0.50`` to avoid symmetry/Hessian singularity)
- Standard counter-ion and chemical-group restraint templates (``BF4-``, ``PF6-``, ``ClO4-``,
  ``NO3-``, ``OTf-``, ``NTf2-``, and generic ``SAME``/``SIMU``/``DELU``/``RIGU``/``EADP``)
- Auditable SHELXL ``.ins`` emission validated by ``checked_res(..., allow_disorder=True)``
- Two-model R/S artefact test helper for chiral structures
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Sequence

from crystalx_core.domain.chirality import RSDisorderTestResult, classify_rs_disorder_test
from crystalx_core.geometry.model import frac_to_cart, orthogonalisation_matrix
from crystalx_core.io.shelx_reader import logical_lines
from crystalx_core.io.shelx_res import ResAtom, ResFile
from crystalx_core.refinement.cycle import METALS, cell_values, checked_res, displacement_value
from crystalx_core.workflow.reconstruction import ReconstructionBlocked

__all__ = [
    "DisorderPolicy",
    "DisorderSplitSite",
    "DisorderComponent",
    "DisorderProposal",
    "COUNTER_ION_TEMPLATES",
    "detect_disorder_template",
    "generate_restraints_for_component",
    "propose_disorder_splits",
    "apply_disorder_proposal",
    "evaluate_rs_disorder_artifact",
]

# Idealized bond/angle target distances (Angstrom) and SHELXL esds for common disordered counter-ions.
COUNTER_ION_TEMPLATES: dict[str, dict[str, object]] = {
    "BF4": {
        "formula": {"B": 1, "F": 4},
        "bonds": {("B", "F"): (1.38, 0.02)},
        "angles_13": {("F", "F"): (2.25, 0.04)},
        "flat": False,
    },
    "PF6": {
        "formula": {"P": 1, "F": 6},
        "bonds": {("P", "F"): (1.59, 0.02)},
        "angles_13": {("F", "F"): (2.25, 0.04)},
        "flat": False,
    },
    "ClO4": {
        "formula": {"Cl": 1, "O": 4},
        "bonds": {("Cl", "O"): (1.43, 0.02)},
        "angles_13": {("O", "O"): (2.34, 0.04)},
        "flat": False,
    },
    "NO3": {
        "formula": {"N": 1, "O": 3},
        "bonds": {("N", "O"): (1.24, 0.02)},
        "angles_13": {("O", "O"): (2.15, 0.04)},
        "flat": True,
    },
    "OTf": {
        "formula": {"C": 1, "F": 3, "O": 3, "S": 1},
        "bonds": {
            ("S", "O"): (1.44, 0.02),
            ("C", "S"): (1.82, 0.02),
            ("C", "F"): (1.33, 0.02),
        },
        "angles_13": {
            ("F", "F"): (2.17, 0.04),
            ("O", "O"): (2.41, 0.04),
        },
        "flat": False,
    },
    "NTf2": {
        "formula": {"C": 2, "F": 6, "N": 1, "O": 4, "S": 2},
        "bonds": {
            ("N", "S"): (1.57, 0.02),
            ("O", "S"): (1.43, 0.02),
            ("C", "S"): (1.83, 0.02),
            ("C", "F"): (1.33, 0.02),
        },
        "angles_13": {
            ("F", "F"): (2.17, 0.04),
            ("O", "O"): (2.43, 0.04),
        },
        "flat": False,
    },
}


@dataclass(frozen=True)
class DisorderPolicy:
    """Bounds and defaults for automatic positional disorder proposal."""

    min_split_distance_angstrom: float = 0.45
    max_split_distance_angstrom: float = 1.25
    min_candidate_peak_height: float = 0.80
    high_u_trigger: float = 0.08
    aniso_ratio_trigger: float = 3.5
    initial_major_occupancy: float = 0.75
    eadp_close_threshold_angstrom: float = 0.55
    simu_sigma: float = 0.04
    simu_sigma_terminal: float = 0.08
    simu_radius: float = 2.0
    delu_sigma1: float = 0.01
    delu_sigma2: float = 0.01
    include_rigu: bool = True
    allow_metal_disorder: bool = False

    def __post_init__(self) -> None:
        if not (0.55 <= self.initial_major_occupancy <= 0.90):
            raise ValueError("initial_major_occupancy must lie in [0.55, 0.90] (never 0.50)")


@dataclass(frozen=True)
class DisorderSplitSite:
    """One parent atom split into PART 1 (major) and PART 2 (minor) sites."""

    parent_site_id: str
    element: str
    sfac_index: int
    part1_label: str
    part1_fractional: tuple[float, float, float]
    part2_label: str
    part2_fractional: tuple[float, float, float]
    separation_angstrom: float
    initial_u_iso: float
    source_peak_label: str | None = None
    source_peak_height: float | None = None
    trigger_reason: str = "split_peak"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DisorderComponent:
    """One connected disordered moiety sharing a single SHELXL free variable."""

    group_id: str
    fvar_index: int
    initial_major_occupancy: float
    sites: tuple[DisorderSplitSite, ...]
    template_kind: str
    restraint_lines: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "group_id": self.group_id,
            "fvar_index": self.fvar_index,
            "initial_major_occupancy": self.initial_major_occupancy,
            "sites": [s.to_dict() for s in self.sites],
            "template_kind": self.template_kind,
            "restraint_lines": list(self.restraint_lines),
        }


@dataclass(frozen=True)
class DisorderProposal:
    """Complete auditable disorder model edit ready to emit as SHELXL instructions."""

    components: tuple[DisorderComponent, ...]
    fvar_values: tuple[float, ...]
    restraint_lines: tuple[str, ...]
    rationale: tuple[str, ...]

    @property
    def has_splits(self) -> bool:
        return bool(self.components)

    def to_dict(self) -> dict:
        return {
            "components": [c.to_dict() for c in self.components],
            "fvar_values": list(self.fvar_values),
            "restraint_lines": list(self.restraint_lines),
            "rationale": list(self.rationale),
        }


def _make_part_labels(parent_label: str, used_upper: set[str]) -> tuple[str, str]:
    """Generate unique 1-4 character SHELX-valid labels for PART 1 ('A') and PART 2 ('B')."""
    base = parent_label.strip()
    if len(base) <= 3:
        cand_a, cand_b = f"{base}A", f"{base}B"
        if cand_a.upper() not in used_upper and cand_b.upper() not in used_upper:
            used_upper.add(cand_a.upper())
            used_upper.add(cand_b.upper())
            return cand_a, cand_b
    prefix = "".join(ch for ch in base if ch.isalpha())[:1] or "X"
    for idx in range(1, 100):
        cand_a, cand_b = f"{prefix}{idx}A", f"{prefix}{idx}B"
        if len(cand_a) <= 4 and cand_a.upper() not in used_upper and cand_b.upper() not in used_upper:
            used_upper.add(cand_a.upper())
            used_upper.add(cand_b.upper())
            return cand_a, cand_b
    raise ReconstructionBlocked("disorder_part_label_budget_exhausted")


def detect_disorder_template(elements: Sequence[str]) -> str:
    """Match the element composition of a disordered group to a standard counter-ion template."""
    counts = Counter(e.strip().capitalize() for e in elements if e.strip().capitalize() != "H")
    if not counts:
        return "generic"
    for name, spec in COUNTER_ION_TEMPLATES.items():
        if counts == Counter(spec["formula"]):
            return name
    # Detect partial fluorinated sulfonyl / CF3 fragments inside larger anions (e.g. partial OTf/NTf2).
    if counts.get("F", 0) >= 3 and counts.get("C", 0) >= 1 and counts.get("S", 0) >= 1:
        if counts.get("N", 0) >= 1 or counts.get("S", 0) >= 2:
            return "NTf2"
        return "OTf"
    if counts.get("F", 0) >= 3 and counts.get("B", 0) == 1 and len(counts) == 2:
        return "BF4"
    if counts.get("F", 0) >= 4 and counts.get("P", 0) == 1 and len(counts) == 2:
        return "PF6"
    if counts.get("O", 0) >= 3 and counts.get("Cl", 0) == 1 and len(counts) == 2:
        return "ClO4"
    if counts.get("O", 0) == 3 and counts.get("N", 0) == 1 and len(counts) == 2:
        return "NO3"
    return "generic"


def _cart_dist(orth, frac_a: tuple[float, float, float], frac_b: tuple[float, float, float]) -> float:
    df = tuple((frac_b[i] - frac_a[i]) - round(frac_b[i] - frac_a[i]) for i in range(3))
    v = frac_to_cart(orth, df)
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def generate_restraints_for_component(
    sites: Sequence[DisorderSplitSite],
    *,
    cell: tuple[float, float, float, float, float, float],
    template_kind: str,
    policy: DisorderPolicy | None = None,
) -> tuple[str, ...]:
    """Emit standard SHELXL geometry and ADP restraints for one disordered PART 1/2 component."""
    policy = policy or DisorderPolicy()
    orth = orthogonalisation_matrix(cell)
    lines: list[str] = []

    p1_labels = [s.part1_label for s in sites]
    p2_labels = [s.part2_label for s in sites]
    all_labels = [*p1_labels, *p2_labels]

    # 1. SAME restraint when >= 3 atoms are split together (matches PART 2 geometry to PART 1).
    if len(sites) >= 3:
        lines.append(f"SAME 0.02 0.04 {' '.join(p1_labels[:1])}>{' '.join(p1_labels[-1:])}" if False else f"SAME 0.02 0.04 {' '.join(p2_labels)}")

    # 2. Chemical template DFIX/DANG/FLAT restraints applied symmetrically to both PART 1 and PART 2.
    spec = COUNTER_ION_TEMPLATES.get(template_kind)
    if spec is not None:
        bonds_spec: dict[tuple[str, str], tuple[float, float]] = spec["bonds"]  # type: ignore[assignment]
        ang_spec: dict[tuple[str, str], tuple[float, float]] = spec["angles_13"]  # type: ignore[assignment]
        for part_idx, part_sites in ((1, [(s.part1_label, s.element, s.part1_fractional) for s in sites]),
                                     (2, [(s.part2_label, s.element, s.part2_fractional) for s in sites])):
            _ = part_idx
            dfix_groups: dict[tuple[float, float], list[tuple[str, str]]] = defaultdict(list)
            dang_groups: dict[tuple[float, float], list[tuple[str, str]]] = defaultdict(list)
            for i in range(len(part_sites)):
                la, ea, fa = part_sites[i]
                for j in range(i + 1, len(part_sites)):
                    lb, eb, fb = part_sites[j]
                    pair_el = tuple(sorted((ea, eb)))
                    dist = _cart_dist(orth, fa, fb)
                    if pair_el in bonds_spec and 0.9 <= dist <= 2.35:
                        dfix_groups[bonds_spec[pair_el]].append((la, lb))
                    elif pair_el in ang_spec and 1.6 <= dist <= 3.1:
                        dang_groups[ang_spec[pair_el]].append((la, lb))
            for (target, esd), pairs in sorted(dfix_groups.items()):
                flat_pairs = " ".join(f"{a} {b}" for a, b in pairs)
                lines.append(f"DFIX {target:.2f} {esd:.2f} {flat_pairs}")
            for (target, esd), pairs in sorted(dang_groups.items()):
                flat_pairs = " ".join(f"{a} {b}" for a, b in pairs)
                lines.append(f"DANG {target:.2f} {esd:.2f} {flat_pairs}")
            if spec.get("flat") and len(part_sites) >= 4:
                lines.append(f"FLAT 0.05 {' '.join(lbl for lbl, _, _ in part_sites)}")

    # 3. ADP stabilization restraints: EADP for closely overlapping pairs (<0.55 A), plus SIMU/DELU/RIGU.
    for s in sites:
        if s.separation_angstrom <= policy.eadp_close_threshold_angstrom:
            lines.append(f"EADP {s.part1_label} {s.part2_label}")

    if all_labels:
        joined = " ".join(all_labels)
        lines.append(f"SIMU {policy.simu_sigma:.2f} {policy.simu_sigma_terminal:.2f} {policy.simu_radius:.1f} {joined}")
        lines.append(f"DELU {policy.delu_sigma1:.2f} {policy.delu_sigma2:.2f} {joined}")
        if policy.include_rigu:
            lines.append(f"RIGU {joined}")

    return tuple(lines)


def _existing_fvars(model: ResFile) -> list[float]:
    for line in logical_lines(model.source):
        if line.instruction == "FVAR" and len(line.tokens) >= 2:
            vals = []
            for tok in line.tokens[1:]:
                try:
                    vals.append(float(tok))
                except ValueError:
                    break
            if vals:
                return vals
    return [1.0]


def _principal_u_axis_split(
    atom: ResAtom,
    cell: tuple[float, float, float, float, float, float],
    *,
    ratio_trigger: float,
    shift_angstrom: float = 0.25,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float] | None:
    """If an anisotropic atom is strongly prolate (max/min U eigenvalue >= ratio_trigger), propose a split."""
    if len(atom.u_values) != 6:
        return None
    u11, u22, u33, u23, u13, u12 = atom.u_values
    # Simple symmetric 3x3 trace/eigenvalue check via Jacobi rotations (pure Python, zero numpy needed).
    mat = [[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]]
    vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(25):
        p, q, max_off = 0, 1, abs(mat[0][1])
        for i, j in ((0, 2), (1, 2)):
            if abs(mat[i][j]) > max_off:
                p, q, max_off = i, j, abs(mat[i][j])
        if max_off < 1e-10:
            break
        diff = mat[q][q] - mat[p][p]
        theta = 0.5 * math.atan2(2.0 * mat[p][q], diff) if abs(diff) > 1e-15 else math.pi / 4.0
        c, s = math.cos(theta), math.sin(theta)
        for k in range(3):
            if k != p and k != q:
                akp, akq = mat[k][p], mat[k][q]
                mat[k][p] = mat[p][k] = c * akp - s * akq
                mat[k][q] = mat[q][k] = s * akp + c * akq
        app, aqq, apq = mat[p][p], mat[q][q], mat[p][q]
        mat[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq
        mat[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq
        mat[p][q] = mat[q][p] = 0.0
        for k in range(3):
            vkp, vkq = vecs[k][p], vecs[k][q]
            vecs[k][p] = c * vkp - s * vkq
            vecs[k][q] = s * vkp + c * vkq
    evals = [mat[0][0], mat[1][1], mat[2][2]]
    max_i = max(range(3), key=lambda k: evals[k])
    min_val = min(evals)
    max_val = evals[max_i]
    if min_val <= 1e-5 or (max_val / min_val) < ratio_trigger:
        return None
    # Convert unit principal axis to fractional shift using approximate diagonal cell lengths.
    axis = (vecs[0][max_i], vecs[1][max_i], vecs[2][max_i])
    a_len, b_len, c_len = cell[0], cell[1], cell[2]
    df = (axis[0] * shift_angstrom / a_len, axis[1] * shift_angstrom / b_len, axis[2] * shift_angstrom / c_len)
    f1 = (atom.x + df[0], atom.y + df[1], atom.z + df[2])
    f2 = (atom.x - df[0], atom.y - df[1], atom.z - df[2])
    return f1, f2, 2.0 * shift_angstrom


def propose_disorder_splits(
    model: ResFile,
    *,
    density=None,
    policy: DisorderPolicy | None = None,
    locked_sites: Sequence[str] = (),
) -> DisorderProposal:
    """Detect split-site disorder candidates, cluster into linked FVAR groups, and emit restraints."""
    policy = policy or DisorderPolicy()
    if not model.header.cell:
        raise ReconstructionBlocked("disorder_proposal_requires_cell")
    cell = cell_values(model.header.cell)
    orth = orthogonalisation_matrix(cell)
    locked_cf = {s.casefold() for s in locked_sites}
    atom_by_id = {a.label: a for a in model.atoms}
    used_upper = {a.label.upper() for a in model.atoms}
    existing_fvars = _existing_fvars(model)

    # Candidate split specs keyed by parent atom label.
    raw_splits: dict[str, DisorderSplitSite] = {}
    rationale: list[str] = []

    # 1. Inspect density-map DISORDER_PART_CANDIDATE peaks (or Q peaks directly if density is None).
    if density is not None:
        features = sorted(density.features, key=lambda f: (-f.height, f.raw_label))
        for feat in features:
            if feat.category != "DISORDER_PART_CANDIDATE":
                continue
            if feat.height < policy.min_candidate_peak_height:
                continue
            parent_id = feat.nearest_atom_id
            if not parent_id or parent_id in raw_splits or parent_id not in atom_by_id:
                continue
            if parent_id.casefold() in locked_cf:
                continue
            atom = atom_by_id[parent_id]
            if atom.part not in (None, 0):
                continue
            elem = model.element_of(atom)
            if elem == "H" or (elem in METALS and not policy.allow_metal_disorder):
                continue
            dist = feat.nearest_atom_distance_angstrom
            if dist is None or not (policy.min_split_distance_angstrom <= dist <= policy.max_split_distance_angstrom):
                continue
            u_val = displacement_value(model, atom)
            p1_lbl, p2_lbl = _make_part_labels(parent_id, used_upper)
            init_u = max(0.015, min(0.06, (u_val or 0.04) * 0.65))
            raw_splits[parent_id] = DisorderSplitSite(
                parent_site_id=parent_id,
                element=elem,
                sfac_index=atom.sfac_index,
                part1_label=p1_lbl,
                part1_fractional=(atom.x, atom.y, atom.z),
                part2_label=p2_lbl,
                part2_fractional=feat.fractional,
                separation_angstrom=round(dist, 4),
                initial_u_iso=round(init_u, 4),
                source_peak_label=feat.raw_label,
                source_peak_height=feat.height,
                trigger_reason="disorder_part_candidate_peak",
            )
            rationale.append(
                f"{parent_id} ({elem}): split via {feat.raw_label} ({feat.height:.2f} e/A^3 at {dist:.2f} A)"
            )
    else:
        for peak in sorted(model.q_peaks, key=lambda p: (-p.height, p.label)):
            if peak.height < policy.min_candidate_peak_height:
                continue
            best_atom: AtomRecord | None = None
            best_dist = math.inf
            for atom in model.atoms:
                if atom.label.casefold() in locked_cf or atom.part not in (None, 0):
                    continue
                elem = model.element_of(atom)
                if elem == "H" or (elem in METALS and not policy.allow_metal_disorder):
                    continue
                d = _cart_dist(orth, (atom.x, atom.y, atom.z), (peak.x, peak.y, peak.z))
                if d < best_dist:
                    best_dist = d
                    best_atom = atom
            if (
                best_atom is not None
                and best_atom.label not in raw_splits
                and policy.min_split_distance_angstrom <= best_dist <= policy.max_split_distance_angstrom
            ):
                u_val = displacement_value(model, best_atom)
                p1_lbl, p2_lbl = _make_part_labels(best_atom.label, used_upper)
                init_u = max(0.015, min(0.06, (u_val or 0.04) * 0.65))
                raw_splits[best_atom.label] = DisorderSplitSite(
                    parent_site_id=best_atom.label,
                    element=model.element_of(best_atom),
                    sfac_index=best_atom.sfac_index,
                    part1_label=p1_lbl,
                    part1_fractional=(best_atom.x, best_atom.y, best_atom.z),
                    part2_label=p2_lbl,
                    part2_fractional=(peak.x, peak.y, peak.z),
                    separation_angstrom=round(best_dist, 4),
                    initial_u_iso=round(init_u, 4),
                    source_peak_label=peak.label,
                    source_peak_height=peak.height,
                    trigger_reason="disorder_part_candidate_peak",
                )
                rationale.append(
                    f"{best_atom.label} ({model.element_of(best_atom)}): split via {peak.label} ({peak.height:.2f} e/A^3 at {best_dist:.2f} A)"
                )

    # 2. Check strongly elongated anisotropic atoms (prolate ADP ratio >= trigger and Ueq >= high_u_trigger).
    for atom in model.atoms:
        if atom.label in raw_splits or atom.label.casefold() in locked_cf or atom.part not in (None, 0):
            continue
        elem = model.element_of(atom)
        if elem == "H" or (elem in METALS and not policy.allow_metal_disorder):
            continue
        u_eq = displacement_value(model, atom)
        if u_eq is None or u_eq < policy.high_u_trigger:
            continue
        aniso_split = _principal_u_axis_split(atom, cell, ratio_trigger=policy.aniso_ratio_trigger)
        if aniso_split is not None:
            f1, f2, sep = aniso_split
            p1_lbl, p2_lbl = _make_part_labels(atom.label, used_upper)
            raw_splits[atom.label] = DisorderSplitSite(
                parent_site_id=atom.label,
                element=elem,
                sfac_index=atom.sfac_index,
                part1_label=p1_lbl,
                part1_fractional=f1,
                part2_label=p2_lbl,
                part2_fractional=f2,
                separation_angstrom=round(sep, 4),
                initial_u_iso=round(max(0.02, min(0.06, u_eq * 0.60)), 4),
                trigger_reason="elongated_anisotropic_adp",
            )
            rationale.append(f"{atom.label} ({elem}): split along elongated ADP principal axis (Ueq={u_eq:.3f})")

    if not raw_splits:
        return DisorderProposal(
            components=(),
            fvar_values=tuple(existing_fvars),
            restraint_lines=(),
            rationale=("no disorder split candidates detected",),
        )

    # 3. Cluster split atoms connected by <= 2.6 A (1-2 bonds or 1-3 geminal F..F / O..O on a disordered group)
    #    so an entire rotating CF3 / BF4 / PF6 / ClO4 / NTf2 group shares ONE linked FVAR.
    split_ids = sorted(raw_splits)
    adj: dict[str, set[str]] = {sid: set() for sid in split_ids}
    for i, a_id in enumerate(split_ids):
        fa = raw_splits[a_id].part1_fractional
        for j in range(i + 1, len(split_ids)):
            b_id = split_ids[j]
            fb = raw_splits[b_id].part1_fractional
            if _cart_dist(orth, fa, fb) <= 2.60:
                adj[a_id].add(b_id)
                adj[b_id].add(a_id)

    visited: set[str] = set()
    components: list[DisorderComponent] = []
    next_fvars = list(existing_fvars)
    all_restraints: list[str] = []

    for sid in split_ids:
        if sid in visited:
            continue
        stack = [sid]
        cluster: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            cluster.append(cur)
            stack.extend(sorted(adj[cur] - visited))
        cluster.sort()
        comp_sites = tuple(raw_splits[k] for k in cluster)
        fvar_idx = len(next_fvars) + 1
        next_fvars.append(policy.initial_major_occupancy)
        template_kind = detect_disorder_template([s.element for s in comp_sites])
        restraints = generate_restraints_for_component(
            comp_sites,
            cell=cell,
            template_kind=template_kind,
            policy=policy,
        )
        all_restraints.extend(restraints)
        components.append(
            DisorderComponent(
                group_id=f"DIS{len(components) + 1:02d}",
                fvar_index=fvar_idx,
                initial_major_occupancy=policy.initial_major_occupancy,
                sites=comp_sites,
                template_kind=template_kind,
                restraint_lines=restraints,
            )
        )

    return DisorderProposal(
        components=tuple(components),
        fvar_values=tuple(next_fvars),
        restraint_lines=tuple(all_restraints),
        rationale=tuple(rationale),
    )


def apply_disorder_proposal(
    model: ResFile,
    proposal: DisorderProposal,
    destination: Path,
) -> Path:
    """Write a SHELXL ``.ins``/``.res`` applying ``proposal`` with PART 1/2, linked FVAR, and restraints."""
    if not proposal.has_splits:
        destination.write_text(model.source.read_text(encoding="utf-8"), encoding="utf-8")
        return destination

    split_parent_upper = {
        s.parent_site_id.upper() for comp in proposal.components for s in comp.sites
    }
    fvar_line = "FVAR " + " ".join(f"{v:.5f}" for v in proposal.fvar_values)

    out: list[str] = []
    fvar_written = False
    restraints_written = False
    parts_written = False

    def _emit_disorder_blocks() -> list[str]:
        block: list[str] = []
        for comp in proposal.components:
            occ_pos = comp.fvar_index * 10.0 + 1.0
            occ_neg = -occ_pos
            block.append(f"REM Disorder group {comp.group_id} (template={comp.template_kind}, FVAR #{comp.fvar_index})")
            block.append("PART 1")
            for s in comp.sites:
                fx, fy, fz = s.part1_fractional
                block.append(
                    f"{s.part1_label:<5s} {s.sfac_index} {fx:9.5f} {fy:9.5f} {fz:9.5f} {occ_pos:9.5f} {s.initial_u_iso:7.5f}"
                )
            block.append("PART 2")
            for s in comp.sites:
                fx, fy, fz = s.part2_fractional
                block.append(
                    f"{s.part2_label:<5s} {s.sfac_index} {fx:9.5f} {fy:9.5f} {fz:9.5f} {occ_neg:9.5f} {s.initial_u_iso:7.5f}"
                )
            block.append("PART 0")
        return block

    for line in logical_lines(model.source):
        if line.instruction == "END":
            break
        if line.tokens and line.tokens[0].upper().startswith("Q") and line.tokens[0][1:].isdigit():
            continue
        if line.instruction == "FVAR":
            if not restraints_written and proposal.restraint_lines:
                out.extend(proposal.restraint_lines)
                restraints_written = True
            if not fvar_written:
                out.append(fvar_line)
                fvar_written = True
            continue
        if line.instruction == "HKLF":
            if not restraints_written and proposal.restraint_lines:
                out.extend(proposal.restraint_lines)
                restraints_written = True
            if not fvar_written:
                out.append(fvar_line)
                fvar_written = True
            if not parts_written:
                out.extend(_emit_disorder_blocks())
                parts_written = True
            out.extend(line.raw_lines)
            break
        if line.tokens and line.tokens[0].upper() in split_parent_upper:
            continue
        out.extend(line.raw_lines)

    if not parts_written:
        if not restraints_written and proposal.restraint_lines:
            out.extend(proposal.restraint_lines)
        if not fvar_written:
            out.append(fvar_line)
        out.extend(_emit_disorder_blocks())
        out.append("HKLF 4")

    out.append("END")
    destination.write_text("\n".join(out) + "\n", encoding="utf-8")
    checked_res(destination, allow_anisotropic=True, allow_disorder=True)
    return destination


def evaluate_rs_disorder_artifact(
    *,
    single_hand_r1: float,
    single_hand_wr2: float,
    single_hand_n_params: int,
    disorder_r1: float,
    disorder_wr2: float,
    disorder_n_params: int,
    minor_occupancy: float,
    minor_occupancy_su: float | None = None,
    single_hand_u_ratio: float | None = None,
    disorder_u_ratio: float | None = None,
    n_reflections: int = 1000,
) -> RSDisorderTestResult:
    """Run the Stage 2 two-model R/S artefact vs true-disorder classification cleanly."""
    return classify_rs_disorder_test(
        r1_single=single_hand_r1,
        wr2_single=single_hand_wr2,
        n_params_single=single_hand_n_params,
        r1_disorder=disorder_r1,
        wr2_disorder=disorder_wr2,
        n_params_disorder=disorder_n_params,
        minor_occupancy=minor_occupancy,
        minor_occupancy_su=minor_occupancy_su,
        u_ratio_single=single_hand_u_ratio,
        u_ratio_disorder=disorder_u_ratio,
        n_reflections=n_reflections,
    )
