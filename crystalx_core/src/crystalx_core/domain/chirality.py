"""Stereochemical hand verification, absolute-structure assessment, and model inversion.

Pure-Python crystallographic stereochemistry layer with zero mandatory third-party
dependencies. All signed chiral volumes use the right-handed orthogonalisation frame
from :mod:`crystalx_core.geometry.model`.

Sign convention (CORN rule in right-handed Cartesian coordinates):
    For a tetrahedral C_alpha centre with substituent vectors
    ``v_N = r_N - r_Ca``, ``v_C = r_C_carbonyl - r_Ca``, ``v_R = r_C_beta - r_Ca``:

        vol = (v_N x v_C) . v_R

    Every proteinogenic L-amino acid (including L-cysteine, regardless of its CIP
    (R)/(S) priority exception) has ``vol > 0``; every D-amino acid has ``vol < 0``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from crystalx_core.domain.chemistry import ATOMIC_NUMBERS, ChemicalPrior
from crystalx_core.domain.symmetry import (
    PseudoSymmetryOp,
    SymmetryOperator,
    format_symm,
    parse_symm,
)
from crystalx_core.geometry.model import COVALENT_RADII, frac_to_cart, orthogonalisation_matrix
from crystalx_core.io.shelx_reader import logical_lines
from crystalx_core.io.shelx_res import ResFile

if TYPE_CHECKING:
    from crystalx_core.io.shelxl_lst import ShelxlListing
    from crystalx_core.validation.platon import PlatonReport

__all__ = [
    "ChivStereoSpec",
    "StereoFragmentSpec",
    "StereocentreObservation",
    "HandPriorVerdict",
    "AbsoluteStructureVerdict",
    "RSDisorderTestResult",
    "signed_chiral_volume",
    "detect_amino_acid_stereocentres",
    "evaluate_fragment_hand",
    "assess_absolute_structure",
    "invert_model_coordinates",
    "classify_rs_disorder_test",
]

_METALS_CHECK = frozenset(
    "Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "In Sn Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb "
    "Bi Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr".split()
)


@dataclass(frozen=True)
class ChivStereoSpec:
    """Explicit CHIV-style stereocentre specification (centre, ordered 3 neighbors, sign)."""

    label: str
    centre_element: str
    neighbor_elements: tuple[str, str, str]
    expected_sign: int  # +1 or -1
    note: str = ""

    def __post_init__(self) -> None:
        if self.expected_sign not in (-1, 1):
            raise ValueError("expected_sign must be +1 or -1")
        if len(self.neighbor_elements) != 3:
            raise ValueError("neighbor_elements must have exactly 3 element symbols")
        for sym in (self.centre_element, *self.neighbor_elements):
            if sym.strip().capitalize() not in ATOMIC_NUMBERS:
                raise ValueError(f"Unknown element symbol in ChivStereoSpec: {sym!r}")


@dataclass(frozen=True)
class StereoFragmentSpec:
    """3D reference fragment (from MOL/SDF or explicit coordinates) for hand comparison."""

    label: str
    elements: tuple[str, ...]
    coords_cart: tuple[tuple[float, float, float], ...]
    bonds: tuple[tuple[int, int], ...]
    stereocentre_indices: tuple[int, ...] = ()
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if len(self.elements) != len(self.coords_cart):
            raise ValueError("elements and coords_cart must have equal length")

    @classmethod
    def from_mol_sdf(cls, path: Path, *, label: str = "") -> "StereoFragmentSpec":
        """Parse a V2000 MOL/SDF file in pure Python (non-H atoms and bonds)."""
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) < 4:
            raise ValueError(f"Invalid MOL/SDF file (too few lines): {path.name}")
        counts_line = lines[3]
        if "V3000" in counts_line.upper():
            raise ValueError("V3000 MOL/SDF requires explicit conversion to V2000")
        try:
            n_atoms = int(counts_line[0:3].strip())
            n_bonds = int(counts_line[3:6].strip())
        except ValueError as exc:
            raise ValueError(f"Unreadable V2000 counts line in {path.name}") from exc

        raw_elements: list[str] = []
        raw_coords: list[tuple[float, float, float]] = []
        idx_map: dict[int, int] = {}
        for i in range(n_atoms):
            row = lines[4 + i]
            x = float(row[0:10].strip())
            y = float(row[10:20].strip())
            z = float(row[20:30].strip())
            sym = row[31:34].strip().capitalize()
            if sym == "H":
                continue
            idx_map[i + 1] = len(raw_elements)
            raw_elements.append(sym)
            raw_coords.append((x, y, z))

        bonds: list[tuple[int, int]] = []
        adj: dict[int, list[int]] = {i: [] for i in range(len(raw_elements))}
        for b in range(n_bonds):
            row = lines[4 + n_atoms + b]
            a1 = int(row[0:3].strip())
            a2 = int(row[3:6].strip())
            if a1 in idx_map and a2 in idx_map:
                u, v = idx_map[a1], idx_map[a2]
                pair = (min(u, v), max(u, v))
                if pair not in bonds:
                    bonds.append(pair)
                    adj[u].append(v)
                    adj[v].append(u)

        centres: list[int] = []
        for idx, nbrs in adj.items():
            if len(nbrs) == 3:
                _vol, norm = signed_chiral_volume(
                    raw_coords[idx],
                    raw_coords[nbrs[0]],
                    raw_coords[nbrs[1]],
                    raw_coords[nbrs[2]],
                )
                if abs(norm) >= 0.35:
                    centres.append(idx)

        return cls(
            label=label or path.stem,
            elements=tuple(raw_elements),
            coords_cart=tuple(raw_coords),
            bonds=tuple(bonds),
            stereocentre_indices=tuple(centres),
            source_path=path,
        )


@dataclass(frozen=True)
class StereocentreObservation:
    """One stereocentre measured on a crystal model."""

    centre_site_id: str
    neighbor_site_ids: tuple[str, str, str]
    neighbor_roles: tuple[str, str, str]
    volume_a3: float
    normalized_volume: float
    observed_hand: str  # "L" | "D" | "+1" | "-1"
    expected_hand: str | None
    matches_prior: bool | None
    detection_mode: str  # "element_assigned" | "provisional_backbone_topology" | "reference_fragment_graph" | "chiv_spec"
    confidence_note: str = ""

    def to_dict(self) -> dict:
        return {
            "centre_site_id": self.centre_site_id,
            "neighbor_site_ids": list(self.neighbor_site_ids),
            "neighbor_roles": list(self.neighbor_roles),
            "volume_a3": round(self.volume_a3, 4),
            "normalized_volume": round(self.normalized_volume, 4),
            "observed_hand": self.observed_hand,
            "expected_hand": self.expected_hand,
            "matches_prior": self.matches_prior,
            "detection_mode": self.detection_mode,
            "confidence_note": self.confidence_note,
        }


@dataclass(frozen=True)
class HandPriorVerdict:
    """Aggregate verdict comparing observed fragment stereocentres against a chemical prior."""

    status: str  # "matches_prior" | "inverted_from_prior" | "ambiguous" | "no_stereocentre_detected"
    observations: tuple[StereocentreObservation, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "observations": [obs.to_dict() for obs in self.observations],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class AbsoluteStructureVerdict:
    """Honest interpretation of SHELXL Flack/Parsons and optional PLATON Hooft statistics."""

    flack_x: float | None = None
    flack_su: float | None = None
    flack_method: str | None = None
    parsons_quotients_used: int | None = None
    hooft_y: float | None = None
    hooft_su: float | None = None
    hooft_p2_true: float | None = None
    hooft_p3_true: float | None = None
    hooft_p3_rac_twin: float | None = None
    hooft_p3_false: float | None = None
    su_threshold_used: float = 0.04
    status: str = "unavailable"  # "confirmed_hand" | "invert_hand" | "inversion_twin_or_wrong_sg" | "inconclusive" | "unavailable"
    agrees_with_platon: bool | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


@dataclass(frozen=True)
class RSDisorderTestResult:
    """Two-model comparison distinguishing genuine R/S disorder from pseudo-symmetry artefact."""

    prior_only_wr2: float
    free_var_wr2: float
    major_occupancy: float
    max_removed_image_peak_e_a3: float | None
    classification: str  # "pseudo_symmetry_artefact_resolved" | "genuine_disorder_or_racemic" | "inconclusive"
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _angle_deg(v1: tuple[float, float, float], v2: tuple[float, float, float]) -> float:
    n1, n2 = _norm(v1), _norm(v2)
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    cos_v = max(-1.0, min(1.0, _dot(v1, v2) / (n1 * n2)))
    return math.degrees(math.acos(cos_v))


def signed_chiral_volume(
    centre: tuple[float, float, float],
    n1: tuple[float, float, float],
    n2: tuple[float, float, float],
    n3: tuple[float, float, float],
) -> tuple[float, float]:
    """Return ``(volume_A3, normalized_volume)`` where ``volume = (v1 x v2) . v3``."""
    v1 = _sub(n1, centre)
    v2 = _sub(n2, centre)
    v3 = _sub(n3, centre)
    vol = _dot(_cross(v1, v2), v3)
    denom = _norm(v1) * _norm(v2) * _norm(v3)
    if denom <= 1e-12:
        return 0.0, 0.0
    return float(vol), float(vol / denom)


def _build_local_graph(model: ResFile, bond_vectors=None) -> tuple[
    dict[str, str],
    dict[str, tuple[tuple[str, str, tuple[float, float, float], float], ...]],
]:
    """Return element map and per-atom neighbor vectors ``(nbr_id, nbr_el, vec_cart, dist)``."""
    elem_of = {a.label: model.element_of(a) for a in model.atoms}
    if bond_vectors is not None:
        graph: dict[str, tuple[tuple[str, str, tuple[float, float, float], float], ...]] = {}
        for atom in model.atoms:
            rows = []
            for bv in bond_vectors.get(atom.label, ()):
                rows.append((bv.neighbor_site_id, bv.neighbor_element, bv.vector_cart, bv.distance_angstrom))
            graph[atom.label] = tuple(rows)
        return elem_of, graph

    # Pure-Python periodic nearest-image bond graph fallback when DensityMapSummary is not provided.
    cell = model.header.cell
    if cell is None:
        return elem_of, {a.label: () for a in model.atoms}
    cell_tuple = (cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
    orth = orthogonalisation_matrix(cell_tuple)
    # Build fractional list for non-H atoms (ASU + periodic shifts; simple and bounded).
    atoms = [a for a in model.atoms if elem_of[a.label] != "H"]
    graph_mut: dict[str, list[tuple[str, str, tuple[float, float, float], float]]] = {a.label: [] for a in atoms}
    for i, ai in enumerate(atoms):
        ei = elem_of[ai.label]
        ri = COVALENT_RADII.get(ei, 1.40)
        for j in range(i + 1, len(atoms)):
            aj = atoms[j]
            ej = elem_of[aj.label]
            rj = COVALENT_RADII.get(ej, 1.40)
            df = (aj.x - ai.x, aj.y - ai.y, aj.z - ai.z)
            df_w = tuple(v - round(v) for v in df)
            vec = frac_to_cart(orth, df_w)
            dist = _norm(vec)
            cap = 3.0 if (ei in _METALS_CHECK or ej in _METALS_CHECK) else 2.2
            upper = min(cap, (ri + rj) * 1.25)
            if 0.85 <= dist <= upper:
                graph_mut[ai.label].append((aj.label, ej, vec, dist))
                graph_mut[aj.label].append((ai.label, ei, (-vec[0], -vec[1], -vec[2]), dist))
    return elem_of, {k: tuple(v) for k, v in graph_mut.items()}


def _is_trigonal_planar_carbonyl(
    site_id: str,
    graph: dict[str, tuple[tuple[str, str, tuple[float, float, float], float], ...]],
    *,
    require_short_bond: bool = True,
) -> bool:
    """Detect sp2 carbonyl carbon (degree 3, angle sum ~360 deg, optional short C=O 1.15-1.32 A)."""
    non_metal = [nbr for nbr in graph.get(site_id, ()) if nbr[1] not in _METALS_CHECK and nbr[1] != "H"]
    if len(non_metal) != 3:
        return False
    vecs = [nbr[2] for nbr in non_metal]
    ang_sum = (
        _angle_deg(vecs[0], vecs[1])
        + _angle_deg(vecs[1], vecs[2])
        + _angle_deg(vecs[2], vecs[0])
    )
    if not (352.0 <= ang_sum <= 360.5):
        return False
    _vol, norm_vol = signed_chiral_volume((0.0, 0.0, 0.0), vecs[0], vecs[1], vecs[2])
    if abs(norm_vol) > 0.14:
        return False
    if require_short_bond:
        return any(1.14 <= nbr[3] <= 1.33 for nbr in non_metal)
    return True


def detect_amino_acid_stereocentres(
    model: ResFile,
    *,
    expected_hand: str | None = None,
    provisional_site_ids: frozenset[str] = frozenset(),
    bond_vectors=None,
    unexplained_q_neighbors: dict[str, int] | None = None,
) -> tuple[StereocentreObservation, ...]:
    """Detect amino-acid C_alpha stereocentres with strict abstention on ambiguous C-only fragments."""
    if expected_hand is not None and expected_hand not in ("L", "D"):
        raise ValueError("expected_hand must be 'L', 'D', or None")

    elem_of, graph = _build_local_graph(model, bond_vectors=bond_vectors)
    q_nbrs = unexplained_q_neighbors or {}
    observations: list[StereocentreObservation] = []

    for atom in model.atoms:
        cid = atom.label
        if elem_of.get(cid) != "C":
            continue
        all_nbrs = graph.get(cid, ())
        # Ignore H and ignore metal bonds directly on C_alpha.
        heavy_non_metal = [n for n in all_nbrs if n[1] != "H" and n[1] not in _METALS_CHECK]
        if len(heavy_non_metal) != 3:
            continue
        if any(not (1.28 <= n[3] <= 1.72) for n in heavy_non_metal):
            continue

        v0, v1, v2 = heavy_non_metal[0][2], heavy_non_metal[1][2], heavy_non_metal[2][2]
        angles = (_angle_deg(v0, v1), _angle_deg(v1, v2), _angle_deg(v2, v0))
        if any(not (92.0 <= a <= 128.0) for a in angles):
            continue
        vol_raw, norm_raw = signed_chiral_volume((0.0, 0.0, 0.0), v0, v1, v2)
        if abs(norm_raw) < 0.35:
            continue

        # Check whether neighbors are element-assigned or provisional C-only.
        nbr_ids = [n[0] for n in heavy_non_metal]
        any_provisional = cid in provisional_site_ids or any(nid in provisional_site_ids for nid in nbr_ids)

        # Case 1: Element-assigned mode (1 N + 2 C where exactly one C is carbonyl C(=O)).
        n_nbrs = [n for n in heavy_non_metal if n[1] == "N"]
        c_nbrs = [n for n in heavy_non_metal if n[1] == "C"]
        if not any_provisional and len(n_nbrs) == 1 and len(c_nbrs) == 2:
            carbonyl_flags = []
            for cn in c_nbrs:
                cn_adj = graph.get(cn[0], ())
                has_co = any(x[1] == "O" and 1.14 <= x[3] <= 1.40 for x in cn_adj)
                carbonyl_flags.append(has_co)
            if carbonyl_flags.count(True) == 1:
                n_node = n_nbrs[0]
                c_carb = c_nbrs[0] if carbonyl_flags[0] else c_nbrs[1]
                c_beta = c_nbrs[1] if carbonyl_flags[0] else c_nbrs[0]
                vol, norm_v = signed_chiral_volume(
                    (0.0, 0.0, 0.0), n_node[2], c_carb[2], c_beta[2]
                )
                hand = "L" if vol > 0.0 else "D"
                observations.append(
                    StereocentreObservation(
                        centre_site_id=cid,
                        neighbor_site_ids=(n_node[0], c_carb[0], c_beta[0]),
                        neighbor_roles=("N", "C_carbonyl", "C_beta"),
                        volume_a3=vol,
                        normalized_volume=norm_v,
                        observed_hand=hand,
                        expected_hand=expected_hand,
                        matches_prior=(hand == expected_hand) if expected_hand else None,
                        detection_mode="element_assigned",
                        confidence_note="assigned_N_Ccarbonyl_Cbeta_tetrahedron",
                    )
                )
                continue

        # Case 2: Provisional C-only fragment topology mode — strict abstention unless unambiguous.
        if all(n[1] == "C" for n in heavy_non_metal):
            if any(not (95.0 <= a <= 125.0) for a in angles):
                continue
            planar_flags = [_is_trigonal_planar_carbonyl(n[0], graph, require_short_bond=True) for n in heavy_non_metal]
            if planar_flags.count(True) != 1:
                continue
            carb_idx = planar_flags.index(True)
            c_carb = heavy_non_metal[carb_idx]
            rem = [heavy_non_metal[k] for k in range(3) if k != carb_idx]
            r0, r1 = rem[0], rem[1]

            # Rule 2a: Backbone amide (-C'(=O)-N-Ca-C(=O)-) — exactly one connects to another planar carbonyl.
            def _connects_other_carbonyl(nid: str) -> bool:
                for x in graph.get(nid, ()):
                    if x[0] == cid or x[0] == c_carb[0]:
                        continue
                    if _is_trigonal_planar_carbonyl(x[0], graph, require_short_bond=True):
                        return True
                return False

            amide0, amide1 = _connects_other_carbonyl(r0[0]), _connects_other_carbonyl(r1[0])
            n_node = None
            c_beta = None
            note = ""
            if amide0 != amide1:
                n_node, c_beta = (r0, r1) if amide0 else (r1, r0)
                note = "provisional_backbone_amide_asymmetry"
            else:
                # Rule 2b: Metal-coordinated donor vs non-metal extended side chain.
                m0 = any(x[1] in _METALS_CHECK for x in graph.get(r0[0], ()))
                m1 = any(x[1] in _METALS_CHECK for x in graph.get(r1[0], ()))
                deg0 = sum(1 for x in graph.get(r0[0], ()) if x[1] != "H" and x[1] not in _METALS_CHECK)
                deg1 = sum(1 for x in graph.get(r1[0], ()) if x[1] != "H" and x[1] not in _METALS_CHECK)
                if m0 != m1:
                    if m0 and deg0 <= 2 and deg1 >= 2:
                        n_node, c_beta = r0, r1
                        note = "provisional_metal_donor_vs_sidechain"
                    elif m1 and deg1 <= 2 and deg0 >= 2:
                        n_node, c_beta = r1, r0
                        note = "provisional_metal_donor_vs_sidechain"
                # Rule 2c: Terminal degree-1 amine vs degree >= 2 side chain ONLY if zero unexplained Q peaks on deg-1 site.
                if n_node is None and (deg0 == 1) != (deg1 == 1):
                    cand_n, cand_cb = (r0, r1) if deg0 == 1 else (r1, r0)
                    cb_deg = deg1 if deg0 == 1 else deg0
                    if cb_deg >= 2 and q_nbrs.get(cand_n[0], 0) == 0:
                        n_node, c_beta = cand_n, cand_cb
                        note = "provisional_terminal_amine_no_unexplained_q"

            if n_node is None or c_beta is None:
                # Strict abstention for Alanine-like, Proline-like, or half-grown side chains.
                continue

            vol, norm_v = signed_chiral_volume((0.0, 0.0, 0.0), n_node[2], c_carb[2], c_beta[2])
            hand = "L" if vol > 0.0 else "D"
            observations.append(
                StereocentreObservation(
                    centre_site_id=cid,
                    neighbor_site_ids=(n_node[0], c_carb[0], c_beta[0]),
                    neighbor_roles=("N", "C_carbonyl", "C_beta"),
                    volume_a3=vol,
                    normalized_volume=norm_v,
                    observed_hand=hand,
                    expected_hand=expected_hand,
                    matches_prior=(hand == expected_hand) if expected_hand else None,
                    detection_mode="provisional_backbone_topology",
                    confidence_note=note,
                )
            )

    return tuple(observations)


def _match_chiv_specs(
    model: ResFile,
    specs: Sequence[ChivStereoSpec],
    *,
    bond_vectors=None,
) -> list[StereocentreObservation]:
    elem_of, graph = _build_local_graph(model, bond_vectors=bond_vectors)
    out: list[StereocentreObservation] = []
    for spec in specs:
        target_el = spec.centre_element.strip().capitalize()
        target_nbrs = tuple(e.strip().capitalize() for e in spec.neighbor_elements)
        # Only unambiguous when all 3 neighbor elements are distinct.
        if len(set(target_nbrs)) != 3:
            continue
        for atom in model.atoms:
            cid = atom.label
            if elem_of.get(cid) != target_el:
                continue
            nbrs = [n for n in graph.get(cid, ()) if n[1] != "H"]
            if len(nbrs) != 3:
                continue
            by_el = {n[1]: n for n in nbrs}
            if set(by_el) != set(target_nbrs):
                continue
            n1, n2, n3 = by_el[target_nbrs[0]], by_el[target_nbrs[1]], by_el[target_nbrs[2]]
            vol, norm_v = signed_chiral_volume((0.0, 0.0, 0.0), n1[2], n2[2], n3[2])
            if abs(norm_v) < 0.25:
                continue
            obs_sign = 1 if vol > 0 else -1
            out.append(
                StereocentreObservation(
                    centre_site_id=cid,
                    neighbor_site_ids=(n1[0], n2[0], n3[0]),
                    neighbor_roles=target_nbrs,
                    volume_a3=vol,
                    normalized_volume=norm_v,
                    observed_hand="+1" if obs_sign > 0 else "-1",
                    expected_hand="+1" if spec.expected_sign > 0 else "-1",
                    matches_prior=(obs_sign == spec.expected_sign),
                    detection_mode="chiv_spec",
                    confidence_note=spec.label,
                )
            )
    return out


def _match_stereo_fragments(
    model: ResFile,
    fragments: Sequence[StereoFragmentSpec],
    *,
    bond_vectors=None,
    max_states: int = 5000,
) -> list[StereocentreObservation]:
    """Bounded pure-Python element-graph subgraph match comparing reference signed chiral volumes."""
    elem_of, graph = _build_local_graph(model, bond_vectors=bond_vectors)
    model_adj: dict[str, dict[str, tuple[float, float, float]]] = {
        k: {n[0]: n[2] for n in v} for k, v in graph.items()
    }
    observations: list[StereocentreObservation] = []

    for frag in fragments:
        n_ref = len(frag.elements)
        if n_ref < 4 or not frag.stereocentre_indices:
            continue
        ref_adj: dict[int, list[int]] = {i: [] for i in range(n_ref)}
        for u, v in frag.bonds:
            ref_adj[u].append(v)
            ref_adj[v].append(u)

        # Order reference vertices by highest degree first for fast backtracking.
        order = sorted(range(n_ref), key=lambda idx: (-len(ref_adj[idx]), idx))
        candidates = {
            idx: [
                a.label
                for a in model.atoms
                if elem_of[a.label] == frag.elements[idx]
                and len(model_adj.get(a.label, ())) >= len(ref_adj[idx])
            ]
            for idx in range(n_ref)
        }
        if any(not candidates[idx] for idx in range(n_ref)):
            continue

        mapping: dict[int, str] = {}
        used: set[str] = set()
        found: list[dict[int, str]] = []
        steps = 0

        def _bt(pos: int) -> None:
            nonlocal steps
            if len(found) >= 1 or steps >= max_states:
                return
            if pos == n_ref:
                found.append(dict(mapping))
                return
            steps += 1
            r_idx = order[pos]
            for m_id in candidates[r_idx]:
                if m_id in used:
                    continue
                ok = True
                for prev_r in ref_adj[r_idx]:
                    if prev_r in mapping and mapping[prev_r] not in model_adj.get(m_id, ()):
                        ok = False
                        break
                if not ok:
                    continue
                mapping[r_idx] = m_id
                used.add(m_id)
                _bt(pos + 1)
                del mapping[r_idx]
                used.remove(m_id)

        _bt(0)
        if not found:
            continue
        matched = found[0]
        for c_idx in frag.stereocentre_indices:
            nbrs = ref_adj.get(c_idx, ())
            if len(nbrs) < 3:
                continue
            r1, r2, r3 = nbrs[0], nbrs[1], nbrs[2]
            ref_vol, ref_norm = signed_chiral_volume(
                frag.coords_cart[c_idx],
                frag.coords_cart[r1],
                frag.coords_cart[r2],
                frag.coords_cart[r3],
            )
            if abs(ref_norm) < 0.25:
                continue
            mc = matched[c_idx]
            m1, m2, m3 = matched[r1], matched[r2], matched[r3]
            if not ({m1, m2, m3} <= set(model_adj.get(mc, ()))):
                continue
            mod_vol, mod_norm = signed_chiral_volume(
                (0.0, 0.0, 0.0),
                model_adj[mc][m1],
                model_adj[mc][m2],
                model_adj[mc][m3],
            )
            if abs(mod_norm) < 0.25:
                continue
            exp_sign = 1 if ref_vol > 0 else -1
            obs_sign = 1 if mod_vol > 0 else -1
            observations.append(
                StereocentreObservation(
                    centre_site_id=mc,
                    neighbor_site_ids=(m1, m2, m3),
                    neighbor_roles=(frag.elements[r1], frag.elements[r2], frag.elements[r3]),
                    volume_a3=mod_vol,
                    normalized_volume=mod_norm,
                    observed_hand="+1" if obs_sign > 0 else "-1",
                    expected_hand="+1" if exp_sign > 0 else "-1",
                    matches_prior=(obs_sign == exp_sign),
                    detection_mode="reference_fragment_graph",
                    confidence_note=frag.label,
                )
            )

    return observations


def evaluate_fragment_hand(
    model: ResFile,
    *,
    prior: ChemicalPrior,
    provisional_site_ids: frozenset[str] = frozenset(),
    bond_vectors=None,
    unexplained_q_neighbors: dict[str, int] | None = None,
) -> HandPriorVerdict:
    """Compare detected model stereocentres against a :class:`ChemicalPrior`."""
    observations: list[StereocentreObservation] = []

    aa_hand = getattr(prior, "amino_acid_hand", None)
    if aa_hand is None and prior.is_peptide_like and prior.is_enantiopure()[0]:
        aa_hand = "L"
    if aa_hand in ("L", "D"):
        observations.extend(
            detect_amino_acid_stereocentres(
                model,
                expected_hand=aa_hand,
                provisional_site_ids=provisional_site_ids,
                bond_vectors=bond_vectors,
                unexplained_q_neighbors=unexplained_q_neighbors,
            )
        )

    chiv_specs = getattr(prior, "chiv_specs", ())
    if chiv_specs:
        observations.extend(_match_chiv_specs(model, chiv_specs, bond_vectors=bond_vectors))

    stereo_fragments = getattr(prior, "stereo_fragments", ())
    if stereo_fragments:
        observations.extend(
            _match_stereo_fragments(model, stereo_fragments, bond_vectors=bond_vectors)
        )

    if not observations:
        return HandPriorVerdict(
            status="no_stereocentre_detected",
            observations=(),
            reason="no unambiguous stereocentre matched the declared stereochemical prior",
        )

    decided = [obs for obs in observations if obs.matches_prior is not None]
    if not decided:
        return HandPriorVerdict(
            status="ambiguous",
            observations=tuple(observations),
            reason="stereocentres detected but no expected hand was declared",
        )
    if all(obs.matches_prior for obs in decided):
        return HandPriorVerdict(
            status="matches_prior",
            observations=tuple(observations),
            reason=f"all {len(decided)} detected stereocentre(s) match the declared prior hand",
        )
    if all(not obs.matches_prior for obs in decided):
        return HandPriorVerdict(
            status="inverted_from_prior",
            observations=tuple(observations),
            reason=f"all {len(decided)} detected stereocentre(s) are inverted relative to the declared prior hand",
        )
    return HandPriorVerdict(
        status="ambiguous",
        observations=tuple(observations),
        reason="conflicting stereocentre hands detected across fragments (possible mixed-hand artefact or diastereomer)",
    )


def assess_absolute_structure(
    listing: "ShelxlListing | None",
    *,
    platon_report: "PlatonReport | None" = None,
    enantiopure: bool = False,
    has_unmerged_friedel_pairs: bool | None = None,
    ins_merg_code: int | None = None,
) -> AbsoluteStructureVerdict:
    """Assess absolute-structure evidence using Flack & Bernardinelli (2000) su thresholds."""
    su_limit = 0.10 if enantiopure else 0.04
    warnings: list[str] = []

    flack = getattr(listing, "flack", None) if listing is not None else None
    hooft = getattr(platon_report, "hooft", None) if platon_report is not None else None

    fx = flack.x if flack is not None else None
    fsu = flack.su if flack is not None else None
    fmethod = flack.method if flack is not None else None
    fquot = flack.n_quotients if flack is not None else None
    hy = hooft.y if hooft is not None else None
    hsu = hooft.su if hooft is not None else None

    if has_unmerged_friedel_pairs is False:
        warnings.append("reflection data have merged or sparse Friedel pairs; anomalous hand is unavailable")
        return AbsoluteStructureVerdict(
            flack_x=fx,
            flack_su=fsu,
            flack_method=fmethod,
            parsons_quotients_used=fquot,
            hooft_y=hy,
            hooft_su=hsu,
            su_threshold_used=su_limit,
            status="unavailable",
            warnings=tuple(warnings),
        )
    if ins_merg_code in (3, 4):
        warnings.append(f"MERG {ins_merg_code} merges Friedel pairs during SHELXL refinement; anomalous hand is unavailable")
        return AbsoluteStructureVerdict(
            flack_x=fx,
            flack_su=fsu,
            flack_method=fmethod,
            parsons_quotients_used=fquot,
            hooft_y=hy,
            hooft_su=hsu,
            su_threshold_used=su_limit,
            status="unavailable",
            warnings=tuple(warnings),
        )

    def _classify_param(val: float | None, su: float | None) -> str:
        if val is None:
            return "unavailable"
        if su is None or su <= 0.0 or su > su_limit:
            return "inconclusive"
        band = max(0.10, 3.0 * su)
        if -band <= val <= min(0.25, band):
            return "confirmed_hand"
        if max(0.75, 1.0 - band) <= val <= 1.0 + band:
            return "invert_hand"
        if 0.20 < val < 0.80:
            return "inversion_twin_or_wrong_sg"
        return "inconclusive"

    flack_status = _classify_param(fx, fsu)
    hooft_status = _classify_param(hy, hsu)

    agrees: bool | None = None
    if flack_status != "unavailable" and hooft_status != "unavailable":
        agrees = (flack_status == hooft_status) or (
            fx is not None and hy is not None and abs(fx - hy) <= 3.0 * math.hypot(fsu or 0.0, hsu or 0.0)
        )
        if not agrees:
            warnings.append("SHELXL Flack x and PLATON Hooft y disagree; manual review required")

    if flack_status != "unavailable":
        status = flack_status
    elif hooft_status != "unavailable":
        status = hooft_status
    else:
        status = "unavailable"

    if flack is not None and flack.advice == "unreliable" and status in ("confirmed_hand", "invert_hand"):
        warnings.append("SHELXL reported absolute structure unreliable")
        status = "inconclusive"

    return AbsoluteStructureVerdict(
        flack_x=fx,
        flack_su=fsu,
        flack_method=fmethod,
        parsons_quotients_used=fquot,
        hooft_y=hy,
        hooft_su=hsu,
        hooft_p2_true=hooft.p2_true if hooft is not None else None,
        hooft_p3_true=hooft.p3_true if hooft is not None else None,
        hooft_p3_rac_twin=hooft.p3_rac_twin if hooft is not None else None,
        hooft_p3_false=hooft.p3_false if hooft is not None else None,
        su_threshold_used=su_limit,
        status=status,
        agrees_with_platon=agrees,
        warnings=tuple(warnings),
    )


def invert_model_coordinates(
    model: ResFile,
    destination: Path,
    *,
    pseudo_op: PseudoSymmetryOp | None = None,
    target_site_ids: Sequence[str] | None = None,
    invert_enantiomorphic_symm: bool = True,
) -> dict:
    """Invert a crystal model (whole structure with enantiomorphic SYMM flip, or non-anchor fragment).

    * Whole-structure inversion (``pseudo_op is None`` and ``target_site_ids is None``):
      negates all atom coordinates ``(x, y, z) -> (-x, -y, -z)`` and negates every ``SYMM``
      translation ``(R, t) -> (R, (-t) mod 1)`` so all 11 enantiomorphic space-group pairs
      (e.g. ``P3_1 <-> P3_2``, ``P4_1 <-> P4_3``) invert consistently without changing HKL indices.
    * Partial hand flip (``pseudo_op`` supplied with ``target_site_ids``):
      maps only ``target_site_ids`` through ``pseudo_op.apply``, preserving anchors and ``SYMM``.
    """
    target_set = {s.casefold() for s in target_site_ids} if target_site_ids is not None else None
    whole_inversion = pseudo_op is None and target_set is None
    if not whole_inversion and pseudo_op is None:
        raise ValueError("partial hand flip requires pseudo_op")

    atom_by_cf = {a.label.casefold(): a for a in model.atoms}
    output: list[str] = []
    inverted_sites: list[str] = []
    flipped_symm: list[dict[str, str]] = []
    seen_end = False

    for logical in logical_lines(model.source):
        if logical.instruction == "END":
            seen_end = True
            output.extend(logical.raw_lines)
            continue
        if seen_end:
            output.extend(logical.raw_lines)
            continue

        if logical.instruction == "SYMM" and whole_inversion and invert_enantiomorphic_symm:
            raw_body = logical.text[4:].strip()
            parsed = parse_symm(raw_body)
            if parsed is not None:
                neg_t = tuple(((-t) % Fraction(1)) for t in parsed.translation)
                new_op = SymmetryOperator(
                    text="",
                    rotation=parsed.rotation,
                    translation=(neg_t[0], neg_t[1], neg_t[2]),
                )
                formatted = format_symm(new_op)
                if formatted != format_symm(parsed):
                    flipped_symm.append({"before": raw_body, "after": formatted})
                output.append(f"SYMM {formatted}")
                continue

        tokens = list(logical.tokens)
        if tokens and tokens[0].casefold() in atom_by_cf and len(tokens) >= 6:
            atom = atom_by_cf[tokens[0].casefold()]
            should_flip = whole_inversion or (target_set is not None and atom.label.casefold() in target_set)
            if should_flip:
                if pseudo_op is not None:
                    nx, ny, nz = pseudo_op.apply((atom.x, atom.y, atom.z))
                else:
                    nx, ny, nz = (-atom.x, -atom.y, -atom.z)
                tokens[2] = f"{nx:.8f}"
                tokens[3] = f"{ny:.8f}"
                tokens[4] = f"{nz:.8f}"
                inverted_sites.append(atom.label)
                output.append(" ".join(tokens))
                continue

        output.extend(logical.raw_lines)

    destination.write_text("\n".join(output) + "\n", encoding="utf-8")
    return {
        "mode": "whole_structure_inversion" if whole_inversion else "partial_pseudo_symmetry_flip",
        "inverted_site_count": len(inverted_sites),
        "inverted_sites": inverted_sites,
        "symm_translations_flipped": flipped_symm,
        "pseudo_op_label": pseudo_op.label if pseudo_op is not None else None,
        "output_path": str(destination),
    }


def classify_rs_disorder_test(
    *,
    prior_only_wr2: float,
    free_var_wr2: float,
    major_occupancy: float,
    max_removed_image_peak_e_a3: float | None = None,
    major_occ_floor: float = 0.90,
    wr2_tol: float = 0.005,
    residual_peak_cap: float = 1.0,
) -> RSDisorderTestResult:
    """Classify the two-model R/S artefact test (prior-only vs free-variable split starting at 0.75:0.25)."""
    delta_wr2 = prior_only_wr2 - free_var_wr2  # positive if free-var improved wR2
    peak_ok = max_removed_image_peak_e_a3 is None or max_removed_image_peak_e_a3 <= residual_peak_cap
    if major_occupancy >= major_occ_floor and delta_wr2 <= wr2_tol and peak_ok:
        return RSDisorderTestResult(
            prior_only_wr2=prior_only_wr2,
            free_var_wr2=free_var_wr2,
            major_occupancy=major_occupancy,
            max_removed_image_peak_e_a3=max_removed_image_peak_e_a3,
            classification="pseudo_symmetry_artefact_resolved",
            reason=(
                f"major occupancy refined to {major_occupancy:.3f} (>= {major_occ_floor:.2f}) "
                f"with negligible wR2 gain ({delta_wr2:+.4f}) and clean residual map"
            ),
        )
    if major_occupancy < 0.80 and delta_wr2 > wr2_tol:
        return RSDisorderTestResult(
            prior_only_wr2=prior_only_wr2,
            free_var_wr2=free_var_wr2,
            major_occupancy=major_occupancy,
            max_removed_image_peak_e_a3=max_removed_image_peak_e_a3,
            classification="genuine_disorder_or_racemic",
            reason=(
                f"free-variable split retains minor component (major={major_occupancy:.3f}) "
                f"and lowers wR2 by {delta_wr2:.4f} (> {wr2_tol:.4f})"
            ),
        )
    return RSDisorderTestResult(
        prior_only_wr2=prior_only_wr2,
        free_var_wr2=free_var_wr2,
        major_occupancy=major_occupancy,
        max_removed_image_peak_e_a3=max_removed_image_peak_e_a3,
        classification="inconclusive",
        reason=(
            f"mixed evidence: major_occ={major_occupancy:.3f}, delta_wR2={delta_wr2:+.4f}, "
            f"max_removed_peak={max_removed_image_peak_e_a3}"
        ),
    )
