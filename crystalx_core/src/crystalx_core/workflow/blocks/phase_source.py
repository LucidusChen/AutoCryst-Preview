"""Block 1: Phase source contracts, heavy-atom scattering share, and ledger seed prep.

Under ``growth_engine='ledger_v1'``, Q peaks emitted by any initial route
(SHELXT, SHELXS, SHELXD, or TEXP) are captured for the persistent Q-peak ledger
instead of being promoted wholesale into placeholder carbon atoms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re
import shutil

from crystalx_core.domain.chemistry import ATOMIC_NUMBERS, ChemicalPrior
from crystalx_core.domain.symmetry import (
    AnchorPseudoSymmetryReport,
    ChiralityCompatibility,
    ProperSubgroupSuggestion,
    SpaceGroupSymmetry,
    analyse_symmetry,
    anchor_pseudo_symmetry,
    expand_space_group,
    proper_subgroup,
)
from crystalx_core.io.shelx_reader import logical_lines
from crystalx_core.io.shelx_res import ResFile, read_res
from crystalx_core.refinement.cycle import METALS, cell_values, checked_res
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from crystalx_core.workspace.hashing import sha256_file

__all__ = [
    "InitialPeakRecord",
    "PhaseSourceRequest",
    "SeedChiralityCheck",
    "AnchorSymmetryAssessment",
    "PhaseSeedResult",
    "heavy_atom_scattering_share",
    "check_seed_chirality",
    "assess_anchor_pseudo_symmetry",
    "prepare_ledger_seed",
]

_Q_LABEL = re.compile(r"Q\d+\Z", re.IGNORECASE)


@dataclass(frozen=True)
class InitialPeakRecord:
    """One Q peak emitted by an initial solver, retained for ledger seeding."""

    label: str
    fractional: tuple[float, float, float]
    height: float
    source_program: str

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "fractional": list(self.fractional),
            "height": self.height,
            "source_program": self.source_program,
        }


@dataclass(frozen=True)
class PhaseSourceRequest:
    """Typed request into Block 1 (Phase Source)."""

    ins_path: Path
    hkl_path: Path
    strategy: str
    engine: str
    metal_only: bool = False
    anchor_elements: tuple[str, ...] = ()
    growth_engine: str = "ledger_v1"


@dataclass(frozen=True)
class SeedChiralityCheck:
    """Compatibility of declared or solver-chosen space group with an enantiopure prior."""

    enantiopure: bool
    enantiopure_reason: str
    symmetry: SpaceGroupSymmetry
    conflict: bool
    unresolved: bool
    proper_subgroup: ProperSubgroupSuggestion | None = None

    def to_dict(self) -> dict:
        return {
            "enantiopure": self.enantiopure,
            "enantiopure_reason": self.enantiopure_reason,
            "compatibility": self.symmetry.compatibility.value,
            "latt": self.symmetry.latt,
            "improper_operations": [op.value for op in self.symmetry.improper_operations],
            "explanation": self.symmetry.explain(),
            "conflict": self.conflict,
            "unresolved": self.unresolved,
            "proper_subgroup": self.proper_subgroup.to_record()
            if self.proper_subgroup is not None
            else None,
        }


@dataclass(frozen=True)
class AnchorSymmetryAssessment:
    """Pre-growth audit of whether heavy-atom anchors induce extra improper symmetry."""

    report: AnchorPseudoSymmetryReport
    has_hand_breaking_info: bool
    hand_breaking_sources: tuple[str, ...]
    should_block: bool

    def to_dict(self) -> dict:
        return {
            "report": self.report.to_record(),
            "has_hand_breaking_info": self.has_hand_breaking_info,
            "hand_breaking_sources": list(self.hand_breaking_sources),
            "should_block": self.should_block,
        }


def check_seed_chirality(
    latt: int | None,
    symm: tuple[str, ...] | list[str],
    prior: ChemicalPrior,
) -> SeedChiralityCheck:
    """Evaluate Sohncke compatibility and compute the exact proper subgroup on conflict."""
    enantiopure, reason = prior.is_enantiopure()
    sym = analyse_symmetry(latt, symm)
    conflict = enantiopure and sym.compatibility is ChiralityCompatibility.CONTAINS_IMPROPER
    unresolved = enantiopure and sym.compatibility is ChiralityCompatibility.UNKNOWN
    sub = proper_subgroup(latt, symm) if conflict else None
    return SeedChiralityCheck(
        enantiopure=enantiopure,
        enantiopure_reason=reason,
        symmetry=sym,
        conflict=conflict,
        unresolved=unresolved,
        proper_subgroup=sub,
    )


def assess_anchor_pseudo_symmetry(
    model: ResFile,
    *,
    anchor_site_ids: tuple[str, ...],
    prior: ChemicalPrior,
    has_unmerged_friedel_pairs: bool,
    ins_merg_code: int | None = None,
    tol_angstrom: float = 0.25,
    allow_arbitrary_hand: bool = False,
) -> AnchorSymmetryAssessment:
    """Compute anchor pseudo-symmetry and decide whether hand-breaking evidence is present."""
    if not model.header.cell or model.header.latt is None:
        empty = AnchorPseudoSymmetryReport(
            anchor_count=0,
            anchor_orbit_size=0,
            space_group_is_centrosymmetric=False,
            polar_axes=(),
            extra_operations=(),
            tol_angstrom=tol_angstrom,
        )
        return AnchorSymmetryAssessment(
            report=empty,
            has_hand_breaking_info=True,
            hand_breaking_sources=(),
            should_block=False,
        )

    ops = expand_space_group(model.header.latt, model.header.symm, include_centring=True)
    anchor_set = {s.casefold() for s in anchor_site_ids}
    anchors = [
        (model.element_of(atom), (atom.x, atom.y, atom.z))
        for atom in model.atoms
        if atom.label.casefold() in anchor_set
    ]
    report = anchor_pseudo_symmetry(
        cell_values(model.header.cell),
        ops,
        anchors,
        tol_angstrom=tol_angstrom,
    )
    sources: list[str] = []
    if has_unmerged_friedel_pairs and ins_merg_code not in (3, 4):
        sources.append("anomalous_friedel_pairs")
    if prior.has_stereochemical_hand_prior:
        sources.append("chirality_prior_stereo")
    if allow_arbitrary_hand:
        sources.append("explicit_allow_arbitrary_hand")
    has_info = bool(sources)
    should_block = report.has_extra_improper and not has_info
    return AnchorSymmetryAssessment(
        report=report,
        has_hand_breaking_info=has_info,
        hand_breaking_sources=tuple(sources),
        should_block=should_block,
    )


@dataclass(frozen=True)
class PhaseSeedResult:
    """Structured output handed from Block 1 to the iterative growth loop."""

    seed_model_path: Path
    paired_hkl_path: Path
    seed_sha256: str
    paired_hkl_sha256: str
    seed_kind: str  # complete_dual_space | heavy_metal_anchor | substructure
    source_program: str
    anchor_site_ids: tuple[str, ...] = ()
    initial_q_peaks: tuple[InitialPeakRecord, ...] = ()
    heavy_atom_scattering_share: float | None = None
    baseline_r1: float | None = None
    baseline_wr2: float | None = None
    baseline_goof: float | None = None
    baseline_model_path: Path | None = None
    baseline_model_sha256: str | None = None
    chirality_check: SeedChiralityCheck | None = None
    anchor_pseudo_symmetry: AnchorSymmetryAssessment | None = None
    has_unmerged_friedel_pairs: bool | None = None
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["seed_model_path"] = str(self.seed_model_path)
        data["paired_hkl_path"] = str(self.paired_hkl_path)
        data["baseline_model_path"] = (
            str(self.baseline_model_path) if self.baseline_model_path else None
        )
        if self.chirality_check is not None:
            data["chirality_check"] = self.chirality_check.to_dict()
        if self.anchor_pseudo_symmetry is not None:
            data["anchor_pseudo_symmetry"] = self.anchor_pseudo_symmetry.to_dict()
        return data


def heavy_atom_scattering_share(
    sfac: tuple[str, ...],
    unit: tuple[float, ...],
    *,
    heavy_elements: frozenset[str] = METALS,
) -> float | None:
    """Compute nominal Sigma(n_i * Z_i^2) metal share over non-H declared contents.

    This is a recorded screening heuristic from declared SFAC/UNIT at
    sin(theta)/lambda = 0, never a hard gate or measured phase-quality claim.
    """
    if not sfac or len(sfac) != len(unit):
        return None
    heavy_sum = 0.0
    total_sum = 0.0
    for symbol, count in zip(sfac, unit):
        if isinstance(count, bool) or not math.isfinite(count) or count < 0:
            return None
        canonical = symbol.strip().capitalize()
        if canonical not in ATOMIC_NUMBERS:
            return None
        if canonical == "H":
            continue
        weight = float(count) * float(ATOMIC_NUMBERS[canonical] ** 2)
        total_sum += weight
        if canonical in heavy_elements:
            heavy_sum += weight
    if total_sum <= 0.0:
        return None
    return heavy_sum / total_sum


def prepare_ledger_seed(
    source: Path,
    destination: Path,
    *,
    source_program: str | None = None,
) -> tuple[dict, tuple[InitialPeakRecord, ...]]:
    """Normalize an automatic initial model for ``ledger_v1`` without promoting Q peaks.

    * Preserves every typed atom row (stripping SHELXT/SHELXS trailing 8th
      peak-height tokens while retaining Uiso and recording those heights).
    * Captures every Q peak (before or after HKLF/END) into ``InitialPeakRecord``
      objects so they seed the persistent ``QPeakLedger`` rather than becoming
      unverified ``D001..Dnnn`` placeholder atoms.
    * Refuses an initial model with zero typed atoms rather than guessing atom
      identities from an untyped peak list.
    """
    parsed = read_res(source)
    hklf_line = next(
        (line.first_line_no for line in logical_lines(source) if line.instruction == "HKLF"),
        None,
    )
    if not parsed.header.cell or hklf_line is None:
        raise ReconstructionBlocked("automatic_seed_cell_and_hklf_required")
    if not parsed.atoms:
        raise ReconstructionBlocked("ledger_v1_initial_seed_has_no_typed_atoms")

    atom_ids = {atom.label for atom in parsed.atoms}
    density_rows: dict[str, dict[str, float]] = {}
    if source_program in {"shelxt", "shelxs"}:
        for line in logical_lines(source):
            if line.tokens and line.tokens[0] in atom_ids and len(line.tokens) == 8:
                try:
                    height = float(line.tokens[7])
                    u_val = float(line.tokens[6])
                except ValueError as exc:
                    raise ReconstructionBlocked("invalid_shelxt_typed_peak_height") from exc
                if not math.isfinite(height) or not math.isfinite(u_val):
                    raise ReconstructionBlocked("nonfinite_shelxt_typed_peak_height")
                density_rows[line.tokens[0]] = {"height": height, "u_iso": u_val}

    captured: list[InitialPeakRecord] = []
    program_label = source_program or "unknown"
    for peak in parsed.q_peaks:
        if (
            all(math.isfinite(v) for v in (peak.x, peak.y, peak.z, peak.height))
            and all(-5.0 < v < 5.0 for v in (peak.x, peak.y, peak.z))
            and peak.height > 0.0
        ):
            captured.append(
                InitialPeakRecord(
                    label=peak.label,
                    fractional=(peak.x, peak.y, peak.z),
                    height=peak.height,
                    source_program=program_label,
                )
            )

    if not parsed.q_peaks and not density_rows:
        shutil.copyfile(source, destination)
    else:
        output: list[str] = []
        for line in logical_lines(source):
            if line.instruction == "END":
                break
            if line.tokens and _Q_LABEL.fullmatch(line.tokens[0]):
                continue
            if line.tokens and line.tokens[0] in density_rows:
                output.append(" ".join(line.tokens[:7]))
            elif line.instruction == "HKLF":
                output.extend(line.raw_lines)
                break
            else:
                output.extend(line.raw_lines)
        destination.write_text("\n".join(output) + "\nEND\n", encoding="utf-8")

    checked_res(destination)
    report = {
        "growth_engine": "ledger_v1",
        "source_program": program_label,
        "source_sha256": parsed.sha256,
        "output_sha256": sha256_file(destination),
        "retained_typed_atom_count": len(parsed.atoms),
        "promoted_peaks": [],
        "initial_q_peaks_captured_for_ledger": [row.to_dict() for row in captured],
        "initial_q_peaks_skipped_nonpositive_or_invalid": len(parsed.q_peaks) - len(captured),
        "wholesale_q_promotion_disabled": True,
        "placeholder_is_an_element_assignment": False,
        "shelxt_typed_peak_heights": density_rows,
        "normalization": "retain_typed_atoms_and_route_initial_q_peaks_to_ledger",
    }
    return report, tuple(captured)
