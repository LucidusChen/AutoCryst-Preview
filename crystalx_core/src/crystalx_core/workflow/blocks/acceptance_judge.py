"""Block 6: Round acceptance and numerical stopping evaluation.

Compares every round (including round 1 against the baseline fit under
``ledger_v1``) on consistent fit/displacement checks and records persistent
Q-peak ledger summaries honestly without claiming scientific validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from crystalx_core.domain.chirality import AbsoluteStructureVerdict
from crystalx_core.io.shelx_res import ResFile
from crystalx_core.refinement.cycle import METALS, FileRefinementResult, displacement_value, important_movement
from crystalx_core.workflow.blocks.density_map import GhostPairDiagnostic, GhostRatioMeasurement
from crystalx_core.workflow.blocks.q_ledger import QPeakLedger

__all__ = [
    "StepVerdict",
    "HandResolutionCheck",
    "StopEvaluation",
    "ChecklistItem",
    "CompletionChecklist",
    "judge_round",
    "evaluate_hand_resolution",
    "evaluate_stop",
    "evaluate_completion_checklist",
]


@dataclass(frozen=True)
class StepVerdict:
    """Decision for one refinement round."""

    reject: bool
    reject_r1: bool
    reject_displacement: bool
    decision_label: str
    rollback_reason: str
    reject_cumulative_r1: bool = False


@dataclass(frozen=True)
class HandResolutionCheck:
    """Round-level evaluation of whether pseudo-symmetric mirror-image ghosts are decaying."""

    applicable: bool
    round_number: int
    ghost_ratio: float | None = None
    mirror_pair_fraction: float | None = None
    control_mirror_pair_fraction: float | None = None
    excess_mirror_pair_fraction: float | None = None
    resolved: bool | None = None
    should_stop_unresolved: bool = False
    stop_code: str | None = None
    absolute_structure: AbsoluteStructureVerdict | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.absolute_structure is not None:
            data["absolute_structure"] = self.absolute_structure.to_dict()
        return data


@dataclass(frozen=True)
class StopEvaluation:
    """Per-round numerical stability and ledger completeness status."""

    delta_r1: float | None
    monitored_site_ids: tuple[str, ...]
    movement_angstrom: float | None
    same_important_elements: bool
    quiet_rounds: int
    stable_transition: bool
    ledger_summary: dict
    hand_resolution: HandResolutionCheck | None = None
    absolute_structure: AbsoluteStructureVerdict | None = None


def judge_round(
    *,
    base_result: FileRefinementResult | None,
    trial_result: FileRefinementResult,
    over_limit_site_ids: tuple[str, ...],
    max_r1_regression: float,
    best_r1: float | None = None,
    is_growth_round: bool = False,
) -> StepVerdict:
    """Decide whether a refined round is retained pending controller commit."""
    reject_step_r1 = base_result is not None and trial_result.r1 > base_result.r1 + max_r1_regression
    reject_cumulative_r1 = (
        is_growth_round
        and best_r1 is not None
        and trial_result.r1 > best_r1 + max_r1_regression
    )
    reject_r1 = reject_step_r1 or reject_cumulative_r1
    reject_displacement = bool(over_limit_site_ids)
    reject = reject_r1 or reject_displacement
    if reject_displacement:
        label = "REJECT_REFINEMENT_DISPLACEMENT"
        reason = "net refinement displacement exceeded the configured experimental limit"
    elif reject_cumulative_r1 and not reject_step_r1:
        label = "REJECT_R_REGRESSION"
        reason = "growth round R1 exceeded best_r1 + max_r1_regression"
    elif reject_r1:
        label = "REJECT_R_REGRESSION"
        reason = "R1 regressed beyond the configured development limit"
    else:
        label = "RETAIN_UNVALIDATED_PENDING_CONTROLLER"
        reason = ""
    return StepVerdict(
        reject=reject,
        reject_r1=reject_r1,
        reject_displacement=reject_displacement,
        decision_label=label,
        rollback_reason=reason,
        reject_cumulative_r1=reject_cumulative_r1,
    )


def evaluate_hand_resolution(
    *,
    round_number: int,
    diagnostics: tuple[GhostPairDiagnostic, ...],
    ghost_ratio: GhostRatioMeasurement | None,
    prior_ghost_ratios: tuple[float, ...] = (),
    flack_verdict: AbsoluteStructureVerdict | None = None,
    min_rounds_before_stop: int = 4,
    unresolved_ghost_ratio_floor: float = 0.50,
    excess_mirror_pair_floor: float = 0.20,
) -> HandResolutionCheck:
    """Assess whether pseudo-symmetric ghost images have decayed cleanly."""
    if not diagnostics and ghost_ratio is None:
        return HandResolutionCheck(
            applicable=False,
            round_number=round_number,
            resolved=None,
            should_stop_unresolved=False,
            stop_code=None,
            absolute_structure=flack_verdict,
        )

    # Pick the worst-case (highest excess) diagnostic with sufficient non-anchor sites.
    worst_diag: GhostPairDiagnostic | None = None
    for d in diagnostics:
        if worst_diag is None or (d.excess_over_control or -1.0) > (worst_diag.excess_over_control or -1.0):
            worst_diag = d

    mpf = worst_diag.mirror_pair_fraction if worst_diag is not None else None
    cmpf = worst_diag.control_mirror_pair_fraction if worst_diag is not None else None
    excess = worst_diag.excess_over_control if worst_diag is not None else None
    sites_tested = worst_diag.sites_tested if worst_diag is not None else 0

    ratio = None
    if ghost_ratio is not None:
        ratio = (
            ghost_ratio.exact_map_ghost_ratio
            if ghost_ratio.exact_map_ghost_ratio is not None
            else ghost_ratio.q_peak_ghost_presence_fraction
        )

    ratio_clean = ratio is None or ratio < 0.30
    mirror_clean = sites_tested < 4 or excess is None or excess <= 0.10
    resolved: bool | None = None
    if ratio is not None or sites_tested >= 4:
        resolved = ratio_clean and mirror_clean

    decaying = bool(
        ratio is not None
        and len(prior_ghost_ratios) >= 1
        and ratio < min(prior_ghost_ratios[-2:]) - 0.10
    )
    high_ratio = ratio is not None and ratio >= unresolved_ghost_ratio_floor
    high_excess = sites_tested >= 4 and excess is not None and excess >= excess_mirror_pair_floor
    should_stop = (
        round_number >= min_rounds_before_stop
        and (high_ratio or high_excess)
        and not decaying
    )
    return HandResolutionCheck(
        applicable=True,
        round_number=round_number,
        ghost_ratio=ratio,
        mirror_pair_fraction=mpf,
        control_mirror_pair_fraction=cmpf,
        excess_mirror_pair_fraction=excess,
        resolved=resolved,
        should_stop_unresolved=should_stop,
        stop_code="hand_not_resolved" if should_stop else None,
        absolute_structure=flack_verdict,
    )


def evaluate_stop(
    *,
    current_model: ResFile,
    returned_model: ResFile,
    base_result: FileRefinementResult | None,
    trial_result: FileRefinementResult,
    important_site_ids: tuple[str, ...],
    locked_sites: tuple[str, ...],
    added_count: int,
    demoted_count: int,
    element_change_count: int,
    prior_quiet_rounds: int,
    stopping_policy: str,
    r1_tolerance: float,
    coordinate_tolerance_angstrom: float,
    require_no_element_changes: bool,
    ledger: QPeakLedger,
    hand_resolution: HandResolutionCheck | None = None,
    absolute_structure: AbsoluteStructureVerdict | None = None,
) -> StopEvaluation:
    """Evaluate numerical stability transition alongside Q-peak ledger and hand-resolution status."""
    delta_r = abs(trial_result.r1 - base_result.r1) if base_result is not None else None
    common = {a.label for a in current_model.atoms} & {a.label for a in returned_model.atoms}
    monitored = tuple(key for key in important_site_ids if key in common)
    if stopping_policy == "movable_and_growth":
        monitored = tuple(key for key in monitored if key not in locked_sites)
        if not monitored:
            monitored = tuple(
                a.label
                for a in returned_model.atoms
                if a.label in common
                and a.label not in locked_sites
                and returned_model.element_of(a) != "H"
            )
    movement = (
        important_movement(current_model, returned_model, monitored)
        if base_result is not None and monitored
        else None
    )
    before_elements = {a.label: current_model.element_of(a) for a in current_model.atoms}
    after_elements = {a.label: returned_model.element_of(a) for a in returned_model.atoms}
    same_elements = all(before_elements[key] == after_elements[key] for key in monitored)
    quiet = prior_quiet_rounds + 1 if added_count == 0 and demoted_count == 0 else 0
    stable = (
        delta_r is not None
        and delta_r <= r1_tolerance
        and movement is not None
        and movement <= coordinate_tolerance_angstrom
        and same_elements
    )
    if stopping_policy == "movable_and_growth":
        stable = stable and quiet >= 2 and demoted_count == 0
    if require_no_element_changes:
        stable = stable and element_change_count == 0
    if hand_resolution is not None and hand_resolution.resolved is False:
        stable = False
    return StopEvaluation(
        delta_r1=delta_r,
        monitored_site_ids=monitored,
        movement_angstrom=movement,
        same_important_elements=same_elements,
        quiet_rounds=quiet,
        stable_transition=stable,
        ledger_summary=ledger.summary_counts(),
        hand_resolution=hand_resolution,
        absolute_structure=absolute_structure,
    )


@dataclass(frozen=True)
class ChecklistItem:
    """One answer-free crystallographic completeness or convergence diagnostic."""

    code: str
    status: str  # "pass" | "warning" | "fail" | "not_applicable"
    value: object
    threshold: str
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CompletionChecklist:
    """Answer-free pre-finishing / pre-checkCIF readiness report (never certifies scientific truth)."""

    ready_for_finishing: bool
    ready_for_checkcif: bool
    items: tuple[ChecklistItem, ...]
    blocking_codes: tuple[str, ...]
    warning_codes: tuple[str, ...]
    scientifically_validated: bool = False

    def to_dict(self) -> dict:
        return {
            "ready_for_finishing": self.ready_for_finishing,
            "ready_for_checkcif": self.ready_for_checkcif,
            "items": [item.to_dict() for item in self.items],
            "blocking_codes": list(self.blocking_codes),
            "warning_codes": list(self.warning_codes),
            "scientifically_validated": False,
        }


def evaluate_completion_checklist(
    model: ResFile,
    *,
    r1: float | None,
    wr2: float | None = None,
    goof: float | None = None,
    max_shift_su: float | None = None,
    n_reflections: int | None = None,
    n_parameters: int | None = None,
    ledger_summary: dict | None = None,
    hand_resolution: HandResolutionCheck | None = None,
    absolute_structure: AbsoluteStructureVerdict | None = None,
) -> CompletionChecklist:
    """Assess answer-free model completeness and numerical health for finishing / checkCIF."""
    items: list[ChecklistItem] = []
    has_metal = any(model.element_of(a) in METALS for a in model.atoms)
    is_centrosymmetric = bool(model.header.latt is not None and model.header.latt > 0)

    # 1. R1 fit indicator
    if r1 is None:
        items.append(ChecklistItem("r1", "fail", None, "<= 0.08 (warn <= 0.12)", "R1 missing"))
    elif r1 <= 0.08:
        items.append(ChecklistItem("r1", "pass", round(r1, 5), "<= 0.08", "R1 within normal isotropic/anisotropic range"))
    elif r1 <= 0.12:
        items.append(ChecklistItem("r1", "warning", round(r1, 5), "<= 0.08 (warn <= 0.12)", "R1 elevated; check missing solvent/disorder/H"))
    else:
        items.append(ChecklistItem("r1", "fail", round(r1, 5), "<= 0.12", "R1 too high for finished heavy-atom model"))

    # 2. wR2 indicator
    if wr2 is not None:
        status = "pass" if wr2 <= 0.22 else "warning" if wr2 <= 0.30 else "fail"
        items.append(ChecklistItem("wr2", status, round(wr2, 5), "<= 0.22 (warn <= 0.30)", "weighted R2(F^2)"))
    else:
        items.append(ChecklistItem("wr2", "not_applicable", None, "<= 0.22", "wR2 not reported"))

    # 3. GooF
    if goof is not None:
        status = "pass" if 0.80 <= goof <= 1.30 else "warning"
        items.append(ChecklistItem("goof", status, round(goof, 4), "[0.80, 1.30]", "goodness of fit on F^2"))
    else:
        items.append(ChecklistItem("goof", "not_applicable", None, "[0.80, 1.30]", "GooF not reported"))

    # 4. Convergence (max shift/su)
    if max_shift_su is not None:
        status = "pass" if max_shift_su <= 0.05 else "warning" if max_shift_su <= 0.50 else "fail"
        items.append(ChecklistItem("max_shift_su", status, round(max_shift_su, 4), "<= 0.05", "maximum parameter shift/su"))
    else:
        items.append(ChecklistItem("max_shift_su", "not_applicable", None, "<= 0.05", "shift/su not reported"))

    # 5. Atomic displacement health (no negative/non-positive U, no blown-up U >= 0.25)
    u_vals = {a.label: displacement_value(model, a) for a in model.atoms if model.element_of(a) != "H"}
    neg_u = sorted(k for k, v in u_vals.items() if v is not None and v <= 0.0)
    high_u = sorted(k for k, v in u_vals.items() if v is not None and v >= 0.25)
    items.append(
        ChecklistItem(
            "nonpositive_u",
            "pass" if not neg_u else "fail",
            neg_u,
            "0 sites with U <= 0",
            "all non-H sites positive definite" if not neg_u else f"non-positive U on {len(neg_u)} site(s)",
        )
    )
    items.append(
        ChecklistItem(
            "high_u",
            "pass" if not high_u else "warning",
            high_u,
            "0 sites with U >= 0.25",
            "all non-H sites have bounded U" if not high_u else f"elevated U >= 0.25 on {len(high_u)} site(s) (check disorder/occupancy)",
        )
    )

    # 6. Residual electron density peak height
    max_q = max((p.height for p in model.q_peaks), default=0.0)
    q_limit = 2.5 if has_metal else 1.5
    q_status = "pass" if max_q <= q_limit else "warning" if max_q <= q_limit * 1.6 else "fail"
    items.append(
        ChecklistItem(
            "residual_peak_max",
            q_status,
            round(max_q, 3),
            f"<= {q_limit:.1f} e/A^3",
            "maximum listed difference-map peak",
        )
    )

    # 7. Persistent unexplained Q peaks in ledger
    if ledger_summary is not None:
        pers = int(ledger_summary.get("persistent_unexplained_q_count", 0) or 0)
        items.append(
            ChecklistItem(
                "persistent_unexplained_q",
                "pass" if pers == 0 else "warning",
                pers,
                "0 persistent unexplained Q peaks",
                "Q-peak ledger clean" if pers == 0 else f"{pers} persistent unexplained Q peak(s) remain",
            )
        )
    else:
        items.append(ChecklistItem("persistent_unexplained_q", "not_applicable", None, "0", "no ledger provided"))

    # 8. Data-to-parameter ratio
    if n_reflections is not None and n_parameters is not None and n_parameters > 0:
        ratio = n_reflections / n_parameters
        min_ratio = 10.0 if is_centrosymmetric else 8.0
        status = "pass" if ratio >= min_ratio else "warning" if ratio >= 6.0 else "fail"
        items.append(ChecklistItem("data_parameter_ratio", status, round(ratio, 2), f">= {min_ratio:.1f}", "reflections per refined parameter"))
    else:
        items.append(ChecklistItem("data_parameter_ratio", "not_applicable", None, ">= 8.0", "data/parameter counts unavailable"))

    # 9. Pseudo-symmetry hand resolution
    if hand_resolution is not None and hand_resolution.applicable:
        h_status = "pass" if hand_resolution.resolved is True else "fail" if hand_resolution.should_stop_unresolved else "warning"
        items.append(
            ChecklistItem(
                "hand_resolution",
                h_status,
                hand_resolution.ghost_ratio,
                "ghost_ratio < 0.30 and excess <= 0.10",
                "pseudo-symmetric ghost density resolved" if h_status == "pass" else "mirror/inversion ghosts not fully resolved",
            )
        )
    else:
        items.append(ChecklistItem("hand_resolution", "not_applicable", None, "n/a", "no anchor pseudo-symmetry"))

    # 10. Absolute structure (non-centrosymmetric only)
    if not is_centrosymmetric and absolute_structure is not None:
        if absolute_structure.status in ("keep_hand", "confirmed"):
            abs_status = "pass"
        elif absolute_structure.status in ("invert_hand", "inverted"):
            abs_status = "fail"
        else:
            abs_status = "warning"
        warn_txt = f" ({'; '.join(absolute_structure.warnings)})" if absolute_structure.warnings else ""
        detail = f"status={absolute_structure.status}, flack_x={absolute_structure.flack_x}, su={absolute_structure.flack_su}{warn_txt}"
        items.append(
            ChecklistItem(
                "absolute_structure",
                abs_status,
                absolute_structure.flack_x,
                "Flack/Hooft keep_hand",
                detail,
            )
        )
    else:
        items.append(ChecklistItem("absolute_structure", "not_applicable", None, "n/a", "centrosymmetric or not evaluated"))

    blocking = tuple(item.code for item in items if item.status == "fail")
    warnings = tuple(item.code for item in items if item.status == "warning")
    # Ready for ANIS/H finishing when no hard structural blockers (negative U, unresolved hand, inverted abs struct, or R1 > 0.12).
    finishing_blockers = {"r1", "nonpositive_u", "hand_resolution", "absolute_structure"}
    ready_finishing = not any(code in finishing_blockers for code in blocking)
    ready_checkcif = len(blocking) == 0
    return CompletionChecklist(
        ready_for_finishing=ready_finishing,
        ready_for_checkcif=ready_checkcif,
        items=tuple(items),
        blocking_codes=blocking,
        warning_codes=warnings,
        scientifically_validated=False,
    )

