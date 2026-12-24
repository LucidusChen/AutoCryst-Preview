"""Block 3b: Chemistry- and geometry-guided peak interpretation with persistent ledger.

New sites enter strictly as provisional carbon placeholders (``C``) derived from
observed density peaks passing symmetry-aware distance, bond-angle, valence and
clash checks. Every chemically unexplained peak stays in ``QPeakLedger`` and is
re-examined on every subsequent cycle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from crystalx_core.io.shelx_res import ResFile
from crystalx_core.refinement.cycle import METALS, cell_values, displacement_value
from crystalx_core.workflow.blocks.density_map import (
    ClassifiedPeak,
    DensityMapSummary,
    SymContact,
    sym_periodic_distance,
)
from crystalx_core.workflow.blocks.q_ledger import (
    DEMOTED_BACK_TO_Q,
    DISORDER_PART_CANDIDATE,
    EXPLAINED_BY_ATOM,
    GHOST_SUPPRESSED,
    RIPPLE_SUSPECT,
    QPeakLedger,
)

__all__ = [
    "GrowthPolicy",
    "ProvisionalSiteProposal",
    "DemotionProposal",
    "GrowthProposal",
    "max_non_h_valence",
    "interpret_peaks",
]

_MAX_NON_H_VALENCE: dict[str, int] = {
    "H": 1,
    "B": 4,
    "C": 4,
    "N": 4,
    "O": 3,
    "F": 2,
    "Si": 6,
    "P": 6,
    "S": 6,
    "Cl": 3,
    "As": 6,
    "Se": 6,
    "Br": 3,
    "Te": 6,
    "I": 3,
}


def max_non_h_valence(element: str) -> int:
    """Conservative upper coordination/valence count for growth eligibility."""
    canonical = element.strip().capitalize()
    if canonical in METALS:
        return 12
    return _MAX_NON_H_VALENCE.get(canonical, 6)


@dataclass(frozen=True)
class GrowthPolicy:
    """Geometry and ledger-demotion bounds for Block 3."""

    max_new_peaks_per_round: int = 12
    minimum_peak_height: float = 0.50
    heavy_atom_peak_floor: float = 0.90
    relative_peak_height_fraction: float = 0.15
    clash_distance_angstrom: float = 1.10
    first_shell_min_angle_deg: float = 65.0
    light_angle_min_deg: float = 90.0
    light_angle_max_deg: float = 155.0
    metal_parent_light_angle_min_deg: float = 65.0
    allow_linear_sp_angle: bool = True
    linear_sp_angle_min_deg: float = 160.0
    ledger_match_radius_angstrom: float = 0.45
    demote_high_u_threshold: float = 0.30
    demote_confirmations: int = 2
    demotion_cooldown_rounds: int = 3
    demotion_reentry_height_factor: float = 1.5
    max_provisional_demotions_per_round: int = 4
    ghost_pair_tol_angstrom: float = 0.50
    ghost_self_exclusion_angstrom: float = 0.80
    ghost_suppression_enabled: bool = True

    def __post_init__(self) -> None:
        if type(self.max_new_peaks_per_round) is not int or not 0 <= self.max_new_peaks_per_round <= 200:
            raise ValueError("max_new_peaks_per_round must be in [0, 200]")
        for name in (
            "minimum_peak_height",
            "heavy_atom_peak_floor",
            "clash_distance_angstrom",
            "first_shell_min_angle_deg",
            "light_angle_min_deg",
            "light_angle_max_deg",
            "metal_parent_light_angle_min_deg",
            "linear_sp_angle_min_deg",
            "ledger_match_radius_angstrom",
            "demote_high_u_threshold",
            "ghost_pair_tol_angstrom",
            "ghost_self_exclusion_angstrom",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(self.relative_peak_height_fraction, bool)
            or not math.isfinite(self.relative_peak_height_fraction)
            or not 0.0 < self.relative_peak_height_fraction <= 1.0
        ):
            raise ValueError("relative_peak_height_fraction must be in (0, 1]")
        if type(self.demote_confirmations) is not int or self.demote_confirmations < 1:
            raise ValueError("demote_confirmations must be a positive integer")
        if type(self.demotion_cooldown_rounds) is not int or self.demotion_cooldown_rounds < 0:
            raise ValueError("demotion_cooldown_rounds must be nonnegative")
        if (
            isinstance(self.demotion_reentry_height_factor, bool)
            or not math.isfinite(self.demotion_reentry_height_factor)
            or self.demotion_reentry_height_factor < 1.0
        ):
            raise ValueError("demotion_reentry_height_factor must be finite and >= 1.0")
        if type(self.ghost_suppression_enabled) is not bool:
            raise ValueError("ghost_suppression_enabled must be a bool")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ProvisionalSiteProposal:
    """One geometry-validated peak proposed as a provisional carbon site."""

    site_id: str
    ledger_id: str
    raw_peak_label: str
    fractional: tuple[float, float, float]
    height: float
    placeholder_element: str
    shell_kind: str  # first_shell | light_shell
    parent_site_ids: tuple[str, ...]
    parent_distances_angstrom: tuple[float, ...]
    checked_angles_deg: tuple[float, ...]

    def to_dict(self) -> dict:
        return {
            "site_id": self.site_id,
            "ledger_id": self.ledger_id,
            "raw_peak_label": self.raw_peak_label,
            "fractional": [round(v, 6) for v in self.fractional],
            "height": self.height,
            "placeholder_element": self.placeholder_element,
            "shell_kind": self.shell_kind,
            "parent_site_ids": list(self.parent_site_ids),
            "parent_distances_angstrom": [round(d, 4) for d in self.parent_distances_angstrom],
            "checked_angles_deg": [round(a, 2) for a in self.checked_angles_deg],
        }


@dataclass(frozen=True)
class DemotionProposal:
    """One unsupported provisional site demoted back to ``QPeakLedger``."""

    site_id: str
    fractional: tuple[float, float, float]
    reasons: tuple[str, ...]
    u_iso: float | None

    def to_dict(self) -> dict:
        return {
            "site_id": self.site_id,
            "fractional": [round(v, 6) for v in self.fractional],
            "reasons": list(self.reasons),
            "u_iso": self.u_iso,
        }


@dataclass(frozen=True)
class GrowthProposal:
    """Block 3 output: provisional site additions, demotions, and per-peak audit."""

    add_sites: tuple[ProvisionalSiteProposal, ...]
    demote_sites: tuple[DemotionProposal, ...]
    decisions: tuple[dict, ...]
    strongest_eligible_height: float
    effective_height_threshold: float
    policy: GrowthPolicy
    ghost_pairs_resolved: tuple[dict, ...] = ()
    hand_choice_status: str = "not_applicable"

    @property
    def selected_peak_ids(self) -> tuple[str, ...]:
        return tuple(item.raw_peak_label for item in self.add_sites)

    @property
    def demoted_site_ids(self) -> tuple[str, ...]:
        return tuple(item.site_id for item in self.demote_sites)

    def to_record(self, *, ledger_summary: dict) -> dict:
        return {
            "enabled": True,
            "mode": "ledger_v1_geometry_growth",
            "policy": self.policy.to_dict(),
            "strongest_eligible_peak_height": self.strongest_eligible_height,
            "effective_height_threshold": self.effective_height_threshold,
            "selected_peak_ids": list(self.selected_peak_ids),
            "add_sites": [item.to_dict() for item in self.add_sites],
            "demote_sites": [item.to_dict() for item in self.demote_sites],
            "decisions": list(self.decisions),
            "ghost_pairs_resolved": list(self.ghost_pairs_resolved),
            "hand_choice_status": self.hand_choice_status,
            "q_ledger_summary": ledger_summary,
            "density_scope": "observed_Q_list_with_persistent_ledger_and_symmetry_geometry",
        }


def _angle_deg(v1: tuple[float, float, float], v2: tuple[float, float, float]) -> float:
    n1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
    n2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    cos_val = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def _check_contact_geometry(
    contact: SymContact,
    existing_vectors: list[tuple[tuple[float, float, float], bool]],
    policy: GrowthPolicy,
) -> tuple[bool, str, tuple[float, ...]]:
    """Validate parent valence and bond angles for ``contact``."""
    limit = max_non_h_valence(contact.element)
    if len(existing_vectors) >= limit:
        return False, "parent_valence_cap", ()
    if not existing_vectors:
        return True, "ok_first_neighbor", ()

    angles: list[float] = []
    if contact.is_metal:
        for vec, _nbr_is_metal in existing_vectors:
            ang = _angle_deg(contact.local_vector_cart, vec)
            angles.append(ang)
            if ang < policy.first_shell_min_angle_deg:
                return False, "metal_coordination_angle_too_acute", tuple(angles)
        return True, "ok_metal_coordination", tuple(angles)

    # Light-atom parent: distinguish non-metal neighbors from metal neighbors
    # (metal neighbors allow pi/eta2 coordination angles down to ~65 deg and linear donors).
    for vec, nbr_is_metal in existing_vectors:
        ang = _angle_deg(contact.local_vector_cart, vec)
        angles.append(ang)
        if nbr_is_metal:
            if ang < policy.metal_parent_light_angle_min_deg:
                return False, "light_parent_metal_angle_too_acute", tuple(angles)
            continue
        in_standard = policy.light_angle_min_deg <= ang <= policy.light_angle_max_deg
        in_linear_sp = (
            policy.allow_linear_sp_angle
            and len(existing_vectors) == 1
            and contact.element in {"C", "N"}
            and ang >= policy.linear_sp_angle_min_deg
        )
        if not (in_standard or in_linear_sp):
            return False, "bond_angle_outside_chemical_window", tuple(angles)
    return True, "ok_light_bond_angle", tuple(angles)


def _next_site_label(used_casefold: set[str]) -> str:
    index = 1
    while f"X{index:03d}".casefold() in used_casefold:
        index += 1
    if index > 999:
        raise ValueError("generated_site_label_budget_exceeded")
    label = f"X{index:03d}"
    used_casefold.add(label.casefold())
    return label


def _symmetry_ops(model: ResFile):
    import gemmi
    from crystalx_core.refinement.adaptive import _symmetry_fractional

    return _symmetry_fractional(model, gemmi)


def interpret_peaks(
    model: ResFile,
    density: DensityMapSummary,
    ledger: QPeakLedger,
    *,
    round_number: int,
    policy: GrowthPolicy | None = None,
    locked_sites: tuple[str, ...] = (),
    baseline_site_ids: tuple[str, ...] = (),
    provisional_site_ids: tuple[str, ...] = (),
    reserved_site_ids: tuple[str, ...] = (),
    demote_streaks: dict[str, int] | None = None,
    demote_enabled: bool = True,
    max_new_peaks: int | None = None,
    pseudo_ops: tuple = (),
    prior=None,
    hand_state: dict | None = None,
    anomalous_pair_selector=None,
) -> tuple[GrowthProposal, QPeakLedger, dict[str, int]]:
    """Update ``QPeakLedger`` and propose geometry-checked provisional additions/demotions."""
    policy = policy or GrowthPolicy()
    peak_budget = policy.max_new_peaks_per_round if max_new_peaks is None else max_new_peaks
    cell = cell_values(model.header.cell)
    operations = _symmetry_ops(model)

    next_ledger, raw_to_ledger = ledger.update_from_density(
        density,
        model=model,
        round_number=round_number,
        cell=cell,
        operations=operations,
        match_radius=policy.ledger_match_radius_angstrom,
        demotion_cooldown_rounds=policy.demotion_cooldown_rounds,
        demotion_reentry_height_factor=policy.demotion_reentry_height_factor,
    )

    # 1. Evaluate every added (non-baseline, non-locked) site for reversible demotion back to QPeakLedger.
    # Demotion eligibility never expires after a site graduates for element typing.
    _ = provisional_site_ids  # Retained in signature for callers; graduation no longer disarms demotion.
    protected = set(locked_sites) | set(baseline_site_ids)
    prev_streaks = dict(demote_streaks or {})
    next_streaks: dict[str, int] = {}
    demote_candidates: list[DemotionProposal] = []

    for atom in model.atoms:
        key = atom.label
        if key in protected or model.element_of(atom) == "H":
            continue
        u_val = displacement_value(model, atom)
        neighbors = density.atom_bond_vectors.get(key, ())
        reasons: list[str] = []
        # A bonded provisional C site with collapsed U <= 0 is typically an under-assigned heavier
        # atom (N/O/P/S/Cl/Br/I/metal) waiting for Block 4 retyping, NOT noise. Only flag
        # nonpositive_u for demotion when the site is isolated (0 bonds) or already non-C.
        if u_val is not None and u_val <= 0.0:
            if len(neighbors) == 0 or model.element_of(atom) != "C":
                reasons.append("nonpositive_u")
        elif u_val is not None and u_val >= policy.demote_high_u_threshold:
            reasons.append("high_u")
        if len(neighbors) == 0:
            reasons.append("isolated_added_site")
        if reasons:
            streak = prev_streaks.get(key, 0) + 1
            next_streaks[key] = streak
            if demote_enabled and streak >= policy.demote_confirmations:
                demote_candidates.append(
                    DemotionProposal(
                        site_id=key,
                        fractional=(atom.x, atom.y, atom.z),
                        reasons=tuple(reasons),
                        u_iso=u_val,
                    )
                )
        else:
            next_streaks[key] = 0

    demote_candidates.sort(key=lambda item: (-len(item.reasons), -(item.u_iso or 0.0), item.site_id))
    # Never leave the model empty.
    max_demote = min(policy.max_provisional_demotions_per_round, max(0, len(model.atoms) - 1))
    demotions = tuple(demote_candidates[:max_demote])
    demoted_ids = {item.site_id for item in demotions}
    for item in demotions:
        next_ledger = next_ledger.mark_demoted(
            item.site_id,
            item.fractional,
            round_number,
            "+".join(item.reasons),
        )
        # Release any ghost peak that had been suppressed because of this now-demoted site.
        next_ledger = next_ledger.release_ghost_suppression(item.site_id, round_number)
        next_streaks.pop(item.site_id, None)

    # 2. Compute relative height reference strictly over eligible bond-shell candidates,
    # explicitly excluding metal ripples and on-atom residuals (never global max_peak_e_a3),
    # capping reference height at 6.0 e/A^3 so a single strong missing heavy peak does not
    # lock out genuine 1.0-1.5 e/A^3 light-atom ligand peaks.
    eligible_categories = {"first_shell_candidate", "light_shell_candidate"}
    excluded_reference_categories = {"metal_ripple", "on_atom_residual"}
    strongest = max(
        (
            peak.height
            for peak in density.features
            if peak.category in eligible_categories
            and peak.category not in excluded_reference_categories
            and math.isfinite(peak.height)
            and peak.height > 0
        ),
        default=0.0,
    )
    non_floor_threshold = max(policy.minimum_peak_height, min(strongest, 6.0) * policy.relative_peak_height_fraction)
    threshold = max(non_floor_threshold, policy.heavy_atom_peak_floor)

    # Track active neighbor vectors per parent (excluding demoted sites, updated as peaks are selected).
    parent_vectors: dict[str, list[tuple[tuple[float, float, float], bool]]] = {
        atom.label: [
            (bv.vector_cart, bv.neighbor_element in METALS)
            for bv in density.atom_bond_vectors.get(atom.label, ())
            if bv.neighbor_site_id not in demoted_ids and bv.neighbor_element != "H"
        ]
        for atom in model.atoms
        if atom.label not in demoted_ids
    }

    used_labels = {atom.label.casefold() for atom in model.atoms} | {
        key.casefold() for key in reserved_site_ids
    }

    # Build coset-unique pseudo-symmetry operators for ghost-pair mutual exclusion.
    ghost_active = bool(pseudo_ops and policy.ghost_suppression_enabled)
    coset_ops = ()
    if ghost_active:
        rank = {"mirror": 0, "inversion": 1, "glide": 2, "rotoinversion": 3}
        by_coset = {}
        for op in pseudo_ops:
            prev = by_coset.get(op.coset_id)
            if prev is None or (rank.get(op.kind, 9), op.max_deviation_angstrom) < (
                rank.get(prev.kind, 9),
                prev.max_deviation_angstrom,
            ):
                by_coset[op.coset_id] = op
        coset_ops = tuple(by_coset[k] for k in sorted(by_coset))

    # Order peaks: when ghost suppression is active, prefer peaks connected to already-accepted
    # non-metal (non-anchor) atoms over metal-only first-shell peaks so an already-chosen hand grows
    # consistently before any mirror-partner pair tie-break!
    ordered_features = list(density.features)
    if ghost_active:
        def _ghost_priority(peak: ClassifiedPeak):
            has_non_metal = any(not c.is_metal and c.site_id not in demoted_ids for c in peak.contacts)
            return (0 if has_non_metal else 1, -peak.height, peak.raw_label)

        ordered_features.sort(key=_ghost_priority)

    ledger_by_id = next_ledger.by_id()
    feature_by_label = {f.raw_label: f for f in ordered_features}
    suppressed_this_round: dict[str, str] = {}  # raw_label -> winning site_id
    ghost_pairs_resolved: list[dict] = []
    hand_choice_status = "not_applicable" if not ghost_active else (
        str((hand_state or {}).get("hand_choice_status", "ghost_exclusion_active"))
    )

    add_sites: list[ProvisionalSiteProposal] = []
    selected_fracs: list[tuple[float, float, float]] = []
    decisions: list[dict] = []

    for peak in ordered_features:
        ledger_id = raw_to_ledger[peak.raw_label]
        entry = ledger_by_id[ledger_id]
        row = {
            "peak_id": peak.raw_label,
            "ledger_id": ledger_id,
            "height": peak.height,
            "category": peak.category,
            "ledger_status_before": entry.status,
            "persistence_rounds": entry.total_rounds,
            "nearest_atom_id": peak.nearest_atom_id,
            "nearest_atom_distance_angstrom": peak.nearest_atom_distance_angstrom,
            "decision": "keep_in_ledger",
            "reason": "",
        }

        if peak.category == "on_atom_residual":
            row["reason"] = "on_atom_residual_evidence"
        elif peak.category == "metal_ripple":
            row["reason"] = "metal_ripple_exclusion"
        elif peak.category == "too_close_split_candidate":
            row["reason"] = "too_close_disorder_split_candidate"
        elif peak.category == "void_peak":
            row["reason"] = "no_bond_distance_contact_kept_as_q"
        elif entry.status == GHOST_SUPPRESSED:
            row["reason"] = "ghost_suppressed"
        elif ghost_active and peak.raw_label in suppressed_this_round:
            partner_site = suppressed_this_round[peak.raw_label]
            next_ledger = next_ledger.mark_ghost_suppressed(
                ledger_id,
                partner_id=partner_site,
                round_number=round_number,
                reason="ghost_pair_mutual_exclusion",
            )
            ledger_by_id = next_ledger.by_id()
            row["reason"] = "ghost_suppressed_partner_selected"
            row["ghost_of_site_id"] = partner_site
        elif (
            ghost_active
            and not peak.on_pseudo_symmetry_locus
            and peak.ghost_of_atom_id is not None
            and peak.ghost_of_atom_id not in demoted_ids
        ):
            next_ledger = next_ledger.mark_ghost_suppressed(
                ledger_id,
                partner_id=peak.ghost_of_atom_id,
                round_number=round_number,
                reason="ghost_of_existing_atom",
            )
            ledger_by_id = next_ledger.by_id()
            row["reason"] = "ghost_of_existing_atom"
            row["ghost_of_site_id"] = peak.ghost_of_atom_id
        elif entry.status == DEMOTED_BACK_TO_Q:
            row["reason"] = "demotion_cooldown_kept_as_q"
        elif peak_budget == 0:
            row["reason"] = "per_round_peak_budget"
        elif not math.isfinite(peak.height) or peak.height < threshold:
            row["reason"] = (
                "heavy_atom_peak_floor"
                if math.isfinite(peak.height)
                and peak.height < policy.heavy_atom_peak_floor
                and policy.heavy_atom_peak_floor >= non_floor_threshold
                else "relative_or_absolute_height"
            )
        elif (
            peak.nearest_atom_distance_angstrom is not None
            and peak.nearest_atom_distance_angstrom < policy.clash_distance_angstrom
        ):
            row["reason"] = "too_close_to_existing_scaffold"
        else:
            # Exclude contacts to sites demoted in this same round.
            active_contacts = [c for c in peak.contacts if c.site_id not in demoted_ids]
            if not active_contacts:
                row["reason"] = "no_active_parent_contact"
            else:
                # Symmetry-periodic clash against peaks already selected in this round.
                peak_clash = any(
                    sym_periodic_distance(cell, operations, peak.fractional, other)
                    < policy.clash_distance_angstrom
                    for other in selected_fracs
                )
                # Also reject if this peak is a pseudo-symmetry ghost of any peak already selected this round.
                ghost_of_selected: str | None = None
                if ghost_active and not peak.on_pseudo_symmetry_locus:
                    for prev_prop in add_sites:
                        for op in coset_ops:
                            g_pos = op.apply(prev_prop.fractional)
                            if (
                                sym_periodic_distance(cell, operations, prev_prop.fractional, g_pos)
                                < policy.ghost_self_exclusion_angstrom
                            ):
                                continue
                            if (
                                sym_periodic_distance(cell, operations, peak.fractional, g_pos)
                                <= policy.ghost_pair_tol_angstrom
                            ):
                                ghost_of_selected = prev_prop.site_id
                                break
                        if ghost_of_selected is not None:
                            break

                if peak_clash:
                    row["reason"] = "too_close_to_selected_peak"
                elif ghost_of_selected is not None:
                    next_ledger = next_ledger.mark_ghost_suppressed(
                        ledger_id,
                        partner_id=ghost_of_selected,
                        round_number=round_number,
                        reason="ghost_pair_mutual_exclusion",
                    )
                    ledger_by_id = next_ledger.by_id()
                    row["reason"] = "ghost_suppressed_partner_selected"
                    row["ghost_of_site_id"] = ghost_of_selected
                elif len(add_sites) >= peak_budget:
                    row["reason"] = "per_round_peak_budget"
                else:
                    # Validate angles & valence across supporting parent(s).
                    valid_contacts: list[SymContact] = []
                    checked_angles: list[float] = []
                    rejection_reason = "bond_angle_outside_chemical_window"
                    for contact in active_contacts:
                        ok, reason, angles = _check_contact_geometry(
                            contact, parent_vectors.get(contact.site_id, []), policy
                        )
                        checked_angles.extend(angles)
                        if ok:
                            valid_contacts.append(contact)
                        else:
                            rejection_reason = reason
                    # Require at least one valid supporting parent AND no severe acute clash (<70 deg) at any other bonded light parent.
                    acute_conflict = any(
                        ang < 70.0
                        for contact in active_contacts
                        if not contact.is_metal
                        for vec, nbr_is_metal in parent_vectors.get(contact.site_id, [])
                        if not nbr_is_metal
                        for ang in (_angle_deg(contact.local_vector_cart, vec),)
                    )
                    if not valid_contacts:
                        row["reason"] = rejection_reason
                        next_ledger = next_ledger.record_rejection(ledger_id, round_number, row["reason"])
                    elif acute_conflict:
                        row["reason"] = "acute_angle_conflict"
                        next_ledger = next_ledger.record_rejection(ledger_id, round_number, row["reason"])
                    else:
                        # Optional anomalous tie-break if this peak has a paired ghost partner not yet evaluated.
                        chosen_peak = peak
                        chosen_ledger_id = ledger_id
                        chosen_contacts = valid_contacts
                        chosen_angles = checked_angles
                        criterion = "connectivity_to_non_anchor" if any(
                            not c.is_metal for c in valid_contacts
                        ) else "peak_height_tiebreak"

                        if ghost_active and peak.ghost_partner_labels and not peak.on_pseudo_symmetry_locus:
                            partner_lbl = next(
                                (lbl for lbl in peak.ghost_partner_labels if lbl in feature_by_label and lbl not in suppressed_this_round),
                                None,
                            )
                            if partner_lbl is not None and anomalous_pair_selector is not None:
                                partner_feat = feature_by_label[partner_lbl]
                                pref = anomalous_pair_selector(peak, partner_feat)
                                if pref == partner_lbl:
                                    # Defer to partner when it arrives in iteration.
                                    row["reason"] = "deferred_to_anomalous_preferred_partner"
                                    decisions.append(row)
                                    continue
                                if pref == peak.raw_label:
                                    criterion = "anomalous_evidence"
                            if criterion == "peak_height_tiebreak" and partner_lbl is not None:
                                hand_choice_status = "arbitrary_recorded_hand_undetermined"

                        site_id = _next_site_label(used_labels)
                        shell_kind = "first_shell" if any(c.is_metal for c in chosen_contacts) else "light_shell"
                        proposal = ProvisionalSiteProposal(
                            site_id=site_id,
                            ledger_id=chosen_ledger_id,
                            raw_peak_label=chosen_peak.raw_label,
                            fractional=chosen_peak.fractional,
                            height=chosen_peak.height,
                            placeholder_element="C",
                            shell_kind=shell_kind,
                            parent_site_ids=tuple(c.site_id for c in chosen_contacts),
                            parent_distances_angstrom=tuple(c.distance_angstrom for c in chosen_contacts),
                            checked_angles_deg=tuple(chosen_angles),
                        )
                        add_sites.append(proposal)
                        selected_fracs.append(chosen_peak.fractional)
                        for c in chosen_contacts:
                            parent_vectors.setdefault(c.site_id, []).append((c.local_vector_cart, False))
                        next_ledger = next_ledger.mark_promoted(chosen_ledger_id, site_id, round_number)
                        if ghost_active and chosen_peak.ghost_partner_labels and not chosen_peak.on_pseudo_symmetry_locus:
                            for partner_lbl in chosen_peak.ghost_partner_labels:
                                suppressed_this_round[partner_lbl] = site_id
                                ghost_pairs_resolved.append(
                                    {
                                        "selected_peak": chosen_peak.raw_label,
                                        "selected_site_id": site_id,
                                        "suppressed_partner_peak": partner_lbl,
                                        "criterion": criterion,
                                    }
                                )
                        row.update(
                            decision="select",
                            reason=f"geometry_supported_{shell_kind}",
                            assigned_site_id=site_id,
                            placeholder_element="C",
                        )

        decisions.append(row)

    growth = GrowthProposal(
        add_sites=tuple(add_sites),
        demote_sites=demotions,
        decisions=tuple(decisions),
        strongest_eligible_height=strongest,
        effective_height_threshold=threshold,
        policy=policy,
        ghost_pairs_resolved=tuple(ghost_pairs_resolved),
        hand_choice_status=hand_choice_status,
    )
    return growth, next_ledger, next_streaks
