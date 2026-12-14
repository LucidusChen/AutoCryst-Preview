"""Block 3a: Persistent, symmetry-aware Q-peak ledger across reconstruction cycles.

Implements owner strategy #3: every chemically unexplained peak remains tracked
as a Q peak across rounds and is re-examined in every cycle as phases improve.
All updates are pure (copy-on-write) so controller rollback restores prior state
without leaking rejected proposals.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable

from crystalx_core.io.shelx_res import ResFile
from crystalx_core.workflow.blocks.density_map import DensityMapSummary, sym_periodic_distance
from crystalx_core.workflow.blocks.phase_source import InitialPeakRecord

__all__ = [
    "UNEXPLAINED_Q",
    "PROMOTED_PROVISIONAL",
    "PROMOTED_CONFIRMED",
    "DEMOTED_BACK_TO_Q",
    "DISORDER_PART_CANDIDATE",
    "GHOST_SUPPRESSED",
    "RIPPLE_SUSPECT",
    "EXPLAINED_BY_ATOM",
    "LEDGER_STATUSES",
    "PeakObservation",
    "LedgerEntry",
    "QPeakLedger",
]

UNEXPLAINED_Q = "UNEXPLAINED_Q"
PROMOTED_PROVISIONAL = "PROMOTED_PROVISIONAL"
PROMOTED_CONFIRMED = "PROMOTED_CONFIRMED"
DEMOTED_BACK_TO_Q = "DEMOTED_BACK_TO_Q"
DISORDER_PART_CANDIDATE = "DISORDER_PART_CANDIDATE"
GHOST_SUPPRESSED = "GHOST_SUPPRESSED"
RIPPLE_SUSPECT = "RIPPLE_SUSPECT"
EXPLAINED_BY_ATOM = "EXPLAINED_BY_ATOM"

LEDGER_STATUSES = frozenset(
    {
        UNEXPLAINED_Q,
        PROMOTED_PROVISIONAL,
        PROMOTED_CONFIRMED,
        DEMOTED_BACK_TO_Q,
        DISORDER_PART_CANDIDATE,
        GHOST_SUPPRESSED,
        RIPPLE_SUSPECT,
        EXPLAINED_BY_ATOM,
    }
)


@dataclass(frozen=True)
class PeakObservation:
    """One round's observation of a tracked ledger peak."""

    round_number: int
    raw_label: str
    height: float
    sigma_ratio: float | None
    map_type: str
    category: str
    nearest_atom_id: str | None
    nearest_atom_distance_angstrom: float | None

    def to_dict(self) -> dict:
        return {
            "round": self.round_number,
            "raw_label": self.raw_label,
            "height": self.height,
            "sigma_ratio": self.sigma_ratio,
            "map_type": self.map_type,
            "category": self.category,
            "nearest_atom_id": self.nearest_atom_id,
            "nearest_atom_distance_angstrom": self.nearest_atom_distance_angstrom,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PeakObservation":
        return cls(
            round_number=int(data["round"]),
            raw_label=str(data["raw_label"]),
            height=float(data["height"]),
            sigma_ratio=float(data["sigma_ratio"]) if data.get("sigma_ratio") is not None else None,
            map_type=str(data["map_type"]),
            category=str(data["category"]),
            nearest_atom_id=data.get("nearest_atom_id"),
            nearest_atom_distance_angstrom=(
                float(data["nearest_atom_distance_angstrom"])
                if data.get("nearest_atom_distance_angstrom") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class LedgerEntry:
    """Persistent cross-round record for one crystallographically distinct peak."""

    ledger_id: str
    canonical_frac: tuple[float, float, float]
    status: str
    observations: tuple[PeakObservation, ...] = ()
    consecutive_rounds: int = 0
    total_rounds: int = 0
    last_seen_round: int = 0
    associated_site_id: str | None = None
    demoted_round: int | None = None
    demoted_height: float | None = None
    ghost_of_site_id: str | None = None
    rejection_history: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in LEDGER_STATUSES:
            raise ValueError(f"Unknown ledger status: {self.status!r}")

    @property
    def latest_height(self) -> float | None:
        return self.observations[-1].height if self.observations else None

    @property
    def height_trend(self) -> str:
        if len(self.observations) < 2:
            return "single_observation"
        delta = self.observations[-1].height - self.observations[-2].height
        if delta > 0.10:
            return "rising"
        if delta < -0.10:
            return "fading"
        return "steady"

    def to_dict(self) -> dict:
        return {
            "ledger_id": self.ledger_id,
            "canonical_frac": [round(v, 6) for v in self.canonical_frac],
            "status": self.status,
            "observations": [obs.to_dict() for obs in self.observations],
            "consecutive_rounds": self.consecutive_rounds,
            "total_rounds": self.total_rounds,
            "last_seen_round": self.last_seen_round,
            "associated_site_id": self.associated_site_id,
            "demoted_round": self.demoted_round,
            "demoted_height": self.demoted_height,
            "ghost_of_site_id": self.ghost_of_site_id,
            "height_trend": self.height_trend,
            "rejection_history": list(self.rejection_history),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LedgerEntry":
        frac = tuple(float(v) for v in data["canonical_frac"])
        return cls(
            ledger_id=str(data["ledger_id"]),
            canonical_frac=(frac[0], frac[1], frac[2]),
            status=str(data["status"]),
            observations=tuple(PeakObservation.from_dict(row) for row in data.get("observations", ())),
            consecutive_rounds=int(data.get("consecutive_rounds", 0)),
            total_rounds=int(data.get("total_rounds", 0)),
            last_seen_round=int(data.get("last_seen_round", 0)),
            associated_site_id=data.get("associated_site_id"),
            demoted_round=data.get("demoted_round"),
            demoted_height=(
                float(data["demoted_height"]) if data.get("demoted_height") is not None else None
            ),
            ghost_of_site_id=data.get("ghost_of_site_id"),
            rejection_history=tuple(str(r) for r in data.get("rejection_history", ())),
        )


def _status_for_category(category: str) -> str:
    if category == "on_atom_residual":
        return EXPLAINED_BY_ATOM
    if category == "metal_ripple":
        return RIPPLE_SUSPECT
    if category == "too_close_split_candidate":
        return DISORDER_PART_CANDIDATE
    return UNEXPLAINED_Q


def _demotion_reference_height(entry: LedgerEntry, explicit_height: float | None = None) -> float | None:
    """Return the reference peak height used to evaluate post-demotion 50% growth."""
    if explicit_height is not None and math.isfinite(explicit_height) and explicit_height > 0.0:
        return float(explicit_height)
    for obs in reversed(entry.observations):
        if obs.category != "on_atom_residual" and math.isfinite(obs.height) and obs.height > 0.0:
            return float(obs.height)
    if entry.latest_height is not None and math.isfinite(entry.latest_height) and entry.latest_height > 0.0:
        return float(entry.latest_height)
    return entry.demoted_height


@dataclass(frozen=True)
class QPeakLedger:
    """Immutable cross-round ledger of density peaks."""

    entries: tuple[LedgerEntry, ...] = ()
    next_index: int = 1

    @classmethod
    def empty(cls) -> "QPeakLedger":
        return cls(entries=(), next_index=1)

    def by_id(self) -> dict[str, LedgerEntry]:
        return {entry.ledger_id: entry for entry in self.entries}

    def entry_for_site(self, site_id: str) -> LedgerEntry | None:
        for entry in self.entries:
            if entry.associated_site_id == site_id:
                return entry
        return None

    def seed_initial_peaks(
        self,
        peaks: Iterable[InitialPeakRecord],
        *,
        cell: tuple[float, float, float, float, float, float],
        operations,
        match_radius: float = 0.45,
    ) -> "QPeakLedger":
        """Register initial solver Q peaks at round 0 as ``UNEXPLAINED_Q``."""
        items = list(self.entries)
        counter = self.next_index
        for peak in sorted(peaks, key=lambda p: (-p.height, p.label)):
            if any(
                sym_periodic_distance(cell, operations, peak.fractional, entry.canonical_frac) <= match_radius
                for entry in items
            ):
                continue
            obs = PeakObservation(
                round_number=0,
                raw_label=peak.label,
                height=peak.height,
                sigma_ratio=None,
                map_type="initial_solver",
                category="initial_q_peak",
                nearest_atom_id=None,
                nearest_atom_distance_angstrom=None,
            )
            items.append(
                LedgerEntry(
                    ledger_id=f"LP{counter:03d}",
                    canonical_frac=peak.fractional,
                    status=UNEXPLAINED_Q,
                    observations=(obs,),
                    consecutive_rounds=1,
                    total_rounds=1,
                    last_seen_round=0,
                )
            )
            counter += 1
        return QPeakLedger(entries=tuple(items), next_index=counter)

    def update_from_density(
        self,
        density: DensityMapSummary,
        *,
        model: ResFile,
        round_number: int,
        cell: tuple[float, float, float, float, float, float],
        operations,
        match_radius: float = 0.45,
        demotion_cooldown_rounds: int = 3,
        demotion_reentry_height_factor: float = 1.5,
    ) -> tuple["QPeakLedger", dict[str, str]]:
        """Match current round peaks into the ledger by symmetry-periodic distance."""
        current = {entry.ledger_id: entry for entry in self.entries}
        active_atom_ids = {atom.label for atom in model.atoms}
        atom_fracs = [(atom.label, (atom.x, atom.y, atom.z)) for atom in model.atoms]

        # Build greedy best-first 1-to-1 matching between observed peaks and ledger entries.
        pairs: list[tuple[float, int, str]] = []
        for idx, peak in enumerate(density.features):
            for entry_id, entry in current.items():
                if entry.status in {PROMOTED_PROVISIONAL, PROMOTED_CONFIRMED} and entry.associated_site_id in active_atom_ids:
                    # Promoted sites remain linked to their atom; only match if an on-atom residual sits on it.
                    if peak.category != "on_atom_residual":
                        continue
                dist = sym_periodic_distance(cell, operations, peak.fractional, entry.canonical_frac)
                if dist <= match_radius:
                    pairs.append((dist, idx, entry_id))
        pairs.sort(key=lambda item: (item[0], item[1], item[2]))

        matched_peaks: dict[int, str] = {}
        matched_entries: set[str] = set()
        for _dist, peak_idx, entry_id in pairs:
            if peak_idx in matched_peaks or entry_id in matched_entries:
                continue
            matched_peaks[peak_idx] = entry_id
            matched_entries.add(entry_id)

        raw_to_ledger: dict[str, str] = {}
        updated: dict[str, LedgerEntry] = {}
        counter = self.next_index

        for entry_id, entry in current.items():
            if entry_id in matched_entries:
                continue
            # Check whether an unexplained peak is now occupied by an active atom.
            new_status = entry.status
            assoc = entry.associated_site_id
            if entry.status in {UNEXPLAINED_Q, RIPPLE_SUSPECT, DISORDER_PART_CANDIDATE, DEMOTED_BACK_TO_Q}:
                occupier = next(
                    (
                        label
                        for label, frac in atom_fracs
                        if sym_periodic_distance(cell, operations, entry.canonical_frac, frac) <= match_radius
                    ),
                    None,
                )
                if occupier is not None:
                    new_status = EXPLAINED_BY_ATOM
                    assoc = occupier
            if entry.status == DEMOTED_BACK_TO_Q and entry.demoted_round is not None:
                if round_number - entry.demoted_round >= demotion_cooldown_rounds and new_status == DEMOTED_BACK_TO_Q:
                    new_status = UNEXPLAINED_Q
            updated[entry_id] = replace(
                entry,
                status=new_status,
                associated_site_id=assoc,
                consecutive_rounds=(
                    entry.consecutive_rounds
                    if entry.status in {PROMOTED_PROVISIONAL, PROMOTED_CONFIRMED}
                    else 0
                ),
            )

        for idx, peak in enumerate(density.features):
            obs = PeakObservation(
                round_number=round_number,
                raw_label=peak.raw_label,
                height=peak.height,
                sigma_ratio=peak.sigma_ratio,
                map_type=density.map_type,
                category=peak.category,
                nearest_atom_id=peak.nearest_atom_id,
                nearest_atom_distance_angstrom=peak.nearest_atom_distance_angstrom,
            )
            if idx in matched_peaks:
                entry_id = matched_peaks[idx]
                prev = current[entry_id]
                new_status = prev.status
                next_demoted_height = prev.demoted_height
                if prev.status not in {PROMOTED_PROVISIONAL, PROMOTED_CONFIRMED, GHOST_SUPPRESSED}:
                    if prev.status == DEMOTED_BACK_TO_Q and prev.demoted_round is not None:
                        cooldown_elapsed = round_number - prev.demoted_round >= demotion_cooldown_rounds
                        height_override = (
                            prev.demoted_height is not None
                            and prev.demoted_height > 0.0
                            and math.isfinite(peak.height)
                            and peak.height + 1e-9 >= prev.demoted_height * demotion_reentry_height_factor
                        )
                        if cooldown_elapsed or height_override:
                            new_status = _status_for_category(peak.category)
                        elif prev.demoted_height is None and math.isfinite(peak.height) and peak.height > 0.0:
                            next_demoted_height = float(peak.height)
                    else:
                        new_status = _status_for_category(peak.category)
                consecutive = (
                    prev.consecutive_rounds + 1
                    if prev.last_seen_round == round_number - 1 or (prev.last_seen_round == 0 and round_number == 1)
                    else 1
                )
                updated[entry_id] = replace(
                    prev,
                    canonical_frac=peak.fractional,
                    status=new_status,
                    demoted_height=next_demoted_height,
                    observations=(*prev.observations, obs),
                    consecutive_rounds=consecutive,
                    total_rounds=prev.total_rounds + 1,
                    last_seen_round=round_number,
                )
                raw_to_ledger[peak.raw_label] = entry_id
            else:
                entry_id = f"LP{counter:03d}"
                counter += 1
                updated[entry_id] = LedgerEntry(
                    ledger_id=entry_id,
                    canonical_frac=peak.fractional,
                    status=_status_for_category(peak.category),
                    observations=(obs,),
                    consecutive_rounds=1,
                    total_rounds=1,
                    last_seen_round=round_number,
                )
                raw_to_ledger[peak.raw_label] = entry_id

        ordered = tuple(updated[key] for key in sorted(updated))
        return QPeakLedger(entries=ordered, next_index=counter), raw_to_ledger

    def mark_promoted(self, ledger_id: str, site_id: str, round_number: int) -> "QPeakLedger":
        items = []
        found = False
        for entry in self.entries:
            if entry.ledger_id == ledger_id:
                found = True
                items.append(
                    replace(
                        entry,
                        status=PROMOTED_PROVISIONAL,
                        associated_site_id=site_id,
                        last_seen_round=max(entry.last_seen_round, round_number),
                    )
                )
            else:
                items.append(entry)
        if not found:
            raise KeyError(f"Unknown ledger_id: {ledger_id}")
        return QPeakLedger(entries=tuple(items), next_index=self.next_index)

    def mark_confirmed(self, site_id: str, round_number: int | None = None) -> "QPeakLedger":
        items = [
            replace(
                entry,
                status=PROMOTED_CONFIRMED,
                last_seen_round=(
                    max(entry.last_seen_round, round_number)
                    if round_number is not None
                    else entry.last_seen_round
                ),
            )
            if entry.associated_site_id == site_id and entry.status == PROMOTED_PROVISIONAL
            else entry
            for entry in self.entries
        ]
        return QPeakLedger(entries=tuple(items), next_index=self.next_index)

    def mark_demoted(
        self,
        site_id: str,
        fractional: tuple[float, float, float],
        round_number: int,
        reason: str,
        *,
        height: float | None = None,
    ) -> "QPeakLedger":
        """Demote an added site back to the ledger as ``DEMOTED_BACK_TO_Q``."""
        items = []
        found = False
        tag = f"r{round_number}:demoted:{site_id}:{reason}"
        for entry in self.entries:
            if entry.associated_site_id == site_id:
                found = True
                items.append(
                    replace(
                        entry,
                        canonical_frac=fractional,
                        status=DEMOTED_BACK_TO_Q,
                        associated_site_id=None,
                        demoted_round=round_number,
                        demoted_height=_demotion_reference_height(entry, height),
                        rejection_history=(*entry.rejection_history, tag),
                    )
                )
            else:
                items.append(entry)
        counter = self.next_index
        if not found:
            ref_height = float(height) if height is not None and math.isfinite(height) and height > 0.0 else None
            items.append(
                LedgerEntry(
                    ledger_id=f"LP{counter:03d}",
                    canonical_frac=fractional,
                    status=DEMOTED_BACK_TO_Q,
                    demoted_round=round_number,
                    demoted_height=ref_height,
                    rejection_history=(tag,),
                )
            )
            counter += 1
        return QPeakLedger(entries=tuple(items), next_index=counter)

    def record_rejection(self, ledger_id: str, round_number: int, reason: str) -> "QPeakLedger":
        items = [
            replace(entry, rejection_history=(*entry.rejection_history, f"r{round_number}:{reason}"))
            if entry.ledger_id == ledger_id
            else entry
            for entry in self.entries
        ]
        return QPeakLedger(entries=tuple(items), next_index=self.next_index)

    def mark_ghost_suppressed(
        self,
        ledger_id: str,
        *,
        partner_id: str,
        round_number: int,
        reason: str = "ghost_pair_mutual_exclusion",
    ) -> "QPeakLedger":
        """Mark a ledger peak as suppressed because it is the pseudo-symmetry ghost of ``partner_id``."""
        tag = f"r{round_number}:ghost_of:{partner_id}:{reason}"
        items = [
            replace(
                entry,
                status=GHOST_SUPPRESSED,
                ghost_of_site_id=partner_id,
                last_seen_round=max(entry.last_seen_round, round_number),
                rejection_history=(*entry.rejection_history, tag),
            )
            if entry.ledger_id == ledger_id
            else entry
            for entry in self.entries
        ]
        return QPeakLedger(entries=tuple(items), next_index=self.next_index)

    def release_ghost_suppression(self, site_id: str, round_number: int) -> "QPeakLedger":
        """Release any peak suppressed as a ghost of ``site_id`` when ``site_id`` is demoted."""
        tag = f"r{round_number}:ghost_released:{site_id}"
        items = [
            replace(
                entry,
                status=UNEXPLAINED_Q,
                ghost_of_site_id=None,
                rejection_history=(*entry.rejection_history, tag),
            )
            if entry.status == GHOST_SUPPRESSED and entry.ghost_of_site_id == site_id
            else entry
            for entry in self.entries
        ]
        return QPeakLedger(entries=tuple(items), next_index=self.next_index)

    def summary_counts(self) -> dict:
        counts = {status: 0 for status in sorted(LEDGER_STATUSES)}
        persistent_unexplained = 0
        for entry in self.entries:
            counts[entry.status] = counts.get(entry.status, 0) + 1
            if entry.status == UNEXPLAINED_Q and entry.total_rounds >= 2:
                persistent_unexplained += 1
        return {
            "total_entries": len(self.entries),
            "unexplained_q_count": counts[UNEXPLAINED_Q],
            "persistent_unexplained_q_count": persistent_unexplained,
            "promoted_provisional_count": counts[PROMOTED_PROVISIONAL],
            "promoted_confirmed_count": counts[PROMOTED_CONFIRMED],
            "demoted_back_to_q_count": counts[DEMOTED_BACK_TO_Q],
            "disorder_part_candidate_count": counts[DISORDER_PART_CANDIDATE],
            "ghost_suppressed_count": counts[GHOST_SUPPRESSED],
            "ripple_suspect_count": counts[RIPPLE_SUSPECT],
            "explained_by_atom_count": counts[EXPLAINED_BY_ATOM],
        }

    def to_dict(self) -> dict:
        return {
            "schema": "autocryst.q_peak_ledger/1",
            "next_index": self.next_index,
            "summary": self.summary_counts(),
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "QPeakLedger":
        if not data:
            return cls.empty()
        entries = tuple(LedgerEntry.from_dict(row) for row in data.get("entries", ()))
        next_idx = int(data.get("next_index", len(entries) + 1))
        return cls(entries=entries, next_index=max(next_idx, len(entries) + 1))
