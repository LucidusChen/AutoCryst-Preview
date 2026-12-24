"""Block 4: Atoms-only element assignment (CrystalX boundary unchanged).

Rules enforced here:
1. CrystalX NEVER receives Q peaks (``include_q_peaks=False`` always).
2. Real inference uses the audited 3.2 A / 0.2 A ``upstream_context`` with
   ``preserve_initial`` site retention (no UNIT-divisibility trimming).
3. Newly added growing-edge sites stay provisional until they survive refinement
   with positive bounded U and no adjacent unexplained bond-shell Q peaks.
4. Element edits and provisional C additions are written without altering the
   legacy ``assign_to_model`` path.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import re

from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.io.shelx_reader import logical_lines
from crystalx_core.io.shelx_res import ResFile
from crystalx_core.refinement.adaptive import AdaptivePolicy, propose_assignments
from crystalx_core.refinement.cycle import METALS, checked_res, displacement_value, shelx_continuation_rows
from crystalx_core.workflow.blocks.density_map import DensityMapSummary
from crystalx_core.workflow.blocks.peak_interpreter import ProvisionalSiteProposal
from crystalx_core.workflow.reconstruction import ReconstructionBlocked, digest
from crystalx_core.workspace.hashing import sha256_file

__all__ = [
    "AssignmentPolicy",
    "NeighborCapCheck",
    "BlockAssignmentProposal",
    "write_atoms_only_model",
    "classify_site_maturity",
    "dry_run_neighbor_cap",
    "assign_atoms_only",
    "apply_ledger_edits",
]

_Q_LABEL = re.compile(r"Q\d+\Z", re.IGNORECASE)
_CRYSTALX_CUTOFF_ANGSTROM = 5.0
_CRYSTALX_NEIGHBOR_CAP = 32
_CRYSTALX_INCLUDE_SELF_LOOP = True


@dataclass(frozen=True)
class AssignmentPolicy:
    """Explicit maturity and CrystalX-invocation rules for Block 4."""

    context_radius_angstrom: float = 3.2
    asu_exclusion_angstrom: float = 0.2
    site_retention: str = "preserve_initial"
    edge_unexplained_neighbor_radius_angstrom: float = 2.0
    mature_u_max: float = 0.20
    mature_confirmations: int = 2
    on_atom_feedback_height_threshold: float = 1.5
    minimum_probability: float = 0.0
    neighbor_cutoff_angstrom: float = _CRYSTALX_CUTOFF_ANGSTROM
    neighbor_cap: int = _CRYSTALX_NEIGHBOR_CAP
    neighbor_include_self_loop: bool = _CRYSTALX_INCLUDE_SELF_LOOP
    neighbor_cap_policy: str = "skip_call"

    def __post_init__(self) -> None:
        if self.neighbor_cap_policy not in ("skip_call", "lock_dense_sites"):
            raise ValueError("neighbor_cap_policy must be 'skip_call' or 'lock_dense_sites'")
        for name in (
            "context_radius_angstrom",
            "asu_exclusion_angstrom",
            "edge_unexplained_neighbor_radius_angstrom",
            "mature_u_max",
            "on_atom_feedback_height_threshold",
            "neighbor_cutoff_angstrom",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.mature_confirmations) is not int or self.mature_confirmations < 1:
            raise ValueError("mature_confirmations must be a positive integer")
        if type(self.neighbor_cap) is not int or self.neighbor_cap < 1:
            raise ValueError("neighbor_cap must be a positive integer")
        if type(self.neighbor_include_self_loop) is not bool:
            raise ValueError("neighbor_include_self_loop must be a bool")
        if (
            isinstance(self.minimum_probability, bool)
            or not math.isfinite(self.minimum_probability)
            or not 0.0 <= self.minimum_probability <= 1.0
        ):
            raise ValueError("minimum_probability must be in [0, 1]")


@dataclass(frozen=True)
class NeighborCapCheck:
    """Dry-run result from the inference wrapper's exact neighbor-list builder."""

    would_truncate: bool
    truncated_nodes: int
    max_neighbors_observed: int
    neighbor_limit: int
    cutoff_angstrom: float
    include_self_loop: bool
    total_graph_sites: int
    main_site_count: int
    offending_nodes: tuple[dict, ...] = ()
    builder_name: str = ""
    skipped_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "would_truncate": self.would_truncate,
            "truncated_nodes": self.truncated_nodes,
            "max_neighbors_observed": self.max_neighbors_observed,
            "neighbor_limit": self.neighbor_limit,
            "cutoff_angstrom": self.cutoff_angstrom,
            "include_self_loop": self.include_self_loop,
            "total_graph_sites": self.total_graph_sites,
            "main_site_count": self.main_site_count,
            "offending_nodes": list(self.offending_nodes),
            "builder": self.builder_name,
            "skipped_reason": self.skipped_reason,
        }


@dataclass(frozen=True)
class BlockAssignmentProposal:
    """Structured Block 4 output."""

    element_overrides: dict[str, str]
    adaptive_state: dict
    assignment: object | None
    inference_executed: bool
    edge_provisional_ids: tuple[str, ...]
    newly_confirmed_ids: tuple[str, ...]
    max_truncated_nodes: int
    atoms_only_model_path: Path
    evidence: dict
    neighbor_cap_skip: dict | None = None


def write_atoms_only_model(
    model: ResFile,
    destination: Path,
    *,
    allow_anisotropic_metals: bool = False,
    allow_disorder: bool = False,
) -> Path:
    """Write an exact copy of ``model`` with all Q peaks stripped."""
    rows: list[str] = []
    for line in logical_lines(model.source):
        if line.instruction == "END":
            break
        if line.tokens and _Q_LABEL.fullmatch(line.tokens[0]):
            continue
        rows.extend(line.raw_lines)
        if line.instruction == "HKLF":
            break
    destination.write_text("\n".join(rows) + "\nEND\n", encoding="utf-8")
    checked_res(destination, allow_anisotropic=allow_anisotropic_metals, allow_disorder=allow_disorder)
    return destination


def write_part_isolated_models(
    model: ResFile,
    directory: Path,
    *,
    allow_anisotropic: bool = True,
) -> dict[int, Path]:
    """Build one clean ``PART 0 + PART k`` atoms-only ``.res`` per disorder conformer ``k > 0``.

    Mutually exclusive disorder conformers (``PART 1``, ``PART 2``, ...) must never appear
    simultaneously in the same 3.2 A GNN neighborhood graph; isolating each conformer prevents
    spurious short-distance edges and neighbor-cap truncations during CrystalX inference.
    """
    active_parts = sorted({abs(int(a.part)) for a in model.atoms if a.part not in (None, 0)})
    if not active_parts:
        return {}
    directory.mkdir(parents=True, exist_ok=True)
    atom_part_by_upper = {a.label.upper(): int(a.part or 0) for a in model.atoms}
    outputs: dict[int, Path] = {}
    for target_part in active_parts:
        rows: list[str] = []
        for line in logical_lines(model.source):
            if line.instruction == "END":
                break
            if line.instruction in ("PART", "RESI"):
                continue
            if line.tokens and _Q_LABEL.fullmatch(line.tokens[0]):
                continue
            if line.tokens and line.tokens[0].upper() in atom_part_by_upper:
                ap = atom_part_by_upper[line.tokens[0].upper()]
                if ap != 0 and abs(ap) != target_part:
                    continue
                # Normalize free-variable occupancy code for clean CrystalX geometry graph input.
                toks = list(line.tokens)
                if len(toks) >= 6:
                    toks[5] = "11.00000"
                rows.append(" ".join(toks))
            else:
                rows.extend(line.raw_lines)
            if line.instruction == "HKLF":
                break
        dest = directory / f"part-{target_part}-atoms-only.res"
        dest.write_text("\n".join(rows) + "\nEND\n", encoding="utf-8")
        checked_res(dest, allow_anisotropic=allow_anisotropic, allow_disorder=False)
        outputs[target_part] = dest
    return outputs


def classify_site_maturity(
    model: ResFile,
    density: DensityMapSummary,
    provisional_site_ids: tuple[str, ...],
    *,
    policy: AssignmentPolicy | None = None,
    maturity_streaks: dict[str, int] | None = None,
) -> tuple[frozenset[str], frozenset[str], dict[str, int]]:
    """Separate growing-edge provisional sites from newly mature interior sites.

    Graduation (allowing CrystalX to retype a newly added site) requires
    ``policy.mature_confirmations`` (default 2) consecutive refined rounds where:
    * displacement parameter satisfies ``0 < U < policy.mature_u_max`` (0.20);
    * the site has at least one bond vector in ``density``; and
    * no active unexplained bond-shell peak sits within
      ``edge_unexplained_neighbor_radius_angstrom`` (2.0 A).
    """
    policy = policy or AssignmentPolicy()
    provisional = set(provisional_site_ids)
    if not provisional:
        return frozenset(), frozenset(), {}

    eligible_heights = [
        float(peak.height)
        for peak in density.features
        if peak.category in {"first_shell_candidate", "light_shell_candidate"}
        and math.isfinite(peak.height)
        and peak.height > 0.0
    ]
    strongest_eligible = max(eligible_heights, default=0.0)
    # Only genuinely strong unresolved bond-shell peaks (>= 0.80 e/A^3 and >= 25% of strongest
    # capped at 6.0 e/A^3) should hold a provisional site immature; weak PLAN 80 ripples must not
    # permanently deadlock newly grown sites as untyped carbon.
    peak_block_floor = max(0.80, min(strongest_eligible, 6.0) * 0.25)

    edge_blocked_by_peak: set[str] = set()
    for peak in density.features:
        if peak.category not in {"first_shell_candidate", "light_shell_candidate"}:
            continue
        if not math.isfinite(peak.height) or peak.height < peak_block_floor:
            continue
        for contact in peak.contacts:
            if (
                contact.site_id in provisional
                and contact.distance_angstrom <= policy.edge_unexplained_neighbor_radius_angstrom
            ):
                edge_blocked_by_peak.add(contact.site_id)

    prev_streaks = dict(maturity_streaks or {})
    next_streaks: dict[str, int] = {}
    still_edge: set[str] = set()
    newly_confirmed: set[str] = set()
    for atom in model.atoms:
        if atom.label not in provisional:
            continue
        u_val = displacement_value(model, atom)
        has_bond = bool(density.atom_bond_vectors.get(atom.label))
        fb = density.atom_feedback.get(atom.label)
        has_strong_on_atom = fb is not None and fb.max_on_atom_height >= 2.0
        # A provisional C site whose U collapsed (<= 0.005) while bonded or carrying a strong
        # positive on-atom peak is physically under-assigned in Z (e.g. N/O/P/S/Cl/metal placed
        # as C); graduate it immediately so Block 4 can retype it instead of deadlocking into
        # nonpositive-U demotion.
        collapsed_heavier_site = (
            u_val is not None
            and u_val <= 0.005
            and (has_bond or has_strong_on_atom)
        )
        has_valid_u = u_val is not None and 0.0 < u_val < policy.mature_u_max
        if collapsed_heavier_site:
            newly_confirmed.add(atom.label)
        elif has_valid_u and has_bond and atom.label not in edge_blocked_by_peak:
            streak = int(prev_streaks.get(atom.label, 0)) + 1
            if streak >= policy.mature_confirmations:
                newly_confirmed.add(atom.label)
            else:
                still_edge.add(atom.label)
                next_streaks[atom.label] = streak
        else:
            still_edge.add(atom.label)
            next_streaks[atom.label] = 0

    return frozenset(still_edge), frozenset(newly_confirmed), next_streaks


def dry_run_neighbor_cap(
    atoms_model: ResFile,
    *,
    assigner=None,
    cutoff_angstrom: float = _CRYSTALX_CUTOFF_ANGSTROM,
    neighbor_limit: int = _CRYSTALX_NEIGHBOR_CAP,
    include_self_loop: bool = _CRYSTALX_INCLUDE_SELF_LOOP,
    require_builder: bool = True,
) -> NeighborCapCheck:
    """Dry-run the exact 3.2 A context and inference wrapper neighbor-list builder.

    Uses ``upstream_context`` (untrimmed 3.2 A / 0.2 A protocol) and
    ``crystalx_engine_apple_silicon.ops.radius_graph_with_diagnostics`` with the
    audited ``TorchMD_ET`` / ``AppleSiliconBackend`` cutoff (5.0 A), cap (32),
    float32 coordinate conversion, and self-loop rule as the single source of truth.
    """
    atoms = atoms_model.atoms
    count = len(atoms)
    if count == 0:
        return NeighborCapCheck(
            would_truncate=False,
            truncated_nodes=0,
            max_neighbors_observed=0,
            neighbor_limit=neighbor_limit,
            cutoff_angstrom=cutoff_angstrom,
            include_self_loop=include_self_loop,
            total_graph_sites=0,
            main_site_count=0,
            builder_name="crystalx_engine_apple_silicon.ops.radius_graph_with_diagnostics",
        )

    try:
        import torch
        from crystalx_engine_apple_silicon.ops import radius_graph_with_diagnostics
        from crystalx_core.app.upstream_heavy import upstream_context
    except ImportError as exc:
        if require_builder:
            raise ReconstructionBlocked("neighbor_cap_dry_run_builder_unavailable") from exc
        return NeighborCapCheck(
            would_truncate=False,
            truncated_nodes=0,
            max_neighbors_observed=0,
            neighbor_limit=neighbor_limit,
            cutoff_angstrom=cutoff_angstrom,
            include_self_loop=include_self_loop,
            total_graph_sites=count,
            main_site_count=count,
            builder_name="unavailable",
            skipped_reason="optional_inference_engine_unavailable",
        )

    current_z = [ATOMIC_NUMBERS[atoms_model.element_of(atom)] for atom in atoms]
    max_image_candidates = getattr(assigner, "max_image_candidates", 5_000_000)
    max_sites = getattr(assigner, "max_sites", 20_000)
    positions, _z, _mults, _sym_src, _gen_order = upstream_context(
        atoms_model,
        atoms,
        current_z,
        max_image_candidates=max_image_candidates,
        max_sites=max_sites,
    )
    ids = tuple(atom.label for atom in atoms)
    context_ids = tuple(f"upstream-context-{i}" for i in range(len(positions) - count))
    all_ids = ids + context_ids

    cpu_pos = torch.tensor(positions, dtype=torch.float32)
    batch = torch.zeros(len(positions), dtype=torch.long)
    _edges, diag = radius_graph_with_diagnostics(
        cpu_pos,
        r=cutoff_angstrom,
        batch=batch,
        loop=include_self_loop,
        max_num_neighbors=neighbor_limit,
    )

    offending: list[dict] = []
    if diag.truncated_nodes > 0:
        # Query per-node degrees with the exact same builder (uncapped) so cutoff,
        # float32 arithmetic, and self-loop counting stay single-source-of-truth.
        uncapped_edges, _uncapped_diag = radius_graph_with_diagnostics(
            cpu_pos,
            r=cutoff_angstrom,
            batch=batch,
            loop=include_self_loop,
            max_num_neighbors=len(positions),
        )
        degrees = torch.bincount(uncapped_edges[1], minlength=len(positions)).tolist()
        for idx, deg in enumerate(degrees):
            if deg > neighbor_limit:
                offending.append(
                    {
                        "node": all_ids[idx],
                        "node_index": idx,
                        "is_main_site": idx < count,
                        "degree": int(deg),
                        "other_nodes_within_cutoff": int(deg) - (1 if include_self_loop else 0),
                    }
                )
        offending.sort(key=lambda row: (-row["degree"], row["node_index"]))

    return NeighborCapCheck(
        would_truncate=diag.truncated_nodes > 0,
        truncated_nodes=int(diag.truncated_nodes),
        max_neighbors_observed=int(diag.max_neighbors_observed),
        neighbor_limit=int(diag.neighbor_limit),
        cutoff_angstrom=float(diag.cutoff_angstrom),
        include_self_loop=include_self_loop,
        total_graph_sites=len(positions),
        main_site_count=count,
        offending_nodes=tuple(offending),
        builder_name="crystalx_engine_apple_silicon.ops.radius_graph_with_diagnostics",
    )


def assign_atoms_only(
    model: ResFile,
    *,
    atoms_only_path: Path,
    assigner,
    density: DensityMapSummary,
    candidate_elements: tuple[str, ...],
    locked_sites: tuple[str, ...] = (),
    provisional_site_ids: tuple[str, ...] = (),
    adaptive_policy: AdaptivePolicy | None = None,
    adaptive_state: dict | None = None,
    inference_protocol: str = "current_labels",
    inference_seed: int = 42,
    original_ins_path: Path | None = None,
    original_ins_sha256: str | None = None,
    initial_labels: dict[str, str] | None = None,
    minimum_probability: float = 0.0,
    allow_anisotropic_metals: bool = False,
    synthetic: bool = False,
    policy: AssignmentPolicy | None = None,
    round_number: int | None = None,
    before_inference=None,
    checkpoint_fn=None,
) -> BlockAssignmentProposal:
    """Run atoms-only CrystalX assignment (zero Q peaks) and protect edge sites."""
    policy = policy or AssignmentPolicy(minimum_probability=minimum_probability)
    adaptive_policy = adaptive_policy or AdaptivePolicy()
    state_copy = deepcopy(adaptive_state or {})

    write_atoms_only_model(
        model,
        atoms_only_path,
        allow_anisotropic_metals=allow_anisotropic_metals,
    )
    atoms_model = checked_res(atoms_only_path, allow_anisotropic=allow_anisotropic_metals)
    atoms_sha = sha256_file(atoms_only_path)

    prev_maturity_streaks = dict(state_copy.get("maturity_streaks", {}))
    edge_provisional, newly_confirmed, next_maturity_streaks = classify_site_maturity(
        atoms_model,
        density,
        provisional_site_ids,
        policy=policy,
        maturity_streaks=prev_maturity_streaks,
    )
    state_copy["maturity_streaks"] = next_maturity_streaks
    locked_set = set(locked_sites)
    mutable_atoms = [
        atom.label
        for atom in atoms_model.atoms
        if atom.label not in locked_set
        and atom.label not in edge_provisional
        and atoms_model.element_of(atom) != "H"
    ]

    if not mutable_atoms:
        overrides = {atom.label: atoms_model.element_of(atom) for atom in atoms_model.atoms}
        return BlockAssignmentProposal(
            element_overrides=overrides,
            adaptive_state=state_copy,
            assignment=None,
            inference_executed=False,
            edge_provisional_ids=tuple(sorted(edge_provisional)),
            newly_confirmed_ids=tuple(sorted(newly_confirmed)),
            max_truncated_nodes=0,
            atoms_only_model_path=atoms_only_path,
            evidence={
                "mode": "atoms_only_32a_skipped_no_mutable_interior_sites",
                "q_peaks_included": False,
                "context_radius_angstrom": policy.context_radius_angstrom,
                "site_retention": policy.site_retention,
                "edge_provisional_site_ids": sorted(edge_provisional),
                "newly_confirmed_site_ids": sorted(newly_confirmed),
                "maturity_streaks": dict(next_maturity_streaks),
                "locked_site_ids": list(locked_sites),
                "on_atom_feedback_sites": sorted(density.atom_feedback),
            },
        )

    # Fix 4: Dry-run the inference wrapper's exact neighbor-list builder on the untrimmed
    # 3.2 A context graph before every CrystalX call. Never feed a graph that would truncate.
    require_builder = (not synthetic) or callable(getattr(assigner, "assign_atoms_only_32a", None))
    neighbor_check = dry_run_neighbor_cap(
        atoms_model,
        assigner=assigner,
        cutoff_angstrom=policy.neighbor_cutoff_angstrom,
        neighbor_limit=policy.neighbor_cap,
        include_self_loop=policy.neighbor_include_self_loop,
        require_builder=require_builder,
    )
    dense_locked_sites: set[str] = set()
    if neighbor_check.would_truncate and policy.neighbor_cap_policy == "lock_dense_sites":
        dense_locked_sites = {
            str(node["node"])
            for node in neighbor_check.offending_nodes
            if node.get("node") is not None
        }
    elif neighbor_check.would_truncate:
        overrides = {atom.label: atoms_model.element_of(atom) for atom in atoms_model.atoms}
        primary = neighbor_check.offending_nodes[0]
        skip_record = {
            "event": "crystalx_skipped_neighbor_cap",
            "round": round_number,
            "node": primary["node"],
            "degree": primary["degree"],
            "other_nodes_within_cutoff": primary["other_nodes_within_cutoff"],
            "offending_nodes": list(neighbor_check.offending_nodes),
            "truncated_nodes_avoided": neighbor_check.truncated_nodes,
            "max_neighbors_observed": neighbor_check.max_neighbors_observed,
            "neighbor_limit": neighbor_check.neighbor_limit,
            "cutoff_angstrom": neighbor_check.cutoff_angstrom,
            "include_self_loop": neighbor_check.include_self_loop,
            "context_radius_angstrom": policy.context_radius_angstrom,
            "total_graph_sites": neighbor_check.total_graph_sites,
            "main_site_count": neighbor_check.main_site_count,
            "builder": neighbor_check.builder_name,
        }
        return BlockAssignmentProposal(
            element_overrides=overrides,
            adaptive_state=state_copy,
            assignment=None,
            inference_executed=False,
            edge_provisional_ids=tuple(sorted(edge_provisional)),
            newly_confirmed_ids=tuple(sorted(newly_confirmed)),
            max_truncated_nodes=0,
            atoms_only_model_path=atoms_only_path,
            evidence={
                "mode": "crystalx_skipped_neighbor_cap",
                "crystalx_skipped_neighbor_cap": skip_record,
                "neighbor_cap_dry_run": neighbor_check.to_dict(),
                "q_peaks_included": False,
                "context_radius_angstrom": policy.context_radius_angstrom,
                "site_retention": policy.site_retention,
                "edge_provisional_site_ids": sorted(edge_provisional),
                "newly_confirmed_site_ids": sorted(newly_confirmed),
                "maturity_streaks": dict(next_maturity_streaks),
                "locked_site_ids": list(locked_sites),
                "on_atom_feedback_sites": sorted(density.atom_feedback),
                "max_truncated_nodes": 0,
            },
            neighbor_cap_skip=skip_record,
        )

    protocol_kwargs: dict = {}
    if inference_protocol != "current_labels":
        if original_ins_path is None or sha256_file(original_ins_path) != original_ins_sha256:
            raise ReconstructionBlocked("original_instruction_protocol_source_changed_or_missing")
        protocol_kwargs = {
            "input_protocol": inference_protocol,
            "original_ins_path": original_ins_path,
            "initial_labels": dict(initial_labels or {}),
            "protocol_seed": inference_seed,
        }

    if before_inference is not None:
        before_inference()

    # Prefer the audited 3.2 A / 0.2 A preserve_initial method on RuntimeElementAssigner;
    # fall back cleanly to assign(..., include_q_peaks=False) for mock/fixture assigners.
    if callable(getattr(assigner, "assign_atoms_only_32a", None)):
        assignment = assigner.assign_atoms_only_32a(
            atoms_only_path,
            candidate_elements=candidate_elements,
            **protocol_kwargs,
        )
        backend_method = "assign_atoms_only_32a"
    else:
        assignment = assigner.assign(
            atoms_only_path,
            candidate_elements=candidate_elements,
            include_q_peaks=False,
            **protocol_kwargs,
        )
        backend_method = "assign_include_q_peaks_false"

    if checkpoint_fn is not None:
        checkpoint_fn()

    if (
        assignment.model_sha256 != atoms_sha
        or sha256_file(atoms_only_path) != atoms_sha
        or assignment.result.input_sha256 != digest(assignment.request)
        or assignment.result.fell_back
    ):
        raise ReconstructionBlocked("pretrained_request_model_or_device_identity_mismatch")
    if not synthetic and assignment.result.probability_kind.startswith("synthetic"):
        raise ReconstructionBlocked("synthetic_predictions_for_measured_data_refused")
    if tuple(assignment.site_ids) != tuple(atom.label for atom in atoms_model.atoms):
        raise ReconstructionBlocked("atoms_only_assignment_included_non_model_sites")

    provenance = getattr(assignment, "provenance", {})
    if not synthetic and provenance.get("input_protocol", "current_labels") != inference_protocol:
        raise ReconstructionBlocked("actual_inference_protocol_differs_from_frozen_policy")
    protocol_choices = provenance.get("protocol_element_choices")

    allowed_z = {ATOMIC_NUMBERS[e] for e in candidate_elements}
    for row in assignment.result.predictions:
        top = row.topk
        if (
            len(top) < 2
            or any(
                p.atomic_number not in allowed_z
                or not math.isfinite(p.probability)
                or not 0.0 <= p.probability <= 1.0
                for p in top
            )
            or any(top[i].probability < top[i + 1].probability for i in range(len(top) - 1))
        ):
            raise ReconstructionBlocked("invalid_pretrained_element_alternatives")

    # Protect locked sites, immature edge-provisional sites, AND any over-dense sites under lock_dense_sites.
    protected = tuple(sorted(locked_set | edge_provisional | dense_locked_sites))
    proposal = propose_assignments(
        atoms_model,
        assignment.result.predictions,
        policy=adaptive_policy,
        state=state_copy,
        protected_site_ids=protected,
        proposed_elements=protocol_choices,
    )
    proposal.state["maturity_streaks"] = next_maturity_streaks

    # Combine raw top-1 / protocol choices with adaptive hysteresis/Uiso policy and
    # preserve locked/edge sites.
    symbols = {z: sym for sym, z in ATOMIC_NUMBERS.items()}
    by_id = {row.site_id: row for row in assignment.result.predictions}
    use_adaptive = adaptive_policy.hysteresis_enabled or adaptive_policy.uiso_checks_enabled
    final_overrides: dict[str, str] = {}
    feedback_notes: list[dict] = []

    # Compute refined Uiso statistics (peer medians + bonded-neighbor medians) for universal
    # X-ray scattering-power consistency checks. Only activates on genuinely refined models
    # (non-uniform Uiso distribution) so unrefined/synthetic uniform-U fixtures stay untouched.
    from statistics import median as _median
    from crystalx_core.workflow.blocks.density_map import sym_periodic_distance
    from crystalx_core.workflow.blocks.peak_interpreter import max_non_h_valence

    u_by_label = {a.label: displacement_value(atoms_model, a) for a in atoms_model.atoms}
    finite_non_h_us = [
        u
        for a in atoms_model.atoms
        if atoms_model.element_of(a) != "H"
        for u in (u_by_label.get(a.label),)
        if u is not None and math.isfinite(u)
    ]
    has_refined_u = (
        len({round(u, 4) for u in finite_non_h_us}) >= 3
        or (len(finite_non_h_us) >= 2 and (max(finite_non_h_us) - min(finite_non_h_us)) >= 0.015)
    )

    healthy_all_us = [u for u in finite_non_h_us if 0.005 < u < 0.35]
    model_u_median = float(_median(healthy_all_us)) if healthy_all_us else 0.05

    peer_u_buckets: dict[str, list[float]] = {}
    for a in atoms_model.atoms:
        el_a = atoms_model.element_of(a)
        u_a = u_by_label.get(a.label)
        if el_a != "H" and u_a is not None and math.isfinite(u_a) and 0.005 < u_a < 0.35:
            peer_u_buckets.setdefault(el_a, []).append(u_a)
    peer_u_median: dict[str, float] = {
        el_a: float(_median(vals))
        for el_a, vals in peer_u_buckets.items()
        if len(vals) >= 3
    }

    def _neighbor_u_median(site_key: str) -> float | None:
        bonds_k = density.atom_bond_vectors.get(site_key, ())
        nbr_vals = [
            u_by_label.get(b.neighbor_site_id)
            for b in bonds_k
        ]
        healthy = [u for u in nbr_vals if u is not None and math.isfinite(u) and 0.005 < u < 0.35]
        return float(_median(healthy)) if healthy else None

    _heavy_ligand_els = frozenset(("Cl", "Br", "I", "S", "P", "Se"))
    has_declared_metal = any(e in METALS for e in candidate_elements)
    heavy_ligand_atoms = [
        (a.label, atoms_model.element_of(a), (float(a.x), float(a.y), float(a.z)), u_by_label.get(a.label))
        for a in atoms_model.atoms
        if atoms_model.element_of(a) in _heavy_ligand_els
    ]
    _hl_cell = None
    _hl_ops = None
    if has_declared_metal and heavy_ligand_atoms and atoms_model.header.cell is not None:
        try:
            import gemmi as _gemmi
            from crystalx_core.refinement.adaptive import _symmetry_fractional
            from crystalx_core.refinement.cycle import cell_values as _cell_values

            _hl_cell = _cell_values(atoms_model.header.cell)
            _hl_ops = _symmetry_fractional(atoms_model, _gemmi)
        except Exception:
            _hl_cell = None
            _hl_ops = None

    # Physics-first under-assigned rescue: catches sites whose Uiso collapsed (or sits far below
    # bonded neighbors/peers alongside positive residual density), including misassigned metals
    # (e.g., heavier halide/metal labeled as lighter metal) and dense-locked sites whose X-ray
    # scattering power evidence is independent of the 32-neighbor GNN cutoff.
    rescued_under_assigned: dict[str, str] = {}
    for atom in atoms_model.atoms:
        key = atom.label
        current_elem = atoms_model.element_of(atom)
        if key in locked_set or key in edge_provisional or current_elem == "H":
            continue
        u_val = u_by_label.get(key)
        if u_val is None or not math.isfinite(u_val):
            continue
        fb = density.atom_feedback.get(key)
        bonds = density.atom_bond_vectors.get(key, ())
        degree = len(bonds)
        nbr_us = [u_by_label.get(b.neighbor_site_id) for b in bonds]
        healthy_nbrs = [u for u in nbr_us if u is not None and 0.010 <= u <= 0.25]
        u_nbr = _neighbor_u_median(key)
        u_peer = peer_u_median.get(current_elem)
        has_on_atom_rescue = u_val <= 0.005 and fb is not None and fb.max_on_atom_height >= 2.0
        has_negative_u_rescue = u_val <= 0.001 and degree >= 1 and len(healthy_nbrs) >= 1
        # Detect metal-like coordination environment: either >=2 long bonds (>=1.85 A) OR a
        # heavy-halide/chalcogenide/pnictogen contact at 2.20-2.95 A (beyond the 2.40 A organic
        # non-metal bond cap, typical for M-I / M-Br / M-Cl / M-S / M-P like Zn-I at 2.52 A).
        heavy_lig_us: list[float] = []
        if (
            _hl_cell is not None
            and _hl_ops is not None
            and current_elem not in METALS
            and u_val <= 0.55 * model_u_median
        ):
            af = (float(atom.x), float(atom.y), float(atom.z))
            for h_lbl, _h_el, h_frac, h_u in heavy_ligand_atoms:
                if h_lbl == key:
                    continue
                d_hl = sym_periodic_distance(_hl_cell, _hl_ops, af, h_frac)
                if 2.20 <= d_hl <= 2.95:
                    if h_u is not None and math.isfinite(h_u) and 0.005 < h_u < 0.45:
                        heavy_lig_us.append(h_u)
        if heavy_lig_us and u_nbr is None:
            u_nbr = float(_median(heavy_lig_us))
        elif heavy_lig_us and u_nbr is not None:
            u_nbr = max(u_nbr, float(_median(heavy_lig_us)))
        has_metal_like_bonds = (
            (degree >= 2 and sum(1 for b in bonds if b.distance_angstrom >= 1.85) >= 2)
            or bool(heavy_lig_us)
            or any(
                b.neighbor_element in _heavy_ligand_els
                and 2.20 <= b.distance_angstrom <= 2.95
                for b in bonds
            )
        )
        has_global_collapse_rescue = (
            has_refined_u
            and u_val <= max(0.015, 0.25 * model_u_median)
            and (
                (u_nbr is not None and u_val / u_nbr <= 0.35)
                or (u_peer is not None and u_val / u_peer <= 0.30)
            )
            and ((fb is not None and fb.max_on_atom_height >= 1.5) or u_val <= max(0.005, 0.15 * model_u_median))
        )
        # Local neighbor-relative collapse rescue: catches mobile/peripheral misassigned metals
        # (e.g. peripheral Zn modeled as O with U=0.05 bonded to I with U=0.34 -> ratio 0.15 <= 0.28).
        has_local_neighbor_collapse_rescue = (
            has_refined_u
            and u_nbr is not None
            and u_val / u_nbr <= 0.28
            and u_val <= 0.55 * model_u_median
            and (has_metal_like_bonds or (fb is not None and fb.max_on_atom_height >= 1.5))
        )
        if (
            has_on_atom_rescue
            or has_negative_u_rescue
            or has_global_collapse_rescue
            or has_local_neighbor_collapse_rescue
        ):
            cur_z = ATOMIC_NUMBERS[current_elem]
            allow_metals_in_pool = (
                (current_elem in METALS)
                or (cur_z >= 15)
                or (
                    has_metal_like_bonds
                    and (
                        u_val <= max(0.010, 0.20 * model_u_median)
                        or (u_nbr is not None and u_val / u_nbr <= 0.28 and u_val <= 0.55 * model_u_median)
                    )
                )
            )
            heavier_candidates = sorted(
                (
                    e
                    for e in candidate_elements
                    if e != "H"
                    and ATOMIC_NUMBERS[e] > cur_z
                    and (allow_metals_in_pool or e not in METALS)
                ),
                key=lambda e: ATOMIC_NUMBERS[e],
            )
            if heavier_candidates:
                pred_row = by_id[key]
                prob_by_el = {
                    symbols[p.atomic_number]: p.probability
                    for p in pred_row.topk
                    if p.atomic_number in symbols
                }
                valence_ok = [e for e in heavier_candidates if max_non_h_valence(e) >= degree]
                pool = valence_ok or heavier_candidates
                # Prevent unverified +20e jumps from light atoms (e.g. undeclared Cl modeled as O
                # jumping straight to I Z=53!) unless backed by massive on-atom residual (>=8 e/A^3),
                # strong GNN agreement (>=0.30), or verified metal-like coordination geometry.
                max_on_atom = fb.max_on_atom_height if fb is not None else 0.0
                safe_pool = [
                    e
                    for e in pool
                    if (ATOMIC_NUMBERS[e] - cur_z <= 20)
                    or max_on_atom >= 8.0
                    or prob_by_el.get(e, 0.0) >= 0.30
                    or (cur_z >= 15)
                    or (e in METALS and has_metal_like_bonds)
                ]
                if not safe_pool:
                    continue
                heavier_ranked = sorted(
                    safe_pool,
                    key=lambda e: (-prob_by_el.get(e, 0.0), ATOMIC_NUMBERS[e]),
                )
                # True period-3 nonmetals (Si=14, P=15, S=16, Cl=17) — never Br(35)/I(53)!
                period3_pool = [e for e in safe_pool if 14 <= ATOMIC_NUMBERS[e] <= 18]
                metal_pool = [e for e in safe_pool if e in METALS]
                if prob_by_el.get(heavier_ranked[0], 0.0) >= 0.05:
                    rescued_under_assigned[key] = heavier_ranked[0]
                elif has_metal_like_bonds and metal_pool and (u_nbr is not None and u_val / u_nbr <= 0.28):
                    rescued_under_assigned[key] = metal_pool[0]
                elif period3_pool and (max_on_atom >= 4.0 or u_val <= 0.002):
                    rescued_under_assigned[key] = period3_pool[0]
                elif ATOMIC_NUMBERS[safe_pool[0]] - cur_z <= 12 or has_metal_like_bonds:
                    rescued_under_assigned[key] = safe_pool[0]

    _werner_metals = frozenset(("Zn", "Cd", "Hg", "Cu", "Ni", "Co", "Fe", "Mn", "Ag", "Cr"))
    _halogens = frozenset(("F", "Cl", "Br", "I"))
    cand_set = set(candidate_elements)

    def _clean_organic_bonds(site_key: str) -> list:
        """Angle-deduplicated (>=75 deg) covalent organic bonds (1.18-1.72 A, non-metal Z<=17)."""
        raw = [
            b
            for b in density.atom_bond_vectors.get(site_key, ())
            if 1.18 <= b.distance_angstrom <= 1.72
            and b.neighbor_element not in METALS
            and ATOMIC_NUMBERS.get(b.neighbor_element, 6) <= 17
        ]
        raw.sort(key=lambda b: b.distance_angstrom)
        kept = []
        for b in raw:
            bx, by, bz = b.vector_cart
            bn = math.sqrt(bx * bx + by * by + bz * bz)
            if bn <= 1e-9:
                continue
            ux, uy, uz = bx / bn, by / bn, bz / bn
            dup = False
            for kb, (kux, kuy, kuz) in kept:
                dot = max(-1.0, min(1.0, ux * kux + uy * kuy + uz * kuz))
                if math.degrees(math.acos(dot)) < 75.0:
                    dup = True
                    break
            if not dup:
                kept.append((b, (ux, uy, uz)))
        return kept

    physics_vetoed: list[dict] = []
    chem_prior_vetoed: list[dict] = []
    werner_donor_adjustments: list[dict] = []
    for atom in atoms_model.atoms:
        key = atom.label
        current_elem = atoms_model.element_of(atom)
        pred = by_id[key]
        if key in locked_set or key in edge_provisional or current_elem == "H":
            final_overrides[key] = current_elem
            continue
        if key in dense_locked_sites:
            # Dense sites skip truncated GNN inference, but still allow physics-verified collapsed-U rescue.
            final_overrides[key] = rescued_under_assigned.get(key, current_elem)
            continue
        if use_adaptive:
            chosen = proposal.overrides[key]
        elif protocol_choices and key in protocol_choices:
            chosen = protocol_choices[key]
        else:
            chosen = symbols[pred.topk[0].atomic_number]

        # Enforce minimum_probability gate for non-locked element changes.
        if chosen != current_elem and pred.topk[0].probability < policy.minimum_probability:
            chosen = current_elem

        # Apply physical on-atom residual + collapsed-Uiso rescue when CrystalX kept the too-light element.
        if key in rescued_under_assigned and chosen == current_elem:
            chosen = rescued_under_assigned[key]

        # Universal scale-invariant X-ray scattering-power guard against large |delta_Z| >= 5 GNN
        # hallucinations (works identically at 100 K small molecules and 300 K macromolecular cages):
        # - Light (Z<=10) -> Heavy (Z>=15): requires genuinely depressed Uiso (<= 0.40*U_model or
        #   <= 0.55*U_nbr or <= 0.025) or strong positive on-atom density (>= 2.0 e/A^3).
        # - Heavy (Z>=15) -> Light (Z<=10): tiered over-assignment Uiso threshold (dz <= -15 requires
        #   >= max(0.38, 2.8*U_model); moderate -15 < dz <= -5 requires >= max(0.28, 2.2*U_model))
        #   AND elevated vs bonded neighbors & same-element peers so peripheral real heavy atoms
        #   are never erroneously demoted to C/N/O.
        # - Heavy (Z>=15) <-> Heavy (Z>=15) (e.g. Zn <-> I): only veto when Uiso actively contradicts
        #   the proposed direction (e.g. upward jump when U > 1.35*U_nbr or downward drop when U < 0.75*U_nbr).
        fb = density.atom_feedback.get(key)
        u_val = u_by_label.get(key)
        if (
            has_refined_u
            and chosen != current_elem
            and key not in rescued_under_assigned
            and u_val is not None
            and math.isfinite(u_val)
        ):
            cur_z = ATOMIC_NUMBERS[current_elem]
            new_z = ATOMIC_NUMBERS[chosen]
            dz = new_z - cur_z
            if abs(dz) >= 5:
                u_nbr = _neighbor_u_median(key)
                u_peer = peer_u_median.get(current_elem)
                u_target_peer = peer_u_median.get(chosen)
                both_heavy = cur_z >= 15 and new_z >= 15
                if both_heavy:
                    if dz > 0:
                        # Heavy -> Heavier (e.g. Zn -> I): allow unless U is abnormally HIGH vs neighbors/target peers.
                        contradicted = (
                            (u_nbr is not None and u_val > 1.35 * u_nbr)
                            or (u_target_peer is not None and u_val > 1.80 * u_target_peer)
                            or u_val > max(0.28, 2.2 * model_u_median)
                        )
                        supported_by_density = not contradicted
                    else:
                        # Heavier -> Lighter heavy (e.g. I -> Zn): allow unless U is abnormally LOW vs neighbors.
                        contradicted = (
                            u_val <= 0.020
                            or (u_nbr is not None and u_val < 0.75 * u_nbr)
                            or (u_peer is not None and u_val < 0.70 * u_peer)
                        )
                        supported_by_density = not contradicted
                elif dz >= 5:
                    # Light -> Heavy (e.g. C/N/O -> S/Cl/Zn/Br/I): strict electron-density evidence required!
                    supported_by_density = (
                        u_val <= min(0.025, 0.50 * model_u_median)
                        or u_val <= 0.40 * model_u_median
                        or (u_nbr is not None and u_val / u_nbr <= 0.55)
                        or (u_peer is not None and u_val / u_peer <= 0.45)
                        or (fb is not None and fb.max_on_atom_height >= 2.0)
                    )
                else:
                    # Heavy -> Light: tiered by |dz| since a >=15e misassignment explodes U dramatically.
                    u_floor = max(0.38, 2.80 * model_u_median) if dz <= -15 else max(0.28, 2.20 * model_u_median)
                    supported_by_density = (
                        u_val >= u_floor
                        and (u_nbr is None or u_val / u_nbr >= 1.85)
                        and (u_peer is None or u_val / u_peer >= 1.85)
                    )
                if not supported_by_density:
                    fallback_el = current_elem
                    for alt in pred.topk:
                        alt_sym = symbols.get(alt.atomic_number)
                        if (
                            alt_sym is not None
                            and abs(alt.atomic_number - cur_z) <= 3
                            and alt.probability >= policy.minimum_probability
                        ):
                            fallback_el = alt_sym
                            break
                    physics_vetoed.append(
                        {
                            "site_id": key,
                            "current_element": current_elem,
                            "vetoed_element": chosen,
                            "fallback_element": fallback_el,
                            "u_iso": round(float(u_val), 5),
                            "u_nbr_median": round(float(u_nbr), 5) if u_nbr is not None else None,
                            "u_peer_median": round(float(u_peer), 5) if u_peer is not None else None,
                            "delta_z": dz,
                        }
                    )
                    chosen = fallback_el

        # General Chemical-Prior Guard 1: Organic Covalent Valence Check (angle-deduplicated bonds).
        # Prevents chemically impossible assignments such as 3- or 4-coordinate organic O,
        # 2+-coordinate covalent organic halogens, or planar/aromatic 4-coordinate N.
        org_bonds = _clean_organic_bonds(key)
        n_org = len(org_bonds)
        valence_violated = False
        valence_reason = ""
        if chosen == "O" and n_org >= 3:
            valence_violated = True
            valence_reason = f"oxygen_organic_degree_{n_org}"
        elif chosen in _halogens and n_org >= 2:
            valence_violated = True
            valence_reason = f"halogen_organic_degree_{n_org}"
        elif chosen == "N" and (n_org >= 5 or (n_org == 4 and any(b.distance_angstrom < 1.40 for b, _ in org_bonds))):
            valence_violated = True
            valence_reason = f"nitrogen_organic_degree_{n_org}"

        if valence_violated:
            val_fallback = None
            for alt in pred.topk:
                alt_sym = symbols.get(alt.atomic_number)
                if alt_sym is None or alt_sym == chosen or alt_sym not in cand_set:
                    continue
                if alt_sym == "O" and n_org >= 3:
                    continue
                if alt_sym in _halogens and n_org >= 2:
                    continue
                if alt_sym == "N" and n_org >= 4:
                    continue
                if ATOMIC_NUMBERS[alt_sym] <= 10:
                    val_fallback = alt_sym
                    break
            if val_fallback is None:
                if "C" in cand_set:
                    val_fallback = "C"
                elif "N" in cand_set and n_org <= 3:
                    val_fallback = "N"
                else:
                    val_fallback = current_elem
            chem_prior_vetoed.append(
                {
                    "site_id": key,
                    "current_element": current_elem,
                    "vetoed_element": chosen,
                    "fallback_element": val_fallback,
                    "reason": valence_reason,
                    "organic_degree": n_org,
                }
            )
            chosen = val_fallback

        # General Chemical-Prior Guard 2: Werner Metal Coordination-Donor sp2 Ring Prior.
        # For planar eta1-sp2 aromatic/imine donors (e.g. pyridine/pyrazine N) coordinated to a
        # Werner metal (Zn/Cd/Cu/Ni/Co/Fe/Mn/Ag/Cr) at 1.80-2.42 A with exact organic degree 2
        # (106-132 deg, exterior bisector aligned with M-X), combine coordination geometry with
        # local Uiso ratio against the two bonded organic neighbors so true pyridine N is never
        # flipped to carbanion C or trigonal-planar oxonium O+ while genuine organometallic M-Ph
        # carbanions stay C.
        if (
            has_refined_u
            and "N" in cand_set
            and n_org == 2
            and chosen in {"C", "O"}
            and current_elem in {"C", "N", "O"}
            and u_val is not None
            and math.isfinite(u_val)
        ):
            m_bonds_w = [
                b
                for b in density.atom_bond_vectors.get(key, ())
                if b.neighbor_element in _werner_metals and 1.80 <= b.distance_angstrom <= 2.42
            ]
            if m_bonds_w:
                (b1, u1), (b2, u2) = org_bonds[0], org_bonds[1]
                if 1.18 <= b1.distance_angstrom <= 1.58 and 1.18 <= b2.distance_angstrom <= 1.58:
                    dot12 = max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2]))
                    ang12 = math.degrees(math.acos(dot12))
                    bx, by, bz = -(u1[0] + u2[0]), -(u1[1] + u2[1]), -(u1[2] + u2[2])
                    bn = math.sqrt(bx * bx + by * by + bz * bz)
                    if 106.0 <= ang12 <= 132.0 and bn > 0.2:
                        bx, by, bz = bx / bn, by / bn, bz / bn
                        mb = min(m_bonds_w, key=lambda b: b.distance_angstrom)
                        mx, my, mz = mb.vector_cart
                        mn = math.sqrt(mx * mx + my * my + mz * mz)
                        if mn > 1e-9:
                            mdot = max(-1.0, min(1.0, (mx * bx + my * by + mz * bz) / mn))
                            m_ang = math.degrees(math.acos(mdot))
                            if m_ang <= 34.0:
                                org_us = [
                                    u_by_label.get(b.neighbor_site_id)
                                    for b, _ in org_bonds
                                ]
                                healthy_org_us = [
                                    u for u in org_us if u is not None and math.isfinite(u) and 0.005 < u < 0.35
                                ]
                                u_org_nbr = float(_median(healthy_org_us)) if healthy_org_us else None
                                if current_elem == "N" and chosen == "C" and (u_org_nbr is None or u_val <= 1.25 * u_org_nbr):
                                    chosen = "N"
                                    werner_donor_adjustments.append(
                                        {
                                            "site_id": key,
                                            "action": "protected_werner_sp2_N_vs_C",
                                            "metal": mb.neighbor_site_id,
                                            "metal_dist_a": round(mb.distance_angstrom, 3),
                                            "u_iso": round(float(u_val), 5),
                                            "u_org_nbr": round(float(u_org_nbr), 5) if u_org_nbr is not None else None,
                                        }
                                    )
                                elif current_elem == "N" and chosen == "O" and (u_org_nbr is None or u_val >= 0.72 * u_org_nbr):
                                    chosen = "N"
                                    werner_donor_adjustments.append(
                                        {
                                            "site_id": key,
                                            "action": "protected_werner_sp2_N_vs_O",
                                            "metal": mb.neighbor_site_id,
                                            "metal_dist_a": round(mb.distance_angstrom, 3),
                                            "u_iso": round(float(u_val), 5),
                                            "u_org_nbr": round(float(u_org_nbr), 5) if u_org_nbr is not None else None,
                                        }
                                    )
                                elif current_elem == "C" and chosen == "C" and u_org_nbr is not None and u_val <= 0.85 * u_org_nbr:
                                    chosen = "N"
                                    werner_donor_adjustments.append(
                                        {
                                            "site_id": key,
                                            "action": "upgraded_werner_sp2_C_to_N",
                                            "metal": mb.neighbor_site_id,
                                            "metal_dist_a": round(mb.distance_angstrom, 3),
                                            "u_iso": round(float(u_val), 5),
                                            "u_org_nbr": round(float(u_org_nbr), 5),
                                        }
                                    )
                                elif current_elem == "O" and chosen == "O" and u_org_nbr is not None and u_val >= 1.20 * u_org_nbr:
                                    chosen = "N"
                                    werner_donor_adjustments.append(
                                        {
                                            "site_id": key,
                                            "action": "corrected_werner_sp2_O_to_N",
                                            "metal": mb.neighbor_site_id,
                                            "metal_dist_a": round(mb.distance_angstrom, 3),
                                            "u_iso": round(float(u_val), 5),
                                            "u_org_nbr": round(float(u_org_nbr), 5),
                                        }
                                    )

        # Attach Block 2 on-atom residual evidence (<0.5 A) to audit; when U checks
        # are active and a strong on-atom positive peak exists, surface heavier runner-up.
        if fb is not None:
            heavier = [
                {"element": symbols[p.atomic_number], "probability": p.probability}
                for p in pred.topk
                if p.atomic_number in symbols and p.atomic_number > ATOMIC_NUMBERS[current_elem]
            ]
            feedback_notes.append(
                {
                    "site_id": key,
                    "current_element": current_elem,
                    "chosen_element": chosen,
                    "max_on_atom_height": fb.max_on_atom_height,
                    "min_distance_angstrom": fb.min_distance_angstrom,
                    "rescued_from_collapsed_u": key in rescued_under_assigned,
                    "heavier_alternatives": heavier,
                }
            )
        final_overrides[key] = chosen

    truncated = int(getattr(assignment.result, "truncated_nodes", 0) or 0)
    evidence = {
        **proposal.evidence,
        "mode": "atoms_only_32a",
        "backend_method": backend_method,
        "q_peaks_included": False,
        "context_radius_angstrom": provenance.get("context_radius_angstrom", policy.context_radius_angstrom),
        "site_retention": provenance.get("site_retention", policy.site_retention),
        "max_truncated_nodes": truncated,
        "neighbor_cap_dry_run": neighbor_check.to_dict(),
        "edge_provisional_site_ids": sorted(edge_provisional),
        "newly_confirmed_site_ids": sorted(newly_confirmed),
        "maturity_streaks": dict(next_maturity_streaks),
        "on_atom_feedback_notes": feedback_notes,
        "physics_vetoed_count": len(physics_vetoed),
        "physics_vetoed_samples": physics_vetoed[:20],
        "chem_prior_vetoed_count": len(chem_prior_vetoed),
        "chem_prior_vetoed_samples": chem_prior_vetoed[:20],
        "werner_donor_adjustments_count": len(werner_donor_adjustments),
        "werner_donor_adjustments_samples": werner_donor_adjustments[:20],
        "rescued_under_assigned_count": len(rescued_under_assigned),
        "orbit_multiplicities": provenance.get("retained_orbit_multiplicities"),
        "fixed_occupancy_cell_total": provenance.get("fixed_occupancy_cell_total"),
    }
    return BlockAssignmentProposal(
        element_overrides=final_overrides,
        adaptive_state=proposal.state,
        assignment=assignment,
        inference_executed=True,
        edge_provisional_ids=tuple(sorted(edge_provisional)),
        newly_confirmed_ids=tuple(sorted(newly_confirmed)),
        max_truncated_nodes=truncated,
        atoms_only_model_path=atoms_only_path,
        evidence=evidence,
    )


def apply_ledger_edits(
    model: ResFile,
    destination: Path,
    *,
    element_overrides: dict[str, str],
    add_sites: tuple[ProvisionalSiteProposal, ...] = (),
    candidate_elements: tuple[str, ...],
    locked_sites: tuple[str, ...] = (),
    allow_anisotropic_metals: bool = False,
) -> dict:
    """Apply Block 4 element updates and append Block 3 provisional C sites."""
    existing = {atom.label: atom for atom in model.atoms}
    choices = {atom.label: model.element_of(atom) for atom in model.atoms}
    if element_overrides:
        if not set(element_overrides) <= set(existing):
            raise ReconstructionBlocked("invalid_explicit_assignment_policy_override")
        if any(
            elem != model.element_of(existing[key])
            and elem not in candidate_elements
            and elem != "H"
            for key, elem in element_overrides.items()
        ):
            raise ReconstructionBlocked("invalid_explicit_assignment_policy_override")
        choices.update(element_overrides)

    # Preserve hydrogens and locked sites unconditionally.
    for key, atom in existing.items():
        if model.element_of(atom) == "H":
            choices[key] = "H"
    for key in locked_sites:
        if key in existing:
            choices[key] = model.element_of(existing[key])

    sfac = list(model.header.sfac)
    used_elements = set(choices.values()) | {item.placeholder_element for item in add_sites}
    for elem in (*candidate_elements, *(item.placeholder_element for item in add_sites)):
        if elem in used_elements and elem not in sfac:
            sfac.append(elem)

    changes: list[dict] = []
    output: list[str] = []
    injected = False
    for line in logical_lines(model.source):
        if line.instruction == "END":
            break
        tokens = line.tokens
        if line.instruction == "SFAC":
            if injected:
                raise ReconstructionBlocked("multiple_sfac_instructions_need_an_explicit_adapter")
            output.extend(shelx_continuation_rows(["SFAC", *sfac]))
            injected = True
        elif tokens and tokens[0] in existing:
            if len(tokens) != 7 and not (
                len(tokens) == 12
                and allow_anisotropic_metals
                and model.element_of(existing[tokens[0]]) in METALS
            ):
                raise ReconstructionBlocked("element_assignment_supports_isotropic_initial_models_only")
            key = tokens[0]
            old_elem = model.element_of(existing[key])
            new_elem = choices[key]
            if new_elem != old_elem:
                changes.append({"site_id": key, "from": old_elem, "to": new_elem})
            tokens[1] = str(sfac.index(new_elem) + 1)
            if len(tokens) == 12 and new_elem not in METALS:
                val = displacement_value(model, existing[key])
                if val is None:
                    raise ReconstructionBlocked("anisotropic_retyped_site_has_no_finite_ueq")
                tokens = tokens[:6] + [f"{val:.8f}"]
            output.extend(shelx_continuation_rows(tokens))
        elif line.instruction == "HKLF":
            for proposal in add_sites:
                elem = proposal.placeholder_element
                x, y, z = proposal.fractional
                output.append(
                    f"{proposal.site_id} {sfac.index(elem) + 1} {x:.8f} {y:.8f} {z:.8f} 11 0.05"
                )
                changes.append(
                    {
                        "site_id": proposal.site_id,
                        "peak_id": proposal.raw_peak_label,
                        "ledger_id": proposal.ledger_id,
                        "from": "Q_PEAK",
                        "to": elem,
                        "provisional_placeholder": True,
                    }
                )
            output.extend(line.raw_lines)
            break
        elif tokens and _Q_LABEL.fullmatch(tokens[0]):
            continue
        elif line.instruction == "UNIT" and len(sfac) != len(model.header.sfac):
            output.extend(
                shelx_continuation_rows([*line.tokens, *(["0"] * (len(sfac) - len(model.header.sfac)))])
            )
        else:
            output.extend(line.raw_lines)

    if not injected:
        raise ReconstructionBlocked("sfac_required_for_element_assignment")
    destination.write_text("\n".join(output) + "\nEND\n", encoding="utf-8")
    checked_res(destination, allow_anisotropic=allow_anisotropic_metals)
    return {
        "changes": changes,
        "probabilities_calibrated": False,
        "geometry_checked": True,
        "q_peaks_fed_to_crystalx": False,
        "candidate_elements": candidate_elements,
        "new_sfac_types": tuple(sfac[len(model.header.sfac):]),
        "unit_new_type_counts": "zero_placeholders_not_inferred_composition",
    }
