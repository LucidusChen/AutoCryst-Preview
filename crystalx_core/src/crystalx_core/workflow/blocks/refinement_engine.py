"""Block 5: Refinement dispatch (SHELXL and cctbx_native) and initial baseline fit.

Preserves separate truthful invocation records for SHELXL external tools versus
the isolated ``cctbx_native`` worker, and adds an explicit baseline refinement
of the unmodified initial seed before round 1 under ``ledger_v1``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path

from crystalx_core.refinement.cycle import (
    FileRefinementResult,
    METALS,
    cell_values,
    checked_res,
    periodic_distance,
    refine_file,
)
from crystalx_core.tools.runner import CancelToken, ResourceLimits
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from crystalx_core.workspace.hashing import sha256_file

__all__ = [
    "RefinementSpec",
    "RefinementOutcome",
    "BaselineFitRecord",
    "compute_displacements",
    "run_refinement",
    "run_baseline_refinement",
]


@dataclass(frozen=True)
class RefinementSpec:
    """Typed refinement controls passed into Block 5."""

    cycles: int = 4
    plan_peaks: int = 20
    fourier_map: int = 2
    method: str = "ls"
    isotropic: bool = True
    anisotropic_metals: bool = False
    damp_factor: float | None = None
    damp_shift_esd_limit: float = 15.0
    locked_sites: tuple[str, ...] = ()
    use_free_flags: bool = False
    timeout_s: float = 300.0
    displacement_threshold_angstrom: float = 0.5
    max_net_shift_angstrom: float | None = None


@dataclass(frozen=True)
class RefinementOutcome:
    """Block 5 output wrapping ``FileRefinementResult`` with displacement metrics."""

    result: FileRefinementResult
    displacements: dict
    over_limit_site_ids: tuple[str, ...]


@dataclass(frozen=True)
class BaselineFitRecord:
    """Recorded fit of the unmodified initial model before round 1."""

    r1: float
    wr2: float | None
    goof: float | None
    n_reflections: int | None
    n_parameters: int | None
    input_model_sha256: str
    refined_model_sha256: str
    refined_model_path: str
    method: str
    fourier_map: int
    listed_peak_count: int
    heavy_atom_scattering_share: float | None
    initial_q_peaks_captured: int

    def to_dict(self) -> dict:
        return asdict(self)


def compute_displacements(
    before_path: Path,
    after_path: Path,
    *,
    locked_sites: tuple[str, ...] = (),
    threshold_angstrom: float = 0.5,
    rejection_limit_angstrom: float | None = None,
    allow_anisotropic_metals: bool = False,
) -> tuple[dict, tuple[str, ...]]:
    """Measure periodic same-site Cartesian shifts from proposed to refined model."""
    before_model = checked_res(before_path, allow_anisotropic=allow_anisotropic_metals)
    after_model = checked_res(after_path, allow_anisotropic=allow_anisotropic_metals)
    if any(
        atom.is_anisotropic and model.element_of(atom) not in METALS
        for model in (before_model, after_model)
        for atom in model.atoms
    ):
        raise ReconstructionBlocked("anisotropic_nonmetal_outside_explicit_metal_policy")
    before_atoms = {atom.label: atom for atom in before_model.atoms}
    cell = cell_values(before_model.header.cell)
    shifts = {
        atom.label: periodic_distance(
            cell,
            (before_atoms[atom.label].x, before_atoms[atom.label].y, before_atoms[atom.label].z),
            (atom.x, atom.y, atom.z),
        )
        for atom in after_model.atoms
        if atom.label in before_atoms
    }
    over_limit = tuple(
        sorted(key for key, value in shifts.items() if rejection_limit_angstrom is not None and value > rejection_limit_angstrom)
    )
    record = {
        "maximum_angstrom": max(shifts.values(), default=None),
        "threshold_angstrom": threshold_angstrom,
        "above_threshold_site_ids": sorted(key for key, value in shifts.items() if value > threshold_angstrom),
        "above_threshold_count": sum(value > threshold_angstrom for value in shifts.values()),
        "compared_site_count": len(shifts),
        "scope": "proposed_model_to_refined_model_periodic_same_site_ids",
        "fixed_site_ids": locked_sites,
        "diagnostic_only": rejection_limit_angstrom is None,
        "rejection_limit_angstrom": rejection_limit_angstrom,
        "over_rejection_limit_site_ids": list(over_limit),
    }
    return record, over_limit


def run_refinement(
    model_path: Path,
    hkl_path: Path,
    *,
    directory: Path,
    spec: RefinementSpec,
    adapter=None,
    refiner=None,
    cancel: CancelToken,
) -> RefinementOutcome:
    """Invoke SHELXL or ``NativeFileRefiner`` and compute periodic site displacements."""
    callable_refiner = refiner or refine_file
    kwargs = dict(
        model_path=model_path,
        hkl_path=hkl_path,
        directory=directory,
        adapter=adapter,
        cycles=spec.cycles,
        plan_peaks=spec.plan_peaks,
        fourier_map=spec.fourier_map,
        anisotropic_metals=spec.anisotropic_metals,
        method=spec.method,
        damp_factor=spec.damp_factor,
        damp_shift_esd_limit=spec.damp_shift_esd_limit,
        timeout_s=spec.timeout_s,
        cancel=cancel,
        locked_sites=spec.locked_sites,
        limits=ResourceLimits(
            cpu_seconds=max(1, math.ceil(spec.timeout_s * (os.cpu_count() or 1))),
            max_file_bytes=128 * 1024 * 1024,
            max_open_files=256,
        ),
    )
    if spec.use_free_flags:
        kwargs["use_free_flags"] = True
    if not spec.isotropic:
        kwargs["isotropic"] = False
    result = callable_refiner(**kwargs)
    displacements, over_limit = compute_displacements(
        model_path,
        result.model_path,
        locked_sites=spec.locked_sites,
        threshold_angstrom=spec.displacement_threshold_angstrom,
        rejection_limit_angstrom=spec.max_net_shift_angstrom,
        allow_anisotropic_metals=spec.anisotropic_metals,
    )
    return RefinementOutcome(result=result, displacements=displacements, over_limit_site_ids=over_limit)


def run_baseline_refinement(
    model_path: Path,
    hkl_path: Path,
    *,
    directory: Path,
    workspace_root: Path,
    spec: RefinementSpec,
    adapter=None,
    refiner=None,
    cancel: CancelToken,
    heavy_atom_share: float | None = None,
    initial_q_peaks_captured: int = 0,
) -> tuple[FileRefinementResult, BaselineFitRecord]:
    """Refine the unmodified initial seed before round 1 to establish a round-0 baseline."""
    from dataclasses import replace

    input_sha = sha256_file(model_path)
    base_name = getattr(refiner, "directory_name", "shelxl")
    subdir = directory / base_name
    try:
        outcome = run_refinement(
            model_path,
            hkl_path,
            directory=subdir,
            spec=spec,
            adapter=adapter,
            refiner=refiner,
            cancel=cancel,
        )
    except ReconstructionBlocked as err:
        if (
            refiner is not None
            or spec.method != "ls"
            or spec.damp_factor is not None
            or str(err) != "r1_missing_or_invalid_no_stability_assessment_possible"
        ):
            raise
        # Undamped SHELXL L.S. can hit REFINEMENT UNSTABLE on sparse/unscaled initial seeds
        # (e.g. initial FVAR 1.0 far from true OSF); retry with explicit damping before blocking.
        damped_spec = replace(spec, damp_factor=1000.0, damp_shift_esd_limit=5.0)
        try:
            outcome = run_refinement(
                model_path,
                hkl_path,
                directory=directory / f"{base_name}-damped",
                spec=damped_spec,
                adapter=adapter,
                refiner=refiner,
                cancel=cancel,
            )
        except ReconstructionBlocked as err2:
            if str(err2) != "r1_missing_or_invalid_no_stability_assessment_possible":
                raise
            cgls_spec = replace(spec, method="cgls", damp_factor=None)
            outcome = run_refinement(
                model_path,
                hkl_path,
                directory=directory / f"{base_name}-cgls",
                spec=cgls_spec,
                adapter=adapter,
                refiner=refiner,
                cancel=cancel,
            )
    returned = checked_res(outcome.result.model_path, allow_anisotropic=spec.anisotropic_metals)
    record = BaselineFitRecord(
        r1=outcome.result.r1,
        wr2=outcome.result.wr2,
        goof=outcome.result.goof,
        n_reflections=outcome.result.n_reflections,
        n_parameters=outcome.result.n_parameters,
        input_model_sha256=input_sha,
        refined_model_sha256=sha256_file(outcome.result.model_path),
        refined_model_path=str(outcome.result.model_path.relative_to(workspace_root)),
        method=outcome.result.method,
        fourier_map=outcome.result.fourier_map,
        listed_peak_count=len(returned.q_peaks),
        heavy_atom_scattering_share=heavy_atom_share,
        initial_q_peaks_captured=initial_q_peaks_captured,
    )
    return outcome.result, record
