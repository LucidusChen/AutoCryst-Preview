"""Opt-in SHELXS tangent expansion from independently generated metal sites.

TEXP na nH Ek: na is the reflection/phase seed count, nH the retained first
heavy atoms. This is a preparation step, not fixed-coordinate refinement.
Command semantics: Sheldrick's SHELXS command reference (university mirror):
https://www.juergenkopf.de/doc/shelxs/reference.html#TEXP
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

from crystalx_core._serde import to_jsonable
from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.errors import CrystalXError
from crystalx_core.io.shelx_reader import logical_lines, read_ins_header
from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.cycle import METALS, pinned_bytes, setting_key
from crystalx_core.tools.adapter import ExternalToolAdapter
from crystalx_core.workspace.hashing import sha256_file
from crystalx_core.workflow.reconstruction import ReconstructionBlocked


def metal_seed_text(source: Path, original_ins: Path, *, phase_count: int,
                    ek: float, seed_elements: tuple[str, ...] = ()):
    """Return only metadata and typed automatic metals, never answer atoms."""
    if type(phase_count) is not int or not 1 <= phase_count <= 10000:
        raise ValueError("TEXP reflection seed count must be in [1,10000]")
    if type(ek) not in (int, float) or not math.isfinite(ek) or ek <= 0:
        raise ValueError("TEXP E threshold must be finite and positive")
    model = read_res(source)
    if any(line.instruction == "DISP" for path in (source, original_ins)
           for line in logical_lines(path)):
        raise ReconstructionBlocked("texp_dispersion_overrides_require_explicit_shelxs_sfac_conversion")
    declared = set(read_ins_header(original_ins).sfac) & METALS
    requested = set(seed_elements) if seed_elements else declared
    if not requested <= declared:
        raise ReconstructionBlocked("texp_metals_must_be_declared_in_original_ins")
    if (model.warnings or not model.header.cell or model.header.latt is None
            or model.header.hklf_format != 4 or not model.header.unit
            or len(model.header.unit) != len(model.header.sfac)):
        raise ReconstructionBlocked("texp_requires_supported_hklf4_initial_metadata")
    if any(ATOMIC_NUMBERS[e] > 94 for e in model.header.sfac):
        raise ReconstructionBlocked("texp_shelxs_scattering_table_supports_first_94_elements_only")
    if any(not math.isfinite(n) or n < 0 for n in model.header.unit):
        raise ReconstructionBlocked("texp_invalid_declared_unit_counts")
    if any(line.instruction in {"TWIN", "BASF", "MERG", "OMIT", "SHEL"}
           for line in logical_lines(source)):
        raise ReconstructionBlocked("texp_initial_data_masks_or_twinning_require_separate_support")
    if any(a.part not in (None, 0) or a.residue is not None or a.afix not in (None, 0)
           or len(a.u_values) not in (1, 2)
           or any(not math.isfinite(v) for v in (a.x, a.y, a.z, a.occupancy_code, *a.u_values))
           or any(not -5 < v < 5 for v in (a.x, a.y, a.z)) for a in model.atoms):
        raise ReconstructionBlocked("texp_initial_disorder_or_parameterization_unsupported")
    metals = [a for a in model.atoms if model.element_of(a) in requested]
    if not metals:
        raise ReconstructionBlocked("texp_no_declared_metal_sites_in_automatic_initial")
    if len({a.label.casefold() for a in metals}) != len(metals):
        raise ReconstructionBlocked("texp_duplicate_metal_site_identity")
    # Commands capable of carrying an author model/restraints/phases are never copied.
    keep = {"TITL", "CELL", "ZERR", "LATT", "SYMM", "SFAC", "UNIT"}
    lines = [line.text for line in logical_lines(source) if line.instruction in keep]
    lines.append(f"TEXP {phase_count} {len(metals)} {ek:.10g}")
    for atom in metals:
        # Preserve SHELX special-position occupancy. Dummy U is not a refined estimate.
        lines.append(f"{atom.label} {atom.sfac_index} {atom.x:.10g} {atom.y:.10g} "
                     f"{atom.z:.10g} {atom.occupancy_code:.10g} 0.05")
    lines += ["HKLF 4", "END"]
    return "\n".join(lines) + "\n", {
        "phase_count": phase_count, "ek": ek, "retained_first_heavy_count": len(metals),
        "seed_site_ids": [a.label for a in metals],
        "seed_element_counts": {e: sum(model.element_of(a) == e for a in metals)
                                for e in sorted({model.element_of(a) for a in metals})},
        "discarded_nonmetal_site_count": len(model.atoms) - len(metals),
        "automatic_initial_sha256": model.sha256,
        "original_ins_sha256": sha256_file(original_ins),
        "source": "typed_automatic_initial_only", "expert_used": False,
        "phase_seed_count_is_not_atom_count": True,
        "fewer_than_five_seed_sites": len(metals) < 5,
        "coordinate_constraints_after_expansion": False,
    }


def execute_metal_tangent(*, source: Path, paired_hkl: Path, original_ins: Path,
        directory: Path, adapter: ExternalToolAdapter, policy, timeout_s: float, cancel, limits):
    """Write a separate invocation/result; keep initial-route provenance intact."""
    if directory.is_symlink() or directory.exists():
        raise ReconstructionBlocked("texp_requires_a_fresh_stage_directory")
    directory.mkdir(parents=True)
    record = {"status": "preparing", "attempted_invocations": 0,
              "scientifically_validated": False, "expert_used": False}
    def save():
        (directory / "result.json").write_text(json.dumps(to_jsonable(record), indent=2, allow_nan=False) + "\n")
    try:
        source_sha, hkl_sha, ins_sha = map(sha256_file, (source, paired_hkl, original_ins))
        for path, digest in ((source, source_sha), (paired_hkl, hkl_sha), (original_ins, ins_sha)):
            pinned_bytes(path, digest, maximum=128 * 1024 * 1024)
        text, evidence = metal_seed_text(source, original_ins, phase_count=policy.texp_phase_count,
                                        ek=policy.texp_ek, seed_elements=policy.texp_seed_elements)
        record.update(evidence)
        instructions, reflections = directory / "texp.ins", directory / "texp.hkl"
        instructions.write_text(text)
        shutil.copyfile(paired_hkl, reflections)
        instruction_sha = sha256_file(instructions)
        command = adapter.build_plan(args=("texp",), cwd=directory, timeout_s=timeout_s,
            expected_outputs=("texp.res",), declared_inputs=("texp.ins", "texp.hkl"),
            label="shelxs_metal_tangent", limits=limits)
        (directory / "command.json").write_text(json.dumps(command.to_record(), indent=2) + "\n")
        record.update(status="running", attempted_invocations=1)
        save()
        outcome, invocation = adapter.invoke(command, log_dir=directory / "logs", cancel=cancel)
        (directory / "invocation.json").write_text(json.dumps(to_jsonable(invocation), indent=2) + "\n")
        if not outcome.succeeded:
            raise ReconstructionBlocked("texp_shelxs_" + outcome.diagnostic.kind.value)
        for path, digest in ((source, source_sha), (paired_hkl, hkl_sha), (original_ins, ins_sha),
                             (instructions, instruction_sha), (reflections, hkl_sha)):
            pinned_bytes(path, digest, maximum=128 * 1024 * 1024)
        output = directory / "texp.res"
        pinned_bytes(output, sha256_file(output))
        expanded = read_res(output)
        if expanded.warnings or (not expanded.atoms and not expanded.q_peaks):
            raise ReconstructionBlocked("texp_output_has_no_supported_sites")
        if setting_key(read_res(source), hkl_sha) != setting_key(expanded, hkl_sha):
            raise ReconstructionBlocked("texp_output_changed_cell_symmetry_or_data_settings")
        record.update(status="ready", output_sha256=expanded.sha256,
                      output_path=str(output), paired_hkl_sha256=hkl_sha,
                      output_atom_count=len(expanded.atoms), output_peak_count=len(expanded.q_peaks))
        save()
        return output, record
    except ReconstructionBlocked as error:
        record.update(status="blocked", blocker=str(error))
        save()
        raise
    except (OSError, ValueError, CrystalXError) as error:
        record.update(status="failed", error_type=type(error).__name__)
        save()
        raise ReconstructionBlocked("texp_unsafe_or_unreadable_stage_artifact") from error
