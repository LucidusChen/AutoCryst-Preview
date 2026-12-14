"""Prospective, resolution-stratified HKLF 4 split and paired growth scoring."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

from crystalx_core.io.shelx_reader import logical_lines
from crystalx_core.io.shelx_res import read_res
from crystalx_core.workflow.reconstruction import ReconstructionBlocked, digest
from crystalx_core.workspace.hashing import sha256_file


def _block(detail):
    raise ReconstructionBlocked("free_set_" + detail)


@dataclass(frozen=True)
class FreeSet:
    work_path: Path
    flagged_path: Path
    work_sha256: str
    flagged_sha256: str
    free: frozenset
    groups: frozenset
    ops: tuple
    split_sha256: str
    systematic_absences_skipped: int = 0
    basis_matrix: tuple[tuple[int, int, int], ...] = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    def group(self, hkl):
        return canonical_group(hkl, self.ops)


def canonical_group(hkl, ops):
    images = [tuple(op.apply_to_hkl(hkl)) for op in ops]
    return min(min(images), min(tuple(-v for v in h) for h in images))


def _group_ops_for_model(parsed, gemmi):
    from crystalx_core.app.reconstruction_runtime_inference import _CENTRING_24

    if not parsed.header.cell or abs(parsed.header.latt or 0) not in _CENTRING_24:
        _block("requires_declared_cell_and_symmetry")
    group = gemmi.GroupOps([gemmi.Op("x,y,z"), *(gemmi.Op(t) for t in parsed.header.symm)])
    group.cen_ops = list(map(list, _CENTRING_24[abs(parsed.header.latt)]))
    group.add_missing_elements()
    if parsed.header.latt > 0:
        group.add_inversion()
    return group


def make_split(ins, hkl, directory, *, seed=42):
    import gemmi
    from crystalx_core.refinement.cycle import cell_values

    parsed = read_res(ins)
    group = _group_ops_for_model(parsed, gemmi)
    instructions = list(logical_lines(ins))
    if [tuple(l.tokens[1:]) for l in instructions if l.instruction == "HKLF"] != [("4",)]:
        _block("requires_unfiltered_untwinned_identity_hklf4")
    if any(l.instruction in {"TWIN", "BASF", "HKLS", "BATCH"} for l in instructions):
        _block("requires_unfiltered_untwinned_identity_hklf4")
    for l in instructions:
        if l.instruction == "MERG":
            code = int(l.tokens[1]) if len(l.tokens) >= 2 and l.tokens[1].lstrip("+-").isdigit() else 2
            if code not in (0, 2):
                _block("requires_unfiltered_untwinned_identity_hklf4")
    ops = tuple(group.sym_ops)
    cell = gemmi.UnitCell(*cell_values(parsed.header.cell))
    if hkl.stat().st_size > 64 * 1024 * 1024:
        _block("reflection_file_too_large")
    raw = hkl.read_bytes()
    rows = []
    groups = set()
    ended = False
    trailer = []
    signed_seen = set()
    repeated = 0
    sys_absent = 0
    for line in raw.decode("ascii").splitlines():
        if not line.strip():
            continue
        if ended:
            keyword = line.split()[0].upper()
            if (
                keyword
                not in {"TITL", "REM", "CELL", "ZERR", "LATT", "SYMM", "SFAC", "UNIT", "TREF", "L.S.", "PLAN", "HKLF", "END"}
                and not keyword.startswith("_")
            ):
                _block("unsupported_trailing_reflection_data")
            trailer.append(line)
            continue
        try:
            index = tuple(int(line[i : i + 4]) for i in (0, 4, 8))
            intensity, sigma = float(line[12:20]), float(line[20:28])
            batch_raw = line[28:32].strip()
            batch = int(batch_raw) if batch_raw else 1
        except ValueError:
            _block("requires_fixed_column_hklf4")
        if line[32:].strip() or not all(map(math.isfinite, (intensity, sigma))):
            _block("unsupported_reflection_record_or_trailing_data")
        if index == (0, 0, 0):
            ended = True
            continue
        if batch == 0:
            batch = 1
        if batch < 0 or sigma <= 0 or batch > 999:
            _block("requires_positive_batch_and_sigma")
        if group.is_systematically_absent(index):
            # Systematic absences are ignored by SHELXL and omitted from LIST 4; retain them
            # with positive batch in the HKL stream (never in free) so SHELXT can still test
            # lower-symmetry subgroups without losing reflections.
            sys_absent += 1
            rows.append((None, line[:28], batch))
            continue
        key = canonical_group(index, ops)
        signed = min(tuple(op.apply_to_hkl(index)) for op in ops)
        repeated += int(signed in signed_seen)
        signed_seen.add(signed)
        groups.add(key)
        rows.append((key, line[:28], batch))
    # Split sorted resolution ranks into ten equal-population strata. Cumulative
    # rounding allocates the exact rounded total across the strata.
    ordered = sorted(groups, key=lambda h: (cell.calculate_1_d2(h), h))
    free = set()
    for i in range(10):
        low, high = len(ordered) * i // 10, len(ordered) * (i + 1) // 10
        count = (high + 10) // 20 - (low + 10) // 20
        ranked = sorted(ordered[low:high], key=lambda h: (digest([seed, *h]), h))
        free.update(ranked[:count])
    if len(free) < 20:
        _block("insufficient_independent_groups_at_five_percent")
    directory.mkdir(exist_ok=False)
    work, flagged = directory / "work.hkl", directory / "flagged.hkl"
    sentinel = "   0   0   0    0.00    0.00   0\n"
    work.write_text("".join(row + f"{b:4d}\n" for g, row, b in rows if g is None or g not in free) + sentinel)
    flagged.write_text("".join(row + f"{(-b if (g is not None and g in free) else b):4d}\n" for g, row, b in rows) + sentinel)
    record = {
        "version": 2,
        "fraction": 0.05,
        "seed": seed,
        "resolution_strata": 10,
        "independent_groups": len(groups),
        "free_groups": sorted(free),
        "observations": len(rows) - sys_absent,
        "total_input_rows": len(rows),
        "systematic_absences_skipped": sys_absent,
        "free_observations": sum(g is not None and g in free for g, _, _ in rows),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "work_sha256": sha256_file(work),
        "flagged_sha256": sha256_file(flagged),
        "minimum_free_groups": 20,
        "trailer_lines_ignored_after_terminator": len(trailer),
        "repeated_native_symmetry_keys": repeated,
    }
    (directory / "split.json").write_text(json.dumps(record, indent=2) + "\n")
    return FreeSet(
        work,
        flagged,
        record["work_sha256"],
        record["flagged_sha256"],
        frozenset(free),
        frozenset(groups),
        ops,
        digest(record),
        systematic_absences_skipped=sys_absent,
    )


def score_result(result, split):
    """Score pinned raw intensities with LIST 4 Fc and the working fitted FVAR."""
    import gemmi
    from statistics import median as _median

    fcf = result.fcf_path
    hashes = dict(result.artifact_sha256s)
    listing = result.model_path.parent / "trial.lst"
    if sha256_file(result.model_path) != hashes.get(result.model_path.name) or result.n_parameters is None:
        _block("model_or_parameter_count_unverified")
    if not fcf or sha256_file(fcf) != hashes.get(fcf.name) or sha256_file(listing) != hashes.get(listing.name):
        _block("metric_artifact_missing_or_changed")
    text = listing.read_text(errors="replace")
    match = re.search(r"R1\(Free\)\s*=.*?and\s+([\d.]+) for all\s+(\d+) data", text)
    if not match:
        _block("native_free_r1_unavailable")
    tags = ["index_h", "index_k", "index_l", "F_squared_calc", "F_squared_meas", "F_squared_sigma", "observed_status"]
    table = gemmi.cif.read_file(str(fcf)).sole_block().find("_refln_", tags)
    # LIST 4 may renormalize its observed column for presentation. On an
    # unconverged model this differs appreciably from the refined working OSF.
    if sha256_file(split.flagged_path) != split.flagged_sha256:
        _block("flagged_observations_changed")
    fvars = [l.tokens for l in logical_lines(result.model_path) if l.instruction == "FVAR"]
    if not fvars or len(fvars[0]) < 2:
        _block("explicit_single_fitted_scale_required")
    try:
        all_fvar_nums = [float(tok) for row in fvars for tok in row[1:]]
    except ValueError:
        _block("invalid_work_scale")
    if not all_fvar_nums or any(not math.isfinite(v) for v in all_fvar_nums) or all_fvar_nums[0] <= 0:
        _block("invalid_work_scale")
    scale = all_fvar_nums[0] ** 2
    if not math.isfinite(scale) or scale <= 0:
        _block("invalid_work_scale")

    def signed_key(h):
        return min(tuple(op.apply_to_hkl(h)) for op in split.ops)

    raw = defaultdict(list)
    for line in split.flagged_path.read_text().splitlines():
        if not line.strip():
            continue
        h = tuple(int(line[i : i + 4]) for i in (0, 4, 8))
        if h == (0, 0, 0):
            break
        if split.group(h) in split.groups:
            raw[signed_key(h)].append((float(line[12:20]), float(line[20:28])))

    # When observations repeat, LIST 4 supplies SHELXL's merged intensities and sigmas.
    # Recover their presentation scale from WORK observations only: prefer exact WORK
    # singletons, and fall back to inverse-variance weighted WORK ratios on high-redundancy
    # datasets that have fewer than 20 singletons.
    presentation = None
    presentation_method = "not_needed"
    if any(len(values) > 1 for values in raw.values()):
        lower, upper, anchors = 0.0, math.inf, 0
        weighted_ratios: list[float] = []
        for row in table:
            h = tuple(int(v) for v in list(row)[:3])
            if split.group(h) in split.free or row[6] == "x":
                continue
            measured = raw.get(signed_key(h), ())
            if not measured:
                continue
            printed = row[4]
            if not re.fullmatch(r"-?\d+\.\d{2}", printed):
                _block("unsupported_list4_print_precision")
            y = float(printed)
            if y <= 0:
                continue
            if len(measured) == 1:
                value = measured[0][0]
                if value > 0:
                    # LIST 4 computes in single precision before decimal formatting.
                    error = 0.005 + abs(y) * 5e-7
                    lower = max(lower, (y - error) / value)
                    upper = min(upper, (y + error) / value)
                    anchors += 1
            else:
                w_sum = sum(1.0 / (s * s) for _v, s in measured if s > 0)
                if w_sum > 0:
                    i_w = sum(v / (s * s) for v, s in measured if s > 0) / w_sum
                    sig_w = math.sqrt(1.0 / w_sum)
                    if i_w > max(0.0, 5.0 * sig_w) and y >= 1.0:
                        weighted_ratios.append(y / i_w)
        if anchors >= 20 and 0 < lower <= upper and math.isfinite(upper):
            presentation = (lower + upper) / 2.0
            presentation_method = "work_singletons"
        elif len(weighted_ratios) >= 20:
            med = _median(weighted_ratios)
            rel_mad = _median([abs(r - med) / med for r in weighted_ratios]) if med > 0 else math.inf
            if med > 0 and math.isfinite(med) and rel_mad <= 0.005:
                presentation = med
                presentation_method = "work_weighted_mean"
            else:
                _block("working_singletons_cannot_certify_list4_observation_scale")
        else:
            _block("working_singletons_cannot_certify_list4_observation_scale")

    groups = set()
    work_terms = []
    contributions = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    seen = set()
    nfree = 0
    for row in table:
        hkl = tuple(int(v) for v in list(row)[:3])
        group = split.group(hkl)
        if group not in split.groups or hkl in seen:
            _block("merged_reflection_identity_mismatch")
        seen.add(hkl)
        groups.add(group)
        calc, obs, sigma = map(float, list(row)[3:6])
        held = group in split.free
        if (row[6] == "x") != held or not all(map(math.isfinite, (calc, obs, sigma))) or calc < 0 or sigma <= 0:
            _block("native_flags_or_intensities_disagree")
        measured = raw.get(signed_key(hkl), ())
        if not measured:
            _block("fcf_observation_has_no_matching_raw_indices")
        if len(measured) == 1:
            obs, sigma = measured[0]
        else:
            if presentation is None:
                _block("list4_observation_scale_unavailable")
            obs, sigma = obs / presentation, sigma / presentation
            raw_values = [v for v, _ in measured]
            rounding = 0.0051 / presentation + abs(obs) * 1e-4
            if obs < min(raw_values) - rounding or obs > max(raw_values) + rounding:
                _block("native_merged_intensity_outside_original_observations")
        fc = math.sqrt(calc * scale)
        fo = math.sqrt(max(0.0, obs))
        terms = (abs(fo - fc), fo, ((obs - calc * scale) / sigma) ** 2, (obs / sigma) ** 2)
        if not held:
            work_terms.append(terms)
        if held:
            for i, v in enumerate(terms):
                contributions[group][i] += v
            nfree += 1
    if groups != split.groups or set(contributions) != split.free or nfree != int(match[2]) or len(seen) - nfree != result.n_reflections:
        _block("native_work_free_counts_disagree")
    work_r1, work_wr2 = _metrics(work_terms)
    r1, wr2 = _metrics(contributions.values())
    if abs(r1 - float(match[1])) > 0.0002:
        _block("independent_free_r1_disagrees_with_listing")
    return contributions, {
        "free_r1_all": r1,
        "free_wr2_sigma": wr2,
        "native_free_r1_all": float(match[1]),
        "parameter_count": result.n_parameters,
        "free_variable_count": len(all_fvar_nums),
        "working_intensity_scale": scale,
        "list4_presentation_factor_from_work": presentation,
        "list4_presentation_scale_method": presentation_method,
        "work_r1_all": work_r1,
        "work_wr2_sigma": work_wr2,
        "free_count": nfree,
        "work_count": len(seen) - nfree,
        "fcf_sha256": hashes[fcf.name],
    }


def _metrics(groups):
    a, b, c, d = map(math.fsum, zip(*groups))
    if b <= 0 or d <= 0:
        _block("zero_metric_denominator")
    return a / b, math.sqrt(c / d)


def paired_decision(control, growth, *, seed=42):
    import numpy as np

    keys = sorted(control)
    if len(keys) < 20 or set(keys) != set(growth):
        _block("unpaired_bootstrap_groups")
    c = np.asarray([control[k] for k in keys])
    g = np.asarray([growth[k] for k in keys])
    if not np.isfinite(c).all() or not np.isfinite(g).all() or np.any(c < 0) or np.any(g < 0):
        _block("invalid_metric_contributions")
    cr, cw = _metrics(c)
    gr, gw = _metrics(g)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(1000):
        sample = rng.integers(len(keys), size=len(keys))
        cc, gg = c[sample, :2].sum(axis=0), g[sample, :2].sum(axis=0)
        if min(cc[1], gg[1]) <= 0:
            _block("bootstrap_zero_amplitude_denominator")
        differences.append(float(gg[0] / gg[1] - cc[0] / cc[1]))
    return {
        "accepted": cr - gr >= 0.002 and gw <= cw,
        "delta_free_r1": gr - cr,
        "delta_free_wr2_sigma": gw - cw,
        "bootstrap_95_interval": np.quantile(differences, [0.025, 0.975]).tolist(),
        "bootstrap_group_replicates": 1000,
        "seed": seed,
        "bootstrap_decides": False,
        "minimum_free_r1_improvement": 0.002,
        "weighting": "inverse observed intensity variance common to both arms",
    }


def verify_initial_split(initial, ins, split):
    """Only transfer flags across a generated initial with verified reciprocal basis."""
    from crystalx_core.app.reconstruction_runtime_inference import _complete_symmetry
    from crystalx_core.refinement.cycle import cell_values

    seed = initial.seed_path
    if (
        sha256_file(seed) != initial.seed_sha256
        or sha256_file(initial.paired_hkl_path) != initial.paired_hkl_sha256
        or sha256_file(seed.parent / "original.hkl") != split.work_sha256
    ):
        _block("initial_work_input_or_generated_output_changed")
    before, after = read_res(ins), read_res(seed)
    if (
        not before.header.cell
        or not after.header.cell
        or any(abs(x - y) > 0.00011 for x, y in zip(cell_values(before.header.cell), cell_values(after.header.cell)))
        or set(_complete_symmetry(before)[0]) != set(_complete_symmetry(after)[0])
    ):
        _block("initial_cell_or_group_changed_requires_a_verified_basis_mapping")
    if initial.strategy.value == "small_molecule":
        if initial.paired_hkl_sha256 != split.work_sha256:
            _block("initial_reflections_differ_from_work_set")
        return
    listing = seed.with_name(seed.stem.removesuffix("_a") + ".lxt")
    hashes = {o["relative_path"]: o["sha256"] for o in initial.invocations[0]["outputs"] if o["role"] == "output"}
    if not listing.is_file() or hashes.get(listing.name) != sha256_file(listing):
        _block("shelxt_orientation_listing_unverified")
    if not any("as input" in l and seed.stem in l.split() for l in listing.read_text(errors="replace").splitlines()):
        _block("shelxt_orientation_requires_a_verified_basis_mapping")
    saw = False
    for raw in initial.paired_hkl_path.read_text().splitlines():
        if not raw.strip():
            continue
        hkl = tuple(int(raw[i : i + 4]) for i in (0, 4, 8))
        if hkl == (0, 0, 0):
            break
        key = split.group(hkl)
        if key not in split.groups or key in split.free:
            _block("shelxt_output_indices_do_not_belong_to_work_set")
        saw = True
    if not saw:
        _block("shelxt_output_work_set_empty")


def adapt_initial_split(initial, ins, split: FreeSet, directory: Path) -> FreeSet:
    """Verify and, if SHELXT changed space group or cell setting, reindex ``split`` without leakage.

    When cell, symmetry, and SHELXT orientation match the input setting, delegates directly to
    ``verify_initial_split`` and returns ``split`` unchanged. Otherwise resolves the unimodular
    reciprocal-basis matrix ``M`` from ``.lxt`` and ``unimodular_transforms``, certifies empirically
    against SHELXT's work-only ``paired_hkl_path`` that zero held-out reflections leaked into the
    phasing input, transforms ``split.flagged_path`` by ``M``, regroups under SHELXT's chosen
    space group, and enforces strict disjointness between work and free groups.
    """
    import time
    import gemmi
    from crystalx_core.app.lattice_basis import (
        IDENTITY,
        BasisUnsupported,
        apply_hkl_matrix,
        inverse as _mat_inv,
        parse_shelxt_orientation,
        transpose_matrix,
        unimodular_transforms,
    )
    from crystalx_core.app.reconstruction_runtime_inference import _complete_symmetry
    from crystalx_core.refinement.cycle import cell_values

    seed = initial.seed_path
    if (
        sha256_file(seed) != initial.seed_sha256
        or sha256_file(initial.paired_hkl_path) != initial.paired_hkl_sha256
        or sha256_file(seed.parent / "original.hkl") != split.work_sha256
    ):
        _block("initial_work_input_or_generated_output_changed")

    before, after = read_res(ins), read_res(seed)
    if not before.header.cell or not after.header.cell:
        _block("initial_cell_or_group_changed_requires_a_verified_basis_mapping")

    same_cell = all(
        abs(x - y) <= 0.00011
        for x, y in zip(cell_values(before.header.cell), cell_values(after.header.cell))
    )
    same_group = set(_complete_symmetry(before)[0]) == set(_complete_symmetry(after)[0])

    if initial.strategy.value != "shelxt":
        verify_initial_split(initial, ins, split)
        return split

    listing = seed.with_name(seed.stem.removesuffix("_a") + ".lxt")
    hashes = {o["relative_path"]: o["sha256"] for o in initial.invocations[0]["outputs"] if o["role"] == "output"}
    if not listing.is_file() or hashes.get(listing.name) != sha256_file(listing):
        _block("shelxt_orientation_listing_unverified")
    lxt_text = listing.read_text(errors="replace")
    parsed_mat = parse_shelxt_orientation(lxt_text, seed.stem)

    if same_cell and same_group and parsed_mat == IDENTITY:
        verify_initial_split(initial, ins, split)
        return split

    # Collect candidate unimodular reciprocal-index maps h_after = M * h_before.
    candidates: list[tuple[tuple[int, int, int], ...]] = []
    if parsed_mat is not None:
        candidates.append(parsed_mat)
        t_mat = transpose_matrix(parsed_mat)
        if t_mat not in candidates:
            candidates.append(t_mat)
    if same_cell and IDENTITY not in candidates:
        candidates.insert(0, IDENTITY)

    try:
        c_before = gemmi.UnitCell(*cell_values(before.header.cell))
        c_after = gemmi.UnitCell(*cell_values(after.header.cell))
        mats, _meta = unimodular_transforms(
            c_before,
            c_after,
            gemmi=gemmi,
            length_tolerance=0.05,
            angle_tolerance=0.5,
            max_candidates=24,
            deadline=time.monotonic() + 5.0,
        )
        for m in mats:
            for variant in (m, transpose_matrix(m)):
                if variant not in candidates:
                    candidates.append(variant)
    except BasisUnsupported:
        if not candidates:
            _block("initial_cell_or_group_changed_requires_a_verified_basis_mapping")

    # Read SHELXT's work-only output HKLs and empirically verify which candidate matrix maps
    # every SHELXT output reflection back into split.work (and ZERO into split.free!).
    shelxt_hkls: list[tuple[int, int, int]] = []
    for raw in initial.paired_hkl_path.read_text().splitlines():
        if not raw.strip():
            continue
        hkl = tuple(int(raw[i : i + 4]) for i in (0, 4, 8))
        if hkl == (0, 0, 0):
            break
        shelxt_hkls.append(hkl)
    if not shelxt_hkls:
        _block("shelxt_output_work_set_empty")

    before_group = _group_ops_for_model(before, gemmi)
    verified_matrix: tuple[tuple[int, int, int], ...] | None = None
    for mat in candidates:
        inv_frac = _mat_inv(mat)
        inv_int = tuple(tuple(int(v) for v in row) for row in inv_frac)
        ok = True
        for h_after in shelxt_hkls:
            h_before = apply_hkl_matrix(inv_int, h_after)
            if before_group.is_systematically_absent(h_before):
                continue
            key = split.group(h_before)
            if key not in split.groups or key in split.free:
                ok = False
                break
        if ok:
            verified_matrix = mat
            break

    if verified_matrix is None:
        _block("shelxt_output_indices_do_not_belong_to_work_set")

    # Reindex split.flagged_path into after's basis and regroup under SHELXT's actual space group.
    after_group = _group_ops_for_model(after, gemmi)
    after_ops = tuple(after_group.sym_ops)
    adapted_rows: list[str] = []
    work_groups_after: set[tuple[int, int, int]] = set()
    free_groups_after: set[tuple[int, int, int]] = set()
    sys_absent_after = 0
    for line in split.flagged_path.read_text().splitlines():
        if not line.strip():
            continue
        h_before = tuple(int(line[i : i + 4]) for i in (0, 4, 8))
        if h_before == (0, 0, 0):
            break
        batch = int(line[28:32].strip())
        is_free = batch < 0
        h_after = apply_hkl_matrix(verified_matrix, h_before)
        if any(abs(v) > 999 for v in h_after):
            _block("reindexed_miller_index_out_of_fixed_width_range")
        if after_group.is_systematically_absent(h_after):
            sys_absent_after += 1
            out_batch = abs(batch)
        else:
            g_after = canonical_group(h_after, after_ops)
            if is_free:
                free_groups_after.add(g_after)
            else:
                work_groups_after.add(g_after)
            out_batch = -abs(batch) if is_free else abs(batch)
        adapted_rows.append(
            f"{h_after[0]:4d}{h_after[1]:4d}{h_after[2]:4d}{line[12:28]}{out_batch:4d}\n"
        )

    # Strict zero-leakage invariant: no symmetry group in the new space group may contain both
    # work observations seen by SHELXT and held-out free observations.
    if work_groups_after & free_groups_after:
        _block("laue_promotion_merged_work_and_free_groups")
    if len(free_groups_after) < 20:
        _block("insufficient_independent_groups_at_five_percent")

    directory.mkdir(parents=True, exist_ok=True)
    adapted_flagged = directory / "adapted_flagged.hkl"
    sentinel = "   0   0   0    0.00    0.00   0\n"
    adapted_flagged.write_text("".join(adapted_rows) + sentinel)
    adapted_flagged_sha = sha256_file(adapted_flagged)
    all_groups_after = frozenset(work_groups_after | free_groups_after)
    record = {
        "version": 2,
        "adapted_from_split_sha256": split.split_sha256,
        "basis_matrix_h_after_from_h_before": [list(r) for r in verified_matrix],
        "same_cell": same_cell,
        "same_group": same_group,
        "independent_groups": len(all_groups_after),
        "free_groups": sorted(free_groups_after),
        "systematic_absences_skipped": sys_absent_after,
        "adapted_flagged_sha256": adapted_flagged_sha,
    }
    (directory / "adapted-split.json").write_text(json.dumps(record, indent=2) + "\n")
    return FreeSet(
        work_path=split.work_path,
        flagged_path=adapted_flagged,
        work_sha256=split.work_sha256,
        flagged_sha256=adapted_flagged_sha,
        free=frozenset(free_groups_after),
        groups=all_groups_after,
        ops=after_ops,
        split_sha256=digest(record),
        systematic_absences_skipped=sys_absent_after,
        basis_matrix=verified_matrix,
    )


def geometry_violations(model, policy):
    from crystalx_core.refinement.adaptive import geometry_summary
    from crystalx_core.refinement.cycle import displacement_value
    geometry=geometry_summary(model,policy=policy)
    values={a.label:displacement_value(model,a) for a in model.atoms}
    if any(v is None for v in values.values()):
        _block("displacement_parameter_unavailable")
    return {
        "high_u":sorted(k for k,v in values.items() if v>=policy.u_abs_high),
        "nonpositive_u":sorted(k for k,v in values.items() if v<=0),
        "close_pairs":sorted(tuple(sorted(r["site_ids"])) for r in geometry["close_pairs"]),
        "isolated":sorted(geometry["isolated_nonexempt_site_ids"]),
    }
