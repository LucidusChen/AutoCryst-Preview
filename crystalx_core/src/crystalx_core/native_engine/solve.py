"""Declared-space-group, bounded smtbx charge flipping; no reference model input."""
from __future__ import annotations

from dataclasses import replace
import itertools
import math
import random

from .model import ELEMENTS,NativeInputError,Site,write_model
from .numerics import observation_array,refine
from .products import freeze_result,difference_density,export_result

class _FlipBudget(Exception):
    pass

class _Unsolved(NativeInputError):
    def __init__(self,partial):
        super().__init__('native_chargeflip_attempt_budget_exhausted')
        self.partial_result=partial


def _base36(number,width):
    alphabet='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ';result=''
    while number:
        number,rem=divmod(number,36);result=alphabet[rem]+result
    return result.rjust(width,'0')


def _run_attempt(solving):
    """Retain numerical failures as one failed seeded attempt, never a solved result."""
    stream=iter(solving);solutions=[];state='searching';detail=None
    try:
        for _ in stream:
            if solving.state is solving.finished:
                solutions=[(f.deep_copy(),tuple(shift),float(cc))
                           for f,shift,cc in solving.f_calc_solutions[:4]]
                state='symmetry_candidates' if solutions else 'no_solution'
                break
    except _FlipBudget:
        state='iteration_budget_exhausted'
    except RuntimeError as exc:
        state='numerical_failure';detail=str(exc)
    finally:
        if hasattr(stream,'close'):
            stream.close()
        # Upstream generators clean up on normal close, but not every exception path.
        if hasattr(solving,'state'):
            solving.clean_up()
    return solutions,state,detail


def solve(model, hkl, xs, parameters):
    from cctbx import maptbx, xray
    from cctbx.array_family import flex
    from smtbx.ab_initio import charge_flipping as cf
    from .worker import read_structure, structure_record

    allowed = {
        "seed",
        "max_attempts",
        "iterations_per_attempt",
        "refinement_iterations",
        "map_peaks",
        "export_formats",
        "allow_special_positions",
        "anomalous_dispersion",
        "allow_disp",
        "patterson_check",
    }
    if set(parameters) - allowed:
        raise NativeInputError("native_unknown_parameters")

    def integer(name, default, lo, hi):
        value = parameters.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise NativeInputError("native_invalid_solver_" + name)
        return value

    seed = integer("seed", 0, 0, 2**31 - 1)
    max_attempts = integer("max_attempts", 8, 1, 32)
    iterations = integer("iterations_per_attempt", 500, 10, 5000)
    refine_iterations = integer("refinement_iterations", 40, 0, 200)
    allow_special = bool(parameters.get("allow_special_positions", False))
    anomalous = str(parameters.get("anomalous_dispersion", "zero"))
    patterson_check = bool(parameters.get("patterson_check", False))

    if model.sites:
        raise NativeInputError("native_initial_model_must_be_empty")
    order = xs.space_group().order_z()
    counts = {e: n / order for e, n in zip(model.elements, model.unit) if e != "H" and n > 0}
    if not counts:
        raise NativeInputError("native_chargeflip_general_position_prior_required")
    if not allow_special and any(abs(n - round(n)) > 1e-8 for n in counts.values()):
        raise NativeInputError("native_chargeflip_general_position_prior_required")
    int_counts = {e: max(1, int(math.ceil(n - 1e-8))) for e, n in counts.items()}
    count = sum(int_counts.values())
    if not 2 <= count <= 300:
        raise NativeInputError("native_chargeflip_supported_site_count_2_to_300")
    elements = [
        e
        for e in sorted(int_counts, key=lambda e: ELEMENTS.index(e), reverse=True)
        for _ in range(int_counts[e])
    ]
    observations = observation_array(xs, hkl)
    f_obs = (
        observations.f_sq_as_f()
        .eliminate_sys_absent()
        .as_non_anomalous_array()
        .merge_equivalents()
        .array()
    )
    f_obs = f_obs.select(f_obs.data() > 0)
    if f_obs.size() < max(30, count * 8):
        raise NativeInputError("native_chargeflip_insufficient_amplitudes")
    n_grid = math.prod(f_obs.crystal_gridding(resolution_factor=0.5).n_real())
    if n_grid > 8_000_000:
        raise NativeInputError("native_map_grid_size_limit")

    patterson_peaks = None
    if patterson_check:
        pmap = f_obs.patterson_map(resolution_factor=0.25).apply_sigma_scaling()
        pcluster = pmap.peak_search(
            maptbx.peak_search_parameters(
                interpolate=True,
                min_distance_sym_equiv=0.6,
                min_cross_distance=0.6,
                max_clusters=12,
                general_positions_only=False,
            )
        ).all(max_clusters=12)
        patterson_peaks = [
            {"uvw": [round(float(v), 5) for v in uvw], "sigma_height": round(float(h), 3)}
            for uvw, h in zip(pcluster.sites(), pcluster.heights())
            if max(abs(x - round(x)) for x in uvw) > 0.02
        ]

    history = []
    best = None
    for attempt in range(max_attempts):
        attempt_seed = (seed + attempt) % 2**31
        rng = random.Random(attempt_seed)

        class BoundedFlipping(cf.basic_iterator):
            calls = 0
            starts = 0

            def start(self, *args, **kwds):
                self.starts += 1
                return super().start(*args, **kwds)

            def __next__(self):
                if self.calls >= iterations:
                    raise _FlipBudget()
                self.calls += 1
                return super().__next__()

        flipping = BoundedFlipping()
        solving = cf.solving_iterator(
            flipping,
            f_obs,
            normalisations_for=cf.amplitude_quasi_normalisations,
            initial_phases_for=lambda f: flex.double([rng.random() * 2 * math.pi for _ in range(f.size())]),
            yield_during_delta_guessing=True,
            yield_solving_interval=1,
            max_solving_iterations=iterations,
            max_attempts_to_get_phase_transition=2,
            max_attempts_to_get_sharp_correlation_map=2,
        )
        row = {
            "attempt": attempt + 1,
            "seed": attempt_seed,
            "algorithm": "smtbx basic charge flipping on quasi-E",
            "iteration_budget": iterations,
            "state": "searching",
            "candidates": [],
        }
        solutions, row["state"], detail = _run_attempt(solving)
        if detail is not None:
            row["numerical_failure_detail"] = detail
        row.update(flipping_iterations=flipping.calls, random_phase_starts=flipping.starts)
        for fcalc, shift, cc in solutions:
            fft = fcalc.fft_map(
                symmetry_flags=maptbx.use_space_group_symmetry, resolution_factor=0.25
            ).apply_volume_scaling()
            cluster = fft.peak_search(
                maptbx.peak_search_parameters(
                    interpolate=True,
                    min_distance_sym_equiv=0.7,
                    min_cross_distance=0.7,
                    max_clusters=count,
                    general_positions_only=not allow_special,
                )
            ).all(max_clusters=count)
            sites = list(cluster.sites())
            candidate_receipt = {
                "symmetry_correlation": cc,
                "origin_shift": list(shift),
                "peak_count": len(sites),
            }
            row["candidates"].append(candidate_receipt)
            if len(sites) != count:
                candidate_receipt["rejected"] = "incomplete_peak_list"
                continue
            candidate_sites = []
            for i, (element, site) in enumerate(zip(elements, sites), 1):
                sof = 11.0
                if allow_special:
                    ss = xs.crystal_symmetry().special_position_settings().site_symmetry(site)
                    site = tuple(ss.exact_site())
                    sof = 10.0 + float(ss.multiplicity()) / float(order)
                candidate_sites.append(Site(element + _base36(i, 4 - len(element)), element, tuple(site), sof, 0.03))
            candidate = replace(model, sites=tuple(candidate_sites))
            try:
                trial_xs = read_structure(
                    candidate,
                    anomalous_dispersion=anomalous,
                    allow_special_position_snap=allow_special,
                )
                if not allow_special and any(sc.multiplicity() != order for sc in trial_xs.scatterers()):
                    candidate_receipt["rejected"] = "special_position_not_supported_by_initial_prior"
                    continue
                updated, trial_xs, obs, fc, fit = refine(
                    candidate, hkl, trial_xs, {"max_iterations": refine_iterations}
                )
                r1 = fit["metrics"]["r1_all"]
                candidate_receipt["refined_r1_all"] = r1
                candidate_receipt["refinement_stop"] = fit["stop_code"]
                if best is None or r1 < best[0]:
                    best = (r1, updated, trial_xs, obs, fc, fit)
            except NativeInputError as exc:
                candidate_receipt["rejected"] = exc.code
        history.append(row)
        # This is an answer-free fit target, not a declaration of truth recovery.
        if best is not None and best[0] < 0.05:
            break
    anomalous_label = "zero (DISP unsupported)" if anomalous == "zero" and not model.dispersion else f"{anomalous} (cctbx.eltbx / DISP)"
    solver = {
        "algorithm": "smtbx charge flipping",
        "declared_space_group_hall": xs.space_group_info().type().hall_symbol(),
        "seed": seed,
        "attempt_limit": max_attempts,
        "iterations_per_attempt": iterations,
        "allow_special_positions": allow_special,
        "anomalous_dispersion": anomalous_label,
        "patterson_peaks": patterson_peaks,
        "attempts": history,
        "prior_policy": (
            "special-position-aware UNIT multiplicities; rank peaks by density and declared element Z"
            if allow_special
            else "integer general-position UNIT multiplicities; rank peaks by density and declared element Z"
        ),
        "expected_nonhydrogen_asu_sites": count,
        "amplitude_selection": "solver-only sqrt(max(I,0)), symmetry/Friedel merge, systematic-absence removal, positive amplitudes",
        "original_observations": len(hkl.rows),
        "solver_amplitudes": f_obs.size(),
        "fit_target": 0.05,
        "fit_target_reached": best is not None and best[0] < 0.05,
        "scientific_validation": "not_checked",
    }
    if best is None:
        raise _Unsolved({"solver": solver})
    _, updated, trial_xs, obs, fc, fit = best
    frozen = freeze_result(updated, hkl, trial_xs, fc, fit)
    density = difference_density(frozen, parameters.get("map_peaks", 20))
    products = export_result(frozen, density, parameters.get("export_formats", ["res", "cif", "fcf"]))
    import json

    output = {
        "model": updated.to_dict(),
        "crystal": structure_record(trial_xs, anomalous_label=anomalous_label),
        "fit": fit,
        "solver": solver,
        "snapshot": json.loads(frozen.canonical_json()),
        "density": density,
        "products": products,
        "canonical_model_text": write_model(updated, include_disp=bool(updated.dispersion)),
        "model_sha256": model.source_sha256,
        "hkl_sha256": hkl.source_sha256,
        "observation_count": len(hkl.rows),
        "scientific_validation": "not_checked",
    }
    if not solver["fit_target_reached"]:
        raise _Unsolved(output)
    return output
