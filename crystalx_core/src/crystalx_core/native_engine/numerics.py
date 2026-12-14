"""Native-only isotropic F² least squares; no imports from the host UI/runtime."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

from .model import NativeInputError

@dataclass(frozen=True)
class FitMetrics:
    r1_all: float
    r1_observed: float | None
    wr2: float
    goof: float
    intensity_scale: float
    reflection_count: int
    observed_count: int
    structural_parameters: int
    parameter_count: int
    degrees_of_freedom: int
    sum_weighted_squared_residual: float


def observation_array(xs, hkl):
    from cctbx import miller
    from cctbx.array_family import flex
    return miller.array(
        miller.set(xs.crystal_symmetry(), flex.miller_index([(r.h, r.k, r.l) for r in hkl.rows]),
                   anomalous_flag=True),
        data=flex.double([r.intensity for r in hkl.rows]),
        sigmas=flex.double([r.sigma for r in hkl.rows])).set_observation_type_xray_intensity()


def _metrics(ls):
    observed = list(ls.observations.fo_sq.data())
    sigmas = list(ls.observations.fo_sq.sigmas())
    calc = list(ls.fc_sq.data())
    weights = list(ls.weights)
    scale = float(ls.scale_factor())
    if not math.isfinite(scale) or scale <= 0:
        raise NativeInputError("native_nonpositive_intensity_scale")
    n = len(observed)
    params = int(ls.n_parameters) + 1  # separable intensity scale is also fitted
    dof = n - params
    if dof <= 0:
        raise NativeInputError("native_nonpositive_degrees_of_freedom")
    numerator = sum(w * (o - scale*c)**2 for o,c,w in zip(observed,calc,weights))
    denominator = sum(w*o*o for o,w in zip(observed,weights))
    if denominator <= 0:
        raise NativeInputError("native_zero_weighted_observed_norm")
    def r1(indices):
        fo = [math.sqrt(max(0., observed[i])) for i in indices]
        fc = [math.sqrt(max(0., scale*calc[i])) for i in indices]
        total = sum(fo)
        return sum(abs(o-c) for o,c in zip(fo,fc))/total if total > 0 else None
    selected = [i for i,(o,s) in enumerate(zip(observed,sigmas)) if o >= 2*s]
    all_r1 = r1(range(n))
    if all_r1 is None:
        raise NativeInputError("native_zero_observed_amplitude_norm")
    metrics = FitMetrics(all_r1, r1(selected), math.sqrt(numerator/denominator),
                         math.sqrt(numerator/dof), scale, n, len(selected),
                         int(ls.n_parameters), params, dof, numerator)
    if not all(math.isfinite(x) for x in asdict(metrics).values() if x is not None):
        raise NativeInputError("native_nonfinite_fit_metrics")
    return metrics, observed, sigmas, calc, weights


def refine(model, hkl, xs, parameters):
    from cctbx.array_family import flex
    from smtbx.refinement import model as RefinementModel, least_squares
    from scitbx.lstbx import normal_eqns_solving
    if set(parameters) - {"max_iterations"}:
        raise NativeInputError("native_unknown_parameters")
    maximum = parameters.get("max_iterations", 8)
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 0 <= maximum <= 200:
        raise NativeInputError("native_invalid_refinement_iterations")
    if not model.sites:
        raise NativeInputError("native_model_has_no_sites")
    for sc in xs.scatterers():
        sc.flags.set_grad_site(True).set_grad_u_iso(True).set_grad_u_aniso(False)
        sc.flags.set_grad_occupancy(False).set_grad_fp(False).set_grad_fdp(False)
    observations = observation_array(xs, hkl)
    problem = RefinementModel(observations.as_xray_observations(), xs, constraints=[],
                              restraints_manager=None,
                              weighting_scheme=least_squares.mainstream_shelx_weighting(*model.weighting),
                              wavelength=model.wavelength)
    ls = problem.least_squares()
    ls.may_parallelise = False
    if observations.size() <= ls.n_parameters + 1:
        raise NativeInputError("native_nonpositive_degrees_of_freedom")
    trace = []
    forward, backward = ls.step_forward, ls.step_backward
    def record_forward():
        before = list(xs.sites_frac())
        forward()
        displacements = [xs.unit_cell().distance(a,b) for a,b in zip(before,xs.sites_frac())]
        trace.append({"attempt": len(trace)+1, "accepted": True,
                      "max_displacement_angstrom": max(displacements, default=0),
                      "step_norm": float(ls.step().norm())})
    def record_backward():
        backward()
        if trace:
            trace[-1]["accepted"] = False
            trace[-1]["rejection_reason"] = "nonpositive_lm_gain"
    ls.step_forward, ls.step_backward = record_forward, record_backward
    try:
        ls.build_up()
        ls.solve()  # Fail on deficient normal equations before calling a damped solver.
        initial = _metrics(ls)[0]
        cycles = normal_eqns_solving.levenberg_marquardt_iterations(
            ls, n_max_iterations=maximum, gradient_threshold=1e-12,
            step_threshold=1e-10, track_all=True)
        final_weight_scale = float(ls.scale_factor())
        ls.build_up()
        # A successful damped step alone does not prove the final normal matrix has rank.
        covariance = ls.covariance_matrix(normalised_by_goof=False)
        diagonal = list(covariance.matrix_packed_u_diagonal())
        if not diagonal or any(not math.isfinite(x) or x < 0 for x in diagonal):
            raise NativeInputError("native_invalid_covariance_diagonal")
    except (RuntimeError, ZeroDivisionError) as exc:
        raise NativeInputError("native_rank_deficient_or_unsolved_normal_equations", str(exc)) from exc
    if any(not 0 <= sc.u_iso <= 5 for sc in xs.scatterers()):
        raise NativeInputError("native_refinement_nonphysical_u")
    if any(abs(sc.occupancy - (site.shelx_sof-10)*xs.space_group().order_z()/sc.multiplicity()) > 1e-10
           for site,sc in zip(model.sites,xs.scatterers())):
        raise NativeInputError("native_refinement_changed_fixed_occupancy")
    metrics, observed, sigmas, calc, weights = _metrics(ls)
    updated_sites = tuple(replace(source, fractional=tuple(sc.site), u_iso=float(sc.u_iso))
                          for source,sc in zip(model.sites,xs.scatterers()))
    updated = replace(model, sites=updated_sites, scale=math.sqrt(metrics.intensity_scale))
    return updated, xs, observations, ls.f_calc.deep_copy(), {
        "metrics": asdict(metrics), "initial_metrics": asdict(initial),
        "iterations": cycles.n_iterations, "iteration_limit": maximum,
        "stop_code": "native_refinement_iteration_limit" if cycles.n_iterations >= maximum else "native_refinement_stationary",
        "step_history": trace,
        "rank_check": "undamped_cholesky_and_finite_covariance_with_intrinsic_origin_fixing",
        "weighting": {"a": model.weighting[0], "b": model.weighting[1],
                      "formula": "1/(sigma^2+(a*P)^2+b*k*P); P=(max(I,0)+2*k*Fc2)/3",
                      "optimization": "none", "scale_convention": "Icalc=k*|Fc|^2",
                      "intensity_scale_used_for_weights": final_weight_scale},
        "cutoff": "R1_observed: I >= 2*sigma; all observations retained in F2 least squares",
        "scattering_table": "wk1995", "anomalous_dispersion": "zero (DISP unsupported)",
        "reflection_values": [{"h": row.h, "k": row.k, "l": row.l, "intensity": o,
                               "sigma": s, "fc_squared_unscaled": c, "weight": w}
                              for row,o,s,c,w in zip(hkl.rows,observed,sigmas,calc,weights)]}
