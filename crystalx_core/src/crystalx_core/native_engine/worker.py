"""Native-only entry point. The host never imports cctbx or smtbx."""
from __future__ import annotations

import contextlib
import io
import json
import platform
import sys

from .model import NativeInputError, parse_model, parse_hkl, write_model

PROTOCOL = "autocryst-native-1"
REQUEST_LIMIT = 16 * 1024 * 1024
RESPONSE_LIMIT = 32 * 1024 * 1024


def read_structure(
    model,
    *,
    anomalous_dispersion: str = "zero",
    allow_special_position_snap: bool = False,
):
    from cctbx import xray
    import iotbx.shelx  # installs the documented from_shelx interface
    try:
        xs = xray.structure.from_shelx(file=io.StringIO(write_model(model, include_disp=False)))
    except Exception as exc:
        raise NativeInputError("native_invalid_crystal_model", str(exc)) from exc
    xs.scattering_type_registry(table="wk1995")
    disp_overrides = {el: (fp, fdp) for el, fp, fdp in getattr(model, "dispersion", ())}
    if anomalous_dispersion not in ("zero", "sasaki", "henke", "disp_only"):
        raise NativeInputError("native_invalid_anomalous_dispersion_table", str(anomalous_dispersion))
    eltbx_mod = None
    if anomalous_dispersion == "sasaki":
        from cctbx.eltbx import sasaki as eltbx_mod
    elif anomalous_dispersion == "henke":
        from cctbx.eltbx import henke as eltbx_mod

    for source, sc in zip(model.sites, xs.scatterers()):
        # The upstream reader rounds occupancy to five decimals. Retain exact SOF
        # semantics instead of importing that lossy conversion into our result.
        sc.occupancy = (source.shelx_sof - 10) * xs.space_group().order_z() / sc.multiplicity()
        if not allow_special_position_snap and any(
            abs(a - b - round(a - b)) > 1e-9 for a, b in zip(source.fractional, sc.site)
        ):
            raise NativeInputError("native_input_site_snapped_to_special_position", sc.label)
        if sc.flags.use_u_aniso():
            raise NativeInputError("native_unsupported_scatterer_parameterization")
        if anomalous_dispersion == "zero" and not disp_overrides:
            if sc.fp != 0 or sc.fdp != 0:
                raise NativeInputError("native_unsupported_scatterer_parameterization")
        else:
            el = source.element
            if el in disp_overrides:
                sc.fp, sc.fdp = disp_overrides[el]
            elif eltbx_mod is not None and el != "H":
                try:
                    fp_fdp = eltbx_mod.table(el).at_angstrom(model.wavelength)
                    sc.fp = float(fp_fdp.fp())
                    sc.fdp = float(fp_fdp.fdp())
                except Exception:
                    sc.fp, sc.fdp = 0.0, 0.0
        if not 0 < sc.occupancy <= 1.00000001:
            raise NativeInputError("native_physical_occupancy_out_of_range", sc.label)
    return xs


def structure_record(xs, *, anomalous_label: str = "zero (DISP unsupported)"):
    return {
        "space_group_hall": xs.space_group_info().type().hall_symbol(),
        "space_group_number": xs.space_group_info().type().number(),
        "general_multiplicity": xs.space_group().order_z(),
        "cell": list(xs.unit_cell().parameters()),
        "sites": [{"label": sc.label, "element": sc.scattering_type,
                   "fractional": list(sc.site), "occupancy": sc.occupancy,
                   "multiplicity": sc.multiplicity(), "u_iso": sc.u_iso,
                   "fp": float(sc.fp), "fdp": float(sc.fdp),
                   "shelx_occupancy_weight": sc.weight()}
                  for sc in xs.scatterers()],
        "scattering_table": "wk1995", "anomalous_dispersion": anomalous_label,
    }


def dispatch(request):
    if not isinstance(request, dict) or set(request) - {"protocol", "operation", "model_text", "hkl_text", "parameters"}:
        raise NativeInputError("native_invalid_request_fields")
    if request.get("protocol") != PROTOCOL:
        raise NativeInputError("native_protocol_mismatch")
    operation = request.get("operation")
    if operation not in {"validate", "refine", "solve"}:
        raise NativeInputError("native_operation_not_available", str(operation))
    parameters = request.get("parameters", {})
    if not isinstance(parameters, dict):
        raise NativeInputError("native_invalid_parameters")
    if operation == "validate" and parameters != {}:
        raise NativeInputError("native_unknown_parameters")
    anomalous = str(parameters.get("anomalous_dispersion", "zero"))
    allow_disp = bool(parameters.get("allow_disp", False) or anomalous != "zero")
    allow_snap = bool(parameters.get("allow_special_position_snap", False))
    model = parse_model(request.get("model_text"), allow_disp=allow_disp)
    hkl = parse_hkl(request.get("hkl_text"))
    xs = read_structure(model, anomalous_dispersion=anomalous, allow_special_position_snap=allow_snap)
    anomalous_label = "zero (DISP unsupported)" if anomalous == "zero" and not model.dispersion else f"{anomalous} (cctbx.eltbx / DISP)"
    if operation == "solve":
        from .solve import solve
        return solve(model, hkl, xs, parameters)
    from .numerics import observation_array
    obs = observation_array(xs, hkl)
    fit, density, products, snapshot = None, None, None, None
    if operation == "refine":
        from .numerics import refine
        from .products import freeze_result, difference_density, export_result
        numerical_parameters = {
            k: v
            for k, v in parameters.items()
            if k not in {"map_peaks", "export_formats", "anomalous_dispersion", "allow_disp", "allow_special_position_snap"}
        }
        model, xs, obs, fc, fit = refine(model, hkl, xs, numerical_parameters)
        frozen = freeze_result(model, hkl, xs, fc, fit)
        snapshot = json.loads(frozen.canonical_json())
        if parameters.get("map_peaks", 0) != 0:
            density = difference_density(frozen, parameters["map_peaks"])
        if parameters.get("export_formats"):
            products = export_result(frozen, density, parameters["export_formats"])
    return {"model": model.to_dict(), "crystal": structure_record(xs, anomalous_label=anomalous_label), "fit": fit,
            "snapshot": snapshot, "density": density, "products": products,
            "canonical_model_text": write_model(model, include_disp=bool(model.dispersion)),
            "original_hkl_text": hkl.original_text,
            "model_sha256": model.source_sha256, "hkl_sha256": hkl.source_sha256,
            "observation_count": obs.size(),
            "negative_intensity_count": sum(r.intensity < 0 for r in hkl.rows),
            "observations": [dict(h=r.h, k=r.k, l=r.l, intensity=r.intensity, sigma=r.sigma,
                                  batch=r.batch) for r in hkl.rows],
            "observation_policy": "original_order_unmerged_friedel_separate_no_rejection",
            "input_controls_not_executed": list(model.controls),
            "scientific_validation": "not_checked"}


def main():
    def deny_network(event,args):
        if event in {"socket.connect","socket.getaddrinfo","socket.gethostbyname"}:
            raise NativeInputError("native_network_access_forbidden")
    sys.addaudithook(deny_network)
    response = {"protocol": PROTOCOL, "engine": "cctbx_native", "machine": platform.machine()}
    try:
        raw = sys.stdin.buffer.read(REQUEST_LIMIT + 1)
        if len(raw) > REQUEST_LIMIT:
            raise NativeInputError("native_request_size_limit")
        request = json.loads(raw)
        # Extension diagnostics must never corrupt the JSON protocol.
        with contextlib.redirect_stdout(sys.stderr):
            response.update(phase="completed", result=dispatch(request))
    except NativeInputError as exc:
        response.update(phase="blocked", stop_code=exc.code, detail=exc.detail)
        if getattr(exc,"partial_result",None) is not None:
            response['result']=exc.partial_result
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        response.update(phase="error", stop_code="native_worker_error", detail=str(exc))
    payload = json.dumps(response, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > RESPONSE_LIMIT:
        payload = json.dumps(dict(protocol=PROTOCOL, engine="cctbx_native", phase="blocked",
                                  stop_code="native_response_size_limit")).encode("utf-8")
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()

if __name__ == "__main__":
    main()
