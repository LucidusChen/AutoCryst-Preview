"""Run-pinned scientific engine selection; inference-device selection is independent."""
from crystalx_core.app.models import RunMode
from crystalx_core.domain.tools import ToolKind
from crystalx_core.native_engine.model import NativeInputError,parse_model,parse_hkl
from crystalx_core.native_engine.supervisor import source_manifest

ENGINE_KINDS=('shelx','cctbx_native','auto')


def native_policy_blockers(request):
    reasons=[]
    if request.mode is not RunMode.REAL: reasons.append('native_engine_requires_real_mode')
    if request.route.strategy.value!='shelxt': reasons.append('native_engine_uses_declared_space_group_charge_flipping_only')
    if request.heavy_preparation!='current_loop' or request.metal_only or request.cycle.texp_enabled:
        reasons.append('native_engine_initial_preparation_policy_unsupported')
    if request.cycle.cross_validate_growth: reasons.append("native_engine_free_set_scoring_unsupported")
    p=request.cycle
    if p.refinement_method!='ls' or p.early_cgls_rounds or p.damp_factor is not None or p.anisotropic_metals or p.fourier_map!=2:
        reasons.append('native_engine_isotropic_lm_and_difference_map_only')
    try:
        from crystalx_core.app.native_engine_provider import _input
        text,_=_input(request.ins_path,2*1024*1024)
        model=parse_model(text)
        if model.sites: reasons.append('native_initial_model_must_be_empty')
        reflections,_=_input(request.hkl_path,12*1024*1024);parse_hkl(reflections)
    except NativeInputError as exc:
        reasons.append(exc.code)
    except (ValueError,OSError,UnicodeError) as exc:
        reasons.append('native_input_unavailable:'+type(exc).__name__)
    return reasons


def select_engine(request,plan,toolchain,native_factory):
    requirements=tuple(dict.fromkeys((*[step.tool for step in plan.steps],
        *((ToolKind.SHELXS,) if request.cycle.texp_enabled else ()),ToolKind.SHELXL)))
    usable=all((r:=toolchain.resolution(k)) is not None and r.is_usable for k in requirements)
    used=request.engine
    if used=='auto':
        used='shelx' if usable or request.mode is RunMode.MOCK_DEMO else 'cctbx_native'
        reason='SHELX preview tools usable' if usable else 'SHELX unavailable; native backup selected' if used=='cctbx_native' else 'synthetic provider retains SHELX protocol'
    else:
        reason='explicit engine selection'
    decision={'engine_requested':request.engine,'engine_used':used,'engine_selection_reason':reason,
              'engine_blocker':None,'engine_environment':None,'actual_initial_method':'charge_flipping' if used=='cctbx_native' else request.route.strategy.value}
    if used=='cctbx_native':
        reasons=native_policy_blockers(request)
        try:
            worker=native_factory(request)
            worker.environment.verify()
            env=worker.environment
            decision['engine_environment']={'lock_sha256':env.lock_sha256,'python_sha256':env.python_sha256,
                'package_manifest_sha256':env.package_manifest_sha256,'source_sha256':source_manifest()}
        except Exception as exc:
            reasons.append('native_engine_unavailable:'+str(exc))
        decision['engine_blocker']='; '.join(reasons) if reasons else None
    return decision


def blocked_before_selection(request,reason):
    return {"engine_requested":request.engine,"engine_used":None,
            "engine_selection_reason":"blocked before engine selection: "+reason,
            "engine_blocker":None,"engine_environment":None,"actual_initial_method":None}
