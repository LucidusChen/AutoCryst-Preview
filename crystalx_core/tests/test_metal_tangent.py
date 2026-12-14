"""Invented inputs and explicit fixture tools; no measured data or answers."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from crystalx_core.app.metal_tangent import metal_seed_text
from crystalx_core.app.reconstruction_backend import ReconstructionRequest, ReconstructionBackendService
from crystalx_core.app.models import RunMode
from crystalx_core.app.solve_routes import InitialRouteConfig, InitialStrategy
from crystalx_core.domain.tools import ToolKind
from crystalx_core.refinement.cycle import promote_initial_peaks, checked_res
from crystalx_core.workflow.refinement_cycle import CyclePolicy
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from test_reconstruction_backend import backend, run_backend, FixtureToolchain

SEED = """TITL invented automatic initial
CELL .71073 10 11 12 90 100 90
LATT 1
SFAC C H O Zn
UNIT 20 40 10 1
L.S. 20
FMAP 2
PLAN 20
C001 1 .1 .2 .3 11 .05 5.6
ZN02 4 .5 .5 .5 10.5 .04 13.6
O003 3 .2 .3 .4 11 .04 6.2
HKLF 4
END
"""


@pytest.fixture
def seed(tmp_path):
    initial = tmp_path / "automatic.res"; initial.write_text(SEED)
    original = tmp_path / "original.ins"; original.write_text(SEED)
    return initial, original


def test_only_declared_metal_sites_seed_the_phase_expansion(seed):
    initial, original = seed
    before = initial.read_bytes()
    text, evidence = metal_seed_text(initial, original, phase_count=100, ek=1.5)
    assert "TEXP 100 1 1.5" in text and "ZN02 4 0.5 0.5 0.5 10.5 0.05" in text
    assert "C001" not in text and "O003" not in text and "L.S." not in text
    assert "FMAP" not in text and "PLAN" not in text
    assert evidence["seed_site_ids"] == ["ZN02"] and evidence["discarded_nonmetal_site_count"] == 2
    assert evidence["fewer_than_five_seed_sites"] and not evidence["expert_used"]
    assert before == initial.read_bytes()


def test_extra_phase_or_model_instructions_are_not_copied(seed):
    initial, original = seed
    initial.write_text(SEED.replace("L.S. 20", "PHAS 1 2 3 90\nTREF 100\nDFIX 1.5 C001 O003"))
    text, _ = metal_seed_text(initial, original, phase_count=75, ek=2.)
    assert not any(word in text for word in ("PHAS", "TREF", "DFIX"))


@pytest.mark.parametrize("change", ["TWIN 1 0 0 0 1 0 0 0 -1", "OMIT 1 2 3", "SHEL 10 .8"])
def test_data_masks_are_blocked_instead_of_silently_removed(seed, change):
    initial, original = seed; initial.write_text(SEED.replace("L.S. 20", change))
    with pytest.raises(ReconstructionBlocked, match="data_masks_or_twinning"):
        metal_seed_text(initial, original, phase_count=100, ek=1.5)


def test_seed_selector_cannot_invent_undeclared_metals(seed):
    with pytest.raises(ReconstructionBlocked, match="declared_in_original"):
        metal_seed_text(*seed, phase_count=100, ek=1.5, seed_elements=("Cu",))


@pytest.mark.parametrize("side",[0,1])
def test_dispersion_overrides_are_blocked_not_silently_dropped(seed,side):
    path=seed[side];path.write_text(path.read_text().replace('UNIT 20','DISP Zn 0.1 0.2\nUNIT 20'))
    with pytest.raises(ReconstructionBlocked,match='dispersion_overrides'):
        metal_seed_text(*seed,phase_count=100,ek=1.5)


@pytest.mark.parametrize("kwargs", [{"texp_enabled":1}, {"texp_phase_count":True},
    {"texp_phase_count":0}, {"texp_phase_count":10001}, {"texp_ek":0}, {"texp_ek":float('nan')},
    {"texp_ek":True}, {"texp_seed_elements":("C",)}, {"texp_seed_elements":("Zn","Zn")},
    {"texp_seed_elements":"Zn"}])
def test_invalid_expansion_policy_is_rejected(kwargs):
    with pytest.raises(ValueError): CyclePolicy(**kwargs)


def test_policy_roundtrip_and_legacy_default_disabled():
    assert not CyclePolicy().texp_enabled
    p=CyclePolicy(texp_enabled=True,texp_phase_count=75,texp_ek=2.,texp_seed_elements=("Zn",))
    assert CyclePolicy.from_dict(json.loads(json.dumps(p.to_dict()))) == p


@pytest.mark.parametrize("options", [{"metal_only":True}, {"heavy_preparation":"upstream_heavy_v1"},
    {"route":InitialRouteConfig(InitialStrategy.SMALL_MOLECULE)},
    {"route":InitialRouteConfig(InitialStrategy.SMALL_MOLECULE,small_solver="shelxd",find_sites=2,plop=(2,))}])
def test_incompatible_pipeline_combinations_are_rejected(tmp_path, options):
    with pytest.raises(ValueError,match="TEXP requires"):
        ReconstructionRequest(tmp_path/'a.ins',tmp_path/'a.hkl',cycle=CyclePolicy(texp_enabled=True),**options)


def test_shelxs_typed_height_is_normalized_before_refinement(seed, tmp_path):
    output=tmp_path/'normalized.res'
    report=promote_initial_peaks(seed[0],output,source_program='shelxs')
    assert report['shelxt_typed_peak_heights']['ZN02']['height']==13.6
    assert all(len(a.u_values)==1 for a in checked_res(output).atoms)


def test_backend_runs_one_expansion_then_shared_loop_and_keeps_initial_provenance(backend,monkeypatch):
    original_state=ReconstructionBackendService._state; seen=[]
    def capture(self,workspace,phase,state,**extra):
        body=original_state(self,workspace,phase,state,**extra)
        if phase=='running' and state is not None and state.history:
            seen.append(body['metal_tangent'])
        return body
    monkeypatch.setattr(ReconstructionBackendService,'_state',capture)
    result,service,chain,assigner=run_backend(backend,policy=CyclePolicy(texp_enabled=True))
    assert result['phase']=='completed',result
    assert result['metal_tangent']['status']=='ready'
    assert result['metal_tangent']['attempted_invocations']==1
    assert len(result['initial']['invocations'])==1
    assert result['tool_calls']==5 and assigner.calls==3
    assert [p.tool_kind for p in chain.executor.calls]==[ToolKind.SHELXT,ToolKind.SHELXS]+[ToolKind.SHELXL]*3
    root=Path(result['run_root']);record=json.loads((root/'metal-tangent/invocation.json').read_text())
    assert record['succeeded'] and record['tool']=='shelxs'
    assert service.status(result['run_id'])['metal_tangent']['status']=='ready'
    assert seen and all(stage['status']=='ready' for stage in seen)
    assert 'TEXP 100 1 1.5' in (root/'metal-tangent/texp.ins').read_text()


def test_missing_shelxs_is_a_preflight_block_without_any_invocation(backend):
    result,_,chain,_=run_backend(backend,policy=CyclePolicy(texp_enabled=True),chain=FixtureToolchain(missing=(ToolKind.SHELXS,)))
    assert result['stop_code']=='preview_blocked' and not chain.executor.calls


def test_expansion_cannot_modify_paired_reflections(backend):
    chain=FixtureToolchain();execute=chain.executor.execute
    def mutate(plan,env,**kwargs):
        outcome=execute(plan,env,**kwargs)
        if plan.tool_kind is ToolKind.SHELXS:(plan.cwd/'texp.hkl').write_text('modified data\n')
        return outcome
    chain.executor.execute=mutate
    result,_,_,assigner=run_backend(backend,policy=CyclePolicy(texp_enabled=True),chain=chain)
    assert result['phase']=='blocked' and result['metal_tangent']['status']=='blocked'
    assert result['tool_calls']==2 and assigner.calls==0


def test_expansion_cannot_change_the_cell_or_reflection_type(backend):
    chain=FixtureToolchain();execute=chain.executor.execute
    def mutate(plan,env,**kwargs):
        outcome=execute(plan,env,**kwargs)
        if plan.tool_kind is ToolKind.SHELXS:
            path=plan.cwd/'texp.res';path.write_text(path.read_text().replace('HKLF 4','HKLF 3'))
        return outcome
    chain.executor.execute=mutate
    result,_,_,assigner=run_backend(backend,policy=CyclePolicy(texp_enabled=True),chain=chain)
    assert result['phase']=='blocked' and assigner.calls==0
    assert result['metal_tangent']['blocker']=='texp_output_changed_cell_symmetry_or_data_settings'


def test_supported_builtin_providers_refuse_to_fake_a_tangent_run(backend):
    from crystalx_core.app.reconstruction_synthetic import toolchain_factory
    _,ins,hkl=backend
    request=ReconstructionRequest(ins,hkl,mode=RunMode.MOCK_DEMO,cycle=CyclePolicy(texp_enabled=True))
    with pytest.raises(ReconstructionBlocked,match='does_not_simulate_metal_tangent'):
        toolchain_factory(request)
