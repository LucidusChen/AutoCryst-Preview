"""Engine selection/pins are independent of optional crystallographic imports."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess

import pytest

from crystalx_core.app.models import RunMode
from crystalx_core.app.reconstruction_backend import ReconstructionBackendService,ReconstructionRequest,FRONTEND_CONTRACT
from crystalx_core.app.reconstruction_engine import select_engine
from crystalx_core.app.solve_routes import plan_initial_route
from crystalx_core.domain.tools import ToolKind
from crystalx_core.workflow.refinement_cycle import CyclePolicy
from test_native_engine_io import MODEL,hkl_text,native_worker
from test_reconstruction_backend import FixtureToolchain,FixtureAssigner

class Availability:
    mode=RunMode.REAL
    def __init__(self,usable): self.usable=usable
    def resolution(self,kind): return SimpleNamespace(is_usable=self.usable)

class FakeEnvironment:
    lock_sha256='1'*64;python_sha256='2'*64;package_manifest_sha256='3'*64
    def verify(self): return None

@pytest.fixture
def simple_request(tmp_path):
    from crystalx_core.native_engine.model import parse_model,write_model
    ins=tmp_path/'synthetic.ins';hkl=tmp_path/'synthetic.hkl'
    ins.write_text(write_model(replace(parse_model(MODEL),sites=())))
    hkl.write_text(hkl_text())
    return ReconstructionRequest(ins,hkl,device='cpu')


def test_auto_chooses_shelx_if_usable_else_native(simple_request,tmp_path):
    plan=plan_initial_route(simple_request.route,ins_path=simple_request.ins_path,hkl_path=simple_request.hkl_path,work_dir=tmp_path/'preview')
    factory=lambda request:SimpleNamespace(environment=FakeEnvironment())
    a=select_engine(simple_request,plan,Availability(True),factory)
    b=select_engine(simple_request,plan,Availability(False),factory)
    c=select_engine(replace(simple_request,engine='cctbx_native'),plan,Availability(True),factory)
    assert a['engine_used']=='shelx' and a['engine_environment'] is None
    assert b['engine_used']==c['engine_used']=='cctbx_native'
    assert b['actual_initial_method']=='charge_flipping'
    assert b['engine_environment']['lock_sha256']=='1'*64


def test_legacy_records_keep_shelx_new_requests_default_auto(simple_request):
    assert simple_request.engine=='auto'
    legacy=simple_request.to_record();legacy.pop('engine')
    assert ReconstructionRequest.from_record(legacy).engine=='shelx'
    with pytest.raises(ValueError,match='engine must be'):
        replace(simple_request,engine='unknown')


def test_new_status_and_request_pin_engine_before_run(simple_request,tmp_path):
    repo=tmp_path/'repo';repo.mkdir();subprocess.run(['git','init','-q',str(repo)],check=True);(repo/'.gitignore').write_text('runs/\n')
    chain=Availability(False)
    service=ReconstructionBackendService(repo,repo/'runs/native-tests',toolchain_factory=lambda request:chain,
        native_factory=lambda request:SimpleNamespace(environment=FakeEnvironment()))
    workspace=service._new(simple_request)
    decision=json.loads((workspace.layout.root/'engine-decision.json').read_text())
    request=json.loads((workspace.layout.root/'request.json').read_text())
    state=json.loads((workspace.layout.root/'state.json').read_text())
    assert decision['engine_requested']=='auto' and decision['engine_used']==request['engine']=='cctbx_native'
    assert state['engine_used']=='cctbx_native' and state['frontend_contract']==FRONTEND_CONTRACT
    chain.usable=True
    preview=service.preview(replace(simple_request,engine='cctbx_native'),_toolchain=chain,_engine_decision=decision)
    assert preview['engine_requested']=='auto' and preview['engine_used']=='cctbx_native'


def test_native_preview_blocks_unsupported_policy_and_missing_environment(simple_request,tmp_path):
    repo=tmp_path/'repo';repo.mkdir();subprocess.run(['git','init','-q',str(repo)],check=True);(repo/'.gitignore').write_text('runs/\n')
    service=ReconstructionBackendService(repo,repo/'runs/native-tests',toolchain_factory=lambda request:Availability(True),
        native_factory=lambda request:SimpleNamespace(environment=FakeEnvironment()))
    preview=service.preview(replace(simple_request,engine='cctbx_native',cycle=CyclePolicy(fourier_map=4)))
    assert not preview['ready_static'] and 'native_engine_isotropic_lm' in ';'.join(preview['blockers'])
    assert preview['tools']==[]


def test_native_initial_has_real_evidence_and_refuses_synthetic_inference(native_worker,tmp_path,monkeypatch):
    import os
    fixture=os.environ.get('CRYSTALX_NATIVE_CHARGEFLIP_FIXTURES')
    if not fixture: pytest.skip('optional frozen synthetic input fixture not selected')
    case=Path(fixture)/'S03'
    repo=tmp_path/'repo';repo.mkdir();subprocess.run(['git','init','-q',str(repo)],check=True);(repo/'.gitignore').write_text('runs/\n')
    class EmptyToolchain(FixtureToolchain): mode=RunMode.REAL
    chain=EmptyToolchain(missing=tuple(ToolKind))
    service=ReconstructionBackendService(repo,repo/'runs/native-tests',toolchain_factory=lambda request:chain,
        assigner_factory=lambda request:FixtureAssigner(),native_factory=lambda request:native_worker)
    request=ReconstructionRequest(case/'input.ins',case/'input.hkl',engine='cctbx_native',device='cpu',
        strict_native=True,cycle=CyclePolicy(iterations=1,max_new_peaks_per_round=0))
    result=service.run(request)
    assert result['phase']=='blocked',result
    assert result['stop_detail']=='synthetic_predictions_for_measured_data_refused'
    assert result['engine_used']=='cctbx_native' and result['actual_initial_method']=='charge_flipping'
    assert not chain.executor.calls
    root=Path(result['run_root'])
    initial=json.loads((root/'initial-result.json').read_text())
    assert initial['engine']=='cctbx_native' and initial['strategy']=='charge_flipping'
    assert initial['engine_invocations'][0]['engine']=='cctbx_native' and 'invocations' not in initial
    assert not list(root.glob('cycles/round-001/shelxl'))
