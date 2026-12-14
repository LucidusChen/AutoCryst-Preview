"""Native provider compatibility is explicit and never a fake external tool."""
from pathlib import Path
import json

import pytest

from crystalx_core.app.native_engine_provider import NativeFileRefiner,compatibility_model
from crystalx_core.io.shelx_res import read_res
from crystalx_core.tools.runner import CancelToken
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from test_native_engine_refinement import native_case


def test_native_metric_annotations_have_explicit_semantics(tmp_path):
    from test_native_engine_io import MODEL
    result={'canonical_model_text':MODEL,'fit':{'metrics':{'r1_all':.1,'r1_observed':.09,'wr2':.2,'goof':1.2,'reflection_count':100,'observed_count':80,'parameter_count':18}},'density':{'maximum_e_per_angstrom3':1.3,'minimum_e_per_angstrom3':-.5,'positive_peaks':[{'fractional':[.1,.2,.3],'height_e_per_angstrom3':1.3}]}}
    path=tmp_path/'native.res';path.write_text(compatibility_model(result))
    parsed=read_res(path)
    assert parsed.r_factors.r1_all==.1 and parsed.r_factors.r1_observed==.09
    assert parsed.r_factors.wr2==.2 and parsed.r_factors.n_parameters==18
    assert parsed.r_factors.highest_peak==1.3 and len(parsed.q_peaks)==1
    assert 'SHELXL' not in path.read_text()
    path.write_text(path.read_text().replace('"r1_all":0.1','"r1_all":"not a number"'))
    parsed=read_res(path)
    assert parsed.r_factors.r1_all is None
    assert any('invalid AutoCryst native' in w for w in parsed.warnings)


def test_native_refiner_keeps_raw_evidence_and_reaccepts_own_compatibility_model(native_case,tmp_path):
    worker,model,hkl,_=native_case
    model_path=tmp_path/'input.res';model_path.write_text(model)
    hkl_path=tmp_path/'input.hkl';hkl_path.write_text(hkl)
    refiner=NativeFileRefiner(worker)
    result=refiner(model_path=model_path,hkl_path=hkl_path,directory=tmp_path/'trial1',cycles=8,
                   timeout_s=30,cancel=CancelToken(),plan_peaks=20)
    assert result.invocation.engine=='cctbx_native' and result.method=='native_lm'
    assert result.r1<.0001 and result.cif_path.is_file() and result.fcf_path.is_file()
    parsed=read_res(result.model_path)
    assert len(parsed.atoms)==5 and len(parsed.q_peaks)==20
    assert parsed.r_factors.r1_observed==result.r1
    assert model_path.read_text()==model and hkl_path.read_text()==hkl
    record=json.loads((tmp_path/'trial1/native-products.json').read_text())
    assert record['engine']=='cctbx_native' and 'tool' not in record
    second=refiner(model_path=result.model_path,hkl_path=hkl_path,directory=tmp_path/'trial2',cycles=4,
                   timeout_s=30,cancel=CancelToken(),plan_peaks=0)
    assert second.r1<.0001 and not read_res(second.model_path).q_peaks
    assert set(dict(second.artifact_sha256s))=={'model.res','candidate.res','candidate.cif','candidate.fcf'}


def test_native_provider_rejects_vendor_adapter_and_unsupported_model_policy(tmp_path):
    refiner=NativeFileRefiner(None)
    kwargs=dict(model_path=tmp_path/'absent',hkl_path=tmp_path/'absent.hkl',directory=tmp_path/'trial',cycles=4,timeout_s=30,cancel=CancelToken())
    with pytest.raises(ReconstructionBlocked,match='must_not_receive_external_adapter'):
        refiner(**kwargs,adapter=object())
    for options in ({'method':'cgls'},{'anisotropic_metals':True},{'locked_sites':('Zn1',)},{'fourier_map':4},{'damp_factor':.5}):
        with pytest.raises(ReconstructionBlocked,match='native_isotropic_refinement_policy_unsupported'):
            refiner(**kwargs,**options)
