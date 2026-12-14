"""Native optional M2 scientific gates; never read private inputs."""
import json
import math
import os
from pathlib import Path
from dataclasses import replace

import pytest

from crystalx_core.native_engine.model import parse_model, write_model
from crystalx_core.native_engine.supervisor import NativeEnvironment, NativeWorker, package_manifest, sha256

@pytest.fixture
def native_case():
    prefix = os.environ.get('CRYSTALX_NATIVE_TEST_PREFIX')
    fixture = os.environ.get('CRYSTALX_NATIVE_SYNTHETIC_FIXTURES')
    if not prefix or not fixture:
        pytest.skip('optional isolated native engine and synthetic fixtures not selected')
    root = Path(prefix)
    worker = NativeWorker(NativeEnvironment(root, os.environ['CRYSTALX_NATIVE_TEST_LOCK'],
                                           sha256(root/'bin/python3.12'),package_manifest(root)))
    case = Path(fixture)/'pminus1'
    assert 'Synthetic' in (case/'truth.res').read_text()
    return worker, (case/'input.res').read_text(), (case/'input.hkl').read_text(), (case/'truth.res').read_text()


def test_independent_metrics_scale_fixed_occupancy_and_recovery(native_case):
    worker, model, hkl, truth = native_case
    response,_ = worker.execute('refine', model, hkl, parameters={'max_iterations':40})
    assert response['phase'] == 'completed', response
    result = response['result'];fit=result['fit'];m=fit['metrics'];rows=fit['reflection_values']
    k=m['intensity_scale']
    r1=sum(abs(math.sqrt(max(r['intensity'],0))-math.sqrt(k*r['fc_squared_unscaled'])) for r in rows)/sum(math.sqrt(max(r['intensity'],0)) for r in rows)
    chi=sum(r['weight']*(r['intensity']-k*r['fc_squared_unscaled'])**2 for r in rows)
    wr2=math.sqrt(chi/sum(r['weight']*r['intensity']**2 for r in rows))
    assert abs(r1-m['r1_all']) < 1e-6
    assert abs(wr2-m['wr2']) < 1e-6
    assert math.sqrt(chi/m['degrees_of_freedom']) == pytest.approx(m['goof'])
    assert m['r1_all'] < .0001 and m['r1_all'] < fit['initial_metrics']['r1_all']
    assert m['parameter_count'] == m['structural_parameters']+1 == 18
    assert m['reflection_count'] == len(rows)
    assert k == pytest.approx(2.89,abs=1e-4)
    source=parse_model(truth)
    for before,after in zip(source.sites,result['model']['sites']):
        assert before.shelx_sof == after['shelx_sof']
        assert abs(before.u_iso-after['u_iso']) < 1e-5
        # All cell edges below12 A; this stronger fractional gate implies <.001 A.
        assert max(abs(a-b) for a,b in zip(before.fractional,after['fractional'])) < 1e-5
    assert result['original_hkl_text'] == hkl
    assert parse_model(result['canonical_model_text']).elements == source.elements
    assert fit['rank_check'].startswith('undamped_cholesky')


def test_singular_duplicate_sites_must_not_be_reported_as_completed(native_case):
    worker, model, hkl, _ = native_case
    parsed=parse_model(model)
    duplicated=replace(parsed,sites=(parsed.sites[0],replace(parsed.sites[0],label='C3'))+parsed.sites[1:])
    response,_=worker.execute('refine',write_model(duplicated),hkl,parameters={'max_iterations':8})
    assert response['phase']=='blocked', response
    assert response['stop_code'] in {'native_rank_deficient_or_unsolved_normal_equations','native_invalid_covariance_diagonal'}


def test_insufficient_observations_and_unknown_controls_block(native_case):
    worker, model, hkl, _ = native_case
    response,_=worker.execute('refine',model,'\n'.join(hkl.splitlines()[:2])+'\n')
    assert response['stop_code']=='native_nonpositive_degrees_of_freedom'
    response,_=worker.execute('refine',model,hkl,parameters={'max_iterations':False})
    assert response['stop_code']=='native_invalid_refinement_iterations'
    response,_=worker.execute('refine',model,hkl,parameters={'discard_negative':True})
    assert response['stop_code']=='native_unknown_parameters'


def test_iteration_budget_is_truthful_and_negative_intensity_not_discarded(native_case):
    worker, model, hkl, _=native_case
    lines=hkl.splitlines()
    lines[0]=lines[0][:12]+f'{-2.:8.2f}'+lines[0][20:]
    response,_=worker.execute('refine',model,'\n'.join(lines)+'\n',parameters={'max_iterations':0})
    assert response['phase']=='completed',response
    fit=response['result']['fit']
    assert fit['iterations']==0 and fit['stop_code']=='native_refinement_iteration_limit'
    assert response['result']['negative_intensity_count']==1
    assert fit['reflection_values'][0]['intensity']==-2
    assert len(fit['reflection_values'])==len(lines)-1
