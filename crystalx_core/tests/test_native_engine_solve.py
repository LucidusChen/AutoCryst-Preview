"""Seeded search safety and optional real solver boundary; synthetic inputs only."""
from dataclasses import replace
from pathlib import Path
import json,os

import pytest

from crystalx_core.native_engine.model import parse_model,write_model
from crystalx_core.native_engine.solve import _run_attempt,_FlipBudget
from test_native_engine_io import native_worker,MODEL,hkl_text

class FailedAttempt:
    finished=object()
    def __init__(self,exception): self.exception=exception;self.cleaned=False;self.state='searching'
    def __iter__(self):
        raise self.exception
        yield 1
    def clean_up(self): self.cleaned=True;del self.state


def test_failed_origin_alignment_is_a_recorded_failed_attempt():
    attempt=FailedAttempt(RuntimeError('lbfgs stpmax'))
    solutions,state,detail=_run_attempt(attempt)
    assert solutions==[] and state=='numerical_failure' and detail=='lbfgs stpmax'
    assert attempt.cleaned


def test_search_budget_cannot_be_reported_as_a_solution():
    attempt=FailedAttempt(_FlipBudget())
    solutions,state,detail=_run_attempt(attempt)
    assert solutions==[] and state=='iteration_budget_exhausted' and detail is None
    assert attempt.cleaned


def test_no_reference_atom_model_is_accepted_for_initial_solution(native_worker):
    response,_=native_worker.execute('solve',MODEL,hkl_text())
    assert response['phase']=='blocked' and response['stop_code']=='native_initial_model_must_be_empty'


def test_general_position_composition_must_be_explicitly_supported(native_worker):
    model=replace(parse_model(MODEL),sites=())
    response,_=native_worker.execute('solve',write_model(model),hkl_text())
    assert response['stop_code']=='native_chargeflip_general_position_prior_required'


def test_seeded_budget_exhaustion_is_bounded_reproducible_and_unsolved(native_worker):
    fixture=os.environ.get('CRYSTALX_NATIVE_CHARGEFLIP_FIXTURES')
    if not fixture: pytest.skip('optional frozen synthetic initial-solution fixtures not selected')
    case=Path(fixture)/'S02'
    model=(case/'input.ins').read_text();hkl=(case/'input.hkl').read_text()
    assert not parse_model(model).sites
    outputs=[]
    for _ in range(2):
        response,_=native_worker.execute('solve',model,hkl,parameters={'seed':7711,'max_attempts':2,'iterations_per_attempt':10},timeout_seconds=30)
        assert response['phase']=='blocked' and response['stop_code']=='native_chargeflip_attempt_budget_exhausted'
        solver=response['result']['solver']
        assert not solver['fit_target_reached']
        assert [r['seed'] for r in solver['attempts']]==[7711,7712]
        assert all(r['flipping_iterations']<=10 for r in solver['attempts'])
        outputs.append(solver)
    assert outputs[0]==outputs[1]
