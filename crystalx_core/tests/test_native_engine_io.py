"""M1 subset and real optional native worker; all inputs are synthetic."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import os
import time

import pytest

from crystalx_core.native_engine.model import NativeInputError, parse_model, parse_hkl, write_model
from crystalx_core.native_engine.supervisor import NativeEnvironment, NativeWorker, package_manifest, sha256

MODEL = """TITL Synthetic special position
CELL 0.71073 9.1 10.2 11.3 84 92 101
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT 1
SFAC C O Zn F
UNIT 2 2 1 0
L.S. 4
WGHT 0.03 1.2
FVAR 0.8
C1 1 0.123456789012 0.234567890123 0.345678901234 11 0.031234567891
O1 2 0.2 0.3 0.4 11 0.04
Zn1 3 0 0 0 10.5 0.02
HKLF 4
END
"""

def hkl_text():
    return ''.join(f'{h:4d}{k:4d}{l:4d}{i:8.2f}{s:8.2f}\n' for h,k,l,i,s in
                   [(1,0,0,123.45,1.25),(-1,0,0,-12.34,2.0),(0,1,2,5.2,0.1),(0,0,0,0,0)])


def test_roundtrip_preserves_prior_sites_and_precision():
    before = parse_model(MODEL)
    after = parse_model(write_model(before))
    assert replace(before, source_sha256='') == replace(after, source_sha256='')
    assert after.elements[-1] == 'F' and after.unit[-1] == 0
    assert after.sites[-1].shelx_sof == 10.5
    assert after.sites[0].fractional[0] == pytest.approx(0.123456789012, abs=1e-14)


def test_negative_intensities_and_raw_bytes_are_preserved():
    text = hkl_text()
    reflection = parse_hkl(text)
    assert reflection.original_text == text
    assert [r.intensity for r in reflection.rows] == [123.45, -12.34, 5.2]
    assert [r.h for r in reflection.rows] == [1, -1, 0]
    assert reflection.rows[1].sigma == 2


@pytest.mark.parametrize('instruction', ['DISP Zn -1.2 0.7 0', 'ANIS', 'PART 1', 'TWIN',
    'BASF 0.1','AFIX 137','HFIX 43 C1','DFIX 1.3 C1 O1','SADI C1 O1',
    'OMIT 1 2 3','MERG 2','SHEL 10 1','DAMP 0.5 15','CGLS 4','ACTA','+included.ins'])
def test_unsupported_semantics_block_before_native_import(instruction):
    with pytest.raises(NativeInputError, match='native_unsupported_instruction'):
        parse_model(MODEL.replace('L.S. 4', instruction))


@pytest.mark.parametrize(('old','new','code'),[
    ('FVAR 0.8','FVAR 0.8 0.3','native_nontrivial_free_variables'),
    ('HKLF 4','HKLF 3','native_only_plain_hklf4_supported'),
    ('11 0.04','21 0.04','native_refined_or_encoded_occupancy'),
    ('11 0.04','11 -1.2','native_nonisotropic_or_encoded_u'),
    ('0.2 0.3 0.4','10.2 0.3 0.4','native_encoded_or_fixed_coordinate'),
    ('0.2 0.3 0.4','nan 0.3 0.4','native_nonfinite_number'),
    ('SFAC C O Zn F','SFAC C O Zn F 1 2','native_custom_or_invalid_sfac'),
])
def test_encoded_or_invalid_model_fields_block(old,new,code):
    with pytest.raises(NativeInputError, match=code):
        parse_model(MODEL.replace(old,new))


def test_reflection_batch_and_overflow_are_explicit_blocks():
    line = hkl_text().splitlines()[0]
    with pytest.raises(NativeInputError, match='native_batch_or_heldout'):
        parse_hkl(line + '  -1\n')
    with pytest.raises(NativeInputError, match='native_invalid_number'):
        parse_hkl(line[:12] + '********' + line[20:] + '\n')
    with pytest.raises(NativeInputError, match='native_nonpositive_observation_sigma'):
        parse_hkl(line[:20] + '    0.00\n')


def test_declared_symmetry_is_retained_and_required():
    text = MODEL.replace('LATT 1','LATT 1\nSYMM -x, y+1/2, -z+1/2')
    after = parse_model(write_model(parse_model(text)))
    assert after.symmetry == ('-x, y+1/2, -z+1/2',)
    with pytest.raises(NativeInputError, match='native_missing_required'):
        parse_model(MODEL.replace('LATT 1\n',''))


def test_no_synthetic_density_peaks_are_accepted_as_atoms():
    with pytest.raises(NativeInputError, match='native_q_peaks_not_model_sites'):
        parse_model(MODEL.replace('Zn1 3 0 0 0 10.5 0.02','Q1 1 0 0 0 11 0.02'))


@pytest.fixture
def native_worker():
    prefix = os.environ.get('CRYSTALX_NATIVE_TEST_PREFIX')
    if not prefix:
        pytest.skip('optional isolated native engine not selected')
    root = Path(prefix)
    environment = NativeEnvironment(root, os.environ['CRYSTALX_NATIVE_TEST_LOCK'],
                                    sha256(root/'bin/python3.12'), package_manifest(root))
    return NativeWorker(environment)


def test_real_native_roundtrip_including_special_position(native_worker, tmp_path):
    response, invocation = native_worker.execute('validate', MODEL, hkl_text(), evidence_root=tmp_path/'evidence')
    assert response['phase'] == 'completed', response
    assert invocation.engine == 'cctbx_native' and invocation.architecture == 'arm64'
    result = response['result']
    assert result['original_hkl_text'] == hkl_text()
    assert result['negative_intensity_count'] == 1
    assert result['observation_count'] == 3
    assert result['crystal']['general_multiplicity'] == 2
    zinc = result['crystal']['sites'][-1]
    assert zinc['occupancy'] == 1 and zinc['multiplicity'] == 1
    assert zinc['shelx_occupancy_weight'] == .5
    assert result['model']['sites'][-1]['shelx_sof'] == 10.5
    assert result['model']['elements'] == ['C','O','Zn','F']
    assert json.loads((tmp_path/'evidence/invocation.json').read_text())['engine'] == 'cctbx_native'
    assert 'tool' not in asdict(invocation)


def test_real_native_p21c_roundtrip(native_worker):
    text = MODEL.replace('9.1 10.2 11.3 84 92 101', '9.1 10.2 11.3 90 103 90')
    text = text.replace('LATT 1', 'LATT 1\nSYMM -x, y+1/2, -z+1/2').replace('10.5 0.02','10.25 0.02')
    response, _ = native_worker.execute('validate', text, hkl_text())
    assert response['phase'] == 'completed', response
    assert response['result']['crystal']['space_group_number'] == 14
    zinc = response['result']['crystal']['sites'][-1]
    assert zinc['occupancy'] == .5 and zinc['multiplicity'] == 2


def test_worker_refuses_unknown_operations_and_instructions(native_worker):
    response, _ = native_worker.execute('shell', MODEL, hkl_text())
    assert response['stop_code'] == 'native_operation_not_available'
    response, _ = native_worker.execute('validate', MODEL.replace('L.S. 4','DISP Zn 0 0 0'), hkl_text())
    assert response['stop_code'] == 'native_unsupported_instruction'


def test_worker_timeout_and_cancel_have_distinct_outcomes(native_worker):
    response, invocation = native_worker.execute('validate', MODEL, hkl_text(), timeout_seconds=0.001)
    assert response['stop_code'] == 'native_worker_timeout'
    assert invocation.phase == 'blocked'
    started = time.monotonic()
    response, invocation = native_worker.execute('validate', MODEL, hkl_text(), cancelled=lambda: time.monotonic()-started > .05)
    assert response['phase'] == 'cancelled'
    assert response['stop_code'] == 'native_cancelled'
    assert invocation.elapsed_seconds < 5
    response, invocation = native_worker.execute('validate', MODEL, hkl_text(), cancelled=lambda: True)
    assert response['stop_code'] == 'native_cancelled_before_start' and invocation is None


def test_environment_pin_changes_block_before_worker(native_worker):
    bad = replace(native_worker.environment, python_sha256='0'*64)
    with pytest.raises(ValueError, match='native_environment_python_pin_mismatch'):
        NativeWorker(bad).execute('validate', MODEL, hkl_text())
    bad = replace(native_worker.environment, package_manifest_sha256='0'*64)
    with pytest.raises(ValueError, match='native_environment_package_manifest_mismatch'):
        NativeWorker(bad).execute('validate', MODEL, hkl_text())


def test_native_reader_does_not_round_fixed_occupancy(native_worker):
    text = MODEL.replace('O1 2 0.2 0.3 0.4 11', 'O1 2 0.2 0.3 0.4 10.123456789')
    response, _ = native_worker.execute('validate', text, hkl_text())
    assert response['phase'] == 'completed', response
    oxygen = response['result']['crystal']['sites'][1]
    assert oxygen['occupancy'] == pytest.approx(.123456789, abs=1e-12)
