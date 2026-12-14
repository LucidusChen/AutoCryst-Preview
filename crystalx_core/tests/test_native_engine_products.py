"""M3 immutable result, signed maps and independently reparsed native exports."""
from dataclasses import FrozenInstanceError,replace
import hashlib
import json
import math
from pathlib import Path

import pytest

from crystalx_core.native_engine.model import Model,NativeInputError
from crystalx_core.native_engine.numerics import FitMetrics
from crystalx_core.native_engine.products import NativeResult,CalculatedObservation
from test_native_engine_refinement import native_case


def analytic_result():
    model=Model('Synthetic',.71073,(10.,10.,10.,90.,90.,90.),-1,(),('C',),(1.,),())
    metric=FitMetrics(.5,.5,.5,1.,1.,2,2,0,1,1,1.)
    rows=(CalculatedObservation(1,0,0,4.,1.,1.,0.,1.),CalculatedObservation(-1,0,0,4.,1.,1.,0.,1.))
    return NativeResult(model,' P 1',('x,y,z',),(),(),rows,metric,1.,'model-pin','hkl-pin')


def test_scientific_snapshot_is_deeply_immutable_and_hash_changes_with_data():
    result=analytic_result();before=result.sha256()
    with pytest.raises(FrozenInstanceError): result.metrics.intensity_scale=2
    with pytest.raises(FrozenInstanceError): result.model.wavelength=1
    with pytest.raises(TypeError): result.observations[0]=result.observations[1]
    assert result.sha256()==before
    assert replace(result,observations=(replace(result.observations[0],intensity=5),)+result.observations[1:]).sha256()!=before


def test_signed_missing_and_extra_atom_density_and_export_consistency(native_case):
    worker,_,hkl,truth=native_case
    from crystalx_core.native_engine.model import parse_model,write_model
    model=parse_model(truth)
    missing=replace(model,sites=tuple(s for s in model.sites if s.label!='O1'))
    extra=replace(model,sites=model.sites+(replace(model.sites[-2],label='O2',fractional=(.417,.364,.429)),))
    gemmi=pytest.importorskip('gemmi')
    for candidate,target,key,sign in ((missing,(.137,.423,.291),'positive_peaks',1),(extra,(.417,.364,.429),'negative_holes',-1)):
        response,_=worker.execute('refine',write_model(candidate),hkl,parameters={'max_iterations':0,'map_peaks':40,'export_formats':['res','cif','fcf']})
        assert response['phase']=='completed',response
        result=response['result'];density=result['density'];products=result['products']
        cell=gemmi.UnitCell(*model.cell)
        def dist(a,b):
            v=cell.orthogonalize(gemmi.Fractional(*[x-y-round(x-y) for x,y in zip(a,b)]))
            return math.sqrt(v.x*v.x+v.y*v.y+v.z*v.z)
        assert min(min(dist(f['fractional'],target),dist(f['fractional'],[-x for x in target])) for f in density[key])<.15
        assert all(sign*f['height_e_per_angstrom3']>0 for f in density[key])
        # No duplicate symmetry/periodic image among returned features.
        features=density[key]
        for i,a in enumerate(features):
            for b in features[:i]:
                assert min(dist(a['fractional'],b['fractional']),dist(a['fractional'],[-x for x in b['fractional']]))>=.499
        assert density['result_sha256']==products['result_sha256']
        assert hashlib.sha256(json.dumps(result['snapshot'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==products['result_sha256']
        assert all(v['errors']==v['warnings']==0 and v['checkcif']=='not_run' for v in products['validation'].values())
        cif=gemmi.cif.read_string(products['files']['cif']).sole_block()
        fcf=gemmi.cif.read_string(products['files']['fcf']).sole_block()
        assert len(cif.find_values('_atom_site_label'))==len(candidate.sites)
        obs=list(map(float,fcf.find_values('_refln_F_squared_meas')));calc=list(map(float,fcf.find_values('_refln_F_squared_calc')))
        weights=[row['weight'] for row in result['snapshot']['observations']]
        r1=sum(abs(math.sqrt(max(o,0))-math.sqrt(max(c,0))) for o,c in zip(obs,calc))/sum(math.sqrt(max(o,0)) for o in obs)
        wr2=math.sqrt(sum(w*(o-c)**2 for w,o,c in zip(weights,obs,calc))/sum(w*o*o for w,o in zip(weights,obs)))
        assert abs(float(cif.find_value('_refine_ls_R_factor_all'))-r1)<1e-6
        assert abs(float(cif.find_value('_refine_ls_wR_factor_ref'))-wr2)<1e-6


def test_native_exports_reject_unknown_format_and_map_budget(native_case):
    worker,model,hkl,_=native_case
    response,_=worker.execute('refine',model,hkl,parameters={'max_iterations':0,'export_formats':['pdb']})
    assert response['stop_code']=='native_unsupported_export_format'
    response,_=worker.execute('refine',model,hkl,parameters={'max_iterations':0,'map_peaks':1000})
    assert response['stop_code']=='native_invalid_map_peak_count'
