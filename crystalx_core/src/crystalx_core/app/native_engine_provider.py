"""Native scientific provider beside the external SHELX adapters, never inside one."""
from __future__ import annotations

from dataclasses import asdict,dataclass
import json
from pathlib import Path
import re
import shutil

from crystalx_core.io.shelx_reader import logical_lines
from crystalx_core.native_engine.model import parse_model,parse_hkl,digest
from crystalx_core.native_engine.supervisor import NativeEnvironment,NativeWorker
from crystalx_core.refinement.cycle import FileRefinementResult,checked_res,pinned_bytes,setting_key
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from crystalx_core.workspace.hashing import sha256_file

APPROVED_NATIVE_LOCK='f408b45ea57d9db01d35bdba370a01878558ce7b2d2e21d0b68f9badf696d200'


def registered_worker() -> NativeWorker:
    """Read only a trusted local installation receipt; never install or repair anything."""
    root=Path.home()/'Library/Application Support/AutoCryst/engines/cctbx-arm64'/APPROVED_NATIVE_LOCK
    path=root/'autocryst-engine.json'
    if not path.is_file() or path.is_symlink():
        raise ReconstructionBlocked('native_engine_installation_receipt_missing')
    body=json.loads(path.read_text())
    if set(body)!={'schema','lock_sha256','python_sha256','package_manifest_sha256'} or body['schema']!='autocryst.native-installation/1' or body['lock_sha256']!=APPROVED_NATIVE_LOCK:
        raise ReconstructionBlocked('native_engine_installation_receipt_invalid')
    worker=NativeWorker(NativeEnvironment(root/'env',body['lock_sha256'],body['python_sha256'],body['package_manifest_sha256']))
    worker.environment.verify()
    return worker


def _input(path,maximum):
    pin=sha256_file(path)
    return pinned_bytes(path,pin,maximum=maximum).decode('utf-8'),pin


def _canonical_model_text(path):
    # Q rows and REM metadata are compatibility products, not model constraints.
    rows=[]
    for line in logical_lines(path):
        fields=line.tokens
        if fields and (fields[0].upper()=='REM' or re.fullmatch(r'Q\d+',fields[0],flags=re.I)):
            continue
        rows.extend(line.raw_lines)
    text='\n'.join(rows)+'\n'
    parse_model(text,allow_empty=False)  # all scientific instructions remain and must be supported
    return text


def compatibility_model(result):
    """Serialize our own metrics and signed-map positive peaks, without a vendor banner."""
    text=result['canonical_model_text']
    metric=result['fit']['metrics']
    density=result.get('density')
    record={'schema':'autocryst.native-metrics/1','r1_all':metric['r1_all'],
            'r1_observed':metric['r1_observed'],'wr2':metric['wr2'],'goof':metric['goof'],
            'n_all':metric['reflection_count'],'n_observed':metric['observed_count'],
            'n_parameters':metric['parameter_count'],'r1_observed_cutoff':'I>=2sigma(I)',
            'highest_peak':density['maximum_e_per_angstrom3'] if density else None,
            'deepest_hole':density['minimum_e_per_angstrom3'] if density else None}
    text+='REM AUTOCRYST_NATIVE_METRICS '+json.dumps(record,allow_nan=False,separators=(',',':'))+'\n'
    if density:
        for i,peak in enumerate(density['positive_peaks'],1):
            xyz=' '.join(format(x,'.12g') for x in peak['fractional'])
            text+=f"Q{i} 1 {xyz} 11 0.05 {peak['height_e_per_angstrom3']:.12g}\n"
    return text


class NativeFileRefiner:
    engine='cctbx_native'
    directory_name='native'
    def __init__(self,worker:NativeWorker): self.worker=worker

    def __call__(self,*,model_path,hkl_path,directory,cycles,timeout_s,cancel,adapter=None,
                 plan_peaks=20,method='ls',damp_factor=None,damp_shift_esd_limit=15.,
                 locked_sites=(),limits=None,isotropic=True,fourier_map=2,anisotropic_metals=False):
        if adapter is not None:
            raise ReconstructionBlocked('native_provider_must_not_receive_external_adapter')
        if method!='ls' or damp_factor is not None or locked_sites or not isotropic or fourier_map!=2 or anisotropic_metals:
            raise ReconstructionBlocked('native_isotropic_refinement_policy_unsupported')
        source=checked_res(model_path)
        original_model=sha256_file(model_path);hkl_text,hkl_sha=_input(hkl_path,12*1024*1024)
        model_text=_canonical_model_text(model_path)
        directory.mkdir(parents=True,exist_ok=False)
        (directory/'model-input.res').write_text(model_text)
        response,record=self.worker.execute('refine',model_text,hkl_text,
            parameters={'max_iterations':cycles,'map_peaks':plan_peaks,'export_formats':['res','cif','fcf']},
            timeout_seconds=timeout_s,cancelled=lambda:cancel.cancelled,evidence_root=directory/'engine')
        if sha256_file(model_path)!=original_model or sha256_file(hkl_path)!=hkl_sha:
            raise ReconstructionBlocked('native_refinement_input_changed')
        if response['phase']!='completed':
            raise ReconstructionBlocked('cancelled' if response['phase']=='cancelled' else response.get('stop_code','native_refinement_failed'))
        result=response['result'];metric=result['fit']['metrics'];products=result['products']
        for extension,text in products['files'].items():
            (directory/('candidate.'+extension)).write_text(text)
        normalized=directory/'model.res';normalized.write_text(compatibility_model(result))
        returned=checked_res(normalized)
        if ([(a.label,returned.element_of(a)) for a in returned.atoms]!=[(a.label,source.element_of(a)) for a in source.atoms]
                or setting_key(returned,hkl_sha)!=setting_key(source,hkl_sha)):
            raise ReconstructionBlocked('native_refinement_changed_sites_elements_or_setting')
        paths=[normalized,directory/'candidate.res',directory/'candidate.cif',directory/'candidate.fcf']
        pins=tuple((p.name,sha256_file(p)) for p in paths)
        (directory/'native-products.json').write_text(json.dumps({'engine':self.engine,
            'invocation_id':record.invocation_id,'result_sha256':products['result_sha256'],
            'output_sha256':dict(pins),'input_model_sha256':original_model,'input_hkl_sha256':hkl_sha,
            'compatibility_annotations':'AUTOCRYST_NATIVE_METRICS plus signed-density positive Q features',
            'policy':{'maximum_lm_iterations':cycles,'cycle_shelxl_cycles_is_legacy_alias':True,
                      'fourier_map':'Fo-Fc','plan_peaks':plan_peaks,'input_ls_controls_not_executed':result['input_controls_not_executed']},
            'scientific_validation':'not_checked'},indent=2)+'\n')
        r1=metric['r1_observed'] if metric['r1_observed'] is not None else metric['r1_all']
        return FileRefinementResult(normalized,directory/'candidate.res',directory/'candidate.cif',
            directory/'candidate.fcf',r1,metric['wr2'],metric['goof'],metric['reflection_count'],
            metric['parameter_count'],record,pins,method='native_lm',fourier_map=2)


@dataclass(frozen=True)
class NativeInitialResult:
    status: str
    seed_path: Path | None
    paired_hkl_path: Path
    seed_sha256: str | None
    paired_hkl_sha256: str
    engine_invocations: tuple[dict,...]
    blockers: tuple[str,...]=()
    seed_format: str='shelx'
    engine: str='cctbx_native'
    strategy: str='charge_flipping'

    @property
    def tool_calls(self): return len(self.engine_invocations)
    @property
    def duration_s(self): return sum(row['elapsed_seconds'] for row in self.engine_invocations)
    def to_dict(self):
        return {**asdict(self),'seed_path':str(self.seed_path) if self.seed_path else None,
                'paired_hkl_path':str(self.paired_hkl_path),'schema':'autocryst.native-initial/1',
                'tool_calls':self.tool_calls,'actual_initial_method':'charge_flipping',
                'assignment_performed':False,'scientific_validation':'not_checked'}


def native_initial(*,worker,ins_path,hkl_path,directory,cancel,timeout_s,seed=0):
    directory.mkdir(parents=True,exist_ok=False)
    ins_text,ins_sha=_input(ins_path,2*1024*1024)
    hkl_text,hkl_sha=_input(hkl_path,12*1024*1024)
    original_model=parse_model(ins_text)
    if original_model.sites:
        raise ReconstructionBlocked('native_initial_model_must_be_empty')
    parse_hkl(hkl_text)
    (directory/'original.ins').write_bytes(ins_text.encode())
    hkl=directory/'original.hkl';hkl.write_bytes(hkl_text.encode());hkl.chmod(0o444)
    parameters={'seed':seed,'max_attempts':8,'iterations_per_attempt':500,'refinement_iterations':40,
                'map_peaks':20,'export_formats':['res','cif','fcf']}
    response,record=worker.execute('solve',ins_text,hkl_text,parameters=parameters,
        timeout_seconds=timeout_s,cancelled=lambda:cancel.cancelled,evidence_root=directory/'engine')
    if sha256_file(ins_path)!=ins_sha or sha256_file(hkl_path)!=hkl_sha or sha256_file(hkl)!=hkl_sha:
        raise ReconstructionBlocked('native_initial_input_changed')
    if response['phase']!='completed':
        return NativeInitialResult('CANCELLED' if response['phase']=='cancelled' else 'BLOCKED' if response['phase']=='blocked' else 'FAILED',None,hkl,None,hkl_sha,
            (asdict(record),) if record else (), (response.get('stop_code','native_initial_failed'),))
    result=response['result']
    seed_path=directory/'native-initial.res';seed_path.write_text(compatibility_model(result))
    checked_res(seed_path)
    (directory/'native-initial-policy.json').write_text(json.dumps({'engine':'cctbx_native',
        'actual_initial_method':'charge_flipping','policy':parameters,'original_ins_sha256':ins_sha,
        'original_hkl_sha256':hkl_sha,'solver':result['solver'],'result_sha256':result['products']['result_sha256'],
        'scientific_validation':'not_checked'},indent=2)+'\n')
    return NativeInitialResult('INITIAL_MODEL_READY',seed_path,hkl,sha256_file(seed_path),hkl_sha,(asdict(record),))
