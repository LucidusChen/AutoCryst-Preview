from pathlib import Path
import pytest

from crystalx_core.refinement.free_set import make_split, paired_decision
from crystalx_core.workflow.reconstruction import ReconstructionBlocked


def inputs(directory, count=600):
    ins=directory/'case.ins';hkl=directory/'case.hkl'
    ins.write_text('TITL split\nCELL .71 10 11 12 90 90 90\nLATT 1\nSFAC C O\nUNIT 4 2\nHKLF 4\nEND\n')
    rows=[f'{sign*(i%30+1):4d}{sign*(i//30+1):4d}{0:4d}{-12.:8.2f}{2.:8.2f}{3:4d}'
          for i in range(count) for sign in (1,-1)]
    hkl.write_text('\n'.join(rows)+'\n')
    return ins,hkl,rows


def test_split_groups_friedels_and_is_order_independent(tmp_path):
    pytest.importorskip('gemmi')
    ins,hkl,rows=inputs(tmp_path)
    original=hkl.read_bytes()
    first=make_split(ins,hkl,tmp_path/'a')
    assert len(first.free)==30 and len(first.groups)==600
    work=first.work_path.read_text().splitlines()[:-1]
    flagged=first.flagged_path.read_text().splitlines()[:-1]
    assert len(work)==1140 and hkl.read_bytes()==original
    assert [row[:28] for row in flagged]==[row[:28] for row in rows]
    for line in flagged:
        idx=tuple(int(line[i:i+4]) for i in (0,4,8))
        assert int(line[28:])==(-3 if first.group(idx) in first.free else 3)
    hkl.write_text('\n'.join(reversed(rows))+'\n')
    assert make_split(ins,hkl,tmp_path/'b').free==first.free


@pytest.mark.parametrize('case', ['small','twin','negative','trailing','transform'])
def test_ineligible_splits_block(tmp_path,case):
    pytest.importorskip('gemmi')
    ins,hkl,rows=inputs(tmp_path,12 if case=='small' else 600)
    if case=='twin':ins.write_text(ins.read_text().replace('HKLF 4','TWIN -1 0 0 0 -1 0 0 0 -1\nHKLF 5'))
    if case=='negative':hkl.write_text(rows[0][:28]+'  -3\n')
    if case=='trailing':hkl.write_text(rows[0]+' unexpected\n')
    if case=='transform':ins.write_text(ins.read_text().replace('HKLF 4','HKLF 4 1 0 1 0 1 0 0 0 0 1'))
    with pytest.raises(ReconstructionBlocked): make_split(ins,hkl,tmp_path/'a')


def test_paired_thresholds_and_bootstrap():
    pytest.importorskip('numpy')
    c={i:(1.,10.,2.,10.) for i in range(20)}
    for numerator,weighted,accepted in [(.96,2.,True),(.99,1.,False),(.96,2.1,False)]:
        g={i:(numerator,10.,weighted,10.) for i in c}
        result=paired_decision(c,g)
        assert result['accepted'] is accepted
        assert result==paired_decision(c,g)
        assert result['bootstrap_95_interval'][0]==pytest.approx((numerator-1)/10)


def test_vendor_trailer_is_ignored_only_after_terminator(tmp_path):
    pytest.importorskip('gemmi')
    ins,hkl,rows=inputs(tmp_path)
    sentinel='   0   0   0    0.00    0.00'
    hkl.write_text('\n'.join([*rows,sentinel,'TITL synthetic footer','HKLF 4','END','_computing_structure_solution test'])+'\n')
    split=make_split(ins,hkl,tmp_path/'a')
    assert 'footer' not in split.work_path.read_text()
    with hkl.open('a') as stream:stream.write(rows[0]+'\n')
    with pytest.raises(ReconstructionBlocked,match='trailing_reflection_data'):
        make_split(ins,hkl,tmp_path/'b')


def test_score_uses_working_fvar_scale_and_detects_native_disagreement(tmp_path):
    """LIST 4 has a different display scale; the raw intensities are authoritative."""
    pytest.importorskip('gemmi')
    from dataclasses import replace
    from crystalx_core.refinement.free_set import score_result
    from crystalx_core.refinement.cycle import FileRefinementResult
    from crystalx_core.workspace.hashing import sha256_file
    ins,hkl,_=inputs(tmp_path,400)
    # Separate native keys so the fixture directly tests the singleton formula.
    rows=[f'{i%30+1:4d}{i//30+1:4d}{1:4d}{100.:8.2f}{4.:8.2f}' for i in range(400)]
    hkl.write_text('\n'.join(rows)+'\n')
    split=make_split(ins,hkl,tmp_path/'split')
    model=tmp_path/'model.res';model.write_text('FVAR 2\nEND\n')
    fcf=tmp_path/'trial.fcf';lst=tmp_path/'trial.lst'
    keys=('index_h','index_k','index_l','F_squared_calc','F_squared_meas','F_squared_sigma','observed_status')
    data=['data_test','loop_',*('_refln_'+tag for tag in keys)]
    for row in rows:
        h=tuple(int(row[n:n+4]) for n in (0,4,8))
        data.append(' '.join(map(str,h))+f' 25 400 16 {"x" if split.group(h) in split.free else "o"}')
    fcf.write_text('\n'.join(data)+'\n')
    lst.write_text('R1(Free) = 0.0000 for 20 Fo > 4sig(Fo) and 0.0000 for all 20 data\n')
    result=FileRefinementResult(model,model,None,fcf,0.,0.,1.,380,5,None)
    def pinned():
        return replace(result,artifact_sha256s=tuple((path.name,sha256_file(path)) for path in (model,fcf,lst)))
    _,m=score_result(pinned(),split)
    assert m['free_r1_all']==m['free_wr2_sigma']==0 and m['working_intensity_scale']==4
    lst.write_text(lst.read_text().replace('0.0000 for all','0.2500 for all'))
    with pytest.raises(ReconstructionBlocked,match='disagrees_with_listing'):score_result(pinned(),split)


def test_work_only_initial_and_symmetry_must_agree(tmp_path):
    pytest.importorskip('gemmi')
    from types import SimpleNamespace
    from crystalx_core.refinement.free_set import verify_initial_split
    from crystalx_core.workspace.hashing import sha256_file
    ins,hkl,_=inputs(tmp_path)
    split=make_split(ins,hkl,tmp_path/'split')
    stage=tmp_path/'stage';stage.mkdir()
    (stage/'original.hkl').write_bytes(split.work_path.read_bytes())
    seed=stage/'case.res';seed.write_bytes(ins.read_bytes())
    initial=SimpleNamespace(seed_path=seed,seed_sha256=sha256_file(seed),paired_hkl_path=split.work_path,
        paired_hkl_sha256=split.work_sha256,strategy=SimpleNamespace(value='small_molecule'))
    verify_initial_split(initial,ins,split)
    seed.write_text(seed.read_text().replace('LATT 1','LATT -1'))
    initial.seed_sha256=sha256_file(seed)
    with pytest.raises(ReconstructionBlocked,match='group_changed'):verify_initial_split(initial,ins,split)
    (stage/'original.hkl').write_bytes(hkl.read_bytes())
    with pytest.raises(ReconstructionBlocked,match='initial_work_input'):verify_initial_split(initial,ins,split)
