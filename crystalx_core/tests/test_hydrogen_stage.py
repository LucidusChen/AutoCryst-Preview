from pathlib import Path
import pytest
from crystalx_core.app.hydrogen_stage import listing_connectivity,hfix_instructions,write_hydrogen_input,hydro_request
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.cycle import checked_res

SRC=Path(__file__).resolve().parents[2]/'crystalx_engine/inference_repo'


def test_published_hfix_mapping_uses_listing_degree(tmp_path):
    if not (SRC/'crystalx_infer/common/hydrogen.py').exists():pytest.skip('optional upstream mapping')
    p=tmp_path/'test.lst';p.write_text('Covalent radii and connectivity table\nC1 - C2 C3_$1\nO1 - C1\nC2 - C1\nC3 - no bonds found\nReflections')
    names=('C1','O1','C2','C3');graph=listing_connectivity(p,names)
    lines,counts=hfix_instructions(SRC,names,[1,1,3,0],graph)
    assert set(lines)=={'HFIX 43 C1','HFIX 147 O1','HFIX 137 C2'}
    assert counts=={'C1':1,'O1':1,'C2':3}
    with pytest.raises(ReconstructionBlocked):listing_connectivity(p,names+('C4',))
    with pytest.raises(ReconstructionBlocked):hfix_instructions(SRC,names,[1,2],graph)


def test_weight_uses_only_post_end_recommendation(tmp_path):
    src=tmp_path/'a.res';out=tmp_path/'b.ins'
    src.write_text('TITL weight\nFVAR 1\nWGHT .1 0\nHKLF 4\nEND\nWGHT .023 1.12\nQ1 1 .1 .1 .1 11 .1\n')
    assert tuple(write_hydrogen_input(src,out,apply_weight=True))==('.023','1.12')
    assert 'WGHT .023 1.12' in out.read_text() and 'Q1' not in out.read_text()
    src.write_text(out.read_text())
    with pytest.raises(ReconstructionBlocked):write_hydrogen_input(src,out,apply_weight=True)


def test_riding_permission_is_scoped_to_supported_hydrogens(tmp_path):
    src=tmp_path/'a.res'
    src.write_text('TITL t\nCELL .71 8 9 10 90 90 90\nLATT -1\nSFAC C H\nUNIT 1 1\nFVAR 1\nC1 1 .1 .2 .3 11 .05\nAFIX 43\nH1 2 .13 .24 .32 11 -1.2\nAFIX 0\nHKLF 4\nEND\n')
    assert len(checked_res(src,allow_riding_h=True).atoms)==2
    with pytest.raises(ReconstructionBlocked):checked_res(src)
    src.write_text(src.read_text().replace('H1 2','C2 1'))
    with pytest.raises(ReconstructionBlocked):checked_res(src,allow_riding_h=True)


def test_hydrogen_descriptors_are_actual_heavy_elements_in_file_order(tmp_path):
    pytest.importorskip('gemmi');pytest.importorskip('scipy')
    src=tmp_path/'a.res';src.write_text('TITL graph\nCELL .71 8 9 10 90 90 90\nLATT 1\nSFAC C O\nUNIT 12 2\nFVAR 1\nC1 1 .1 .2 .3 11 .05\nO1 2 .2 .1 .3 11 .06\nHKLF 4\nEND\n')
    r=hydro_request(read_res(src));assert r.main_site_count==2 and r.site_ids[:2]==('C1','O1') and r.atomic_numbers[:2]==(6,8)


def test_listing_uses_shelx_case_insensitive_ids(tmp_path):
    p=tmp_path/'case.lst'
    p.write_text('Covalent radii and connectivity table\nZn1 - O1 O1_$2\nO1 - Zn1\nReflections\n')
    assert listing_connectivity(p,['ZN1','O1'])=={'ZN1':['O1','O1_$2'],'O1':['Zn1']}
