"""Unit tests for Phase B Stage 2: symmetry subgroups, anchor pseudo-symmetry, chirality, Flack/Hooft."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from crystalx_core.app.models import ChemicalPriorInput
from crystalx_core.app.reconstruction_stops import STOP_CODES
from crystalx_core.domain.chemistry import ChemicalPrior
from crystalx_core.domain.chirality import (
    ChivStereoSpec,
    StereoFragmentSpec,
    assess_absolute_structure,
    classify_rs_disorder_test,
    detect_amino_acid_stereocentres,
    evaluate_fragment_hand,
    invert_model_coordinates,
    signed_chiral_volume,
)
from crystalx_core.domain.symmetry import (
    ChiralityCompatibility,
    analyse_symmetry,
    anchor_pseudo_symmetry,
    expand_space_group,
    polar_origin_axes,
    proper_subgroup,
)
from crystalx_core.io.shelx_res import read_res
from crystalx_core.io.shelxl_lst import parse_lst_text
from crystalx_core.validation.platon import parse_chk_text


def test_proper_subgroup_centrosymmetric_and_glide_closure() -> None:
    # P21/m (LATT 1, SYMM -x, y+1/2, -z) -> P21 (LATT -1)
    p21m = proper_subgroup(1, ("-x, y+1/2, -z",))
    assert p21m is not None
    assert p21m.subgroup_latt == -1
    assert p21m.index == 2
    assert p21m.z_prime_multiplier == 2
    assert len(p21m.subgroup_symm) == 1
    assert p21m.candidate_twin_laws == ()
    assert analyse_symmetry(p21m.subgroup_latt, p21m.subgroup_symm).compatibility is ChiralityCompatibility.SOHNCKE

    # P21/c specified ONLY by its c-glide (x, 1/2-y, 1/2+z) + LATT 1:
    # naive SYMM filtering would drop the glide and wrongly give P1; exact closure recovers P21!
    p21c_from_glide = proper_subgroup(1, ("x, 1/2-y, 1/2+z",))
    assert p21c_from_glide is not None
    assert p21c_from_glide.subgroup_latt == -1
    assert len(p21c_from_glide.subgroup_symm) == 1
    sub_ops = expand_space_group(p21c_from_glide.subgroup_latt, p21c_from_glide.subgroup_symm)
    assert len(sub_ops) == 2
    assert all(op.is_proper for op in sub_ops)
    assert p21c_from_glide.candidate_twin_laws == ()

    # C2/c -> C2 (LATT 7 -> LATT -7)
    c2c = proper_subgroup(7, ("-x, y, 1/2-z",))
    assert c2c is not None
    assert c2c.subgroup_latt == -7
    assert len(c2c.subgroup_symm) == 1
    assert c2c.candidate_twin_laws == ()

    # P-1 -> P1
    p_1 = proper_subgroup(1, ())
    assert p_1 is not None
    assert p_1.subgroup_latt == -1
    assert p_1.subgroup_symm == ()
    assert p_1.candidate_twin_laws == ()

    # Already Sohncke -> None
    assert proper_subgroup(-1, ("-x, y+1/2, -z",)) is None


def test_proper_subgroup_pna21_to_p21_derives_exact_laue_twin_law() -> None:
    pna21_symm = ("-x, -y, 1/2+z", "1/2-x, 1/2+y, 1/2+z", "1/2+x, 1/2-y, z")
    sub = proper_subgroup(-1, pna21_symm)
    assert sub is not None
    assert sub.subgroup_latt == -1
    assert sub.index == 2
    assert len(sub.subgroup_symm) == 1
    assert sub.preserves_hkl_indexing is True
    # Pna21 -> P21(c) loses orthorhombic 2-fold perpendicular to c -> 1 proper twin law coset.
    assert len(sub.candidate_twin_laws) == 1
    twin = sub.candidate_twin_laws[0]
    assert twin in (
        ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    )


def test_polar_origin_axes() -> None:
    assert polar_origin_axes(expand_space_group(-1, ())) == ("x", "y", "z")
    assert polar_origin_axes(expand_space_group(-1, ("-x, y+1/2, -z",))) == ("y",)
    assert polar_origin_axes(
        expand_space_group(-1, ("-x, -y, 1/2+z", "1/2-x, 1/2+y, 1/2+z", "1/2+x, 1/2-y, z"))
    ) == ("z",)
    assert polar_origin_axes(
        expand_space_group(-1, ("1/2-x, -y, 1/2+z", "-x, 1/2+y, 1/2-z", "1/2+x, 1/2-y, -z"))
    ) == ()


def test_anchor_pseudo_symmetry_across_space_groups() -> None:
    ortho_cell = (12.0, 14.0, 16.0, 90.0, 90.0, 90.0)
    mono_cell = (12.0, 14.0, 16.0, 90.0, 102.0, 90.0)

    # 1. Single metal in P1 -> extra -I at (x_M, y_M, z_M), no mirror
    ops_p1 = expand_space_group(-1, ())
    rep_p1 = anchor_pseudo_symmetry(mono_cell, ops_p1, [("Ag", (0.17, 0.29, 0.41))])
    assert rep_p1.has_extra_inversion is True
    assert rep_p1.has_extra_improper is True
    assert rep_p1.polar_axes == ("x", "y", "z")
    inv_op = next(op for op in rep_p1.extra_operations if op.kind == "inversion")
    assert math.isclose(inv_op.location_frac[0], 0.17, abs_tol=1e-4)
    assert math.isclose(inv_op.location_frac[1], 0.29, abs_tol=1e-4)
    assert math.isclose(inv_op.location_frac[2], 0.41, abs_tol=1e-4)

    # 2. Single metal in P21 -> extra -I AND induced mirror m_y at y = 0.23
    ops_p21 = expand_space_group(-1, ("-x, y+1/2, -z",))
    rep_p21 = anchor_pseudo_symmetry(mono_cell, ops_p21, [("Ag", (0.15, 0.23, 0.37))])
    assert rep_p21.has_extra_inversion is True
    assert rep_p21.polar_axes == ("y",)
    mirrors = [op for op in rep_p21.extra_operations if op.kind == "mirror"]
    assert len(mirrors) == 1
    assert mirrors[0].normal_axis == (0, 1, 0)
    # Test shifted() moves the mirror plane cleanly
    shifted = mirrors[0].shifted((0.0, 0.13, 0.0))
    assert math.isclose(shifted.apply((0.4, 0.23 + 0.13, 0.7))[1], (0.23 + 0.13) % 1.0, abs_tol=1e-5)

    # 3. Single metal in Pna21 -> extra -I AND mirror m_z at z = 0.31
    ops_pna21 = expand_space_group(
        -1, ("-x, -y, 1/2+z", "1/2-x, 1/2+y, 1/2+z", "1/2+x, 1/2-y, z")
    )
    rep_pna21 = anchor_pseudo_symmetry(ortho_cell, ops_pna21, [("Ag", (0.18, 0.27, 0.31))])
    assert rep_pna21.has_extra_inversion is True
    assert rep_pna21.polar_axes == ("z",)
    assert any(op.kind == "mirror" and op.normal_axis == (0, 0, 1) for op in rep_pna21.extra_operations)

    # 4. Single metal in P212121 at general position -> NO extra improper operation!
    ops_p212121 = expand_space_group(
        -1, ("1/2-x, -y, 1/2+z", "-x, 1/2+y, 1/2-z", "1/2+x, 1/2-y, -z")
    )
    rep_gen = anchor_pseudo_symmetry(ortho_cell, ops_p212121, [("Ag", (0.13, 0.21, 0.37))])
    assert rep_gen.has_extra_improper is False

    # 5. Single metal in P212121 near x = 0 -> detects extra mirror m_x (and induced -I via 21_x * m_x!)
    rep_near = anchor_pseudo_symmetry(ortho_cell, ops_p212121, [("Ag", (0.002, 0.21, 0.37))])
    assert rep_near.has_extra_improper is True
    assert any(op.kind in ("mirror", "glide") and op.normal_axis == (1, 0, 0) for op in rep_near.extra_operations)

    # 5b. Two metals in P1 symmetric across z = 0.25 (different x,y? No, same x,y -> mirror m_z, NO inversion!)
    # Add a 3rd metal on z = 0.25 at different (x,y) to break the inversion midpoint while preserving mirror m_z!
    rep_mirror_only = anchor_pseudo_symmetry(
        ortho_cell,
        ops_p1,
        [("Ag", (0.10, 0.20, 0.15)), ("Ag", (0.10, 0.20, 0.35)), ("Ag", (0.45, 0.60, 0.25))],
    )
    assert rep_mirror_only.has_extra_improper is True
    assert rep_mirror_only.has_extra_inversion is False
    assert any(op.kind == "mirror" and op.normal_axis == (0, 0, 1) for op in rep_mirror_only.extra_operations)

    # 6. Two unrelated metals in P21 -> NO extra improper operation
    rep_two = anchor_pseudo_symmetry(
        mono_cell, ops_p21, [("Ag", (0.12, 0.15, 0.23)), ("Ag", (0.41, 0.33, 0.19))]
    )
    assert rep_two.has_extra_improper is False

    # 7. Centrosymmetric P21/c -> space_group_is_centrosymmetric=True, no extra ops
    ops_p21c = expand_space_group(1, ("-x, 1/2+y, 1/2-z",))
    rep_centro = anchor_pseudo_symmetry(mono_cell, ops_p21c, [("Cu", (0.21, 0.19, 0.28))])
    assert rep_centro.space_group_is_centrosymmetric is True
    assert rep_centro.has_extra_improper is False


def test_signed_chiral_volume_and_amino_acid_detection(tmp_path: Path) -> None:
    # Ideal right-handed L-amino acid tripod (H toward +z; N -> C_carb -> C_beta clockwise viewed from +z):
    ca = (0.0, 0.0, 0.0)
    n_pos = (-1.20, -0.70, -0.50)
    c_carb = (0.00, 1.40, -0.50)
    c_beta = (1.20, -0.70, -0.50)
    vol_l, norm_l = signed_chiral_volume(ca, n_pos, c_carb, c_beta)
    assert vol_l > 0.0
    assert norm_l > 0.45

    # Mirror across xy-plane (negate z) gives D-amino acid with negative signed volume
    vol_d, norm_d = signed_chiral_volume(ca, (-1.20, -0.70, 0.50), (0.00, 1.40, 0.50), (1.20, -0.70, 0.50))
    assert vol_d < 0.0
    assert math.isclose(vol_d, -vol_l, rel_tol=1e-6)

    # Write a minimal P1 .res with an element-assigned L-alanine fragment in a 20 A cubic box
    def _write_res(path: Path, atoms: list[tuple[str, str, tuple[float, float, float]]]) -> Path:
        sfac = []
        for _lbl, el, _xyz in atoms:
            if el not in sfac:
                sfac.append(el)
        lines = [
            "TITL chiral_test",
            "CELL 1.54184 20.0 20.0 20.0 90.0 90.0 90.0",
            "ZERR 1 0.001 0.001 0.001 0.0 0.0 0.0",
            "LATT -1",
            "SFAC " + " ".join(sfac),
            "UNIT " + " ".join("4" for _ in sfac),
            "FVAR 1.0",
        ]
        for lbl, el, (x, y, z) in atoms:
            lines.append(f"{lbl} {sfac.index(el)+1} {x/20.0:.6f} {y/20.0:.6f} {z/20.0:.6f} 11.0 0.03")
        lines += ["HKLF 4", "END"]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    # Shift molecule to box centre (10, 10, 10)
    def _shift(pt: tuple[float, float, float], sign_z: float = 1.0) -> tuple[float, float, float]:
        return (10.0 + pt[0], 10.0 + pt[1], 10.0 + sign_z * pt[2])

    # Element-assigned L-alanine with genuinely trigonal-planar sp2 carbonyl C1 (O1, O2 in CA1-C1 plane)
    # Direction along CA1->C1 is u = (0, 1.40, -0.50)/1.4866; perp in-plane is (1, 0, 0).
    # Place O1/O2 at C1 + 1.25*(cos(60)*u ± sin(60)*e_x) -> exact 120 deg sp2 planar!
    l_u = math.hypot(1.40, -0.50)
    uy, uz = 1.40 / l_u, -0.50 / l_u
    o1_pt = (1.25 * math.sqrt(3) / 2.0, 1.40 + 1.25 * 0.5 * uy, -0.50 + 1.25 * 0.5 * uz)
    o2_pt = (-1.25 * math.sqrt(3) / 2.0, 1.40 + 1.25 * 0.5 * uy, -0.50 + 1.25 * 0.5 * uz)
    l_atoms = [
        ("CA1", "C", _shift(ca)),
        ("N1", "N", _shift(n_pos)),
        ("C1", "C", _shift(c_carb)),
        ("O1", "O", _shift(o1_pt)),
        ("O2", "O", _shift(o2_pt)),
        ("CB1", "C", _shift(c_beta)),
    ]
    res_l = read_res(_write_res(tmp_path / "l_ala.res", l_atoms))
    obs_l = detect_amino_acid_stereocentres(res_l, expected_hand="L")
    assert len(obs_l) == 1
    assert obs_l[0].observed_hand == "L"
    assert obs_l[0].matches_prior is True
    assert obs_l[0].detection_mode == "element_assigned"

    verdict_l = evaluate_fragment_hand(res_l, prior=ChemicalPrior(amino_acid_hand="L"))
    assert verdict_l.status == "matches_prior"
    verdict_wrong = evaluate_fragment_hand(res_l, prior=ChemicalPrior(amino_acid_hand="D"))
    assert verdict_wrong.status == "inverted_from_prior"

    # Provisional C-only Alanine-like (both N1 and CB1 are deg-1 C): MUST strictly abstain!
    c_only_ala = [(lbl, "C", xyz) for lbl, _el, xyz in l_atoms]
    res_c_ala = read_res(_write_res(tmp_path / "c_only_ala.res", c_only_ala))
    assert detect_amino_acid_stereocentres(
        res_c_ala,
        expected_hand="L",
        provisional_site_ids=frozenset(lbl for lbl, _, _ in c_only_ala),
    ) == ()

    # Provisional C-only with deg-2 side chain (Val/Leu-like): abstains if unexplained Q on deg-1 site,
    # succeeds ONLY when unexplained_q_neighbors[N1] == 0!
    c_only_ext = c_only_ala + [("CG1", "C", _shift((2.30, -1.30, -1.20)))]
    res_c_ext = read_res(_write_res(tmp_path / "c_only_ext.res", c_only_ext))
    prov_all = frozenset(lbl for lbl, _, _ in c_only_ext)
    assert detect_amino_acid_stereocentres(
        res_c_ext, expected_hand="L", provisional_site_ids=prov_all, unexplained_q_neighbors={"N1": 1}
    ) == ()
    obs_ext = detect_amino_acid_stereocentres(
        res_c_ext, expected_hand="L", provisional_site_ids=prov_all, unexplained_q_neighbors={"N1": 0}
    )
    assert len(obs_ext) == 1
    assert obs_ext[0].observed_hand == "L"
    assert obs_ext[0].detection_mode == "provisional_backbone_topology"


def test_invert_model_coordinates_enantiomorphic_p31_to_p32(tmp_path: Path) -> None:
    p31 = tmp_path / "p31.res"
    p31.write_text(
        "\n".join(
            [
                "TITL p31_test",
                "CELL 1.54184 10.0 10.0 15.0 90.0 90.0 120.0",
                "ZERR 3 0.001 0.001 0.001 0.0 0.0 0.0",
                "LATT -1",
                "SYMM -y, x-y, z+1/3",
                "SYMM -x+y, -x, z+2/3",
                "SFAC C",
                "UNIT 6",
                "FVAR 1.0",
                "C1 1 0.150000 0.250000 0.100000 11.0 0.03",
                "HKLF 4",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "p32.res"
    report = invert_model_coordinates(read_res(p31), out)
    assert report["mode"] == "whole_structure_inversion"
    assert report["inverted_site_count"] == 1
    assert len(report["symm_translations_flipped"]) == 2
    inverted = read_res(out)
    assert math.isclose(inverted.atoms[0].x, -0.15, abs_tol=1e-6)
    assert "2/3" in inverted.header.symm[0]
    assert "1/3" in inverted.header.symm[1]


def test_flack_hooft_parsing_and_absolute_structure_verdicts() -> None:
    lst_text = """
    R1 = 0.0328 for 10200 Fo > 4sig(Fo) and 0.0350 for all 10587 data
    wR2 = 0.0863, GooF = S = 1.027, Restrained GooF = 1.027 for all data
    Flack x = -0.022 ( 0.007 ) from 1350 Parsons quotients
    """
    lst = parse_lst_text(lst_text)
    assert lst.flack is not None
    assert math.isclose(lst.flack.x or 0.0, -0.022, abs_tol=1e-6)
    assert math.isclose(lst.flack.su or 0.0, 0.007, abs_tol=1e-6)
    assert lst.flack.method == "parsons"
    assert lst.flack.n_quotients == 1350

    chk_text = """
    PLAT033_ALERT_4_G Flack x Value Deviates > 3.0 * sigma from Zero ...
    Hooft y = -0.018(6)
    P2(true) = 1.000
    P3(true) = 1.000  P3(rac-twin) = 0.000  P3(false) = 0.000
    Bijvoet Pairs : 1350
    """
    rep = parse_chk_text(chk_text)
    assert rep.hooft is not None
    assert math.isclose(rep.hooft.y or 0.0, -0.018, abs_tol=1e-6)
    assert math.isclose(rep.hooft.su or 0.0, 0.006, abs_tol=1e-6)
    assert rep.hooft.n_bijvoet_pairs == 1350
    assert len(rep.chirality_alerts) == 1

    v_ok = assess_absolute_structure(lst, platon_report=rep, enantiopure=False, has_unmerged_friedel_pairs=True)
    assert v_ok.status == "confirmed_hand"
    assert v_ok.agrees_with_platon is True

    # Merged Friedel pairs or MERG 4 forces unavailable!
    assert assess_absolute_structure(lst, has_unmerged_friedel_pairs=False).status == "unavailable"
    assert assess_absolute_structure(lst, has_unmerged_friedel_pairs=True, ins_merg_code=4).status == "unavailable"

    # Wrong hand Flack x = 0.99(2)
    lst_inv = parse_lst_text(
        "Flack x = 0.99(2) by Parsons' method\n ** Absolute structure probably wrong - invert and repeat **\n"
    )
    assert lst_inv.flack is not None
    assert lst_inv.flack.advice == "invert_suggested"
    assert not lst_inv.has_fatal_error
    v_inv = assess_absolute_structure(lst_inv, has_unmerged_friedel_pairs=True)
    assert v_inv.status == "invert_hand"


def test_rs_disorder_test_and_stop_codes_and_prior_roundtrip() -> None:
    artefact = classify_rs_disorder_test(
        prior_only_wr2=0.142, free_var_wr2=0.141, major_occupancy=0.96, max_removed_image_peak_e_a3=0.45
    )
    assert artefact.classification == "pseudo_symmetry_artefact_resolved"

    genuine = classify_rs_disorder_test(
        prior_only_wr2=0.180, free_var_wr2=0.125, major_occupancy=0.52, max_removed_image_peak_e_a3=2.3
    )
    assert genuine.classification == "genuine_disorder_or_racemic"

    for code in (
        "space_group_conflicts_with_enantiopure_prior",
        "anchor_substructure_pseudo_symmetric",
        "hand_not_resolved",
    ):
        assert code in STOP_CODES

    inp = ChemicalPriorInput(metals=("Ag",), enantiopure=True, amino_acid_hand="L")
    assert inp.validate() == []
    assert ChemicalPriorInput.from_dict(inp.to_dict()) == inp
    assert inp.to_prior().is_enantiopure()[0] is True
    assert inp.to_prior().has_stereochemical_hand_prior is True

    bad = ChemicalPriorInput(racemic=True, enantiopure=True)
    assert any(i.code == "contradictory_chirality_prior" for i in bad.validate())
