"""Unit & synthetic crystallographic tests for GWEN (Guided Weighted Expansion from Nuclei)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from crystalx_core.app.gwen_phasing import (
    GWENConfig,
    GWENPeak,
    assess_gwen_suitability,
    cluster_disconnected_voids,
    compute_sim_read_weights,
    find_heavy_nuclei_patterson,
    run_gwen_initial_solution,
)
from crystalx_core.app.solve_routes import (
    InitialRouteConfig,
    InitialStrategy,
    plan_initial_route,
)
from crystalx_core.refinement.cycle import cell_values
from crystalx_core.workflow.reconstruction import ReconstructionBlocked


def _build_synthetic_crystal_dataset(
    tmp_path: Path,
    *,
    cell: tuple[float, float, float, float, float, float],
    latt: int,
    symm: tuple[str, ...],
    sfac: tuple[str, ...],
    unit: tuple[int, ...],
    true_atoms: list[tuple[str, tuple[float, float, float], float, float]],
    d_min: float = 0.85,
) -> tuple[Path, Path]:
    """Generate exact synthetic HKLF 4 intensities from true_atoms via gemmi (zero private data)."""
    import gemmi

    ins_lines = [
        "TITL synthetic_gwen_test",
        f"CELL 0.71073 {cell[0]:.4f} {cell[1]:.4f} {cell[2]:.4f} {cell[3]:.2f} {cell[4]:.2f} {cell[5]:.2f}",
        "ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01",
        f"LATT {latt}",
        *(f"SYMM {s}" for s in symm),
        "SFAC " + " ".join(sfac),
        "UNIT " + " ".join(str(u) for u in unit),
        "HKLF 4",
        "END",
    ]
    ins_path = tmp_path / "case.ins"
    ins_path.write_text("\n".join(ins_lines) + "\n", encoding="utf-8")

    from crystalx_core.app.gwen_phasing import _symop_matrices
    import numpy as np

    g_cell = gemmi.UnitCell(*cell)
    op_mats = _symop_matrices(latt, symm)
    st = gemmi.SmallStructure()
    st.cell = g_cell
    st.spacegroup_hm = "P 1"
    for idx, (el, (x, y, z), occ, u_iso) in enumerate(true_atoms, 1):
        f0 = np.array([x, y, z], dtype=np.float64)
        for op_i, (rot, trans) in enumerate(op_mats):
            fi = rot @ f0 + trans
            site = gemmi.SmallStructure.Site()
            site.label = f"{el}{idx}_{op_i}"
            site.element = gemmi.Element(el)
            site.fract = gemmi.Fractional(float(fi[0]), float(fi[1]), float(fi[2]))
            site.occ = occ
            site.u_iso = u_iso
            st.sites.append(site)

    calc = gemmi.StructureFactorCalculatorX(g_cell)
    hmax = int(math.floor(cell[0] / d_min))
    kmax = int(math.floor(cell[1] / d_min))
    lmax = int(math.floor(cell[2] / d_min))

    hkl_lines = []
    for h in range(-hmax, hmax + 1):
        for k in range(-kmax, kmax + 1):
            for l in range(0, lmax + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                if l == 0 and (k < 0 or (k == 0 and h < 0)):
                    continue
                if g_cell.calculate_d((h, k, l)) < d_min:
                    continue
                fc = calc.calculate_sf_from_small_structure(st, (h, k, l))
                i_val = abs(fc) ** 2
                sig_val = max(0.5, 0.03 * i_val)
                hkl_lines.append(f"{h:4d}{k:4d}{l:4d}{i_val:8.2f}{sig_val:8.2f}   1")
    hkl_lines.append("   0   0   0    0.00    0.00   0")
    hkl_path = tmp_path / "case.hkl"
    hkl_path.write_text("\n".join(hkl_lines) + "\n", encoding="utf-8")
    return ins_path, hkl_path


def test_gwen_suitability_rejects_light_organic_and_accepts_metal_complex(tmp_path: Path) -> None:
    light = assess_gwen_suitability(("C", "H", "N", "O"), (40, 44, 4, 8), latt=1, symm=())
    assert light["suitable"] is False
    assert light["heavy_elements"] == []

    cu_p1bar = assess_gwen_suitability(("C", "H", "Cu", "N", "O"), (22, 26, 1, 8, 4), latt=1, symm=())
    assert cu_p1bar["suitable"] is True
    assert cu_p1bar["heavy_elements"] == ["Cu"]
    assert cu_p1bar["special_position_expected"] is True
    assert cu_p1bar["expected_asu_nuclei"] == 1
    assert cu_p1bar["heavy_share_all"] > 0.30

    # plan_initial_route must cleanly block organic-only dataset for GWEN
    ins = tmp_path / "org.ins"
    hkl = tmp_path / "org.hkl"
    ins.write_text(
        "TITL organic\nCELL 0.71073 8 9 10 90 90 90\nLATT 1\nSFAC C H N O\nUNIT 20 24 4 4\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    hkl.write_text("   1   0   0  100.00    2.00\n   0   0   0    0.00    0.00\n", encoding="utf-8")
    plan = plan_initial_route(
        InitialRouteConfig(strategy=InitialStrategy.GWEN),
        ins_path=ins,
        hkl_path=hkl,
        work_dir=tmp_path / "work",
    )
    assert any("gwen_unsuitable" in b for b in plan.blockers)


def test_gwen_route_config_roundtrip() -> None:
    cfg = InitialRouteConfig(
        strategy=InitialStrategy.GWEN,
        gwen_max_shells=5,
        gwen_nuclei_finder="patterson_fft",
        gwen_min_heavy_share=0.20,
        gwen_max_new_peaks_per_shell=10,
    )
    restored = InitialRouteConfig.from_dict(cfg.to_dict())
    assert restored == cfg


def test_sim_read_weights_centric_acentric_monotonic_and_overflow_safe() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    n = 200
    d = np.linspace(5.0, 0.85, n)
    fo = np.linspace(10.0, 120.0, n)
    fc = fo * 0.92 + 3.0
    centric = np.zeros(n, dtype=bool)
    centric[::2] = True
    eps = np.ones(n, dtype=np.float64)

    res = compute_sim_read_weights(fo, fc, d, centric, eps)
    assert np.all(np.isfinite(res["fom"]))
    assert np.all((res["fom"] >= 0.0) & (res["fom"] <= 1.0))
    assert 0.3 < res["mean_fom"] <= 1.0
    assert 0.1 < res["mean_sigma_a"] < 1.0
    assert res["r_calc"] < 0.20

    # Extreme amplitude test: i1e/i0e must never overflow to NaN
    big_fo = np.full(60, 1e6)
    big_fc = np.full(60, 1e6)
    res_big = compute_sim_read_weights(big_fo, big_fc, np.linspace(4.0, 0.9, 60), np.zeros(60, dtype=bool), np.ones(60))
    assert np.all(np.isfinite(res_big["fom"]))


def test_gwen_patterson_recovers_general_position_heavy_nucleus(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")
    np = pytest.importorskip("numpy")

    # Synthetic P-1 crystal with 2 Ag atoms in general position (1 in ASU) + 4 coordinated O/C atoms
    cell = (9.0, 10.0, 11.0, 90.0, 90.0, 90.0)
    ag_true = (0.18, 0.24, 0.31)
    true_atoms = [
        ("Ag", ag_true, 1.0, 0.02),
        ("O", (0.18, 0.46, 0.31), 1.0, 0.03),   # 2.20 A from Ag
        ("O", (0.42, 0.24, 0.31), 1.0, 0.03),   # 2.16 A from Ag
        ("C", (0.18, 0.59, 0.31), 1.0, 0.04),   # 1.30 A from O1
    ]
    ins_path, hkl_path = _build_synthetic_crystal_dataset(
        tmp_path,
        cell=cell,
        latt=1,
        symm=(),
        sfac=("C", "O", "Ag"),
        unit=(2, 4, 2),
        true_atoms=true_atoms,
        d_min=0.90,
    )
    from crystalx_core.app.gwen_phasing import _gemmi_group_and_cell, _read_merged_hklf4
    from crystalx_core.io.shelx_reader import read_ins_header

    hdr = read_ins_header(ins_path)
    g_cell, _sg, g_group = _gemmi_group_and_cell(hdr)
    refl = _read_merged_hklf4(hkl_path, g_cell, g_group)

    pat = find_heavy_nuclei_patterson(ins_path, refl, n_nuclei=1)
    assert len(pat["nuclei"]) == 1
    el, found_frac, _occ, _score = pat["nuclei"][0]
    assert el == "Ag"

    # In P-1 there are 8 equivalent inversion centers (origin shifts by 0 or 0.5 along each axis) + sign inversion
    best_err_a = 1e9
    for sign in (1.0, -1.0):
        for ox in (0.0, 0.5):
            for oy in (0.0, 0.5):
                for oz in (0.0, 0.5):
                    dx = ((sign * found_frac[0] + ox - ag_true[0] + 0.5) % 1.0) - 0.5
                    dy = ((sign * found_frac[1] + oy - ag_true[1] + 0.5) % 1.0) - 0.5
                    dz = ((sign * found_frac[2] + oz - ag_true[2] + 0.5) % 1.0) - 0.5
                    err = math.sqrt((dx * cell[0]) ** 2 + (dy * cell[1]) ** 2 + (dz * cell[2]) ** 2)
                    best_err_a = min(best_err_a, err)
    assert best_err_a < 0.25, f"Patterson nucleus error too large: {best_err_a:.3f} A (found={found_frac})"


def test_gwen_shell_expansion_grows_bonded_ligands_and_honestly_reports_disconnected_void(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")

    # Synthetic P-1 crystal:
    # - Cu at inversion center (0, 0, 0) [occ 0.5 -> 1 per unit cell]
    # - Bonded coordination sphere O1 at (0.20, 0.0, 0.0) [2.0 A] and O2 at (0.0, 0.20, 0.0) [2.0 A]
    # - Bonded second-shell C1 at (0.34, 0.0, 0.0) [1.4 A from O1]
    # - DISCONNECTED solvent/void cluster at (0.50, 0.50, 0.50) [~8.6 A from Cu, > 4.5 A from skeleton!]
    cell = (10.0, 10.0, 10.0, 90.0, 90.0, 90.0)
    true_atoms = [
        ("Cu", (0.00, 0.00, 0.00), 0.5, 0.02),
        ("O", (0.20, 0.00, 0.00), 1.0, 0.03),
        ("O", (0.00, 0.20, 0.00), 1.0, 0.03),
        ("C", (0.34, 0.00, 0.00), 1.0, 0.035),
        # Disconnected solvent molecule in the cell center channel
        ("O", (0.50, 0.50, 0.50), 0.5, 0.04),
    ]
    ins_path, hkl_path = _build_synthetic_crystal_dataset(
        tmp_path,
        cell=cell,
        latt=1,
        symm=(),
        sfac=("C", "O", "Cu"),
        unit=(2, 5, 1),
        true_atoms=true_atoms,
        d_min=0.90,
    )

    out = run_gwen_initial_solution(
        ins_path=ins_path,
        hkl_path=hkl_path,
        work_dir=tmp_path / "gwen_run",
        shelxl_adapter=None,  # pure offline gemmi FFT expansion test!
        config=GWENConfig(max_shells=3, max_new_peaks_per_shell=4, min_peak_sigma=2.8),
    )

    assert out.scientifically_validated is False
    assert out.nuclei_count == 1
    assert out.final_atom_count >= 3, f"Expected bonded ligands to grow, got {out.final_atom_count} atoms"
    assert out.seed_path.is_file() and out.paired_hkl_path.is_file()
    assert out.void_report_path.is_file() and out.summary_path.is_file()

    # Check that NO atom was fabricated near the disconnected void (0.5, 0.5, 0.5)!
    from crystalx_core.io.shelx_res import read_res

    final_model = read_res(out.seed_path)
    for atom in final_model.atoms:
        dist_to_void = math.sqrt(
            (((atom.x - 0.5 + 0.5) % 1.0 - 0.5) * 10.0) ** 2
            + (((atom.y - 0.5 + 0.5) % 1.0 - 0.5) * 10.0) ** 2
            + (((atom.z - 0.5 + 0.5) % 1.0 - 0.5) * 10.0) ** 2
        )
        assert dist_to_void > 2.5, f"GWEN fabricated an atom inside disconnected void at dist={dist_to_void:.2f} A"

    # AND the disconnected solvent peak MUST be honestly reported in gwen-void-report.json!
    void_report = json.loads(out.void_report_path.read_text(encoding="utf-8"))
    assert void_report["policy"] == "disconnected_density_never_forced_into_atoms"
    assert void_report["void_cluster_count"] >= 1
    # Verify one cluster lies right at (0.5, 0.5, 0.5)
    min_void_err = min(
        math.sqrt(
            (((c["centroid_frac"][0] - 0.5 + 0.5) % 1.0 - 0.5) * 10.0) ** 2
            + (((c["centroid_frac"][1] - 0.5 + 0.5) % 1.0 - 0.5) * 10.0) ** 2
            + (((c["centroid_frac"][2] - 0.5 + 0.5) % 1.0 - 0.5) * 10.0) ** 2
        )
        for c in void_report["clusters"]
    )
    assert min_void_err < 0.45, f"Expected disconnected void cluster near (0.5,0.5,0.5), err={min_void_err:.2f} A"
    assert out.anchor_pseudo_symmetry is not None
    assert out.anchor_pseudo_symmetry["space_group_is_centrosymmetric"] is True


def test_gwen_heavy_element_sorting_excludes_light_metals_like_li() -> None:
    # Li (Z=3) must never outrank S (Z=16) as heavy nucleus
    res = assess_gwen_suitability(("C", "H", "Li", "O", "S"), (12, 16, 4, 8, 4), latt=1, symm=("-X, 0.5+Y, 0.5-Z",))
    assert res["suitable"] is True
    assert res["heavy_elements"] == ["S"]

    # Heavier metal (Cd, Z=48) must sort ahead of lighter metal (Mn, Z=25)
    multi = assess_gwen_suitability(("C", "Mn", "Cd", "O"), (20, 4, 4, 8), latt=1, symm=("-X, 0.5+Y, 0.5-Z",))
    assert multi["heavy_elements"] == ["Cd", "Mn"]


def test_sim_read_weights_includes_sublattice_zero_fc_reflections() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    fo = np.full(100, 50.0)
    fc = np.full(100, 50.0)
    fc[::2] = 0.0  # Simulate heavy atom on sub-lattice special position (half of reflections Fc==0)
    d = np.linspace(4.0, 0.9, 100)
    res = compute_sim_read_weights(fo, fc, d, np.ones(100, dtype=bool), np.ones(100))
    # Must NOT drop Fc==0 reflections (dropping them would falsely report r_calc == 0.0!)
    assert res["r_calc"] > 0.45


def test_gwen_patterson_recovers_monoclinic_p21c_general_position_nucleus(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")

    # Monoclinic P21/c with 1 Cu in ASU at general position (0.14, 0.22, 0.19) + 2 coordinated O
    cell = (9.5, 11.0, 12.0, 90.0, 102.0, 90.0)
    cu_true = (0.14, 0.22, 0.19)
    symm = ("-X, 0.5+Y, 0.5-Z",)
    true_atoms = [
        ("Cu", cu_true, 1.0, 0.02),
        ("O", (0.35, 0.22, 0.19), 1.0, 0.03),
        ("O", (0.14, 0.40, 0.19), 1.0, 0.03),
    ]
    ins_path, hkl_path = _build_synthetic_crystal_dataset(
        tmp_path,
        cell=cell,
        latt=1,
        symm=symm,
        sfac=("O", "Cu"),
        unit=(8, 4),
        true_atoms=true_atoms,
        d_min=0.95,
    )
    from crystalx_core.app.gwen_phasing import (
        _cell_orth_matrix,
        _gemmi_group_and_cell,
        _min_sym_distance,
        _read_merged_hklf4,
        _symop_matrices,
    )
    from crystalx_core.io.shelx_reader import read_ins_header

    hdr = read_ins_header(ins_path)
    g_cell, _sg, g_group = _gemmi_group_and_cell(hdr)
    refl = _read_merged_hklf4(hkl_path, g_cell, g_group)
    pat = find_heavy_nuclei_patterson(ins_path, refl, n_nuclei=1)
    assert len(pat["nuclei"]) == 1
    el, found_frac, _occ, _score = pat["nuclei"][0]
    assert el == "Cu"
    assert (pat.get("nuclei_cc_e") or 0.0) > 0.65

    # Check distance to true Cu under P21/c symmetry + allowed Cheshire origin shifts (0 or 0.5 along a,b,c)
    op_mats = _symop_matrices(1, symm)
    orth_m = _cell_orth_matrix(cell)
    best_err = 1e9
    for ox in (0.0, 0.5):
        for oy in (0.0, 0.5):
            for oz in (0.0, 0.5):
                shifted = ((found_frac[0] + ox) % 1.0, (found_frac[1] + oy) % 1.0, (found_frac[2] + oz) % 1.0)
                best_err = min(best_err, _min_sym_distance(shifted, cu_true, op_mats, orth_m))
    assert best_err < 0.25, f"P21/c Patterson error too large: {best_err:.3f} A (found={found_frac})"


def test_gwen_suitability_retains_heteronuclear_heavy_and_detects_placeholder_unit() -> None:
    # Heteronuclear metal + heavy halide must retain BOTH sorted by Z descending (never drop I or Cl!)
    zn_i = assess_gwen_suitability(("C", "H", "N", "O", "Zn", "I"), (40, 40, 8, 8, 2, 4), latt=-1, symm=())
    assert zn_i["suitable"] is True
    assert zn_i["heavy_elements"] == ["I", "Zn"]
    assert zn_i["unit_reliable"] is True

    cd_cl = assess_gwen_suitability(("C", "H", "N", "Cd", "Cl"), (24, 24, 4, 2, 4), latt=1, symm=())
    assert cd_cl["suitable"] is True
    assert cd_cl["heavy_elements"] == ["Cd", "Cl"]

    # Placeholder vendor UNIT (all equal counts, e.g. 120 120 120 120 120 120) must be flagged
    # unreliable and estimate expected_asu_nuclei from cell volume rather than trusting 120!
    placeholder = assess_gwen_suitability(
        ("C", "H", "N", "O", "Zn", "I"),
        (120, 120, 120, 120, 120, 120),
        latt=-1,
        symm=(),
        cell_volume_a3=12000.0,
    )
    assert placeholder["suitable"] is True
    assert placeholder["unit_reliable"] is False
    assert placeholder["heavy_elements"] == ["I", "Zn"]
    assert 4 <= placeholder["expected_asu_nuclei"] <= 40


def test_gwen_exact_anomalous_cc_detects_true_and_inverted_hand(tmp_path: Path) -> None:
    gemmi = pytest.importorskip("gemmi")
    np = pytest.importorskip("numpy")

    from crystalx_core.app.gwen_phasing import _symop_matrices
    from crystalx_core.app.gwen_v2_engine import compute_exact_anomalous_cc
    from crystalx_core.io.shelx_res import read_res

    # Synthetic chiral P1 heteronuclear dimer (Zn + 2 I + 2 N) at Cu Ka (1.54184 A)
    cell = gemmi.UnitCell(10.0, 11.0, 12.0, 90.0, 90.0, 90.0)
    wl = 1.54184
    energy_ev = 12398.41984 / wl
    true_sites = [
        ("I1", "I", (0.12, 0.18, 0.22), 0.03),
        ("I2", "I", (0.37, 0.25, 0.30), 0.03),
        ("Zn1", "Zn", (0.22, 0.22, 0.25), 0.03),
        ("N1", "N", (0.20, 0.05, 0.15), 0.04),
        ("N2", "N", (0.25, 0.35, 0.12), 0.04),
    ]
    # Generate exact synthetic Bijvoet pairs including Cromer-Liberman f', f''
    hkls = []
    for h in range(-5, 6):
        for k in range(-5, 6):
            for l in range(0, 6):
                if (h, k, l) == (0, 0, 0):
                    continue
                if l == 0 and (k < 0 or (k == 0 and h < 0)):
                    continue
                if cell.calculate_d((h, k, l)) >= 1.15:
                    hkls.append((h, k, l))
    hkl_arr = np.array(hkls, dtype=np.int32)
    d_arr = np.array([cell.calculate_d(tuple(int(v) for v in r)) for r in hkl_arr], dtype=np.float64)
    s2 = (1.0 / (2.0 * d_arr)) ** 2
    h_f = hkl_arr.astype(np.float64)
    fp_vec = np.zeros(len(hkl_arr), dtype=np.complex128)
    fm_vec = np.zeros(len(hkl_arr), dtype=np.complex128)
    from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
    for _lbl, el, xyz, u in true_sites:
        fp, fpp = gemmi.cromer_liberman(ATOMIC_NUMBERS[el], energy_ev)
        coef = gemmi.Element(el).it92
        f_c = (np.sum(np.array(coef.a)[:, None] * np.exp(-np.array(coef.b)[:, None] * s2[None, :]), axis=0) + float(coef.c) + fp) + 1j * fpp
        ph = 2.0 * np.pi * (h_f @ np.array(xyz))
        dw = np.exp(-8.0 * (np.pi ** 2) * s2 * u)
        fp_vec += f_c * dw * np.exp(1j * ph)
        fm_vec += f_c * dw * np.exp(-1j * ph)
    bij = {"count": len(hkl_arr), "hkl": hkl_arr, "dano": np.abs(fp_vec) - np.abs(fm_vec), "d": d_arr}
    op_mats = _symop_matrices(-1, ())

    def _write_model(name: str, invert: bool) -> Path:
        lines = [
            "TITL synth",
            "CELL 1.54184 10.0 11.0 12.0 90 90 90",
            "ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01",
            "LATT -1",
            "SFAC I Zn N",
            "UNIT 2 1 2",
            "FVAR 1.0",
        ]
        sf = {"I": 1, "Zn": 2, "N": 3}
        for lbl, el, (x, y, z), u in true_sites[:3]:
            if invert:
                x, y, z = (-x) % 1.0, (-y) % 1.0, (-z) % 1.0
            lines.append(f"{lbl:<4s} {sf[el]} {x:9.5f} {y:9.5f} {z:9.5f} 11.00000 {u:7.4f}")
        lines += ["HKLF 4", "END"]
        p = tmp_path / name
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    m_true = read_res(_write_model("true.res", invert=False))
    m_inv = read_res(_write_model("inv.res", invert=True))
    cc_t, _, hand_t = compute_exact_anomalous_cc(m_true, bij, cell, op_mats, wl)
    cc_i, _, hand_i = compute_exact_anomalous_cc(m_inv, bij, cell, op_mats, wl)
    assert hand_t == 1 and cc_t > 0.30
    assert hand_i == -1 and cc_i < -0.30


def test_stage_a_special_position_sof_and_aniso_npd_detection() -> None:
    from types import SimpleNamespace
    from crystalx_core.app.gwen_phasing import _cell_orth_matrix, _symop_matrices
    from crystalx_core.app.gwen_v2_engine import _is_aniso_npd, _special_position_sof

    # Centrosymmetric P-1: inversion center at (0,0,0) has multiplicity 2 -> sof = 10.5
    ops = _symop_matrices(1, ())
    orth = _cell_orth_matrix((10.0, 10.0, 10.0, 90.0, 90.0, 90.0))
    assert abs(_special_position_sof((0.0, 0.0, 0.0), ops, orth) - 10.5) < 1e-4
    assert abs(_special_position_sof((0.12, 0.23, 0.34), ops, orth) - 11.0) < 1e-4

    # Anisotropic NPD eigenvalue detection (SHELX order: U11, U22, U33, U23, U13, U12)
    healthy = SimpleNamespace(u_values=(0.04, 0.05, 0.06, 0.005, -0.002, 0.003))
    npd_atom = SimpleNamespace(u_values=(0.04, 0.04, 0.04, 0.05, 0.0, 0.0))
    iso_atom = SimpleNamespace(u_values=(0.04,))
    assert _is_aniso_npd(healthy) is False
    assert _is_aniso_npd(npd_atom) is True
    assert _is_aniso_npd(iso_atom) is False



