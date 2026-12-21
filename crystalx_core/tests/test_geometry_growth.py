"""Additive unit tests for Block 2 symmetry-aware density map and Block 3b geometry growth."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("gemmi")
pytest.importorskip("scipy")

from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.cycle import inference_input
from crystalx_core.workflow.blocks.density_map import (
    MapPolicy,
    extract_density_map,
    metal_first_shell_window,
)
from crystalx_core.workflow.blocks.peak_interpreter import GrowthPolicy, interpret_peaks
from crystalx_core.workflow.blocks.q_ledger import (
    DEMOTED_BACK_TO_Q,
    DISORDER_PART_CANDIDATE,
    RIPPLE_SUSPECT,
    UNEXPLAINED_Q,
    QPeakLedger,
)


def _write_res(path, body: str):
    path.write_text(body, encoding="utf-8")
    return path


def test_symmetry_mate_clash_caught_by_ledger_v1_when_legacy_misses(tmp_path):
    # P-1 cell (10x10x10): C1 at (0.20, 0.20, 0.20) has inversion mate C1' at (0.80, 0.80, 0.80).
    # Q1 at (0.83, 0.80, 0.80) is 0.30 A from C1' (on-atom residual) yet >5 A from ASU C1.
    # Q2 at (0.87, 0.80, 0.80) is 0.70 A from C1' (too-close split candidate) yet >5 A from ASU C1.
    src = _write_res(
        tmp_path / "pbar1.res",
        "TITL p-1 symmetry clash\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT 1\n"
        "SFAC C O\n"
        "UNIT 4 2\n"
        "C1 1 0.200 0.200 0.200 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1 1 0.830 0.800 0.800 11.0 0.05 5.0\n"
        "Q2 1 0.870 0.800 0.800 11.0 0.05 4.0\n",
    )
    model = read_res(src)

    # Confirm legacy translation-only inference_input misses the inversion-mate clash on Q1.
    legacy_selected = inference_input(
        model, tmp_path / "legacy_in.res", max_new_peaks=5, min_peak_height=0.5, min_distance=0.8
    )
    assert "Q1" in legacy_selected

    # Block 2 + Block 3 catch both symmetry-mate clashes via full Gemmi symmetry closure.
    density = extract_density_map(model)
    by_label = {f.raw_label: f for f in density.features}
    assert by_label["Q1"].category == "on_atom_residual"
    assert by_label["Q1"].nearest_atom_id == "C1"
    assert by_label["Q1"].nearest_atom_distance_angstrom == pytest.approx(0.30, abs=1e-3)
    assert "C1" in density.atom_feedback
    assert density.atom_feedback["C1"].max_on_atom_height == pytest.approx(5.0)

    assert by_label["Q2"].category == "too_close_split_candidate"
    assert by_label["Q2"].nearest_atom_distance_angstrom == pytest.approx(0.70, abs=1e-3)

    growth, ledger, _ = interpret_peaks(model, density, QPeakLedger(), round_number=1)
    assert growth.add_sites == ()
    statuses = {e.status for e in ledger.entries}
    assert DISORDER_PART_CANDIDATE in statuses


def test_element_aware_metal_first_shell_windows_and_ripples(tmp_path):
    li_lo, li_hi = metal_first_shell_window("Li")
    cu_lo, cu_hi = metal_first_shell_window("Cu")
    ag_lo, ag_hi = metal_first_shell_window("Ag")
    rb_lo, rb_hi = metal_first_shell_window("Rb")
    assert li_hi < ag_hi < rb_hi
    assert rb_lo <= 3.15 <= rb_hi
    assert not (cu_lo <= 3.15 <= cu_hi)

    # Rb with a peak at 3.15 A (valid Rb-O first shell) and Ag with a ripple at 0.95 A.
    src = _write_res(
        tmp_path / "metals.res",
        "TITL rb and ag windows\n"
        "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C O Cu Ag Rb\n"
        "UNIT 4 4 1 1 1\n"
        "RB1 5 0.100 0.100 0.100 11.0 0.03\n"
        "CU1 3 0.500 0.500 0.500 11.0 0.03\n"
        "AG1 4 0.800 0.100 0.100 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1 1 0.2575 0.100 0.100 11.0 0.05 4.0\n"
        "Q2 1 0.6575 0.500 0.500 11.0 0.05 4.0\n"
        "Q3 1 0.8475 0.100 0.100 11.0 0.05 6.0\n",
    )
    model = read_res(src)
    density = extract_density_map(model, policy=MapPolicy(metal_ripple_radius_angstrom=1.20))
    by_label = {f.raw_label: f for f in density.features}

    # 3.15 A from Rb1 -> first_shell_candidate; 3.15 A from Cu1 -> void_peak; 0.95 A from Ag1 -> metal_ripple.
    assert by_label["Q1"].category == "first_shell_candidate"
    assert by_label["Q2"].category == "void_peak"
    assert by_label["Q3"].category == "metal_ripple"

    growth, ledger, _ = interpret_peaks(model, density, QPeakLedger(), round_number=1)
    assert [s.raw_peak_label for s in growth.add_sites] == ["Q1"]
    assert growth.add_sites[0].placeholder_element == "C"
    assert growth.add_sites[0].shell_kind == "first_shell"

    # Q2 remains UNEXPLAINED_Q; Q3 is RIPPLE_SUSPECT.
    by_raw = {e.observations[-1].raw_label: e for e in ledger.entries}
    assert by_raw["Q2"].status == UNEXPLAINED_Q
    assert by_raw["Q3"].status == RIPPLE_SUSPECT


def test_metal_and_light_angles_linear_sp_and_valence_cap(tmp_path):
    # Cubic 20x20x20 cell (1 frac = 20 A):
    # Group 1 (Cu1 + N1 along +x at 2.0 A):
    #   Q1 at 90 deg (+y, 2.0 A) -> accept
    #   Q2 at 45 deg (+x/+y, 2.0 A) -> reject (metal angle < 65 deg)
    # Group 2 (sp2 C1 + C2 along -x at 1.45 A):
    #   Q3 at 120 deg from C2 (1.45 A) -> accept
    #   Q4 at 50 deg from C2 (1.45 A) -> reject (acute angle)
    # Group 3 (linear sp C3 + C4 along -x at 1.45 A):
    #   Q5 at 180 deg (+x, 1.20 A) -> accept (linear sp C/N)
    # Group 4 (saturated tetrahedral C5 with 4 bonded carbons):
    #   Q6 at 1.50 A -> reject (parent_valence_cap)
    # Void peak Q7 at (0.90, 0.90, 0.90) -> kept as UNEXPLAINED_Q.
    ang55 = math.radians(55.0)
    ang60 = math.radians(60.0)   # 120 deg from (-1, 0, 0)
    ang130 = math.radians(130.0) # 50 deg from (-1, 0, 0)

    # 55 deg from N1 at 2.10 A from Cu1 -> 1.90 A from N1 (outside light bond window),
    # so only contact is Cu1 with acute L-M-L angle 55 deg < 65 deg.
    q2_x = 0.10 + (2.10 * math.cos(ang55)) / 20.0
    q2_y = 0.10 - (2.10 * math.sin(ang55)) / 20.0

    q3_x = 0.50 + (1.45 * math.cos(ang60)) / 20.0
    q3_y = 0.10 + (1.45 * math.sin(ang60)) / 20.0

    q4_x = 0.50 + (1.45 * math.cos(ang130)) / 20.0
    q4_y = 0.10 - (1.45 * math.sin(ang130)) / 20.0  # placed on -y side so no clash with Q3

    # Tetrahedral directions around C5 at (0.50, 0.50, 0.50), bond length 1.54 A:
    d = 1.54 / (math.sqrt(3.0) * 20.0)
    src = _write_res(
        tmp_path / "angles.res",
        "TITL geometry rules\n"
        "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C N Cu\n"
        "UNIT 12 2 1\n"
        "CU1 3 0.1000 0.1000 0.1000 11.0 0.03\n"
        "N1  2 0.2000 0.1000 0.1000 11.0 0.03\n"
        "C1  1 0.5000 0.1000 0.1000 11.0 0.03\n"
        "C2  1 0.4275 0.1000 0.1000 11.0 0.03\n"
        "C3  1 0.1000 0.5000 0.1000 11.0 0.03\n"
        "C4  1 0.0275 0.5000 0.1000 11.0 0.03\n"
        "C5  1 0.5000 0.5000 0.5000 11.0 0.03\n"
        f"C6  1 {0.5+d:.5f} {0.5+d:.5f} {0.5+d:.5f} 11.0 0.03\n"
        f"C7  1 {0.5+d:.5f} {0.5-d:.5f} {0.5-d:.5f} 11.0 0.03\n"
        f"C8  1 {0.5-d:.5f} {0.5+d:.5f} {0.5-d:.5f} 11.0 0.03\n"
        f"C9  1 {0.5-d:.5f} {0.5-d:.5f} {0.5+d:.5f} 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1  1 0.1000 0.2000 0.1000 11.0 0.05 4.0\n"
        f"Q2  1 {q2_x:.5f} {q2_y:.5f} 0.1000 11.0 0.05 3.8\n"
        f"Q3  1 {q3_x:.5f} {q3_y:.5f} 0.1000 11.0 0.05 3.6\n"
        f"Q4  1 {q4_x:.5f} {q4_y:.5f} 0.1000 11.0 0.05 3.5\n"
        "Q5  1 0.1600 0.5000 0.1000 11.0 0.05 3.4\n"
        "Q6  1 0.5000 0.5000 0.5750 11.0 0.05 3.2\n"
        "Q7  1 0.9000 0.9000 0.9000 11.0 0.05 3.0\n",
    )
    model = read_res(src)
    density = extract_density_map(model)
    growth, ledger, _ = interpret_peaks(
        model, density, QPeakLedger(), round_number=1, policy=GrowthPolicy(max_new_peaks_per_round=12)
    )

    selected_labels = [s.raw_peak_label for s in growth.add_sites]
    assert selected_labels == ["Q1", "Q3", "Q5"]

    decisions = {row["peak_id"]: row for row in growth.decisions}
    assert decisions["Q2"]["reason"] == "metal_coordination_angle_too_acute"
    assert decisions["Q4"]["reason"] in {"bond_angle_outside_chemical_window", "acute_angle_conflict"}
    assert decisions["Q6"]["reason"] == "parent_valence_cap"
    assert decisions["Q7"]["reason"] == "no_bond_distance_contact_kept_as_q"
    assert any(e.status == UNEXPLAINED_Q and e.observations[-1].raw_label == "Q7" for e in ledger.entries)


def test_provisional_site_demotion_back_to_ledger_after_two_rounds(tmp_path):
    # X001 is provisional with high U_iso=0.45 and isolated; C1 is baseline with high U_iso=0.50 (protected).
    src = _write_res(
        tmp_path / "demote.res",
        "TITL provisional demotion\n"
        "CELL 0.71073 15.0 15.0 15.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C O\n"
        "UNIT 4 2\n"
        "C1   1 0.100 0.100 0.100 11.0 0.50\n"
        "O1   2 0.200 0.100 0.100 11.0 0.03\n"
        "X001 1 0.600 0.600 0.600 11.0 0.45\n"
        "HKLF 4\n"
        "END\n",
    )
    model = read_res(src)
    density = extract_density_map(model)

    # Seed ledger with X001 already promoted at round 1.
    ledger = QPeakLedger()
    g1, ledger1, streaks1 = interpret_peaks(
        model,
        density,
        ledger,
        round_number=1,
        baseline_site_ids=("C1", "O1"),
        provisional_site_ids=("X001",),
        demote_streaks={},
    )
    assert g1.demoted_site_ids == ()
    assert streaks1["X001"] == 1

    # Round 2: second confirmation triggers demotion of X001 (never baseline C1!).
    g2, ledger2, streaks2 = interpret_peaks(
        model,
        density,
        ledger1,
        round_number=2,
        baseline_site_ids=("C1", "O1"),
        provisional_site_ids=("X001",),
        demote_streaks=streaks1,
    )
    assert g2.demoted_site_ids == ("X001",)
    assert "C1" not in g2.demoted_site_ids
    assert "X001" not in streaks2
    assert any(
        e.status == DEMOTED_BACK_TO_Q
        and e.demoted_round == 2
        and e.associated_site_id is None
        and any("demoted:X001" in tag for tag in e.rejection_history)
        for e in ledger2.entries
    )
