"""Additive unit tests for Block 1 seed prep and Block 3a persistent QPeakLedger."""

from __future__ import annotations

import pytest

from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.adaptive import _symmetry_fractional
from crystalx_core.refinement.cycle import cell_values
from crystalx_core.workflow.blocks.density_map import extract_density_map
from crystalx_core.workflow.blocks.phase_source import (
    heavy_atom_scattering_share,
    prepare_ledger_seed,
)
from crystalx_core.workflow.blocks.q_ledger import (
    DEMOTED_BACK_TO_Q,
    EXPLAINED_BY_ATOM,
    PROMOTED_CONFIRMED,
    PROMOTED_PROVISIONAL,
    UNEXPLAINED_Q,
    QPeakLedger,
)
from crystalx_core.workflow.reconstruction import ReconstructionBlocked


def _write_res(path, body: str):
    path.write_text(body, encoding="utf-8")
    return path


def test_prepare_ledger_seed_captures_initial_q_peaks_without_promotion(tmp_path):
    src = _write_res(
        tmp_path / "shelxt_a.res",
        "TITL synthetic shelxt seed\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT 1\n"
        "SFAC C N O Ag\n"
        "UNIT 8 4 4 2\n"
        "AG1 4 0.10 0.10 0.10 11.0 0.03 45.2\n"
        "C1 1 0.30 0.10 0.10 11.0 0.04 12.1\n"
        "Q1 1 0.10 0.32 0.10 11.0 0.05 4.8\n"
        "HKLF 4\n"
        "END\n"
        "Q2 1 0.50 0.50 0.50 11.0 0.05 2.4\n"
        "Q3 1 0.60 0.60 0.60 11.0 0.05 -0.3\n",
    )
    dst = tmp_path / "seed.res"
    report, captured = prepare_ledger_seed(src, dst, source_program="shelxt")

    assert report["growth_engine"] == "ledger_v1"
    assert report["wholesale_q_promotion_disabled"] is True
    assert report["promoted_peaks"] == []
    assert report["retained_typed_atom_count"] == 2
    assert set(report["shelxt_typed_peak_heights"]) == {"AG1", "C1"}
    assert report["shelxt_typed_peak_heights"]["AG1"]["height"] == pytest.approx(45.2)

    # Positive Q peaks (both pre-HKLF and post-END) captured; negative peak skipped.
    assert [p.label for p in captured] == ["Q1", "Q2"]
    assert report["initial_q_peaks_skipped_nonpositive_or_invalid"] == 1

    # Output model has only the original typed atoms (no D001 promotion, no 8th token, no Q lines).
    parsed = read_res(dst)
    assert [a.label for a in parsed.atoms] == ["AG1", "C1"]
    assert parsed.atoms[0].u_iso == pytest.approx(0.03)
    assert parsed.q_peaks == ()


def test_prepare_ledger_seed_blocks_when_zero_typed_atoms(tmp_path):
    src = _write_res(
        tmp_path / "peaks_only.res",
        "TITL empty atoms\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C O\n"
        "UNIT 4 2\n"
        "Q1 1 0.10 0.20 0.30 11.0 0.05 8.5\n"
        "HKLF 4\n"
        "END\n",
    )
    with pytest.raises(ReconstructionBlocked, match="no_typed_atoms"):
        prepare_ledger_seed(src, tmp_path / "seed.res", source_program="shelxs")


def test_heavy_atom_scattering_share_diagnostic():
    assert heavy_atom_scattering_share(("C", "H", "N", "O"), (20, 24, 4, 4)) == pytest.approx(0.0)
    share = heavy_atom_scattering_share(("C", "H", "N", "O", "Ag"), (20, 20, 4, 4, 2))
    expected = (2 * 47**2) / (20 * 6**2 + 4 * 7**2 + 4 * 8**2 + 2 * 47**2)
    assert share == pytest.approx(expected)
    assert heavy_atom_scattering_share(("C", "O"), (4,)) is None
    assert heavy_atom_scattering_share((), ()) is None


def test_ledger_symmetry_periodic_cross_round_matching_and_trend(tmp_path):
    gemmi = pytest.importorskip("gemmi")
    # P21/c cell with inversion + screw axis: peak at (0.20, 0.30, 0.40) is symmetry-equivalent
    # to (-0.20 + 1, 0.5 + 0.30, 0.5 - 0.40) = (0.80, 0.80, 0.10).
    res0 = _write_res(
        tmp_path / "r0.res",
        "TITL p21c ledger\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT 1\n"
        "SYMM -X, 0.5+Y, 0.5-Z\n"
        "SFAC C O\n"
        "UNIT 8 4\n"
        "C1 1 0.05 0.05 0.05 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1 1 0.200 0.300 0.400 11.0 0.05 2.0\n",
    )
    _, init_peaks = prepare_ledger_seed(res0, tmp_path / "r0_clean.res", source_program="shelxt")
    m0 = read_res(tmp_path / "r0_clean.res")
    cell = cell_values(m0.header.cell)
    ops = _symmetry_fractional(m0, gemmi)

    ledger0 = QPeakLedger().seed_initial_peaks(init_peaks, cell=cell, operations=ops)
    assert len(ledger0.entries) == 1
    assert ledger0.entries[0].ledger_id == "LP001"
    assert ledger0.entries[0].status == UNEXPLAINED_Q

    # Round 1: symmetry mate shifted by 0.05 A (0.005 along a) with rising height 3.4.
    res1 = _write_res(
        tmp_path / "r1.res",
        "TITL p21c ledger r1\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT 1\n"
        "SYMM -X, 0.5+Y, 0.5-Z\n"
        "SFAC C O\n"
        "UNIT 8 4\n"
        "C1 1 0.05 0.05 0.05 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1 1 0.805 0.800 0.100 11.0 0.05 3.4\n",
    )
    m1 = read_res(res1)
    density1 = extract_density_map(m1)
    ledger1, raw_map = ledger0.update_from_density(
        density1, model=m1, round_number=1, cell=cell, operations=ops
    )

    # Copy-on-write: ledger0 untouched.
    assert ledger0.entries[0].total_rounds == 1
    assert raw_map["Q1"] == "LP001"
    assert len(ledger1.entries) == 1
    e1 = ledger1.by_id()["LP001"]
    assert e1.total_rounds == 2
    assert e1.consecutive_rounds == 2
    assert e1.height_trend == "rising"

    # JSON round-trip preserves exact state.
    restored = QPeakLedger.from_dict(ledger1.to_dict())
    assert restored.to_dict() == ledger1.to_dict()


def test_ledger_demotion_cooldown_reentry_and_explained_by_atom(tmp_path):
    gemmi = pytest.importorskip("gemmi")
    res = _write_res(
        tmp_path / "p1.res",
        "TITL ledger transitions\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C O\n"
        "UNIT 4 2\n"
        "C1 1 0.10 0.10 0.10 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1 1 0.50 0.50 0.50 11.0 0.05 2.5\n",
    )
    model = read_res(res)
    cell = cell_values(model.header.cell)
    ops = _symmetry_fractional(model, gemmi)
    density = extract_density_map(model)

    l1, raw_map = QPeakLedger().update_from_density(
        density, model=model, round_number=1, cell=cell, operations=ops
    )
    lid = raw_map["Q1"]
    l1_prom = l1.mark_promoted(lid, "X001", round_number=1)
    assert l1_prom.by_id()[lid].status == PROMOTED_PROVISIONAL

    l2_dem = l1_prom.mark_demoted("X001", (0.50, 0.50, 0.50), round_number=2, reason="high_u")
    assert l2_dem.by_id()[lid].status == DEMOTED_BACK_TO_Q
    assert l2_dem.by_id()[lid].demoted_round == 2

    # Round 3 (within 2-round cooldown): remains DEMOTED_BACK_TO_Q.
    l3, _ = l2_dem.update_from_density(
        density, model=model, round_number=3, cell=cell, operations=ops, demotion_cooldown_rounds=2
    )
    assert l3.by_id()[lid].status == DEMOTED_BACK_TO_Q

    # Round 4 (cooldown elapsed): recovers to UNEXPLAINED_Q for re-examination.
    l4, _ = l3.update_from_density(
        density, model=model, round_number=4, cell=cell, operations=ops, demotion_cooldown_rounds=2
    )
    assert l4.by_id()[lid].status == UNEXPLAINED_Q

    # Confirmation path.
    l4_conf = l4.mark_promoted(lid, "X002", round_number=4).mark_confirmed("X002", round_number=5)
    assert l4_conf.by_id()[lid].status == PROMOTED_CONFIRMED

    # If an atom later occupies the void peak site, ledger marks it EXPLAINED_BY_ATOM.
    res_filled = _write_res(
        tmp_path / "p1_filled.res",
        "TITL ledger filled\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C O\n"
        "UNIT 4 2\n"
        "C1 1 0.10 0.10 0.10 11.0 0.03\n"
        "O1 2 0.502 0.500 0.500 11.0 0.03\n"
        "HKLF 4\n"
        "END\n",
    )
    m_filled = read_res(res_filled)
    d_filled = extract_density_map(m_filled)
    l5, _ = l4.update_from_density(
        d_filled, model=m_filled, round_number=5, cell=cell, operations=ops
    )
    assert l5.by_id()[lid].status == EXPLAINED_BY_ATOM
    assert l5.by_id()[lid].associated_site_id == "O1"
