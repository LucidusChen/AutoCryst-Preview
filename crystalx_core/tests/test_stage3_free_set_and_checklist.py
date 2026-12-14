"""Stage 3 tests: upgraded free_set CV gate (absences, batch=0, multi-FVAR, high-redundancy LIST 4, SHELXT reindexing) and CompletionChecklist."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from crystalx_core.domain.chirality import AbsoluteStructureVerdict
from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.cycle import FileRefinementResult
from crystalx_core.refinement.free_set import (
    adapt_initial_split,
    make_split,
    score_result,
)
from crystalx_core.workflow.blocks.acceptance_judge import evaluate_completion_checklist
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from crystalx_core.workspace.hashing import sha256_file


def _write_p21c_ins(path: Path, a: float = 10.0, b: float = 12.0, c: float = 14.0, beta: float = 102.0) -> None:
    path.write_text(
        f"TITL p21c\nCELL 0.71073 {a} {b} {c} 90 {beta} 90\nLATT 1\nSYMM -X, 0.5+Y, 0.5-Z\n"
        "SFAC C N O\nUNIT 20 4 8\nOMIT -2 50\nMERG 2\nHKLF 4\nEND\n",
        encoding="utf-8",
    )


def test_make_split_handles_systematic_absences_and_batch_zero(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    ins = tmp_path / "p21c.ins"
    hkl = tmp_path / "p21c.hkl"
    _write_p21c_ins(ins)

    rows: list[str] = []
    # Include 10 systematic absences: 0 k 0 with odd k, and h 0 l with odd l.
    for k in (1, 3, 5, 7, 9):
        rows.append(f"{0:4d}{k:4d}{0:4d}{1.20:8.2f}{2.00:8.2f}{0:4d}")
    for l in (1, 3, 5, 7, 9):
        rows.append(f"{1:4d}{0:4d}{l:4d}{0.80:8.2f}{2.00:8.2f}{0:4d}")
    # Include 500 general non-absent reflections with batch = 0 (common in Bruker/Rigaku HKLs).
    count = 0
    for h in range(1, 15):
        for k in range(1, 10):
            for l in range(1, 6):
                rows.append(f"{h:4d}{k:4d}{l:4d}{120.00:8.2f}{3.00:8.2f}{0:4d}")
                count += 1
                if count >= 500:
                    break
            if count >= 500:
                break
        if count >= 500:
            break
    hkl.write_text("\n".join(rows) + "\n   0   0   0    0.00    0.00   0\n", encoding="utf-8")

    split = make_split(ins, hkl, tmp_path / "split")
    assert split.systematic_absences_skipped == 10
    assert len(split.groups) == 500
    assert len(split.free) == 25
    # Verify free reflections got batch = -1 (NOT -0!) and absent reflections kept positive +1.
    flagged_lines = [l for l in split.flagged_path.read_text().splitlines() if l.strip()][:-1]
    neg_batches = [int(l[28:32]) for l in flagged_lines if int(l[28:32]) < 0]
    assert len(neg_batches) == 25
    assert all(b == -1 for b in neg_batches)


def test_score_result_supports_multi_fvar_and_zero_singleton_high_redundancy(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    ins = tmp_path / "highred.ins"
    hkl = tmp_path / "highred.hkl"
    ins.write_text(
        "TITL highred\nCELL 0.71073 10 11 12 90 90 90\nLATT 1\nSFAC C O\nUNIT 4 2\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    # Every single reflection has 3 repeated observations (ZERO singletons!).
    rows: list[str] = []
    hkls: list[tuple[int, int, int]] = []
    for i in range(420):
        h = (i % 20 + 1, i // 20 + 1, 1)
        hkls.append(h)
        # Three observations whose inverse-variance weighted mean is exactly 100.00.
        rows.append(f"{h[0]:4d}{h[1]:4d}{h[2]:4d}{98.00:8.2f}{4.00:8.2f}{1:4d}")
        rows.append(f"{h[0]:4d}{h[1]:4d}{h[2]:4d}{100.00:8.2f}{4.00:8.2f}{1:4d}")
        rows.append(f"{h[0]:4d}{h[1]:4d}{h[2]:4d}{102.00:8.2f}{4.00:8.2f}{1:4d}")
    hkl.write_text("\n".join(rows) + "\n   0   0   0    0.00    0.00   0\n", encoding="utf-8")

    split = make_split(ins, hkl, tmp_path / "split")

    # Multi-FVAR model (OSF = 2.0 -> scale = 4.0, plus disorder free variables 0.75 and 0.62).
    model = tmp_path / "model.res"
    model.write_text("FVAR 2.0000 0.7500 0.6200\nEND\n", encoding="utf-8")
    fcf = tmp_path / "trial.fcf"
    lst = tmp_path / "trial.lst"
    # Presentation factor = 3.5 -> LIST 4 writes F_squared_meas = 350.00, sigma = 8.08, Fc^2 = 25.00 (25*4 = 100!).
    pres = 3.5
    keys = ("index_h", "index_k", "index_l", "F_squared_calc", "F_squared_meas", "F_squared_sigma", "observed_status")
    data = ["data_test", "loop_", *("_refln_" + tag for tag in keys)]
    for h in hkls:
        status = "x" if split.group(h) in split.free else "o"
        data.append(f"{h[0]} {h[1]} {h[2]} 25.00 {100.0 * pres:.2f} {2.31 * pres:.2f} {status}")
    fcf.write_text("\n".join(data) + "\n", encoding="utf-8")
    lst.write_text(
        f"R1(Free) = 0.0000 for {len(split.free)} Fo > 4sig(Fo) and 0.0000 for all {len(split.free)} data\n",
        encoding="utf-8",
    )

    result = FileRefinementResult(
        model,
        model,
        None,
        fcf,
        0.0,
        0.0,
        1.0,
        len(hkls) - len(split.free),
        12,
        None,
        artifact_sha256s=tuple((p.name, sha256_file(p)) for p in (model, fcf, lst)),
    )
    _terms, metrics = score_result(result, split)
    assert metrics["free_r1_all"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["working_intensity_scale"] == pytest.approx(4.0)
    assert metrics["free_variable_count"] == 3
    assert metrics["list4_presentation_scale_method"] == "work_weighted_mean"
    assert metrics["list4_presentation_factor_from_work"] == pytest.approx(pres, rel=1e-3)


def test_adapt_initial_split_reindexes_shelxt_axis_swap_and_blocks_laue_leak(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    # Input in P21/m with a=10, b=12, c=14, beta=90 (orthorhombic-metric monoclinic).
    ins = tmp_path / "case.ins"
    ins.write_text(
        "TITL swap\nCELL 0.71073 10.0 12.0 14.0 90 90 90\nLATT 1\nSYMM -X, 0.5+Y, -Z\n"
        "SFAC C O\nUNIT 10 4\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    hkl = tmp_path / "case.hkl"
    rows = []
    for h in range(1, 11):
        for k in range(1, 9):
            for l in range(1, 7):
                rows.append(f"{h:4d}{k:4d}{l:4d}{100.00:8.2f}{3.00:8.2f}{1:4d}")
    hkl.write_text("\n".join(rows) + "\n   0   0   0    0.00    0.00   0\n", encoding="utf-8")
    split = make_split(ins, hkl, tmp_path / "split")

    # Simulate SHELXT lowering to Sohncke P21 (LATT -1) AND swapping a <-> c with (h',k',l') = (l, k, -h)!
    stage = tmp_path / "initial"
    stage.mkdir()
    (stage / "original.hkl").write_bytes(split.work_path.read_bytes())
    seed = stage / "solve_a.res"
    seed.write_text(
        "TITL swap_after\nCELL 0.71073 14.0 12.0 10.0 90 90 90\nLATT -1\nSYMM -X, 0.5+Y, -Z\n"
        "SFAC C O\nUNIT 10 4\nC1 1 0.1 0.2 0.3 11.0 0.03\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    lxt = stage / "solve.lxt"
    lxt.write_text(
        "   R1  Rweak  Alpha  Orientation               Space group  File\n"
        " 0.12  0.04   0.05   0 0 1 0 1 0 -1 0 0        P21          solve_a\n",
        encoding="utf-8",
    )
    # Build SHELXT paired_hkl by applying (0,0,1; 0,1,0; -1,0,0) to split.work_path!
    paired_hkl = stage / "solve_a.hkl"
    out_rows = []
    for line in split.work_path.read_text().splitlines():
        h, k, l = int(line[0:4]), int(line[4:8]), int(line[8:12])
        if (h, k, l) == (0, 0, 0):
            break
        out_rows.append(f"{l:4d}{k:4d}{-h:4d}{line[12:]}\n")
    paired_hkl.write_text("".join(out_rows) + "   0   0   0    0.00    0.00   0\n", encoding="utf-8")

    initial = SimpleNamespace(
        seed_path=seed,
        seed_sha256=sha256_file(seed),
        paired_hkl_path=paired_hkl,
        paired_hkl_sha256=sha256_file(paired_hkl),
        strategy=SimpleNamespace(value="shelxt"),
        invocations=({"outputs": [{"role": "output", "relative_path": lxt.name, "sha256": sha256_file(lxt)}]},),
    )

    adapted = adapt_initial_split(initial, ins, split, tmp_path / "split_adapted")
    assert adapted.basis_matrix == ((0, 0, 1), (0, 1, 0), (-1, 0, 0))
    assert len(adapted.free) == len(split.free)
    assert adapted.flagged_path.is_file()

    # Now test that a Laue-class promotion (P1 -> P21/m where two independent P1 reflections merge,
    # one in work and one in free) MUST block cleanly with laue_promotion_merged_work_and_free_groups!
    ins_p1 = tmp_path / "p1.ins"
    ins_p1.write_text(
        "TITL p1\nCELL 0.71073 10.0 12.0 14.0 90 90 90\nLATT -1\nSFAC C O\nUNIT 10 4\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    hkl_p1 = tmp_path / "p1.hkl"
    p1_rows = []
    for h in range(1, 9):
        for k in range(1, 9):
            for l in range(1, 5):
                # Include BOTH (h, k, l) and (-h, k, -l) which are independent in P1 but equivalent in P2/m!
                p1_rows.append(f"{h:4d}{k:4d}{l:4d}{100.00:8.2f}{3.00:8.2f}{1:4d}")
                p1_rows.append(f"{-h:4d}{k:4d}{-l:4d}{100.00:8.2f}{3.00:8.2f}{1:4d}")
    hkl_p1.write_text("\n".join(p1_rows) + "\n   0   0   0    0.00    0.00   0\n", encoding="utf-8")
    split_p1 = make_split(ins_p1, hkl_p1, tmp_path / "split_p1")

    stage2 = tmp_path / "initial2"
    stage2.mkdir()
    (stage2 / "original.hkl").write_bytes(split_p1.work_path.read_bytes())
    seed2 = stage2 / "p2m_a.res"
    seed2.write_text(
        "TITL p2m\nCELL 0.71073 10.0 12.0 14.0 90 90 90\nLATT 1\nSYMM -X, Y, -Z\n"
        "SFAC C O\nUNIT 10 4\nC1 1 0.1 0.2 0.3 11.0 0.03\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    lxt2 = stage2 / "p2m.lxt"
    lxt2.write_text("0.10 0.03 0.04 as input P2/m p2m_a\n", encoding="utf-8")
    paired2 = stage2 / "p2m_a.hkl"
    paired2.write_bytes(split_p1.work_path.read_bytes())
    initial2 = SimpleNamespace(
        seed_path=seed2,
        seed_sha256=sha256_file(seed2),
        paired_hkl_path=paired2,
        paired_hkl_sha256=sha256_file(paired2),
        strategy=SimpleNamespace(value="shelxt"),
        invocations=({"outputs": [{"role": "output", "relative_path": lxt2.name, "sha256": sha256_file(lxt2)}]},),
    )
    with pytest.raises(ReconstructionBlocked, match="laue_promotion_merged_work_and_free_groups"):
        adapt_initial_split(initial2, ins_p1, split_p1, tmp_path / "split_p2m")


def test_completion_checklist_flags_blockers_and_passes_clean_model(tmp_path: Path) -> None:
    good_res = tmp_path / "good.res"
    good_res.write_text(
        "TITL good\nCELL 0.71073 10 10 10 90 90 90\nLATT 1\nSFAC C N O\nUNIT 4 2 2\n"
        "C1 1 0.1 0.2 0.3 11.0 0.025\nN1 2 0.2 0.2 0.3 11.0 0.028\nHKLF 4\nEND\n"
        "Q1 1 0.5 0.5 0.5 11.0 0.05 0.42\n",
        encoding="utf-8",
    )
    m_good = read_res(good_res)
    chk_ok = evaluate_completion_checklist(
        m_good,
        r1=0.041,
        wr2=0.105,
        goof=1.04,
        max_shift_su=0.002,
        n_reflections=1200,
        n_parameters=90,
        ledger_summary={"persistent_unexplained_q_count": 0},
    )
    assert chk_ok.ready_for_finishing is True
    assert chk_ok.ready_for_checkcif is True
    assert chk_ok.blocking_codes == ()
    assert chk_ok.scientifically_validated is False

    # Model with negative U and inverted Flack must block finishing & checkCIF!
    bad_res = tmp_path / "bad.res"
    bad_res.write_text(
        "TITL bad\nCELL 0.71073 10 10 10 90 90 90\nLATT -1\nSFAC C N O\nUNIT 4 2 2\n"
        "C1 1 0.1 0.2 0.3 11.0 -0.001\nN1 2 0.2 0.2 0.3 11.0 0.028\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    from crystalx_core.domain.chirality import assess_absolute_structure
    from crystalx_core.io.shelxl_lst import FlackEstimate

    m_bad = read_res(bad_res)
    inv_abs = assess_absolute_structure(
        SimpleNamespace(flack=FlackEstimate(x=0.98, su=0.015, method="parsons_quotients", n_quotients=400)),
        enantiopure=True,
        has_unmerged_friedel_pairs=True,
    )
    chk_bad = evaluate_completion_checklist(
        m_bad,
        r1=0.055,
        wr2=0.15,
        goof=1.02,
        absolute_structure=inv_abs,
    )
    assert chk_bad.ready_for_finishing is False
    assert chk_bad.ready_for_checkcif is False
    assert "nonpositive_u" in chk_bad.blocking_codes
    assert "absolute_structure" in chk_bad.blocking_codes
