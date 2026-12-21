"""Targeted unit and cycle tests for Stage 1.1 Fixes 1-4 (ledger_v1 only; legacy unchanged)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

pytest.importorskip("gemmi")
pytest.importorskip("scipy")

from crystalx_core.app.reconstruction_demo import SyntheticInference, SyntheticPreparer
from crystalx_core.app.reconstruction_runtime_inference import RuntimeAssignment
from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.domain.ids import StageId
from crystalx_core.domain.inference import ClassProbability, ElementPrediction
from crystalx_core.domain.onion import OnionStage, StageBudget, StageKind
from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.cycle import FileRefinementResult, checked_res, inference_input
from crystalx_core.tools.runner import CancelToken
from crystalx_core.workflow.blocks.acceptance_judge import judge_round
from crystalx_core.workflow.blocks.density_map import MapPolicy, extract_density_map
from crystalx_core.workflow.blocks.element_assigner import (
    AssignmentPolicy,
    assign_atoms_only,
    dry_run_neighbor_cap,
)
from crystalx_core.workflow.blocks.peak_interpreter import GrowthPolicy, interpret_peaks
from crystalx_core.workflow.blocks.q_ledger import (
    DEMOTED_BACK_TO_Q,
    PROMOTED_CONFIRMED,
    PROMOTED_PROVISIONAL,
    UNEXPLAINED_Q,
    QPeakLedger,
)
from crystalx_core.workflow.onion import StageRequest, StageResourceMeter
from crystalx_core.workflow.reconstruction import DensityObservation, DensityPeak, digest, read_snapshot
from crystalx_core.workflow.refinement_cycle import CyclePolicy, CycleState, RefinementCycleExecutor
from crystalx_core.workspace.hashing import sha256_file
from crystalx_core.workspace.store import RunWorkspace


def _write_res(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


class _RecordingAssigner:
    """Mock assigner that forces specified elements and records calls."""

    def __init__(self, forced_elements: dict[str, str] | None = None):
        self.calls: list[dict] = []
        self.forced_elements = dict(forced_elements or {})
        self.inference = SyntheticInference()

    def assign(self, path, *, candidate_elements, include_q_peaks=True, **kwargs):
        parsed = read_res(path)
        self.calls.append(
            {
                "path": path,
                "include_q_peaks": include_q_peaks,
                "q_count": len(parsed.q_peaks),
                "site_ids": tuple(a.label for a in parsed.atoms),
            }
        )
        model = read_snapshot(path, reflection_sha256=digest("s11-hkl"), coordinate_bound=5.0)
        peaks = (
            tuple(DensityPeak(p.label, (p.x, p.y, p.z), p.height) for p in parsed.q_peaks)
            if include_q_peaks
            else ()
        )
        obs = DensityObservation(
            model.sha256,
            model.basis_key,
            model.sha256,
            "Q_PEAK_LIST" if include_q_peaks else "ATOMS_ONLY",
            peaks,
        )
        prepared = SyntheticPreparer().prepare(model, obs)
        base = self.inference.predict_elements(prepared.request)
        allowed_z = [ATOMIC_NUMBERS[e] for e in candidate_elements if e != "H"]
        preds = []
        for pred in base.predictions:
            elem = self.forced_elements.get(pred.site_id)
            if elem is not None:
                z_top = ATOMIC_NUMBERS[elem]
                z_alt = next(z for z in allowed_z if z != z_top)
                preds.append(
                    ElementPrediction(
                        site_id=pred.site_id,
                        topk=(ClassProbability(z_top, 0.90), ClassProbability(z_alt, 0.10)),
                    )
                )
            else:
                preds.append(
                    ElementPrediction(
                        site_id=pred.site_id,
                        topk=(ClassProbability(allowed_z[0], 0.80), ClassProbability(allowed_z[1], 0.20)),
                    )
                )
        result = replace(base, predictions=tuple(preds))
        return RuntimeAssignment(
            prepared.request,
            result,
            sha256_file(path),
            prepared.request.site_ids,
            (),
            {"actual_pretrained_weights_executed": False, "synthetic": True, "input_protocol": "current_labels"},
        )


def _dummy_result(model_path: Path, r1: float) -> FileRefinementResult:
    return FileRefinementResult(
        model_path=model_path,
        raw_res_path=model_path,
        cif_path=None,
        fcf_path=None,
        r1=r1,
        wr2=r1 * 2.0,
        goof=1.02,
        n_reflections=1000,
        n_parameters=40,
        invocation=None,
    )


def _make_stage_request(ws: RunWorkspace, index: int) -> StageRequest:
    budget = StageBudget(
        max_attempts=1,
        max_candidates=1,
        max_new_atoms=12,
        max_tool_calls=2,
        max_wall_clock_s=60.0,
    )
    stage = OnionStage(
        stage_id=StageId(f"s-{index:03d}"),
        kind=StageKind.SHELL_EXPANSION,
        index=index,
        shell=1,
        budget=budget,
    )
    return StageRequest(
        stage=stage,
        workspace=ws,
        diagnosis=None,  # type: ignore[arg-type]
        prior=None,  # type: ignore[arg-type]
        radiation=None,  # type: ignore[arg-type]
        lineage=None,  # type: ignore[arg-type]
        input_candidate=None,
        active_lock_ids=(),
        meter=StageResourceMeter(budget=budget, cancel_token=CancelToken()),
    )


# ---------------------------------------------------------------------------
# Fix 1: Permanent demotion for added sites, 2-round graduation, anti-oscillation
# ---------------------------------------------------------------------------


def test_fix1_graduated_added_site_remains_demotable_on_high_u_nonpositive_u_or_isolation(tmp_path):
    """Graduated (PROMOTED_CONFIRMED) added sites never lose demotion eligibility; baseline/locked stay protected."""
    # Round 1: Q1 at 1.45 A from C1 -> promoted to X001.
    r1_model = read_res(
        _write_res(
            tmp_path / "r1.res",
            "TITL fix1 grad demote r1\n"
            "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
            "LATT -1\n"
            "SFAC C N O Ag\n"
            "UNIT 8 2 2 1\n"
            "AG1 4 0.1000 0.1000 0.1000 11.0 0.50\n"
            "C1  1 0.5000 0.5000 0.5000 11.0 0.50\n"
            "O1  3 0.5725 0.5000 0.5000 11.0 0.03\n"
            "HKLF 4\n"
            "END\n"
            "Q1  1 0.4638 0.5628 0.5000 11.0 0.05 2.00\n",
        )
    )
    d1 = extract_density_map(r1_model)
    g1, ledger1, streaks1 = interpret_peaks(
        r1_model,
        d1,
        QPeakLedger(),
        round_number=1,
        locked_sites=("AG1",),
        baseline_site_ids=("AG1", "C1", "O1"),
    )
    assert [s.site_id for s in g1.add_sites] == ["X001"]
    assert ledger1.entry_for_site("X001").status == PROMOTED_PROVISIONAL

    # Graduate X001 to PROMOTED_CONFIRMED and retype it to N (provisional_site_ids is now EMPTY!).
    ledger_confirmed = ledger1.mark_confirmed("X001", round_number=3)
    assert ledger_confirmed.entry_for_site("X001").status == PROMOTED_CONFIRMED

    # Now X001 (retyped as N, graduated, no longer provisional) blows up to U = 0.35 (>= 0.30).
    # Baseline C1 and locked AG1 also have U = 0.50 and MUST remain protected.
    high_u_model = read_res(
        _write_res(
            tmp_path / "r4_high_u.res",
            "TITL fix1 graduated high u\n"
            "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
            "LATT -1\n"
            "SFAC C N O Ag\n"
            "UNIT 8 2 2 1\n"
            "AG1  4 0.1000 0.1000 0.1000 11.0 0.50\n"
            "C1   1 0.5000 0.5000 0.5000 11.0 0.50\n"
            "O1   3 0.5725 0.5000 0.5000 11.0 0.03\n"
            "X001 2 0.4638 0.5628 0.5000 11.0 0.35\n"
            "HKLF 4\n"
            "END\n",
        )
    )
    d4 = extract_density_map(high_u_model)
    g4, ledger4, streaks4 = interpret_peaks(
        high_u_model,
        d4,
        ledger_confirmed,
        round_number=4,
        locked_sites=("AG1",),
        baseline_site_ids=("AG1", "C1", "O1"),
        provisional_site_ids=(),  # Already graduated!
        demote_streaks=streaks1,
    )
    assert g4.demoted_site_ids == ()
    assert streaks4["X001"] == 1

    # Second consecutive round with U >= 0.30 -> graduated X001 IS demoted back to DEMOTED_BACK_TO_Q!
    g5, ledger5, streaks5 = interpret_peaks(
        high_u_model,
        d4,
        ledger4,
        round_number=5,
        locked_sites=("AG1",),
        baseline_site_ids=("AG1", "C1", "O1"),
        provisional_site_ids=(),
        demote_streaks=streaks4,
    )
    assert g5.demoted_site_ids == ("X001",)
    assert "C1" not in g5.demoted_site_ids
    assert "AG1" not in g5.demoted_site_ids
    assert "X001" not in streaks5
    entry = ledger5.by_id()["LP001"]
    assert entry.status == DEMOTED_BACK_TO_Q
    assert entry.demoted_round == 5
    assert entry.demoted_height == pytest.approx(2.00)
    assert entry.associated_site_id is None

    # Also verify nonpositive U (U <= 0) and isolation triggers for graduated added sites.
    for tag, x_line, expected_reason in (
        ("nonpos", "X002 2 0.4638 0.5628 0.5000 11.0 -0.02\n", "nonpositive_u"),
        ("isolated", "X002 2 0.8500 0.8500 0.8500 11.0 0.05\n", "isolated_added_site"),
    ):
        m = read_res(
            _write_res(
                tmp_path / f"{tag}.res",
                "TITL trigger check\n"
                "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
                "LATT -1\n"
                "SFAC C N O\n"
                "UNIT 8 2 2\n"
                "C1   1 0.5000 0.5000 0.5000 11.0 0.03\n"
                "O1   3 0.5725 0.5000 0.5000 11.0 0.03\n"
                + x_line
                + "HKLF 4\n"
                "END\n",
            )
        )
        dm = extract_density_map(m)
        _, l_a, st_a = interpret_peaks(
            m, dm, QPeakLedger(), round_number=1, baseline_site_ids=("C1", "O1"), provisional_site_ids=()
        )
        assert st_a["X002"] == 1
        g_b, _, _ = interpret_peaks(
            m,
            dm,
            l_a,
            round_number=2,
            baseline_site_ids=("C1", "O1"),
            provisional_site_ids=(),
            demote_streaks=st_a,
        )
        assert g_b.demoted_site_ids == ("X002",)
        assert expected_reason in g_b.demote_sites[0].reasons


def test_fix1_graduation_requires_two_consecutive_rounds_with_u_below_020(tmp_path):
    """Graduation requires 2 consecutive refined rounds with 0 < U < 0.20; U >= 0.20 resets streak."""
    def _model_with_u(name: str, u_val: float):
        return read_res(
            _write_res(
                tmp_path / f"{name}.res",
                "TITL graduation streak\n"
                "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
                "LATT -1\n"
                "SFAC C N O Ag\n"
                "UNIT 8 2 2 1\n"
                "AG1  4 0.1000 0.1000 0.1000 11.0 0.03\n"
                f"X001 1 0.2100 0.1000 0.1000 11.0 {u_val:.4f}\n"
                "C1   1 0.5000 0.5000 0.5000 11.0 0.03\n"
                "HKLF 4\n"
                "END\n",
            )
        )

    assigner = _RecordingAssigner(forced_elements={"X001": "N", "C1": "O"})
    assert AssignmentPolicy().mature_u_max == pytest.approx(0.20)
    assert AssignmentPolicy().mature_confirmations == 2

    # Round 1: U = 0.15 -> streak 1 (< 2), still provisional (stays C).
    m1 = _model_with_u("m1", 0.15)
    p1 = assign_atoms_only(
        m1,
        atoms_only_path=tmp_path / "in1.res",
        assigner=assigner,
        density=extract_density_map(m1),
        candidate_elements=("C", "N", "O", "Ag"),
        locked_sites=("AG1",),
        provisional_site_ids=("X001",),
        synthetic=True,
    )
    assert p1.newly_confirmed_ids == ()
    assert p1.edge_provisional_ids == ("X001",)
    assert p1.element_overrides["X001"] == "C"
    assert p1.adaptive_state["maturity_streaks"]["X001"] == 1

    # Round 2: U = 0.20 (NOT strictly < 0.20!) -> streak resets to 0!
    m2 = _model_with_u("m2", 0.20)
    p2 = assign_atoms_only(
        m2,
        atoms_only_path=tmp_path / "in2.res",
        assigner=assigner,
        density=extract_density_map(m2),
        candidate_elements=("C", "N", "O", "Ag"),
        locked_sites=("AG1",),
        provisional_site_ids=("X001",),
        adaptive_state=p1.adaptive_state,
        synthetic=True,
    )
    assert p2.newly_confirmed_ids == ()
    assert p2.adaptive_state["maturity_streaks"]["X001"] == 0
    assert p2.element_overrides["X001"] == "C"

    # Round 3: U = 0.18 -> streak 1 (still not graduated).
    m3 = _model_with_u("m3", 0.18)
    p3 = assign_atoms_only(
        m3,
        atoms_only_path=tmp_path / "in3.res",
        assigner=assigner,
        density=extract_density_map(m3),
        candidate_elements=("C", "N", "O", "Ag"),
        locked_sites=("AG1",),
        provisional_site_ids=("X001",),
        adaptive_state=p2.adaptive_state,
        synthetic=True,
    )
    assert p3.newly_confirmed_ids == ()
    assert p3.adaptive_state["maturity_streaks"]["X001"] == 1
    assert p3.element_overrides["X001"] == "C"

    # Round 4: U = 0.19 -> 2nd consecutive round with 0 < U < 0.20 -> graduates and CrystalX retypes to N!
    m4 = _model_with_u("m4", 0.19)
    p4 = assign_atoms_only(
        m4,
        atoms_only_path=tmp_path / "in4.res",
        assigner=assigner,
        density=extract_density_map(m4),
        candidate_elements=("C", "N", "O", "Ag"),
        locked_sites=("AG1",),
        provisional_site_ids=("X001",),
        adaptive_state=p3.adaptive_state,
        synthetic=True,
    )
    assert p4.newly_confirmed_ids == ("X001",)
    assert p4.edge_provisional_ids == ()
    assert p4.element_overrides["X001"] == "N"


def test_fix1_demotion_cooldown_prevents_add_demote_oscillation_and_allows_50pct_rise(tmp_path):
    """A demoted peak cannot be re-added for 3 rounds unless its height rises by >= 50%."""
    def _model_with_q(name: str, height: float):
        return read_res(
            _write_res(
                tmp_path / f"{name}.res",
                "TITL anti oscillation\n"
                "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
                "LATT -1\n"
                "SFAC C O\n"
                "UNIT 8 2\n"
                "C1 1 0.5000 0.5000 0.5000 11.0 0.03\n"
                "O1 2 0.5725 0.5000 0.5000 11.0 0.03\n"
                "HKLF 4\n"
                "END\n"
                f"Q1 1 0.4638 0.5628 0.5000 11.0 0.05 {height:.2f}\n",
            )
        )

    # Round 1: Q1 (height 1.60) is promoted to X001.
    m_q160 = _model_with_q("r1_q160", 1.60)
    g1, ledger1, streaks1 = interpret_peaks(
        m_q160, extract_density_map(m_q160), QPeakLedger(), round_number=1, baseline_site_ids=("C1", "O1")
    )
    assert [s.site_id for s in g1.add_sites] == ["X001"]

    # Rounds 2-3: X001 refines to U = 0.45 (also attach a weak 0.30 on-atom residual to verify
    # on-atom residuals do NOT lower demoted_height below 1.60!).
    m_x_high_u = read_res(
        _write_res(
            tmp_path / "r2_x_high_u.res",
            "TITL x high u\n"
            "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
            "LATT -1\n"
            "SFAC C O\n"
            "UNIT 8 2\n"
            "C1   1 0.5000 0.5000 0.5000 11.0 0.03\n"
            "O1   2 0.5725 0.5000 0.5000 11.0 0.03\n"
            "X001 1 0.4638 0.5628 0.5000 11.0 0.45\n"
            "HKLF 4\n"
            "END\n"
            "Q1   1 0.4650 0.5628 0.5000 11.0 0.05 0.30\n",
        )
    )
    dm_x = extract_density_map(m_x_high_u)
    g2, ledger2, streaks2 = interpret_peaks(
        m_x_high_u, dm_x, ledger1, round_number=2, baseline_site_ids=("C1", "O1"), demote_streaks=streaks1
    )
    assert g2.demoted_site_ids == ()
    g3, ledger3, streaks3 = interpret_peaks(
        m_x_high_u, dm_x, ledger2, round_number=3, baseline_site_ids=("C1", "O1"), demote_streaks=streaks2
    )
    assert g3.demoted_site_ids == ("X001",)
    assert ledger3.by_id()["LP001"].status == DEMOTED_BACK_TO_Q
    assert ledger3.by_id()["LP001"].demoted_round == 3
    assert ledger3.by_id()["LP001"].demoted_height == pytest.approx(1.60)

    # Round 4 (+1 after demotion): Q1 reappears at 1.60 (same height) -> MUST NOT be re-added!
    g4, ledger4, streaks4 = interpret_peaks(
        m_q160, extract_density_map(m_q160), ledger3, round_number=4, baseline_site_ids=("C1", "O1"), demote_streaks=streaks3
    )
    assert g4.add_sites == ()
    assert g4.decisions[0]["reason"] == "demotion_cooldown_kept_as_q"
    assert ledger4.by_id()["LP001"].status == DEMOTED_BACK_TO_Q

    # Round 5 (+2 after demotion): Q1 rises to 2.35 (+46.9%, < 50% threshold 2.40) -> STILL blocked!
    m_q235 = _model_with_q("r5_q235", 2.35)
    g5, ledger5, streaks5 = interpret_peaks(
        m_q235, extract_density_map(m_q235), ledger4, round_number=5, baseline_site_ids=("C1", "O1"), demote_streaks=streaks4
    )
    assert g5.add_sites == ()
    assert g5.decisions[0]["reason"] == "demotion_cooldown_kept_as_q"
    assert ledger5.by_id()["LP001"].status == DEMOTED_BACK_TO_Q

    # Round 6 (+3 after demotion): 3-round cooldown elapsed -> eligible again!
    g6, ledger6, _ = interpret_peaks(
        m_q160, extract_density_map(m_q160), ledger5, round_number=6, baseline_site_ids=("C1", "O1"), demote_streaks=streaks5
    )
    assert len(g6.add_sites) == 1
    assert ledger6.by_id()["LP001"].status == PROMOTED_PROVISIONAL

    # Early override branch from Round 3: at Round 4 (+1), height jumps to 2.40 (exact +50%) -> allowed immediately!
    m_q240 = _model_with_q("r4_q240", 2.40)
    g4_rise, ledger4_rise, _ = interpret_peaks(
        m_q240, extract_density_map(m_q240), ledger3, round_number=4, baseline_site_ids=("C1", "O1"), demote_streaks=streaks3
    )
    assert len(g4_rise.add_sites) == 1
    assert ledger4_rise.by_id()["LP001"].status == PROMOTED_PROVISIONAL


# ---------------------------------------------------------------------------
# Fix 2: heavy_atom_peak_floor = 0.90 under ledger_v1 only, excluding ripples/on-atom
# ---------------------------------------------------------------------------


def test_fix2_heavy_atom_peak_floor_rejects_noise_and_excludes_ripples_from_relative_reference(tmp_path):
    """0.90 e/A^3 floor rejects 0.52-0.83 noise; huge metal ripples/on-atom peaks do NOT inflate relative bar."""
    assert CyclePolicy().heavy_atom_peak_floor == pytest.approx(0.90)
    assert GrowthPolicy().heavy_atom_peak_floor == pytest.approx(0.90)
    for bad in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="heavy_atom_peak_floor"):
            CyclePolicy(heavy_atom_peak_floor=bad)

    # AG1 with:
    # - Q1: 18.0 e/A^3 metal_ripple at 0.95 A from AG1
    # - Q2: 8.0 e/A^3 on_atom_residual at 0.25 A from AG1
    # - Q3: 1.10 e/A^3 real first-shell donor at 2.20 A from AG1 (MUST BE ACCEPTED!)
    # - Q4: 0.83 e/A^3 weak ghost peak at 1.45 A from C1 (MUST BE REJECTED by 0.90 floor!)
    # - Q5: 0.52 e/A^3 weak ghost peak at 1.45 A from C2 (MUST BE REJECTED by 0.90 floor!)
    src = _write_res(
        tmp_path / "ripple_floor.res",
        "TITL ripple exclusion and floor\n"
        "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C O Ag\n"
        "UNIT 8 4 1\n"
        "AG1 3 0.1000 0.1000 0.1000 11.0 0.03\n"
        "C1  1 0.5000 0.5000 0.5000 11.0 0.03\n"
        "C2  1 0.8000 0.5000 0.5000 11.0 0.03\n"
        "REM Highest difference peak 18.000, deepest hole -1.200, 1-sigma level 0.150\n"
        "HKLF 4\n"
        "END\n"
        "Q1  1 0.1475 0.1000 0.1000 11.0 0.05 18.00\n"
        "Q2  1 0.1125 0.1000 0.1000 11.0 0.05 8.00\n"
        "Q3  1 0.1000 0.2100 0.1000 11.0 0.05 1.10\n"
        "Q4  1 0.5725 0.5000 0.5000 11.0 0.05 0.83\n"
        "Q5  1 0.8725 0.5000 0.5000 11.0 0.05 0.52\n",
    )
    model = read_res(src)
    density = extract_density_map(model, policy=MapPolicy(metal_ripple_radius_angstrom=1.20))
    assert density.max_peak_e_a3 == pytest.approx(18.00)

    growth, _, _ = interpret_peaks(
        model,
        density,
        QPeakLedger(),
        round_number=1,
        baseline_site_ids=("AG1", "C1", "C2"),
    )
    # Global 18.0 ripple and 8.0 on-atom peak are excluded from strongest_eligible_height!
    assert growth.strongest_eligible_height == pytest.approx(1.10)
    assert growth.effective_height_threshold == pytest.approx(0.90)
    assert [s.raw_peak_label for s in growth.add_sites] == ["Q3"]

    decisions = {row["peak_id"]: row for row in growth.decisions}
    assert decisions["Q1"]["reason"] == "metal_ripple_exclusion"
    assert decisions["Q2"]["reason"] == "on_atom_residual_evidence"
    assert decisions["Q3"]["decision"] == "select"
    assert decisions["Q4"]["reason"] == "heavy_atom_peak_floor"
    assert decisions["Q5"]["reason"] == "heavy_atom_peak_floor"

    # Legacy inference_input is completely unaffected by heavy_atom_peak_floor (still accepts 0.83 >= 0.50).
    legacy_selected = inference_input(
        model, tmp_path / "legacy_in.res", max_new_peaks=12, min_peak_height=0.50, min_distance=0.80
    )
    assert "Q4" in legacy_selected

    # Verify legacy RefinementCycleExecutor proposal_sha256 is byte-identical regardless of heavy_atom_peak_floor.
    shas = []
    for tag, floor_val in (("default_floor", 0.90), ("high_floor", 5.00)):
        ws = RunWorkspace.create(tmp_path / f"ws_leg_{tag}", label=tag)
        res_copy = ws.layout.root / "model.res"
        res_copy.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        hkl_copy = ws.layout.root / "data.hkl"
        hkl_copy.write_text("   1   0   0   100.00     2.00\n   0   0   0     0.00     0.00\n", encoding="utf-8")

        def _refiner(*, model_path: Path, directory: Path, **_kwargs):
            directory.mkdir(parents=True, exist_ok=True)
            out = directory / "trial.res"
            out.write_text(model_path.read_text(encoding="utf-8"), encoding="utf-8")
            return _dummy_result(out, 0.18)

        st = CycleState(model_path=res_copy, hkl_path=hkl_copy)
        ex = RefinementCycleExecutor(
            st,
            assigner=_RecordingAssigner(forced_elements={"AG1": "Ag", "C1": "C", "C2": "C"}),
            adapter=None,
            policy=CyclePolicy(growth_engine="legacy", heavy_atom_peak_floor=floor_val),
            candidate_elements=("C", "O", "Ag"),
            cancel=CancelToken(),
            synthetic=True,
            refiner=_refiner,
        )
        ex.execute(_make_stage_request(ws, 1))
        shas.append(st.history[0]["proposal_sha256"])
        assert "best_r1" not in st.adaptive_state
        assert "crystalx_skipped_neighbor_cap" not in st.history[0]
        assert "Q4" in st.history[0]["selected_partial_q_peaks"]
    assert shas[0] == shas[1]


# ---------------------------------------------------------------------------
# Fix 3: Cumulative R1 guard (best_r1 starts at baseline.r1, updated on commit only)
# ---------------------------------------------------------------------------


def test_fix3_cumulative_r1_guard_rejects_multistep_growth_drift_and_updates_only_on_commit(tmp_path):
    """Growth round R1 > best_r1 + max_r1_regression is rejected even when per-step delta is small."""
    m = tmp_path / "dummy.res"
    m.write_text("dummy", encoding="utf-8")

    # Unit check on judge_round: baseline/best_r1 = 0.200, prev = 0.212, trial = 0.225, limit = 0.020.
    v_growth = judge_round(
        base_result=_dummy_result(m, 0.212),
        trial_result=_dummy_result(m, 0.225),
        over_limit_site_ids=(),
        max_r1_regression=0.020,
        best_r1=0.200,
        is_growth_round=True,
    )
    assert v_growth.reject is True
    assert v_growth.reject_r1 is True
    assert v_growth.reject_cumulative_r1 is True
    assert v_growth.decision_label == "REJECT_R_REGRESSION"

    # Same R1 on a NON-growth round (added == 0) passes because 0.225 <= 0.212 + 0.020.
    v_nongrowth = judge_round(
        base_result=_dummy_result(m, 0.212),
        trial_result=_dummy_result(m, 0.225),
        over_limit_site_ids=(),
        max_r1_regression=0.020,
        best_r1=0.200,
        is_growth_round=False,
    )
    assert v_nongrowth.reject is False
    assert v_nongrowth.reject_cumulative_r1 is False

    # End-to-end RefinementCycleExecutor test (in-sandbox) verifying best_r1 lifecycle across commit/reject/abort.
    ws = RunWorkspace.create(tmp_path / "ws_best_r1", label="best_r1")
    hkl_path = ws.layout.root / "data.hkl"
    hkl_path.write_text("   1   0   0   100.00     2.00\n   0   0   0     0.00     0.00\n", encoding="utf-8")

    base_res = _write_res(
        ws.layout.root / "baseline.res",
        "TITL best_r1 test\n"
        "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C O\n"
        "UNIT 12 4\n"
        "C1 1 0.2000 0.2000 0.2000 11.0 0.03\n"
        "O1 2 0.2725 0.2000 0.2000 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1 1 0.1638 0.2628 0.2000 11.0 0.05 3.00\n",
    )
    # Sequence of refined R1 values and post-refinement Q peaks:
    # Call 1 (round 1 growth): R1 = 0.212 (<= 0.220 -> RETAINED; best_r1 stays 0.200!), adds Q2 for round 2.
    # Call 2 (round 2 growth): R1 = 0.225 (> 0.200 + 0.020 -> REJECTED cumulatively; best_r1 stays 0.200!).
    # Call 3 (round 3 non-growth backoff=2 or growth with R1=0.165 -> RETAINED; best_r1 drops to 0.165!).
    # Call 4 (round 4 aborted trial with R1=0.120 -> ABORTED; best_r1 restored to 0.165!).
    step_plan = [
        (0.212, "Q1 1 0.5000 0.5000 0.5000 11.0 0.05 3.00\nQ2 1 0.1638 0.1372 0.2000 11.0 0.05 3.00\n"),
        (0.225, "Q2 1 0.1638 0.1372 0.2000 11.0 0.05 3.00\n"),
        (0.165, "Q3 1 0.3088 0.2628 0.2000 11.0 0.05 3.00\n"),
        (0.120, ""),
    ]
    call_idx = {"n": 0}

    def _mock_refiner(*, model_path: Path, directory: Path, **_kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        r1_val, extra_q = step_plan[call_idx["n"]]
        call_idx["n"] += 1
        out_res = directory / "trial.res"
        body = model_path.read_text(encoding="utf-8")
        out_res.write_text(body + extra_q, encoding="utf-8")
        out_lst = directory / "trial.lst"
        out_lst.write_text(f"R1 = {r1_val:.4f}\n", encoding="utf-8")
        return _dummy_result(out_res, r1_val)

    state = CycleState(
        model_path=base_res,
        hkl_path=hkl_path,
        result=_dummy_result(base_res, 0.200),
        adaptive_state={"q_ledger": QPeakLedger().to_dict(), "provisional_site_ids": (), "demote_streaks": {}},
    )
    executor = RefinementCycleExecutor(
        state,
        assigner=_RecordingAssigner(forced_elements={"C1": "C", "O1": "O", "X001": "C", "X002": "C"}),
        adapter=None,
        policy=CyclePolicy(growth_engine="ledger_v1", max_r1_regression=0.020, rejection_backoff=False),
        candidate_elements=("C", "O"),
        cancel=CancelToken(),
        synthetic=True,
        refiner=_mock_refiner,
    )
    # Initialized directly from baseline.r1 = 0.200!
    assert state.adaptive_state["best_r1"] == pytest.approx(0.200)

    # Round 1: growth round adds X001, R1 = 0.212 <= 0.220 -> retained; best_r1 stays 0.200!
    req1 = _make_stage_request(ws, 1)
    res1 = executor.execute(req1)
    assert res1.should_rollback is False
    assert res1.new_atoms_added == 1
    executor.commit_stage(req1, res1.candidates[0], ())
    assert state.result.r1 == pytest.approx(0.212)
    assert state.adaptive_state["best_r1"] == pytest.approx(0.200)
    assert state.history[-1]["best_r1_after_round"] == pytest.approx(0.200)

    # Round 2: growth round adds X002, R1 = 0.225 (per-step +0.013 <= 0.020, but +0.025 > best_r1 + 0.020!) -> REJECTED!
    req2 = _make_stage_request(ws, 2)
    res2 = executor.execute(req2)
    assert res2.should_rollback is True
    assert res2.new_atoms_added == 1
    assert state.history[-1]["decision"] == "REJECT_R_REGRESSION"
    assert state.history[-1]["reject_cumulative_r1"] is True
    assert state.adaptive_state["best_r1"] == pytest.approx(0.200)

    # Round 3: growth round improves R1 to 0.165 -> retained; best_r1 updates to 0.165!
    req3 = _make_stage_request(ws, 3)
    res3 = executor.execute(req3)
    assert res3.should_rollback is False
    executor.commit_stage(req3, res3.candidates[0], ())
    assert state.adaptive_state["best_r1"] == pytest.approx(0.165)

    # Round 4: R1 drops to 0.120, but controller aborts -> best_r1 MUST remain 0.165!
    req4 = _make_stage_request(ws, 4)
    res4 = executor.execute(req4)
    assert res4.should_rollback is False
    executor.abort_stage(req4, "synthetic_abort")
    assert state.adaptive_state["best_r1"] == pytest.approx(0.165)


# ---------------------------------------------------------------------------
# Fix 4: Pre-call neighbor-cap dry-run guard (dense cluster of 33 other nodes inside 5 A)
# ---------------------------------------------------------------------------


def _build_dense_cluster_res(path: Path, n_other_nodes: int) -> Path:
    """Create a P1 30x30x30 A cell with center C001 + n_other_nodes well-separated atoms inside 4.8 A."""
    spacing = 1.80
    offsets = []
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 3):
                if (ix, iy, iz) == (0, 0, 0):
                    continue
                dx, dy, dz = ix * spacing, iy * spacing, iz * spacing
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 4.80:
                    offsets.append((dist, dx, dy, dz))
    offsets.sort()
    assert len(offsets) >= n_other_nodes, f"Need {n_other_nodes} cluster points, have {len(offsets)}"

    lines = [
        "TITL dense cluster neighbor cap test",
        "CELL 0.71073 30.0 30.0 30.0 90 90 90",
        "LATT -1",
        "SFAC C N O",
        f"UNIT {n_other_nodes + 1} 2 2",
        "C001 1 0.500000 0.500000 0.500000 11.0 0.04",
    ]
    for idx, (_dist, dx, dy, dz) in enumerate(offsets[:n_other_nodes], start=2):
        x = 0.5 + dx / 30.0
        y = 0.5 + dy / 30.0
        z = 0.5 + dz / 30.0
        lines.append(f"C{idx:03d} 1 {x:.6f} {y:.6f} {z:.6f} 11.0 0.04")
    lines.extend(["HKLF 4", "END"])
    return _write_res(path, "\n".join(lines) + "\n")


def test_fix4_neighbor_cap_self_loop_boundary_and_dense_33_node_cluster_skip(tmp_path):
    """Dry-run uses wrapper's radius_graph_with_diagnostics; skips CrystalX on >=32 other nodes (33+ with self-loop)."""
    pytest.importorskip("torch")
    pytest.importorskip("gemmi")
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("crystalx_engine_apple_silicon.ops")

    # 1. Exact self-loop boundary:
    #    - 31 other nodes inside 5 A -> degree 32 (self + 31) <= 32 -> NOT truncated.
    #    - 32 other nodes inside 5 A -> degree 33 (self + 32) > 32 -> TRUNCATED (matches 1565987 round 13!).
    #    - 33 other nodes inside 5 A -> degree 34 (self + 33) > 32 -> TRUNCATED.
    m31 = read_res(_build_dense_cluster_res(tmp_path / "cluster_31.res", 31))
    chk31 = dry_run_neighbor_cap(m31)
    assert chk31.would_truncate is False
    assert chk31.truncated_nodes == 0
    assert chk31.max_neighbors_observed == 32
    assert chk31.include_self_loop is True
    assert chk31.builder_name == "crystalx_engine_apple_silicon.ops.radius_graph_with_diagnostics"

    m32 = read_res(_build_dense_cluster_res(tmp_path / "cluster_32.res", 32))
    chk32 = dry_run_neighbor_cap(m32)
    assert chk32.would_truncate is True
    assert chk32.max_neighbors_observed == 33
    assert any(row["node"] == "C001" and row["degree"] == 33 and row["other_nodes_within_cutoff"] == 32 for row in chk32.offending_nodes)

    # 2. Dense cluster with 33 other nodes inside 5 A -> assign_atoms_only skips CrystalX cleanly!
    m33_path = _build_dense_cluster_res(tmp_path / "cluster_33.res", 33)
    m33 = read_res(m33_path)
    density33 = extract_density_map(m33)
    assigner = _RecordingAssigner(forced_elements={"C001": "O"})
    before_calls = []

    proposal = assign_atoms_only(
        m33,
        atoms_only_path=tmp_path / "inference-33.res",
        assigner=assigner,
        density=density33,
        candidate_elements=("C", "N", "O"),
        synthetic=True,
        round_number=7,
        before_inference=lambda: before_calls.append(True),
    )

    assert proposal.inference_executed is False
    assert proposal.assignment is None
    assert before_calls == []
    assert assigner.calls == []
    # Current elements preserved (C001 stayed C, NOT flipped to O).
    assert all(elem == "C" for elem in proposal.element_overrides.values())
    assert proposal.max_truncated_nodes == 0
    # 3.2 A context protocol NOT trimmed.
    assert proposal.evidence["context_radius_angstrom"] == pytest.approx(3.2)
    assert proposal.evidence["mode"] == "crystalx_skipped_neighbor_cap"
    skip = proposal.neighbor_cap_skip
    assert skip is not None
    assert skip["event"] == "crystalx_skipped_neighbor_cap"
    assert skip["round"] == 7
    assert skip["node"] == "C001"
    assert skip["degree"] == 34
    assert skip["other_nodes_within_cutoff"] == 33
    assert skip["neighbor_limit"] == 32
    assert skip["cutoff_angstrom"] == pytest.approx(5.0)
    assert skip["include_self_loop"] is True

    # 3. Full RefinementCycleExecutor round records skip separately from inference_calls.
    ws = RunWorkspace.create(tmp_path / "ws_dense", label="dense_skip")
    hkl_path = ws.layout.root / "data.hkl"
    hkl_path.write_text("   1   0   0   100.00     2.00\n   0   0   0     0.00     0.00\n", encoding="utf-8")
    ws_res = _build_dense_cluster_res(ws.layout.root / "baseline.res", 33)

    def _mock_refiner(*, model_path: Path, directory: Path, **_kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        out_res = directory / "trial.res"
        out_res.write_text(model_path.read_text(encoding="utf-8"), encoding="utf-8")
        out_lst = directory / "trial.lst"
        out_lst.write_text("R1 = 0.1900\n", encoding="utf-8")
        return _dummy_result(out_res, 0.1900)

    state = CycleState(
        model_path=ws_res,
        hkl_path=hkl_path,
        result=_dummy_result(ws_res, 0.200),
        adaptive_state={"q_ledger": QPeakLedger().to_dict(), "provisional_site_ids": (), "demote_streaks": {}},
    )
    executor = RefinementCycleExecutor(
        state,
        assigner=assigner,
        adapter=None,
        policy=CyclePolicy(growth_engine="ledger_v1"),
        candidate_elements=("C", "N", "O"),
        cancel=CancelToken(),
        synthetic=True,
        refiner=_mock_refiner,
    )
    req = _make_stage_request(ws, 1)
    stage_res = executor.execute(req)
    assert stage_res.should_rollback is False
    # Zero inference calls charged; 1 neighbor-cap skip recorded separately!
    assert state.inference_calls == 0
    assert assigner.calls == []
    assert executor.crystalx_skipped_neighbor_cap_count == 1
    entry = state.history[0]
    assert entry["inference_executed"] is False
    assert entry["crystalx_skipped_neighbor_cap_count"] == 1
    assert entry["crystalx_skipped_neighbor_cap"]["node"] == "C001"
    assert entry["crystalx_skipped_neighbor_cap"]["degree"] == 34
    assert entry["crystalx_skipped_neighbor_cap"]["round"] == 1
    assert (ws.layout.root / "cycles/round-001/crystalx-skipped-neighbor-cap.json").is_file()
    skip_artifact = json.loads((ws.layout.root / "cycles/round-001/crystalx-skipped-neighbor-cap.json").read_text())
    assert skip_artifact["node"] == "C001"
    assert skip_artifact["degree"] == 34
    assert skip_artifact["round"] == 1
    # All element types preserved in assigned.res!
    assigned_model = checked_res(ws.layout.root / "cycles/round-001/assigned.res")
    assert all(assigned_model.element_of(a) == "C" for a in assigned_model.atoms)
