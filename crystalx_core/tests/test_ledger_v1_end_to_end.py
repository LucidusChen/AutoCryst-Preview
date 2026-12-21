"""Additive end-to-end tests for growth_engine='ledger_v1' using mocks and fixtures only."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

pytest.importorskip("gemmi")
pytest.importorskip("scipy")

from crystalx_core.app.demo import DEMO_CELL, demo_atoms
from crystalx_core.app.models import RunMode
from crystalx_core.app.mock_toolchain import _mock_identity
from crystalx_core.app.reconstruction_backend import ReconstructionBackendService, ReconstructionRequest
from crystalx_core.app.reconstruction_demo import SyntheticInference, SyntheticPreparer
from crystalx_core.app.reconstruction_runtime_inference import RuntimeAssignment
from crystalx_core.app.reconstruction_synthetic import toolchain_factory as synthetic_toolchain_factory
from crystalx_core.app.toolchain import Toolchain
from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.domain.ids import StageId
from crystalx_core.domain.inference import ClassProbability, ElementPrediction
from crystalx_core.domain.onion import OnionStage, StageBudget, StageKind
from crystalx_core.domain.tools import (
    BinaryArch,
    HostPlatform,
    ToolAvailabilityReport,
    ToolDiagnostic,
    ToolDiagnosticKind,
    ToolKind,
    ToolResolution,
)
from crystalx_core.io.shelx_res import read_res
from crystalx_core.private_acceptance.sealing import verify_seal
from crystalx_core.refinement.cycle import checked_res
from crystalx_core.tools.runner import CancelToken, ProcessRunner, RawResult
from crystalx_core.workflow.blocks.q_ledger import (
    PROMOTED_CONFIRMED,
    UNEXPLAINED_Q,
    QPeakLedger,
)
from crystalx_core.workflow.onion import StageRequest, StageResourceMeter
from crystalx_core.workflow.reconstruction import (
    DensityObservation,
    ReconstructionBlocked,
    digest,
    read_snapshot,
)
from crystalx_core.workflow.refinement_cycle import CyclePolicy, CycleState, RefinementCycleExecutor
from crystalx_core.workspace.hashing import sha256_file
from crystalx_core.workspace.store import RunWorkspace
from test_reconstruction_backend import backend


def _demo_seed_with_initial_q_peaks() -> tuple[str, tuple[float, float, float], tuple[float, float, float]]:
    """Build a demo P21 seed (Zn1 + C1) plus one bonded first-shell Q1 and one void Q2."""
    atoms = demo_atoms()
    zn, o1, n1 = atoms[0], atoms[1], atoms[4]
    # Void peak chosen far (>3.4 A) from all Zn/O1/N1 symmetry images in P21 DEMO_CELL.
    void_frac = (0.0, 0.0, 0.60)
    row = lambda lbl, idx, xyz: f"{lbl} {idx} " + " ".join(f"{v:.8f}" for v in xyz) + " 11.00000 0.03000"
    text = (
        "TITL CRYSTALX-SYNTHETIC-DEMO ledger_v1 seed\n"
        "CELL 0.71073 " + " ".join(str(v) for v in DEMO_CELL) + "\n"
        "LATT -1\n"
        "SYMM -X,Y+1/2,-Z\n"
        "SFAC C H N O Zn\n"
        "UNIT 10 28 4 12 2\n"
        "FVAR 1\n"
        + row("Zn1", 5, zn.frac) + "\n"
        + row("C1", 1, o1.frac) + "\n"
        + "HKLF 4\n"
        + "END\n"
        + f"Q1 1 {n1.frac[0]:.8f} {n1.frac[1]:.8f} {n1.frac[2]:.8f} 11.0 0.05 4.20000\n"
        + f"Q2 1 {void_frac[0]:.8f} {void_frac[1]:.8f} {void_frac[2]:.8f} 11.0 0.05 2.10000\n"
    )
    return text, n1.frac, void_frac


class _LedgerMockExecutor:
    supports_control = True

    def __init__(self, *, r1_sequence: tuple[float, ...] = (0.25, 0.18, 0.16, 0.16, 0.16)):
        self.calls = []
        self.r1_sequence = r1_sequence
        self.shelxl_calls = 0
        self.seed_text, self.bonded_q_frac, self.void_q_frac = _demo_seed_with_initial_q_peaks()

    def execute(self, plan, env, *, cancel=None, stdout_path=None, stderr_path=None):
        self.calls.append(plan)
        if cancel and cancel.cancelled:
            return RawResult(None, "", "", cancelled=True)
        root = plan.cwd
        stem = plan.argv[1]
        if plan.tool_kind is ToolKind.SHELXT:
            (root / (stem + "_a.res")).write_text(self.seed_text, encoding="utf-8")
            (root / (stem + "_a.hkl")).write_bytes((root / (stem + ".hkl")).read_bytes())
        elif plan.tool_kind is ToolKind.SHELXL:
            r1 = self.r1_sequence[min(self.shelxl_calls, len(self.r1_sequence) - 1)]
            self.shelxl_calls += 1
            text = (root / "trial.ins").read_text(encoding="utf-8")
            atoms = []
            for row in text.splitlines():
                fields = row.split()
                if len(fields) == 7:
                    try:
                        int(fields[1])
                        float(fields[2])
                    except ValueError:
                        continue
                    atoms.append(fields)
            has_x = any(a[0].startswith("X") for a in atoms)
            summary = (
                f"R1 = {r1:.6f} for 800 Fo > 4sig(Fo) and {r1:.6f} for all 1000 data\n"
                "wR2 = 0.400000, GooF = S = 1.030000, Restrained GooF = 1.030000 for all data\n"
            )
            rem = "".join("REM " + line + "\n" for line in summary.splitlines())
            rem += f"REM {4 * len(atoms)} parameters refined using 0 restraints\n"
            q_lines = []
            if not has_x:
                q_lines.append(
                    f"Q1 1 {self.bonded_q_frac[0]:.8f} {self.bonded_q_frac[1]:.8f} {self.bonded_q_frac[2]:.8f} 11.0 0.05 4.00000\n"
                )
            q_lines.append(
                f"Q2 1 {self.void_q_frac[0]:.8f} {self.void_q_frac[1]:.8f} {self.void_q_frac[2]:.8f} 11.0 0.05 2.00000\n"
            )
            (root / "trial.res").write_text(text + rem + "".join(q_lines), encoding="utf-8")
            (root / "trial.lst").write_text(
                summary + f"{4 * len(atoms)} / {4 * len(atoms)} parameters\n",
                encoding="utf-8",
            )
            (root / "trial.cif").write_text("data_synthetic\n_audit_creation_method 'ledger fixture'\n")
            (root / "trial.fcf").write_text("data_synthetic\n")
        else:
            raise AssertionError(plan.tool_kind)
        return RawResult(0, "synthetic ledger fixture\n", "")


class _LedgerMockToolchain(Toolchain):
    mode = RunMode.MOCK_DEMO

    def __init__(self, *, r1_sequence=(0.25, 0.18, 0.16, 0.16, 0.16)):
        self.executor = _LedgerMockExecutor(r1_sequence=r1_sequence)

    def availability(self):
        values = {
            kind.value: ToolResolution(
                kind,
                _mock_identity(kind),
                ToolDiagnostic(ToolDiagnosticKind.OK, "ledger fixture"),
            )
            for kind in ToolKind
        }
        return ToolAvailabilityReport(HostPlatform("demo", BinaryArch.UNKNOWN), values)

    def _runner(self):
        return ProcessRunner(self.executor, base_env={})


class _StrictAtomsOnlyAssigner:
    """Mock assigner asserting zero Q peaks and retyping mature X001 -> N, C1 -> O."""

    def __init__(self):
        self.calls: list[dict] = []
        self.inference = SyntheticInference()

    def assign(self, path, *, candidate_elements, include_q_peaks=True, **kwargs):
        parsed = read_res(path)
        assert include_q_peaks is False, "CrystalX must never receive Q peaks under ledger_v1"
        assert parsed.q_peaks == (), "inference-input.res must contain zero Q peaks under ledger_v1"
        self.calls.append({"site_ids": tuple(a.label for a in parsed.atoms)})
        model = read_snapshot(path, reflection_sha256=digest("ledger-hkl"), coordinate_bound=5.0)
        obs = DensityObservation(model.sha256, model.basis_key, model.sha256, "ATOMS_ONLY", ())
        prepared = SyntheticPreparer().prepare(model, obs)
        base = self.inference.predict_elements(prepared.request)
        targets = {"Zn1": "Zn", "C1": "O", "X001": "N"}
        preds = []
        for pred in base.predictions:
            elem = targets.get(pred.site_id, "C")
            z_top = ATOMIC_NUMBERS[elem]
            z_alt = next(ATOMIC_NUMBERS[e] for e in candidate_elements if e != elem and e != "H")
            preds.append(
                ElementPrediction(
                    site_id=pred.site_id,
                    topk=(ClassProbability(z_top, 0.90), ClassProbability(z_alt, 0.10)),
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


def test_ledger_v1_policy_validation_and_opt_in_default(backend):
    _, ins, hkl = backend
    assert CyclePolicy().growth_engine == "legacy"
    assert CyclePolicy(growth_engine="ledger_v1").growth_engine == "ledger_v1"
    with pytest.raises(ValueError, match="growth_engine"):
        CyclePolicy(growth_engine="invalid_mode")
    with pytest.raises(ValueError, match="current_loop"):
        ReconstructionRequest(
            ins,
            hkl,
            heavy_preparation="upstream_heavy_v1",
            cycle=CyclePolicy(growth_engine="ledger_v1"),
        )
    req_ledger = ReconstructionRequest(
        ins,
        hkl,
        cycle=CyclePolicy(growth_engine="ledger_v1"),
        mode=RunMode.MOCK_DEMO,
    )
    with pytest.raises(ReconstructionBlocked, match="legacy_growth_engine_only"):
        synthetic_toolchain_factory(req_ledger)


def test_ledger_v1_end_to_end_baseline_initial_q_seeding_provisional_growth_and_seal(backend):
    repo, ins, hkl = backend
    chain = _LedgerMockToolchain(r1_sequence=(0.25, 0.18, 0.16, 0.16, 0.16))
    assigner = _StrictAtomsOnlyAssigner()
    service = ReconstructionBackendService(
        repo,
        repo / "runs/ledger_e2e",
        toolchain_factory=lambda _req: chain,
        assigner_factory=lambda _req: assigner,
    )
    request = ReconstructionRequest(
        ins,
        hkl,
        cycle=CyclePolicy(growth_engine="ledger_v1", iterations=3),
        mode=RunMode.MOCK_DEMO,
    )
    summary = service.run(request)
    assert summary["phase"] == "completed", summary
    assert summary["growth_engine"] == "ledger_v1"
    assert summary["stop_code"] == "fixed_rounds_completed"

    root = Path(summary["run_root"])
    # Block 1: zero wholesale Q promotion; initial Q peaks captured for ledger.
    seed_promo = json.loads((root / "seed-promotion.json").read_text())
    assert seed_promo["promoted_peaks"] == []
    assert seed_promo["wholesale_q_promotion_disabled"] is True
    assert len(seed_promo["initial_q_peaks_captured_for_ledger"]) == 2

    # Block 5: baseline refinement ran before round 1.
    assert summary["baseline"]["r1"] == pytest.approx(0.25)
    assert (root / "cycles/baseline/result.json").is_file()
    assert (root / "cycles/baseline/q-ledger.json").is_file()
    assert summary["heavy_atom_scattering_share"] > 0.0
    # 1 SHELXT + 1 baseline SHELXL + 3 round SHELXL = 5 tool calls.
    assert summary["tool_calls"] == 5

    # Round 1: X001 added as provisional C placeholder; CrystalX received only (Zn1, C1), zero Q peaks.
    assert assigner.calls[0]["site_ids"] == ("Zn1", "C1")
    r1_assigned = checked_res(root / "cycles/round-001/assigned.res")
    r1_elems = {a.label: r1_assigned.element_of(a) for a in r1_assigned.atoms}
    assert r1_elems == {"Zn1": "Zn", "C1": "O", "X001": "C"}

    # Round 2: X001 has only 1 refined round (< 2 required for graduation) -> stays placeholder C!
    assert "X001" in assigner.calls[1]["site_ids"]
    r2_assigned = checked_res(root / "cycles/round-002/assigned.res")
    r2_elems = {a.label: r2_assigned.element_of(a) for a in r2_assigned.atoms}
    assert r2_elems["X001"] == "C"

    # Round 3: X001 completes 2 consecutive refined rounds with 0 < U < 0.20 -> graduates & CrystalX assigns N!
    assert "X001" in assigner.calls[2]["site_ids"]
    r3_assigned = checked_res(root / "cycles/round-003/assigned.res")
    r3_elems = {a.label: r3_assigned.element_of(a) for a in r3_assigned.atoms}
    assert r3_elems["X001"] == "N"

    # Persistent QPeakLedger: Q1 promoted & confirmed; void peak Q2 remains UNEXPLAINED_Q across rounds.
    r3_ledger = QPeakLedger.from_dict(json.loads((root / "cycles/round-003/q-ledger.json").read_text()))
    statuses = {e.status for e in r3_ledger.entries}
    assert PROMOTED_CONFIRMED in statuses
    assert UNEXPLAINED_Q in statuses
    assert summary["q_ledger_summary"]["unexplained_q_count"] >= 1
    assert summary["q_ledger_summary"]["promoted_confirmed_count"] == 1

    # Void Q2 was NEVER turned into an atom.
    final_model = checked_res(Path(summary["ai_solved_res"]))
    assert len(final_model.atoms) == 3

    # Seal integrity verified.
    seal = verify_seal(root, private_root=service.runs_root, expected_seal_sha256=summary["seal_sha256"])
    assert seal.file_for_role("model").sha256 == sha256_file(Path(summary["ai_solved_res"]))


def test_ledger_v1_baseline_catches_round_1_r1_regression(backend):
    repo, ins, hkl = backend
    # Baseline = 0.15; every round trial regresses to 0.25 (> 0.15 + 0.02 = 0.17).
    chain = _LedgerMockToolchain(r1_sequence=(0.15, 0.25, 0.25, 0.25, 0.25, 0.25))
    assigner = _StrictAtomsOnlyAssigner()
    service = ReconstructionBackendService(
        repo,
        repo / "runs/ledger_regress",
        toolchain_factory=lambda _req: chain,
        assigner_factory=lambda _req: assigner,
    )
    request = ReconstructionRequest(
        ins,
        hkl,
        cycle=CyclePolicy(growth_engine="ledger_v1", iterations=1, max_r1_regression=0.02),
        mode=RunMode.MOCK_DEMO,
    )
    summary = service.run(request)
    assert summary["baseline"]["r1"] == pytest.approx(0.15)
    assert summary["history"][0]["decision"] == "REJECT_R_REGRESSION"
    # Final sealed model remains the baseline model, NOT the regressed round-1 trial.
    root = Path(summary["run_root"])
    baseline_sha = summary["baseline"]["refined_model_sha256"]
    assert sha256_file(Path(summary["ai_solved_res"])) == baseline_sha
    assert verify_seal(root, private_root=service.runs_root, expected_seal_sha256=summary["seal_sha256"])


def test_ledger_v1_metal_only_skips_round1_inference_then_assigns_on_round2(backend):
    from crystalx_core.app.models import ChemicalPriorInput

    repo, ins, hkl = backend
    chain = _LedgerMockToolchain(r1_sequence=(0.30, 0.22, 0.18, 0.16, 0.16))
    assigner = _StrictAtomsOnlyAssigner()
    service = ReconstructionBackendService(
        repo,
        repo / "runs/ledger_metal_only",
        toolchain_factory=lambda _req: chain,
        assigner_factory=lambda _req: assigner,
    )
    request = ReconstructionRequest(
        ins,
        hkl,
        metal_only=True,
        cycle=CyclePolicy(growth_engine="ledger_v1", iterations=3),
        prior=ChemicalPriorInput(allow_arbitrary_hand_break=True),
        mode=RunMode.MOCK_DEMO,
    )
    summary = service.run(request)
    assert summary["phase"] == "completed", summary
    # Round 1 only has locked Zn1 -> CrystalX skipped cleanly without charging an inference call.
    assert summary["history"][0]["inference_executed"] is False
    assert summary["history"][0]["accepted_new_site_count"] == 1
    # Round 2: X001 has only 1 refined round (< 2 required for graduation) -> CrystalX still skipped!
    assert summary["history"][1]["inference_executed"] is False
    # Round 3: X001 matures after 2 consecutive refined rounds -> CrystalX runs atoms-only and assigns N.
    assert summary["history"][2]["inference_executed"] is True
    assert summary["inference_calls"] == 1
    final_model = checked_res(Path(summary["ai_solved_res"]))
    assert {a.label: final_model.element_of(a) for a in final_model.atoms} == {"Zn1": "Zn", "X001": "N"}


def test_ledger_v1_metal_only_blocks_pseudo_symmetric_single_metal_with_merged_hkl(backend):
    """Single Zn in P1 with merged HKL has inversion pseudo-symmetry and must block cleanly."""
    repo, ins, hkl = backend
    chain = _LedgerMockToolchain(r1_sequence=(0.30, 0.22))
    assigner = _StrictAtomsOnlyAssigner()
    service = ReconstructionBackendService(
        repo,
        repo / "runs/ledger_metal_only_blocked",
        toolchain_factory=lambda _req: chain,
        assigner_factory=lambda _req: assigner,
    )
    request = ReconstructionRequest(
        ins,
        hkl,
        metal_only=True,
        cycle=CyclePolicy(growth_engine="ledger_v1", iterations=3),
        mode=RunMode.MOCK_DEMO,
    )
    summary = service.run(request)
    assert summary["phase"] == "blocked"
    assert summary["stop_code"] == "anchor_substructure_pseudo_symmetric"


def test_ledger_v1_executor_abort_stage_restores_prior_q_ledger_atomically(tmp_path):
    """Pure in-sandbox rollback test verifying abort_stage restores prior QPeakLedger & provisional state."""
    ws = RunWorkspace.create(tmp_path / "ws_runs", label="ledger_abort")
    seed_text, _, _ = _demo_seed_with_initial_q_peaks()
    model_path = ws.layout.root / "baseline.res"
    model_path.write_text(seed_text, encoding="utf-8")
    hkl_path = ws.layout.root / "data.hkl"
    hkl_path.write_text("   1   0   0   100.00     2.00\n   0   0   0     0.00     0.00\n", encoding="utf-8")

    chain = _LedgerMockToolchain(r1_sequence=(0.20, 0.18))
    assigner = _StrictAtomsOnlyAssigner()
    initial_ledger = QPeakLedger()
    state = CycleState(
        model_path=model_path,
        hkl_path=hkl_path,
        adaptive_state={
            "q_ledger": initial_ledger.to_dict(),
            "provisional_site_ids": (),
            "demote_streaks": {},
        },
    )
    executor = RefinementCycleExecutor(
        state,
        assigner=assigner,
        adapter=chain.adapter(ToolKind.SHELXL),
        policy=CyclePolicy(growth_engine="ledger_v1"),
        candidate_elements=("C", "N", "O", "Zn"),
        cancel=CancelToken(),
        synthetic=True,
    )
    budget = StageBudget(max_attempts=1, max_candidates=1, max_new_atoms=12, max_tool_calls=1, max_wall_clock_s=60.0)
    stage = OnionStage(stage_id=StageId("s-001"), kind=StageKind.SHELL_EXPANSION, index=1, shell=1, budget=budget)
    meter = StageResourceMeter(budget=budget, cancel_token=CancelToken())
    req = StageRequest(
        stage=stage,
        workspace=ws,
        diagnosis=None,  # type: ignore[arg-type]
        prior=None,  # type: ignore[arg-type]
        radiation=None,  # type: ignore[arg-type]
        lineage=None,  # type: ignore[arg-type]
        input_candidate=None,
        active_lock_ids=(),
        meter=meter,
    )
    stage_res = executor.execute(req)
    assert stage_res.accepted_candidate_id is not None
    # Pending state would promote X001, but controller aborts the stage!
    executor.abort_stage(req, "synthetic_controller_reject")

    restored_ledger = QPeakLedger.from_dict(state.adaptive_state["q_ledger"])
    assert restored_ledger.summary_counts()["promoted_provisional_count"] == 0
    assert state.adaptive_state["provisional_site_ids"] == ()
    assert state.model_path == model_path
