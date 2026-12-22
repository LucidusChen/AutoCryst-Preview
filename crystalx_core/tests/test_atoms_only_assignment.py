"""Additive unit tests for Block 4 atoms-only CrystalX assignment (3.2 A / preserve_initial)."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math

import pytest

pytest.importorskip("gemmi")
pytest.importorskip("scipy")

from crystalx_core.app.reconstruction_demo import SyntheticInference, SyntheticPreparer
from crystalx_core.app.reconstruction_runtime_inference import (
    RuntimeAssignment,
    RuntimeElementAssigner,
)
from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.domain.inference import ClassProbability, ElementPrediction, InferenceDevice
from crystalx_core.io.shelx_res import read_res
from crystalx_core.workflow.blocks.density_map import extract_density_map
from crystalx_core.workflow.blocks.element_assigner import (
    AssignmentPolicy,
    apply_ledger_edits,
    assign_atoms_only,
)
from crystalx_core.workflow.blocks.peak_interpreter import ProvisionalSiteProposal
from crystalx_core.workflow.reconstruction import DensityObservation, digest, read_snapshot
from crystalx_core.workspace.hashing import sha256_file


def _write_res(path, body: str):
    path.write_text(body, encoding="utf-8")
    return path


class _RecordingAssigner:
    """Mock assigner that verifies zero Q peaks and returns deterministic non-C top-1 for X001."""

    def __init__(self, forced_elements: dict[str, str] | None = None):
        self.calls: list[dict] = []
        self.forced_elements = forced_elements or {}
        self.inference = SyntheticInference()

    def assign(self, path, *, candidate_elements, include_q_peaks=True, **kwargs):
        parsed = read_res(path)
        self.calls.append(
            {
                "path": path,
                "include_q_peaks": include_q_peaks,
                "q_count_in_file": len(parsed.q_peaks),
                "site_ids": tuple(a.label for a in parsed.atoms),
            }
        )
        assert include_q_peaks is False
        assert parsed.q_peaks == ()
        model = read_snapshot(path, reflection_sha256=digest("mock-hkl"), coordinate_bound=5.0)
        obs = DensityObservation(model.sha256, model.basis_key, model.sha256, "ATOMS_ONLY", ())
        prepared = SyntheticPreparer().prepare(model, obs)
        base = self.inference.predict_elements(prepared.request)
        preds = []
        for pred in base.predictions:
            forced = self.forced_elements.get(pred.site_id)
            if forced:
                z_top = ATOMIC_NUMBERS[forced]
                alt = next(ATOMIC_NUMBERS[e] for e in candidate_elements if e != forced and e != "H")
                preds.append(
                    ElementPrediction(
                        site_id=pred.site_id,
                        topk=(
                            ClassProbability(z_top, 0.90),
                            ClassProbability(alt, 0.10),
                        ),
                    )
                )
            else:
                # Filter base predictions to declared candidate_elements.
                allowed_z = [ATOMIC_NUMBERS[e] for e in candidate_elements if e != "H"]
                z1, z2 = allowed_z[0], allowed_z[1]
                preds.append(
                    ElementPrediction(
                        site_id=pred.site_id,
                        topk=(ClassProbability(z1, 0.80), ClassProbability(z2, 0.20)),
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


def test_atoms_only_strips_q_peaks_graduates_mature_site_and_protects_edge_site(tmp_path):
    # AG1 (locked) bonded to X001 (mature: U=0.04, no adjacent unexplained Q peak)
    # and X002 (edge: has unexplained light-shell peak Q1 at 1.45 A from X002).
    # C1 is an ordinary interior atom.
    src = _write_res(
        tmp_path / "model.res",
        "TITL maturity test\n"
        "CELL 0.71073 20.0 20.0 20.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C N O Ag\n"
        "UNIT 8 2 2 1\n"
        "AG1  4 0.1000 0.1000 0.1000 11.0 0.03\n"
        "X001 1 0.2100 0.1000 0.1000 11.0 0.04\n"
        "X002 1 0.1000 0.2100 0.1000 11.0 0.04\n"
        "C1   1 0.5000 0.5000 0.5000 11.0 0.04\n"
        "HKLF 4\n"
        "END\n"
        "Q1   1 0.1000 0.2825 0.1000 11.0 0.05 3.5\n"
        "Q2   1 0.8000 0.8000 0.8000 11.0 0.05 2.0\n",
    )
    model = read_res(src)
    density = extract_density_map(model)
    assigner = _RecordingAssigner(forced_elements={"X001": "N", "X002": "O", "C1": "O"})
    before_calls = []

    # Round 1 of refinement maturity check: X001 has 1 valid round (< 2 required),
    # so both X001 and X002 remain edge-provisional (placeholder C); only C1 is retyped.
    proposal1 = assign_atoms_only(
        model,
        atoms_only_path=tmp_path / "inference-input-r1.res",
        assigner=assigner,
        density=density,
        candidate_elements=("C", "N", "O", "Ag"),
        locked_sites=("AG1",),
        provisional_site_ids=("X001", "X002"),
        synthetic=True,
        before_inference=lambda: before_calls.append(True),
    )

    assert len(before_calls) == 1
    assert len(assigner.calls) == 1
    assert proposal1.inference_executed is True
    assert proposal1.evidence["q_peaks_included"] is False
    assert proposal1.newly_confirmed_ids == ()
    assert proposal1.edge_provisional_ids == ("X001", "X002")
    assert proposal1.adaptive_state["maturity_streaks"] == {"X001": 1, "X002": 0}
    assert proposal1.element_overrides["X001"] == "C"
    assert proposal1.element_overrides["X002"] == "C"
    assert proposal1.element_overrides["C1"] == "O"

    # Round 2 of refinement maturity check: X001 reaches 2 consecutive rounds with 0 < U < 0.20
    # and graduates; X002 remains blocked on the growing edge by Q1.
    proposal = assign_atoms_only(
        model,
        atoms_only_path=tmp_path / "inference-input.res",
        assigner=assigner,
        density=density,
        candidate_elements=("C", "N", "O", "Ag"),
        locked_sites=("AG1",),
        provisional_site_ids=("X001", "X002"),
        adaptive_state=proposal1.adaptive_state,
        synthetic=True,
        before_inference=lambda: before_calls.append(True),
    )

    assert len(before_calls) == 2
    assert len(assigner.calls) == 2
    assert proposal.inference_executed is True
    assert proposal.evidence["q_peaks_included"] is False
    assert proposal.newly_confirmed_ids == ("X001",)
    assert proposal.edge_provisional_ids == ("X002",)

    # Mature X001 gets reassigned to N; immature edge X002 stays C; locked AG1 stays Ag.
    assert proposal.element_overrides["AG1"] == "Ag"
    assert proposal.element_overrides["X001"] == "N"
    assert proposal.element_overrides["X002"] == "C"
    assert proposal.element_overrides["C1"] == "O"

    # Apply overrides + one new provisional C site (X003).
    new_site = ProvisionalSiteProposal(
        site_id="X003",
        ledger_id="LP001",
        raw_peak_label="Q1",
        fractional=(0.1000, 0.2825, 0.1000),
        height=3.5,
        placeholder_element="C",
        shell_kind="light_shell",
        parent_site_ids=("X002",),
        parent_distances_angstrom=(1.45,),
        checked_angles_deg=(180.0,),
    )
    out_path = tmp_path / "assigned.res"
    edits = apply_ledger_edits(
        model,
        out_path,
        element_overrides=proposal.element_overrides,
        add_sites=(new_site,),
        candidate_elements=("C", "N", "O", "Ag"),
        locked_sites=("AG1",),
    )
    assert edits["q_peaks_fed_to_crystalx"] is False
    written = read_res(out_path)
    assert written.q_peaks == ()
    by_label = {a.label: written.element_of(a) for a in written.atoms}
    assert by_label == {"AG1": "Ag", "X001": "N", "X002": "C", "C1": "O", "X003": "C"}


def test_atoms_only_skips_inference_without_charging_when_only_locked_and_edge_sites(tmp_path):
    src = _write_res(
        tmp_path / "locked_only.res",
        "TITL locked only\n"
        "CELL 0.71073 15.0 15.0 15.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C Ag\n"
        "UNIT 4 1\n"
        "AG1  2 0.100 0.100 0.100 11.0 0.03\n"
        "X001 1 0.240 0.100 0.100 11.0 0.40\n"
        "HKLF 4\n"
        "END\n",
    )
    model = read_res(src)
    density = extract_density_map(model)
    assigner = _RecordingAssigner()
    before_calls = []

    proposal = assign_atoms_only(
        model,
        atoms_only_path=tmp_path / "inference-input.res",
        assigner=assigner,
        density=density,
        candidate_elements=("C", "Ag"),
        locked_sites=("AG1",),
        provisional_site_ids=("X001",),
        synthetic=True,
        before_inference=lambda: before_calls.append(True),
    )

    assert proposal.inference_executed is False
    assert before_calls == []
    assert assigner.calls == []
    assert proposal.element_overrides == {"AG1": "Ag", "X001": "C"}
    assert proposal.edge_provisional_ids == ("X001",)


def test_runtime_assign_atoms_only_32a_preserves_special_positions_and_x_labels(tmp_path, monkeypatch):
    # P-1 cell (LATT 1) with AG1 on inversion center (0,0,0) (orbit mult 1),
    # C1 at general position (mult 2), and X001 at general position (mult 2) -> cell total = 5 (odd!).
    # Also includes Q1, Q2 which MUST be excluded from CrystalX.
    res_path = _write_res(
        tmp_path / "special_pos.res",
        "TITL special position odd UNIT\n"
        "CELL 0.71073 6.0 8.0 8.0 90 90 90\n"
        "LATT 1\n"
        "SFAC C N O Ag\n"
        "UNIT 4 0 0 1\n"
        "AG1  4 0.0000 0.0000 0.0000 10.5 0.03\n"
        "C1   1 0.3500 0.0000 0.0000 11.0 0.04\n"
        "X001 1 0.0000 0.2700 0.0000 11.0 0.04\n"
        "HKLF 4\n"
        "END\n"
        "Q1   1 0.5000 0.5000 0.5000 11.0 0.05 5.0\n",
    )

    # Create fake checkpoint & repo root; monkeypatch backend to avoid loading torch weights.
    fake_repo = tmp_path / "fake_inference_repo"
    fake_repo.mkdir()
    fake_ckpt = tmp_path / "fake.pth"
    fake_ckpt.write_bytes(b"mock-weights-bytes")
    fake_sha = hashlib.sha256(b"mock-weights-bytes").hexdigest()

    captured_requests = []

    class _MockBackend:
        shape = type("Shape", (), {"num_classes": 119, "max_z": 119})()

        def __init__(self, source_root, checkpoint, *, expected_sha256):
            self.expected_sha256 = expected_sha256

        def predict_elements(self, request, *, device, allow_cpu_fallback=False):
            from crystalx_core.domain.inference import ElementInferenceResult, ModelIdentity

            captured_requests.append(request)
            main_ids = request.site_ids[: request.main_site_count]
            cands = request.candidate_atomic_numbers
            preds = tuple(
                ElementPrediction(
                    site_id=sid,
                    topk=(
                        ClassProbability(cands[0], 0.70),
                        ClassProbability(cands[1], 0.30),
                    ),
                )
                for sid in main_ids
            )
            return ElementInferenceResult(
                predictions=preds,
                model_identity=ModelIdentity(
                    weights_sha256=self.expected_sha256,
                    source_files=(),
                    hidden_channels=128,
                    num_classes=119,
                    num_layers=6,
                    num_rbf=32,
                ),
                device_requested=device,
                device_used=device,
                fell_back=False,
                fallback_reason="",
                neighbor_policy="fixed_max_num_neighbors",
                truncated_nodes=0,
                probability_kind="mock_softmax",
                warnings=(),
                wall_clock_s=0.001,
                input_sha256=digest(request),
                candidate_atomic_numbers=cands,
                torch_version="mock",
                probabilities_calibrated=False,
                scientific_validation_performed=False,
            )

    pytest.importorskip("gemmi")
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    as_backend = pytest.importorskip("crystalx_engine_apple_silicon.backend")
    as_parity = pytest.importorskip("crystalx_engine_apple_silicon.parity")

    monkeypatch.setattr(as_parity, "UPSTREAM_SHA256", {})
    monkeypatch.setattr(as_backend, "AppleSiliconBackend", _MockBackend)

    assigner = RuntimeElementAssigner(
        fake_repo,
        fake_ckpt,
        expected_checkpoint_sha256=fake_sha,
        device=InferenceDevice.CPU,
    )

    out = assigner.assign_atoms_only_32a(res_path, candidate_elements=("C", "N", "O", "Ag"))

    assert len(captured_requests) == 1
    req = captured_requests[0]
    # All 3 ASU atoms preserved (no UNIT-divisibility truncation); zero Q peaks!
    assert out.site_ids == ("AG1", "C1", "X001")
    assert req.main_site_count == 3
    assert req.site_ids[:3] == ("AG1", "C1", "X001")
    assert not any(sid.startswith("Q") for sid in req.site_ids)
    # X001 uses its SFAC atomic number (C=6), not its label prefix.
    assert req.atomic_numbers[:3] == (47, 6, 6)
    # Context shell nodes are strictly within (0.2, 3.2) A of main sites.
    assert len(req.site_ids) > 3
    for xyz in req.positions_angstrom[3:]:
        min_d = min(math.dist(xyz, main) for main in req.positions_angstrom[:3])
        assert 0.2 < min_d < 3.2

    assert out.provenance["context_radius_angstrom"] == 3.2
    assert out.provenance["asu_image_exclusion_angstrom"] == 0.2
    assert out.provenance["site_retention"] == "preserve_initial"
    assert out.provenance["q_peaks_included"] is False
    assert tuple(out.provenance["retained_orbit_multiplicities"]) == (1, 2, 2)
    assert out.provenance["fixed_occupancy_cell_total"] == pytest.approx(5.0)
    # Output predictions cover strictly the 3 main ASU atoms.
    assert tuple(p.site_id for p in out.result.predictions) == ("AG1", "C1", "X001")


def test_on_atom_feedback_surfaced_in_block4_evidence(tmp_path):
    # Q1 at 0.25 A from C1 -> on-atom residual evidence attached to C1, not fed to CrystalX.
    src = _write_res(
        tmp_path / "on_atom.res",
        "TITL on-atom feedback\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "LATT -1\n"
        "SFAC C N O\n"
        "UNIT 4 2 2\n"
        "C1 1 0.200 0.200 0.200 11.0 0.03\n"
        "O1 3 0.350 0.200 0.200 11.0 0.03\n"
        "HKLF 4\n"
        "END\n"
        "Q1 1 0.225 0.200 0.200 11.0 0.05 5.2\n",
    )
    model = read_res(src)
    density = extract_density_map(model)
    assigner = _RecordingAssigner(forced_elements={"C1": "N"})

    proposal = assign_atoms_only(
        model,
        atoms_only_path=tmp_path / "inference-input.res",
        assigner=assigner,
        density=density,
        candidate_elements=("C", "N", "O"),
        synthetic=True,
        policy=AssignmentPolicy(),
    )
    notes = proposal.evidence["on_atom_feedback_notes"]
    assert len(notes) == 1
    assert notes[0]["site_id"] == "C1"
    assert notes[0]["max_on_atom_height"] == pytest.approx(5.2)
    assert any(alt["element"] == "N" for alt in notes[0]["heavier_alternatives"])
