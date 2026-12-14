"""Stage 2 workflow integration tests: chirality guards, pseudo-symmetry, ghost exclusion, and element/metal rescues."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from crystalx_core.app.models import ChemicalPriorInput
from crystalx_core.app.reconstruction_backend import ReconstructionRequest
from crystalx_core.domain.chemistry import ChemicalPrior
from crystalx_core.domain.symmetry import anchor_pseudo_symmetry, expand_space_group
from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.adaptive import AdaptivePolicy
from crystalx_core.refinement.cycle import cell_values
from crystalx_core.workflow.blocks.acceptance_judge import evaluate_hand_resolution
from crystalx_core.workflow.blocks.density_map import (
    GhostPairDiagnostic,
    GhostRatioMeasurement,
    extract_density_map,
)
from crystalx_core.workflow.blocks.element_assigner import (
    AssignmentPolicy,
    assign_atoms_only,
)
from crystalx_core.workflow.blocks.peak_interpreter import (
    GrowthPolicy,
    interpret_peaks,
)
from crystalx_core.workflow.blocks.phase_source import (
    assess_anchor_pseudo_symmetry,
    check_seed_chirality,
)
from crystalx_core.workflow.blocks.q_ledger import QPeakLedger


def _write_res(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def test_seed_chirality_guard_blocks_p21_m_for_enantiopure_and_suggests_p21(tmp_path: Path) -> None:
    res = _write_res(
        tmp_path,
        "p21m.res",
        """
TITL p21m_test
CELL 0.71073 10.0 12.0 10.0 90 100 90
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT 1
SYMM -X, 0.5+Y, -Z
SFAC C N O Zn
UNIT 20 4 8 2
Zn1 4 0.1000 0.2500 0.2000 11.00000 0.02000
HKLF 4
END
""",
    )
    model = read_res(res)
    prior_enantiopure = ChemicalPrior(
        declared_elements=("C", "N", "O", "Zn"),
        enantiopure=True,
        amino_acid_hand="L",
    )
    check = check_seed_chirality(model.header.latt, model.header.symm, prior_enantiopure)
    assert check.conflict is True
    assert check.proper_subgroup is not None
    assert check.proper_subgroup.subgroup_latt == -1
    assert check.proper_subgroup.index == 2
    assert check.proper_subgroup.z_prime_multiplier == 2

    # Achiral prior never triggers conflict.
    check_achiral = check_seed_chirality(
        model.header.latt, model.header.symm, ChemicalPrior(declared_elements=("C", "N", "O", "Zn"))
    )
    assert check_achiral.conflict is False
    assert check_achiral.proper_subgroup is None


def test_anchor_pseudo_symmetry_gate_respects_friedel_and_prior_and_override(tmp_path: Path) -> None:
    # Single metal in P21: induces exact mirror perpendicular to b (y -> 2*y_Zn - y) and inversion.
    res = _write_res(
        tmp_path,
        "p21_single_metal.res",
        """
TITL p21_metal
CELL 0.71073 10.0 12.0 10.0 90 95 90
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT -1
SYMM -X, 0.5+Y, -Z
SFAC C N O Zn
UNIT 20 4 8 2
Zn1 4 0.2000 0.2500 0.3000 11.00000 0.02000
HKLF 4
END
""",
    )
    model = read_res(res)
    prior_plain = ChemicalPrior(declared_elements=("C", "N", "O", "Zn"))

    # Merged data + no stereochemical prior + no arbitrary override -> MUST block.
    blocked = assess_anchor_pseudo_symmetry(
        model,
        anchor_site_ids=("Zn1",),
        prior=prior_plain,
        has_unmerged_friedel_pairs=False,
        ins_merg_code=2,
        allow_arbitrary_hand=False,
    )
    assert blocked.report.has_extra_improper is True
    assert blocked.should_block is True
    assert blocked.has_hand_breaking_info is False
    assert blocked.hand_breaking_sources == ()

    # Unmerged Friedel pairs -> anomalous dispersion available -> proceed!
    with_friedel = assess_anchor_pseudo_symmetry(
        model,
        anchor_site_ids=("Zn1",),
        prior=prior_plain,
        has_unmerged_friedel_pairs=True,
        ins_merg_code=2,
        allow_arbitrary_hand=False,
    )
    assert with_friedel.should_block is False
    assert "anomalous_friedel_pairs" in with_friedel.hand_breaking_sources

    # MERG 4 destroys Friedel pairs even if HKL had them -> MUST block!
    merg4_blocked = assess_anchor_pseudo_symmetry(
        model,
        anchor_site_ids=("Zn1",),
        prior=prior_plain,
        has_unmerged_friedel_pairs=True,
        ins_merg_code=4,
        allow_arbitrary_hand=False,
    )
    assert merg4_blocked.should_block is True

    # Known L-amino-acid stereochemical prior -> proceed!
    prior_l = ChemicalPrior(declared_elements=("C", "N", "O", "Zn"), enantiopure=True, amino_acid_hand="L")
    with_prior = assess_anchor_pseudo_symmetry(
        model,
        anchor_site_ids=("Zn1",),
        prior=prior_l,
        has_unmerged_friedel_pairs=False,
        allow_arbitrary_hand=False,
    )
    assert with_prior.should_block is False
    assert "chirality_prior_stereo" in with_prior.hand_breaking_sources

    # Explicit arbitrary hand break -> proceed!
    with_arb = assess_anchor_pseudo_symmetry(
        model,
        anchor_site_ids=("Zn1",),
        prior=prior_plain,
        has_unmerged_friedel_pairs=False,
        allow_arbitrary_hand=True,
    )
    assert with_arb.should_block is False
    assert "explicit_allow_arbitrary_hand" in with_arb.hand_breaking_sources


def test_ghost_pair_mutual_exclusion_and_release_on_demotion(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")
    # Single Zn at (0.20, 0.25, 0.30) in P21 (b=12 A -> y_Zn=0.25 -> mirror y -> 0.5 - y).
    # Two mirror-related Q peaks ~2.08 A from Zn at y = 0.37 and y = 0.13 (2.88 A apart).
    res = _write_res(
        tmp_path,
        "p21_ghost_peaks.res",
        """
TITL p21_ghost
CELL 0.71073 10.0 12.0 10.0 90 90 90
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT -1
SYMM -X, 0.5+Y, -Z
SFAC C N O Zn
UNIT 20 4 8 2
Zn1 4 0.2000 0.2500 0.3000 11.00000 0.02000
HKLF 4
END
Q1 1 0.3500 0.3700 0.3000 11.00000 0.05 4.20
Q2 1 0.3500 0.1300 0.3000 11.00000 0.05 4.10
""",
    )
    model = read_res(res)
    ops = expand_space_group(model.header.latt, model.header.symm, include_centring=True)
    report = anchor_pseudo_symmetry(
        cell_values(model.header.cell),
        ops,
        [("Zn", (0.20, 0.25, 0.30))],
    )
    pseudo_ops = report.unique_coset_operations()
    assert pseudo_ops

    density = extract_density_map(
        model,
        pseudo_ops=pseudo_ops,
        anchor_site_ids=("Zn1",),
        candidate_elements=("C", "N", "O", "Zn"),
    )
    by_peak = {p.raw_label: p for p in density.features}
    assert "Q2" in by_peak["Q1"].ghost_partner_labels
    assert "Q1" in by_peak["Q2"].ghost_partner_labels

    ledger = QPeakLedger()
    growth, ledger1, streaks1 = interpret_peaks(
        model,
        density,
        ledger,
        round_number=1,
        policy=GrowthPolicy(max_new_peaks_per_round=6, heavy_atom_peak_floor=0.9),
        locked_sites=("Zn1",),
        baseline_site_ids=("Zn1",),
        pseudo_ops=pseudo_ops,
    )
    assert growth.selected_peak_ids == ("Q1",)
    assert len(growth.add_sites) == 1
    promoted_id = growth.add_sites[0].site_id
    assert any(
        d["peak_id"] == "Q2" and d["reason"] == "ghost_suppressed_partner_selected"
        for d in growth.decisions
    )
    assert len(growth.ghost_pairs_resolved) == 1

    # Verify ledger marked Q2 as ghost_of_site_id = promoted_id.
    q2_entries = [e for e in ledger1.entries if e.ghost_of_site_id == promoted_id]
    assert len(q2_entries) == 1

    # Now simulate that promoted_id fails refinement (U = 0.55) and gets demoted -> ghost partner MUST be released!
    res_round2 = _write_res(
        tmp_path,
        "p21_ghost_r2.res",
        f"""
TITL p21_ghost_r2
CELL 0.71073 10.0 12.0 10.0 90 90 90
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT -1
SYMM -X, 0.5+Y, -Z
SFAC C N O Zn
UNIT 20 4 8 2
Zn1 4 0.2000 0.2500 0.3000 11.00000 0.02000
{promoted_id} 1 0.3500 0.3700 0.3000 11.00000 0.55000
HKLF 4
END
Q1 1 0.3500 0.1300 0.3000 11.00000 0.05 4.10
""",
    )
    model2 = read_res(res_round2)
    density2 = extract_density_map(
        model2,
        pseudo_ops=pseudo_ops,
        anchor_site_ids=("Zn1",),
        candidate_elements=("C", "N", "O", "Zn"),
    )
    growth2, ledger2, streaks2 = interpret_peaks(
        model2,
        density2,
        ledger1,
        round_number=2,
        policy=GrowthPolicy(max_new_peaks_per_round=6, heavy_atom_peak_floor=0.9),
        locked_sites=("Zn1",),
        baseline_site_ids=("Zn1",),
        provisional_site_ids=(promoted_id,),
        demote_streaks=streaks1,
        pseudo_ops=pseudo_ops,
    )
    # High U requires 2 consecutive rounds (Stage 1.1 Fix 1 anti-oscillation rule).
    assert promoted_id not in growth2.demoted_site_ids
    assert streaks2.get(promoted_id) == 1

    growth3, ledger3, _streaks3 = interpret_peaks(
        model2,
        density2,
        ledger2,
        round_number=3,
        policy=GrowthPolicy(max_new_peaks_per_round=6, heavy_atom_peak_floor=0.9),
        locked_sites=("Zn1",),
        baseline_site_ids=("Zn1",),
        provisional_site_ids=(promoted_id,),
        demote_streaks=streaks2,
        pseudo_ops=pseudo_ops,
    )
    assert promoted_id in growth3.demoted_site_ids
    assert all(e.ghost_of_site_id is None for e in ledger3.entries)


def test_rb_large_metal_existing_bond_not_marked_isolated(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")
    # Rb-O at 3.05 A: > 3.00 A default existing_metal_bond_max_angstrom, <= 3.40 A metal_windows["Rb"][1].
    res = _write_res(
        tmp_path,
        "rb_o_305.res",
        """
TITL rb_o_bond
CELL 0.71073 10.0 10.0 10.0 90 90 90
ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01
LATT -1
SFAC C O Rb
UNIT 4 4 1
Rb1 3 0.0000 0.0000 0.0000 11.00000 0.02500
O1  2 0.3050 0.0000 0.0000 11.00000 0.04500
HKLF 4
END
""",
    )
    model = read_res(res)
    density = extract_density_map(model, candidate_elements=("C", "O", "Rb"))
    assert len(density.atom_bond_vectors["O1"]) >= 1
    assert any(
        b.neighbor_site_id == "Rb1" and abs(b.distance_angstrom - 3.05) < 0.02
        for b in density.atom_bond_vectors["O1"]
    )


def test_collapsed_u_on_atom_residual_rescues_s_as_c_without_corrupting_neighbors(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")
    # C1 is actually S (U = -0.001 with on-atom peak Q1 = 6.2 e/A^3 right on top of C1).
    # C2 is a normal carbon bonded to C1 (U = 0.032, no on-atom peak).
    res = _write_res(
        tmp_path,
        "s_as_c.res",
        """
TITL s_as_c
CELL 0.71073 10.0 10.0 10.0 90 90 90
ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01
LATT -1
SFAC C S
UNIT 4 2
C1 1 0.2000 0.2000 0.2000 11.00000 -0.00100
C2 1 0.3750 0.2000 0.2000 11.00000 0.03200
HKLF 4
END
Q1 1 0.2010 0.2000 0.2000 11.00000 0.05 6.20
""",
    )
    model = read_res(res)
    density = extract_density_map(model, candidate_elements=("C", "S"))
    assert "C1" in density.atom_feedback
    assert density.atom_feedback["C1"].max_on_atom_height >= 6.0

    class _StubAssigner:
        def assign(self, inference_path: Path, **kwargs):
            from crystalx_core.workspace.hashing import sha256_file
            from crystalx_core.workflow.reconstruction import digest

            req = {"path": str(inference_path)}
            preds = (
                SimpleNamespace(
                    site_id="C1",
                    predicted_element="C",
                    predicted_atomic_number=6,
                    probability=0.95,
                    probabilities={"C": 0.95, "S": 0.05},
                    topk=(
                        SimpleNamespace(atomic_number=6, probability=0.95),
                        SimpleNamespace(atomic_number=16, probability=0.05),
                    ),
                    truncated_neighbors=0,
                ),
                SimpleNamespace(
                    site_id="C2",
                    predicted_element="S",
                    predicted_atomic_number=16,
                    probability=0.90,
                    probabilities={"S": 0.90, "C": 0.10},
                    topk=(
                        SimpleNamespace(atomic_number=16, probability=0.90),
                        SimpleNamespace(atomic_number=6, probability=0.10),
                    ),
                    truncated_neighbors=0,
                ),
            )
            return SimpleNamespace(
                model_sha256=sha256_file(inference_path),
                site_ids=("C1", "C2"),
                request=req,
                result=SimpleNamespace(
                    input_sha256=digest(req),
                    fell_back=False,
                    probability_kind="synthetic_test",
                    predictions=preds,
                    model_identity=SimpleNamespace(weights_sha256="0" * 64),
                ),
                provenance={"input_protocol": "current_labels"},
                to_record=lambda: {},
            )

    out_path = tmp_path / "inf.res"
    res_assign = assign_atoms_only(
        model,
        atoms_only_path=out_path,
        assigner=_StubAssigner(),
        candidate_elements=("C", "S"),
        density=density,
        adaptive_policy=AdaptivePolicy(hysteresis_enabled=False, uiso_checks_enabled=False),
        adaptive_state={},
        policy=AssignmentPolicy(),
        synthetic=True,
    )
    # C1 (collapsed U + 6.2 e/A^3 on-atom residual) MUST be rescued to S!
    assert res_assign.element_overrides.get("C1") == "S"
    # C2 (healthy U = 0.032, no on-atom peak) MUST NOT be jumped +10 Z to S!
    assert res_assign.element_overrides.get("C2") == "C"


def test_hand_resolution_check_stops_when_ghosts_persist_and_continues_when_decaying() -> None:
    diag_bad = (
        GhostPairDiagnostic(
            operation_label="x, -y+1/2, z",
            operation_kind="mirror",
            sites_tested=10,
            sites_excluded_near_locus=0,
            paired_sites=7,
            mirror_pair_fraction=0.70,
            control_mirror_pair_fraction=0.05,
            excess_over_control=0.65,
            peaks_tested=10,
            peak_mirror_pair_fraction=0.60,
            peak_control_fraction=0.05,
        ),
    )
    gr_high = GhostRatioMeasurement(
        exact_map_ghost_ratio=0.68,
        q_peak_ghost_presence_fraction=0.70,
        q_peak_ghost_mean_height=2.2,
        evaluated_atom_count=10,
        method="fcf_fo_map",
    )
    chk_stop = evaluate_hand_resolution(
        round_number=4,
        diagnostics=diag_bad,
        ghost_ratio=gr_high,
        prior_ghost_ratios=(0.72, 0.70, 0.69),
        min_rounds_before_stop=4,
    )
    assert chk_stop.resolved is False
    assert chk_stop.should_stop_unresolved is True
    assert chk_stop.stop_code == "hand_not_resolved"

    gr_decay = GhostRatioMeasurement(
        exact_map_ghost_ratio=0.55,
        q_peak_ghost_presence_fraction=0.50,
        q_peak_ghost_mean_height=1.5,
        evaluated_atom_count=10,
        method="fcf_fo_map",
    )
    chk_decay = evaluate_hand_resolution(
        round_number=4,
        diagnostics=diag_bad,
        ghost_ratio=gr_decay,
        prior_ghost_ratios=(0.90, 0.85, 0.75),
        min_rounds_before_stop=4,
    )
    assert chk_decay.should_stop_unresolved is False

    diag_clean = (
        GhostPairDiagnostic(
            operation_label="x, -y+1/2, z",
            operation_kind="mirror",
            sites_tested=10,
            sites_excluded_near_locus=0,
            paired_sites=0,
            mirror_pair_fraction=0.0,
            control_mirror_pair_fraction=0.04,
            excess_over_control=-0.04,
            peaks_tested=10,
            peak_mirror_pair_fraction=0.0,
            peak_control_fraction=0.04,
        ),
    )
    gr_clean = GhostRatioMeasurement(
        exact_map_ghost_ratio=0.08,
        q_peak_ghost_presence_fraction=0.0,
        q_peak_ghost_mean_height=0.0,
        evaluated_atom_count=10,
        method="fcf_fo_map",
    )
    chk_clean = evaluate_hand_resolution(
        round_number=4,
        diagnostics=diag_clean,
        ghost_ratio=gr_clean,
        prior_ghost_ratios=(0.50, 0.25, 0.12),
    )
    assert chk_clean.resolved is True
    assert chk_clean.should_stop_unresolved is False


def test_chemical_prior_input_and_request_backward_compat(tmp_path: Path) -> None:
    ins = tmp_path / "a.ins"
    hkl = tmp_path / "a.hkl"
    ins.write_text("TITL a\nEND\n", encoding="utf-8")
    hkl.write_text("   0   0   0    0.00    0.00\n", encoding="utf-8")

    # Legacy record without "prior" key still parses cleanly.
    req_legacy = ReconstructionRequest.from_record(
        {"ins_path": str(ins), "hkl_path": str(hkl), "candidate_elements": ["C", "N", "O"]}
    )
    assert req_legacy.prior.enantiopure is None
    assert req_legacy.prior.amino_acid_hand is None
    assert req_legacy.prior.to_prior().is_enantiopure()[0] is False

    # New record with explicit Stage 2 prior fields round-trips cleanly.
    prior_in = ChemicalPriorInput(
        elements=("C", "N", "O", "Zn"),
        enantiopure=True,
        amino_acid_hand="L",
        allow_improper_space_group=False,
        allow_arbitrary_hand_break=True,
    )
    req_new = ReconstructionRequest.from_record(
        {
            "ins_path": str(ins),
            "hkl_path": str(hkl),
            "candidate_elements": ["C", "N", "O", "Zn"],
            "prior": prior_in.to_dict(),
        }
    )
    assert req_new.prior == prior_in
    domain_prior = req_new.prior.to_prior()
    assert domain_prior.is_enantiopure()[0] is True
    assert domain_prior.amino_acid_hand == "L"
    assert domain_prior.has_stereochemical_hand_prior is True
