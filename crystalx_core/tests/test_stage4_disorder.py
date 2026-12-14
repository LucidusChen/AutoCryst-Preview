"""Stage 4 unit tests: PART 1/2 disorder modeling, linked FVAR, counter-ion templates, PART-aware geometry & CrystalX subgraphs."""

from __future__ import annotations

from pathlib import Path

import pytest

from crystalx_core.io.shelx_res import read_res
from crystalx_core.refinement.adaptive import AdaptivePolicy, geometry_summary, parts_mutually_exclusive
from crystalx_core.refinement.cycle import checked_res
from crystalx_core.refinement.disorder import (
    DisorderPolicy,
    apply_disorder_proposal,
    detect_disorder_template,
    propose_disorder_splits,
)
from crystalx_core.workflow.blocks.element_assigner import write_part_isolated_models
from crystalx_core.workflow.reconstruction import ReconstructionBlocked


def test_detect_disorder_templates() -> None:
    assert detect_disorder_template(["B", "F", "F", "F", "F"]) == "BF4"
    assert detect_disorder_template(["P", "F", "F", "F", "F", "F", "F"]) == "PF6"
    assert detect_disorder_template(["Cl", "O", "O", "O", "O"]) == "ClO4"
    assert detect_disorder_template(["N", "O", "O", "O"]) == "NO3"
    assert detect_disorder_template(["C", "F", "F", "F", "S", "O", "O", "O"]) == "OTf"
    assert detect_disorder_template(["N", "S", "S", "O", "O", "O", "O", "C", "C", "F", "F", "F", "F", "F", "F"]) == "NTf2"
    assert detect_disorder_template(["C", "C", "C"]) == "generic"


def test_propose_and_apply_bf4_disorder_model_and_part_aware_geometry(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")
    # Disordered BF4- counter-ion in a 12 A cubic P1 cell alongside an ordered C1-C2 backbone.
    # Four F atoms around B1 have nearby split peaks Q1..Q4 at ~0.72 A (rotation around B1).
    res_path = tmp_path / "bf4.res"
    res_path.write_text(
        """
TITL bf4_disorder
CELL 0.71073 12.0 12.0 12.0 90 90 90
ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01
LATT -1
SFAC C B F
UNIT 2 1 4
FVAR 1.15000
C1 1 0.10000 0.10000 0.10000 11.00000 0.02500
C2 1 0.22800 0.10000 0.10000 11.00000 0.02600
B1 2 0.50000 0.50000 0.50000 11.00000 0.04500
F1 3 0.56600 0.56600 0.56600 11.00000 0.09500
F2 3 0.56600 0.43400 0.43400 11.00000 0.09800
F3 3 0.43400 0.56600 0.43400 11.00000 0.09200
F4 3 0.43400 0.43400 0.56600 11.00000 0.09600
HKLF 4
END
Q1 1 0.52500 0.59500 0.56600 11.00000 0.05 2.40
Q2 1 0.59500 0.42500 0.47500 11.00000 0.05 2.30
Q3 1 0.47500 0.59500 0.42500 11.00000 0.05 2.25
Q4 1 0.42500 0.47500 0.59500 11.00000 0.05 2.20
""".strip()
        + "\n",
        encoding="utf-8",
    )
    model = read_res(res_path)
    proposal = propose_disorder_splits(model, policy=DisorderPolicy(initial_major_occupancy=0.75))
    assert proposal.has_splits is True
    assert len(proposal.components) == 1
    comp = proposal.components[0]
    assert comp.fvar_index == 2
    assert comp.initial_major_occupancy == pytest.approx(0.75)
    assert len(comp.sites) == 4
    assert proposal.fvar_values == pytest.approx((1.15, 0.75))
    assert any(line.startswith("SAME ") for line in comp.restraint_lines)
    assert any(line.startswith("SIMU ") for line in comp.restraint_lines)
    assert any(line.startswith("DELU ") for line in comp.restraint_lines)
    assert any(line.startswith("RIGU ") for line in comp.restraint_lines)

    out_path = tmp_path / "bf4_split.ins"
    apply_disorder_proposal(model, proposal, out_path)

    # Default checked_res (allow_disorder=False) MUST still reject PART 1/2!
    with pytest.raises(ReconstructionBlocked, match="unsupported_disorder"):
        checked_res(out_path, allow_anisotropic=True, allow_disorder=False)

    # Opt-in allow_disorder=True MUST accept the split model!
    split_model = checked_res(out_path, allow_anisotropic=True, allow_disorder=True)
    part1_atoms = [a for a in split_model.atoms if a.part == 1]
    part2_atoms = [a for a in split_model.atoms if a.part == 2]
    part0_atoms = [a for a in split_model.atoms if (a.part or 0) == 0]
    assert len(part1_atoms) == 4
    assert len(part2_atoms) == 4
    assert len(part0_atoms) == 3  # C1, C2, B1
    assert all(a.occupancy_code == pytest.approx(21.0) for a in part1_atoms)
    assert all(a.occupancy_code == pytest.approx(-21.0) for a in part2_atoms)

    # PART-aware geometry_summary MUST NOT report F1A (PART 1) vs F1B (PART 2) (~0.6 A apart!) as close_pairs!
    assert parts_mutually_exclusive(1, 2) is True
    assert parts_mutually_exclusive(0, 1) is False
    assert parts_mutually_exclusive(1, 1) is False
    geom = geometry_summary(split_model, policy=AdaptivePolicy(close_distance_angstrom=1.0))
    assert geom["close_pair_count"] == 0

    # PART-isolated CrystalX sub-models must isolate PART 0 + PART 1 and PART 0 + PART 2 cleanly.
    iso = write_part_isolated_models(split_model, tmp_path / "part_graphs")
    assert set(iso) == {1, 2}
    m1 = checked_res(iso[1], allow_anisotropic=True, allow_disorder=False)
    m2 = checked_res(iso[2], allow_anisotropic=True, allow_disorder=False)
    assert len(m1.atoms) == 7  # 3 ordered + 4 PART 1
    assert len(m2.atoms) == 7  # 3 ordered + 4 PART 2
    assert {a.label for a in m1.atoms}.isdisjoint({a.label for a in part2_atoms})
    assert {a.label for a in m2.atoms}.isdisjoint({a.label for a in part1_atoms})


def test_prolate_anisotropic_adp_triggers_disorder_split(tmp_path: Path) -> None:
    res_path = tmp_path / "prolate.res"
    # C2 has strongly prolate ADP along z: U33 = 0.24 vs U11 = U22 = 0.025 (ratio 9.6 >= 3.5, Ueq = 0.097 >= 0.08).
    res_path.write_text(
        """
TITL prolate
CELL 0.71073 10.0 10.0 10.0 90 90 90
LATT -1
SFAC C O
UNIT 4 2
FVAR 1.00000
C1 1 0.20000 0.20000 0.20000 11.00000 0.02500
C2 1 0.35400 0.20000 0.20000 11.00000 0.02500 0.02500 =
   0.24000 0.00000 0.00000 0.00000
HKLF 4
END
""".strip()
        + "\n",
        encoding="utf-8",
    )
    model = checked_res(res_path, allow_anisotropic=True)
    proposal = propose_disorder_splits(model)
    assert proposal.has_splits is True
    assert len(proposal.components) == 1
    site = proposal.components[0].sites[0]
    assert site.parent_site_id == "C2"
    assert site.trigger_reason == "elongated_anisotropic_adp"
    # Split along z by +-0.25 A in a 10 A cell -> z1 = 0.225, z2 = 0.175!
    assert abs(site.part1_fractional[2] - site.part2_fractional[2]) == pytest.approx(0.05, abs=1e-3)
    # EADP should be emitted since separation (0.50 A) <= 0.55 A!
    assert any(line.startswith("EADP ") for line in proposal.restraint_lines)
