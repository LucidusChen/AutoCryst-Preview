"""Unit tests for Block 4 X-ray scattering-power Uiso physics guard and maturity fixes."""

from __future__ import annotations

from pathlib import Path

from crystalx_core.domain.inference import (
    ClassProbability,
    ElementInferenceResult,
    ElementPrediction,
    InferenceDevice,
    ModelIdentity,
)
from crystalx_core.io.shelx_res import read_res
from crystalx_core.workflow.blocks.density_map import extract_density_map
from crystalx_core.workflow.blocks.element_assigner import (
    AssignmentPolicy,
    assign_atoms_only,
    classify_site_maturity,
)
from crystalx_core.workflow.reconstruction import digest
from crystalx_core.workspace.hashing import sha256_file


class _DummyAssignment:
    def __init__(self, model_path: Path, site_ids: tuple[str, ...], preds: list[ElementPrediction]):
        self.model_sha256 = sha256_file(model_path)
        self.site_ids = site_ids
        self.request = {"model": str(model_path), "sites": list(site_ids)}
        self.provenance = {"input_protocol": "current_labels"}
        self.result = ElementInferenceResult(
            predictions=tuple(preds),
            model_identity=ModelIdentity(
                weights_sha256="0" * 64,
                source_files=(),
                hidden_channels=64,
                num_classes=118,
                num_layers=2,
                num_rbf=16,
            ),
            device_requested=InferenceDevice.CPU,
            device_used=InferenceDevice.CPU,
            fell_back=False,
            fallback_reason="",
            neighbor_policy="strict_32",
            truncated_nodes=0,
            probability_kind="measured_calibrated_mock",
            warnings=(),
            wall_clock_s=0.01,
            input_sha256=digest(self.request),
            candidate_atomic_numbers=(6, 7, 8, 30, 53),
            torch_version="mock",
        )


class _ScriptedAssigner:
    def __init__(self, topk_by_site: dict[str, list[tuple[int, float]]]):
        self._topk = topk_by_site

    def assign(self, atoms_only_path: Path, *, candidate_elements, include_q_peaks=False, **kwargs):
        assert include_q_peaks is False
        m = read_res(atoms_only_path)
        sids = tuple(a.label for a in m.atoms)
        preds = []
        for a in m.atoms:
            rows = self._topk.get(a.label, [(6, 0.90), (7, 0.10)])
            preds.append(
                ElementPrediction(
                    site_id=a.label,
                    topk=tuple(ClassProbability(atomic_number=z, probability=p) for z, p in rows),
                )
            )
        return _DummyAssignment(atoms_only_path, sids, preds)


def test_maturity_ignores_weak_peaks_and_graduates_collapsed_u_provisional_site(tmp_path: Path) -> None:
    res_p = tmp_path / "m.res"
    res_p.write_text(
        "\n".join(
            [
                "TITL maturity_test",
                "CELL 0.71073 10.0 10.0 10.0 90 90 90",
                "ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01",
                "LATT -1",
                "SFAC C O S",
                "UNIT 4 2 1",
                "FVAR 1.0",
                "C1 1 0.10000 0.10000 0.10000 11.00000 0.04000",
                "C2 1 0.24000 0.10000 0.10000 11.00000 0.04500",
                "C3 1 0.38000 0.10000 0.10000 11.00000 -0.00100",
                "HKLF 4",
                "END",
                "Q1 1 0.24000 0.24000 0.10000 11.00000 0.05000 0.25",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    model = read_res(res_p)
    dens = extract_density_map(model)
    # C2 has only a weak 0.25 e/A^3 Q-peak nearby -> should advance maturity streak, NOT reset to 0!
    # C3 has collapsed U=-0.001 while bonded -> should graduate IMMEDIATELY (instead of deadlocking)!
    still_edge, newly_conf, streaks = classify_site_maturity(
        model,
        dens,
        ("C2", "C3"),
        policy=AssignmentPolicy(mature_confirmations=2),
        maturity_streaks={"C2": 1, "C3": 0},
    )
    assert "C2" in newly_conf
    assert "C3" in newly_conf
    assert not still_edge


def test_physics_guard_vetoes_hallucinations_and_protects_peripheral_heavy(tmp_path: Path) -> None:
    res_p = tmp_path / "refined.res"
    res_p.write_text(
        "\n".join(
            [
                "TITL physics_guard_test",
                "CELL 1.54184 15.0 15.0 15.0 90 90 90",
                "ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01",
                "LATT -1",
                "SFAC C N O Zn I",
                "UNIT 10 4 4 2 4",
                "FVAR 1.0",
                # Warm crystal (model_u_median ~ 0.14):
                # I1 peripheral real iodine bonded to Zn1 at 2.55 A, U=0.22 (normal peripheral I, must NOT drop to O!)
                "I1   5 0.10000 0.10000 0.10000 11.00000 0.22000",
                "ZN1  4 0.27000 0.10000 0.10000 11.00000 0.16000",
                "I2   5 0.27000 0.27000 0.10000 11.00000 0.14000",
                "I3   5 0.60000 0.60000 0.60000 11.00000 0.13000",
                "I4   5 0.60000 0.77000 0.60000 11.00000 0.15000",
                # High-U light C1 (U=0.24): GNN hallucinates C1 -> I (+47e); MUST be vetoed!
                "C1   1 0.50000 0.10000 0.10000 11.00000 0.24000",
                "C2   1 0.59500 0.10000 0.10000 11.00000 0.14500",
                "C3   1 0.69000 0.10000 0.10000 11.00000 0.13500",
                # Collapsed-U O1 (undeclared-Cl-like site, U=-0.001, only 1 C-length bond): must NOT jump +45e to I!
                "O1   3 0.78500 0.10000 0.10000 11.00000 -0.00100",
                "HKLF 4",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    model = read_res(res_p)
    dens = extract_density_map(model)
    assigner = _ScriptedAssigner(
        {
            "I1": [(8, 0.85), (53, 0.15)],   # GNN tries erroneous I -> O drop!
            "ZN1": [(30, 0.90), (53, 0.10)],
            "I2": [(53, 0.95), (30, 0.05)],
            "I3": [(53, 0.95), (30, 0.05)],
            "I4": [(53, 0.95), (30, 0.05)],
            "C1": [(53, 0.80), (6, 0.20)],   # GNN hallucinates high-U C1 -> I!
            "C2": [(7, 0.80), (6, 0.20)],    # Valid small C -> N switch (|dZ|=1) MUST pass freely!
            "C3": [(6, 0.90), (7, 0.10)],
            "O1": [(8, 0.95), (6, 0.05)],    # Collapsed-U O1 with no Cl in SFAC must NOT jump +45e to I!
        }
    )
    prop = assign_atoms_only(
        model,
        atoms_only_path=tmp_path / "atoms_only.res",
        assigner=assigner,
        density=dens,
        candidate_elements=("C", "N", "O", "Zn", "I"),
        synthetic=False,
        policy=AssignmentPolicy(neighbor_cap_policy="lock_dense_sites"),
    )
    assert prop.element_overrides["C1"] == "C"   # High-U C -> I hallucination VETOED!
    assert prop.element_overrides["I1"] == "I"   # Peripheral real I -> O drop VETOED!
    assert prop.element_overrides["C2"] == "N"   # Small |dZ|=1 C -> N allowed freely!
    assert prop.element_overrides["O1"] != "I"   # Never auto-jumps +45e O -> I!
    assert prop.evidence["physics_vetoed_count"] == 2


def test_chemical_prior_valence_werner_donor_and_local_metal_rescue(tmp_path: Path) -> None:
    res_p = tmp_path / "chem_prior.res"
    res_p.write_text(
        "\n".join(
            [
                "TITL chem_prior_test",
                "CELL 1.54184 20.0 20.0 20.0 90 90 90",
                "ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01",
                "LATT -1",
                "SFAC C N O Zn I",
                "UNIT 16 4 4 2 4",
                "FVAR 1.0",
                # 1. Trivalent organic carbon (3 C neighbors at 1.40 A, 120 deg): GNN wrongly proposes O!
                "CTRI 1 0.20000 0.20000 0.20000 11.00000 0.14000",
                "C10  1 0.27000 0.20000 0.20000 11.00000 0.13500",
                "C11  1 0.16500 0.26062 0.20000 11.00000 0.14500",
                "C12  1 0.16500 0.13938 0.20000 11.00000 0.14200",
                # 2. Planar eta1-sp2 pyridine N coordinated to Zn1 at 2.04 A along exterior bisector (120 deg):
                # GNN tries flipping N -> C; must stay N because U(NPY)=0.12 <= 1.25*U(ortho-C=0.13)!
                "ZN1  4 0.50000 0.20000 0.20000 11.00000 0.11000",
                "NPY  2 0.60200 0.20000 0.20000 11.00000 0.12000",
                "C21  1 0.63575 0.25846 0.20000 11.00000 0.13000",
                "C22  1 0.63575 0.14154 0.20000 11.00000 0.13200",
                # 3. Genuine organometallic Zn-Ph ipso-C (U=0.130 == ortho-C U=0.130): must stay C!
                "CPH  1 0.39800 0.20000 0.20000 11.00000 0.13000",
                "C31  1 0.36425 0.25846 0.20000 11.00000 0.13000",
                "C32  1 0.36425 0.14154 0.20000 11.00000 0.13100",
                # 4. Peripheral mobile Zn mis-typed as O (U=0.048) bonded to I at 2.52 A (U=0.31 -> ratio 0.155 <= 0.28):
                "I1   5 0.80000 0.70000 0.50000 11.00000 0.31000",
                "OZN  3 0.92600 0.70000 0.50000 11.00000 0.04800",
                "HKLF 4",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    model = read_res(res_p)
    dens = extract_density_map(model)
    assigner = _ScriptedAssigner(
        {
            "CTRI": [(8, 0.99), (6, 0.01)],   # GNN wrongly predicts trivalent O!
            "NPY": [(6, 0.99), (7, 0.01)],    # GNN wrongly tries flipping Werner pyridine N -> C!
            "CPH": [(6, 0.99), (7, 0.01)],    # Real organometallic M-Ph C!
            "OZN": [(8, 0.99), (6, 0.01)],    # Peripheral Zn sitting as O next to I!
            "ZN1": [(30, 0.99), (53, 0.01)],
            "I1": [(53, 0.99), (30, 0.01)],
        }
    )
    prop = assign_atoms_only(
        model,
        atoms_only_path=tmp_path / "atoms_only_cp.res",
        assigner=assigner,
        density=dens,
        candidate_elements=("C", "N", "O", "Zn", "I"),
        synthetic=False,
        policy=AssignmentPolicy(neighbor_cap_policy="lock_dense_sites"),
    )
    assert prop.element_overrides["CTRI"] == "C"  # Trivalent O VETOED!
    assert prop.element_overrides["NPY"] == "N"   # Werner sp2 pyridine N PROTECTED!
    assert prop.element_overrides["CPH"] == "C"   # Genuine organometallic M-Ph C PRESERVED!
    assert prop.element_overrides["OZN"] == "Zn"  # Peripheral Zn locally RESCUED!
    assert prop.evidence["chem_prior_vetoed_count"] == 1
    assert prop.evidence["werner_donor_adjustments_count"] == 1

