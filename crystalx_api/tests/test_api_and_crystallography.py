"""Unit and integration tests for crystalx_api crystallography 3D/FFT engine and FastAPI endpoints."""

from __future__ import annotations

import base64
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from crystalx_api.app import create_app
from crystalx_api.crystallography import (
    ORTEP_50PCT_SCALE,
    build_scene_from_res,
    cell_matrices,
    compute_electron_density_grid,
    compute_ortep_ellipsoid,
    extract_alert_atoms,
    mutate_delete_atoms,
    mutate_promote_q_peak,
    mutate_reassign_element,
    mutate_split_disorder,
    mutate_toggle_anis,
)
from crystalx_core.io.shelx_res import read_res

SAMPLE_RES = """TITL test_complex
CELL 0.71073 10.0000 12.0000 14.0000 90.000 105.000 90.000
ZERR 4 0.001 0.001 0.001 0.01 0.01 0.01
LATT 1
SYMM -X, 0.5+Y, 0.5-Z
SFAC C N O Cu
UNIT 16 4 8 4
REM R1 = 0.0412 for 1200 Fo > 4sig(Fo) and 0.0450 for all 1300 data
REM wR2 = 0.1120, GooF = S = 1.045, Restrained GooF = 1.045
REM 60 parameters refined using 0 restraints
REM Highest difference peak 0.42, deepest hole -0.35, 1-sigma level 0.08
FVAR 1.00000
Cu1 4 0.100000 0.200000 0.250000 11.00000 0.02500 0.03000 =
    0.03500 0.00200 0.00400 -0.00100
O1  3 0.285000 0.200000 0.250000 11.00000 0.04000
C1  1 0.400000 0.250000 0.280000 11.00000 0.04500
N1  2 0.100000 0.360000 0.250000 11.00000 0.03500
Q1  1 0.510000 0.280000 0.310000 11.00000 0.05 1.85
HKLF 4
END
"""

SAMPLE_INS_CENTRO = """TITL chiral_check
CELL 0.71073 10.0 12.0 14.0 90.0 98.0 90.0
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT 1
SYMM -X, 0.5+Y, -Z
SFAC C H N O
UNIT 20 30 4 4
HKLF 4
END
"""


def _make_sample_hkl() -> str:
    rows = []
    for h in range(-3, 4):
        for k in range(-3, 4):
            for l in range(0, 4):
                if h == 0 and k == 0 and l == 0:
                    continue
                inten = 120.0 / (1.0 + 0.3 * (h * h + k * k + l * l))
                rows.append(f"{h:4d}{k:4d}{l:4d}{inten:8.2f}{3.0:8.2f}\n")
    rows.append(f"{0:4d}{0:4d}{0:4d}{0.0:8.2f}{0.0:8.2f}\n")
    return "".join(rows)


def test_ortep_ellipsoid_exact_isotropic_and_anisotropic_npd() -> None:
    m, _, vol, recip = cell_matrices(10.0, 12.0, 14.0, 90.0, 105.0, 90.0)
    assert vol == pytest.approx(10.0 * 12.0 * 14.0 * math.sin(math.radians(105.0)), rel=1e-6)

    # Isotropic U=0.04 -> exact 50% radius = 1.53817225 * 0.2 = 0.30763 A
    u_eq, ell = compute_ortep_ellipsoid((0.04,), m, recip)
    assert u_eq == pytest.approx(0.04, rel=1e-6)
    assert ell is not None
    assert ell["is_npd"] is False
    assert ell["radii_50pct"][0] == pytest.approx(ORTEP_50PCT_SCALE * 0.2, rel=1e-4)

    # Anisotropic positive-definite tensor on monoclinic cell -> proper orthonormal det=+1 axes
    u_eq_a, ell_a = compute_ortep_ellipsoid((0.02, 0.03, 0.05, 0.002, 0.005, -0.001), m, recip)
    assert ell_a is not None and ell_a["is_npd"] is False
    axes = np.array(ell_a["axes"])
    assert np.linalg.det(axes) == pytest.approx(1.0, abs=1e-4)
    assert np.allclose(axes.T @ axes, np.eye(3), atol=1e-4)
    assert u_eq_a == pytest.approx(np.mean(ell_a["eigenvalues"]), rel=1e-5)

    # NPD tensor -> flagged cleanly!
    _, ell_npd = compute_ortep_ellipsoid((-0.01, 0.03, 0.04, 0.0, 0.0, 0.0), m, recip)
    assert ell_npd is not None and ell_npd["is_npd"] is True

    # SHELX riding hydrogen (-1.2 / -1.5 multiplier) -> never flagged as NPD!
    u_h, ell_h = compute_ortep_ellipsoid((-1.2,), m, recip, element="H")
    assert u_h > 0.0 and ell_h is not None and ell_h["is_npd"] is False


def test_scene_builder_symmetry_packing_and_fft_density(tmp_path: Path) -> None:
    res = tmp_path / "model.res"
    hkl = tmp_path / "model.hkl"
    res.write_text(SAMPLE_RES, encoding="utf-8")
    hkl.write_text(_make_sample_hkl(), encoding="utf-8")

    sc_asym = build_scene_from_res(res, run_id="r-test", revision_id="initial", mode="asymmetric")
    assert len(sc_asym["atoms"]) == 4
    assert len(sc_asym["q_peaks"]) == 1
    assert sc_asym["q_peaks"][0]["label"] == "Q1"
    assert sc_asym["q_peaks"][0]["category"] == "bonded_candidate"
    assert sc_asym["metrics"]["r1"] == pytest.approx(0.0412)
    assert sc_asym["metrics"]["n_aniso"] == 1
    assert any(b["is_metal_coord"] for b in sc_asym["bonds"])

    sc_pack = build_scene_from_res(res, run_id="r-test", revision_id="initial", mode="packing")
    assert len(sc_pack["atoms"]) >= 12  # P21/c has Z=4 -> >= 16 atoms in unit cell

    # Real 3D FFT Fo-Fc and 2Fo-Fc maps via gemmi!
    pytest.importorskip("gemmi")
    for mt in ("fofc", "2fofc"):
        grid = compute_electron_density_grid(res, hkl_path=hkl, map_type=mt, max_dim=28)
        raw = base64.b64decode(grid["values_b64_f32"])
        arr = np.frombuffer(raw, dtype="<f4")
        assert arr.size == grid["nx"] * grid["ny"] * grid["nz"]
        assert np.isfinite(arr).all()
        assert grid["sigma"] > 0.0


def test_res_mutators_and_alert_atom_matcher(tmp_path: Path) -> None:
    res = tmp_path / "model.res"
    res.write_text(SAMPLE_RES, encoding="utf-8")

    # Reassign C1 -> S (auto-appends S to SFAC & UNIT!)
    out_s = tmp_path / "s.ins"
    out_s.write_text(mutate_reassign_element(res, ["C1"], "S"), encoding="utf-8")
    m_s = read_res(out_s)
    assert "S" in m_s.header.sfac
    assert m_s.element_of(next(a for a in m_s.atoms if a.label == "C1")) == "S"

    # Promote Q1 -> O
    out_q = tmp_path / "q.ins"
    out_q.write_text(mutate_promote_q_peak(res, "Q1", "O"), encoding="utf-8")
    m_q = read_res(out_q)
    assert len(m_q.atoms) == 5

    # Delete O1
    out_d = tmp_path / "d.ins"
    out_d.write_text(mutate_delete_atoms(res, ["O1"]), encoding="utf-8")
    assert len(read_res(out_d).atoms) == 3

    # Toggle ANIS -> converts Cu1 back to isotropic
    out_iso = tmp_path / "iso.ins"
    out_iso.write_text(mutate_toggle_anis(res), encoding="utf-8")
    assert all(len(a.u_values) == 1 for a in read_res(out_iso).atoms)

    # Split C1 into PART 1 / PART 2 with linked FVAR
    split_ins, info = mutate_split_disorder(res, atom_labels=["C1"])
    out_sp = tmp_path / "sp.ins"
    out_sp.write_text(split_ins, encoding="utf-8")
    m_sp = read_res(out_sp)
    parts = {a.part or 0 for a in m_sp.atoms}
    assert {0, 1, 2} <= parts
    assert info["mode"] == "manual_atom_split"

    # PLATON alert atom extraction
    hits = extract_alert_atoms("PLAT220_ALERT_2_B Large Non-Solvent C1 Ueq(max)/Ueq(min) ratio near Cu1", ["Cu1", "O1", "C1", "N1"])
    assert hits == ["C1", "Cu1"]


def test_fastapi_upload_chirality_precheck_and_subgroup_rewrite(tmp_path: Path) -> None:
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("runs/\n", encoding="utf-8")
    app = create_app(repository=tmp_path, workbench_root=tmp_path / "runs" / "wb", ui_dist=tmp_path / "no_dist")
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cap = client.get("/api/system/capabilities")
    assert r_cap.status_code == 200
    assert "demos" in r_cap.json()

    # Upload centrosymmetric P21/m dataset
    r_up = client.post(
        "/api/projects/upload",
        data={"label": "Enantiopure Test"},
        files={
            "ins_file": ("case.ins", SAMPLE_INS_CENTRO.encode("utf-8"), "text/plain"),
            "hkl_file": ("case.hkl", _make_sample_hkl().encode("utf-8"), "text/plain"),
        },
    )
    assert r_up.status_code == 200
    proj = r_up.json()
    pid = proj["project_id"]
    assert proj["chirality"]["is_centrosymmetric"] is True
    assert proj["chirality"]["proper_subgroup_latt"] == -1

    # Re-diagnose with enantiopure=True -> blocked_under_enantiopure=True!
    r_ch = client.post(f"/api/projects/{pid}/diagnose-prior", json={"enantiopure": True})
    assert r_ch.status_code == 200
    assert r_ch.json()["chirality"]["blocked_under_enantiopure"] is True
    assert r_ch.json()["chirality"]["warning"] is not None

    # Apply 1-click proper Sohncke subgroup -> switches to chiral P21 (LATT -1)!
    r_sub = client.post(f"/api/projects/{pid}/apply-subgroup")
    assert r_sub.status_code == 200
    sub_diag = r_sub.json()
    assert sub_diag["latt"] == -1
    assert sub_diag["chirality"]["is_sohncke"] is True
    assert sub_diag["chirality"]["blocked_under_enantiopure"] is False
    assert sub_diag["gwen_suitable"] is False

    # Upload non-centrosymmetric heavy-metal crystal -> GWEN must be recommended even though GraPhAI is centro-only!
    heavy_ins = """TITL acentric_cu_test
CELL 0.71073 9.5 10.5 11.5 90.0 90.0 90.0
ZERR 4 0.001 0.001 0.001 0.01 0.01 0.01
LATT -1
SYMM 0.5-X, -Y, 0.5+Z
SYMM -X, 0.5+Y, 0.5-Z
SYMM 0.5+X, 0.5-Y, -Z
SFAC C H N O Cu
UNIT 24 32 4 8 4
HKLF 4
END
"""
    r_h = client.post(
        "/api/projects/upload",
        data={"label": "Acentric Cu Test"},
        files={
            "ins_file": ("cu.ins", heavy_ins.encode("utf-8"), "text/plain"),
            "hkl_file": ("cu.hkl", _make_sample_hkl().encode("utf-8"), "text/plain"),
        },
    )
    assert r_h.status_code == 200
    h_diag = r_h.json()
    assert h_diag["chirality"]["is_centrosymmetric"] is False
    assert h_diag["gwen_suitable"] is True
    assert h_diag["gwen_heavy_elements"] == ["Cu"]
    assert h_diag["gwen_heavy_share"] > 0.30
    assert "gwen" in h_diag["recommended_strategies"]

    # Verify CreateRunRequest schema accepts GWEN strategy and parameters cleanly
    from crystalx_api.schemas import CreateRunRequest

    req = CreateRunRequest(
        project_id=h_diag["project_id"],
        strategy="gwen",
        gwen_max_shells=10,
        gwen_nuclei_finder="patterson_fft",
        gwen_max_new_peaks_per_shell=16,
    )
    assert req.strategy == "gwen"
    assert req.gwen_max_shells == 10


def test_discover_revisions_excludes_rejected_rounds(tmp_path: Path) -> None:
    import json
    import subprocess
    from crystalx_api.session_store import WorkbenchStore

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("runs/\n", encoding="utf-8")
    store = WorkbenchStore(repository=tmp_path, workbench_root=tmp_path / "runs" / "wb")

    run_root = tmp_path / "runs" / "wb" / "runs" / "run-demo"
    res_body = (
        "TITL demo\n"
        "CELL 0.71073 10.0 10.0 10.0 90 90 90\n"
        "ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01\n"
        "LATT -1\n"
        "SFAC C N\n"
        "UNIT 4 2\n"
        "C1 1 0.1 0.1 0.1 11.0 0.04\n"
        "HKLF 4\n"
        "END\n"
    )
    # Round 1: accepted
    rd1 = run_root / "cycles" / "round-001"
    (rd1 / "refined").mkdir(parents=True)
    (rd1 / "refined" / "model.res").write_text(res_body, encoding="utf-8")
    (rd1 / "decision.json").write_text(
        json.dumps({"decision": "RETAIN_UNVALIDATED_PENDING_CONTROLLER", "r1": 0.12}),
        encoding="utf-8",
    )
    # Round 2: rejected rollback -> MUST NOT appear in revisions or become latest!
    rd2 = run_root / "cycles" / "round-002"
    (rd2 / "refined").mkdir(parents=True)
    (rd2 / "refined" / "model.res").write_text(res_body, encoding="utf-8")
    (rd2 / "decision.json").write_text(
        json.dumps({"decision": "REJECT_REGRESSION", "r1": 0.35}),
        encoding="utf-8",
    )

    revs = store._discover_revisions(run_root)
    rev_ids = [r["summary"]["id"] for r in revs]
    assert "round-001" in rev_ids
    assert "round-002" not in rev_ids


def test_apply_composition_unlocks_gwen_for_vendor_light_ins(tmp_path: Path) -> None:
    import subprocess
    from fastapi.testclient import TestClient
    from crystalx_api.app import create_app

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("runs/\n", encoding="utf-8")
    app = create_app(repository=tmp_path, workbench_root=tmp_path / "runs" / "wb")
    client = TestClient(app)

    vendor_ins = """TITL vendor_placeholder_test
CELL 1.54184 15.0 20.0 18.0 90.0 102.0 90.0
ZERR 4 0.001 0.001 0.001 0.0 0.003 0.0
LATT 1
SYMM -X, Y+0.5, -Z
SFAC C H N O
UNIT 200 240 20 20
HKLF 4
END
"""
    r_up = client.post(
        "/api/projects/upload",
        data={"label": "Vendor Placeholder"},
        files={
            "ins_file": ("vendor.ins", vendor_ins.encode("utf-8"), "text/plain"),
            "hkl_file": ("vendor.hkl", _make_sample_hkl().encode("utf-8"), "text/plain"),
        },
    )
    assert r_up.status_code == 200
    diag0 = r_up.json()
    assert diag0["gwen_suitable"] is False

    # User declares heavy metal & counter-ion elements via Chemical Prior SFAC override
    r_comp = client.post(
        f"/api/projects/{diag0['project_id']}/apply-composition",
        json={"declared_elements": ["C", "H", "N", "O", "Cu", "S", "F"], "enantiopure": True},
    )
    assert r_comp.status_code == 200, r_comp.text
    diag1 = r_comp.json()
    assert diag1["sfac"] == ["C", "H", "N", "O", "Cu", "S", "F"]
    assert len(diag1["unit"]) == len(diag1["sfac"])
    assert diag1["gwen_suitable"] is True
    assert "Cu" in diag1["gwen_heavy_elements"]
    assert "gwen" in diag1["recommended_strategies"]
    assert diag1["chirality"]["blocked_under_enantiopure"] is True

    # Invalid element symbol should return 400 cleanly
    r_bad = client.post(
        f"/api/projects/{diag0['project_id']}/apply-composition",
        json={"declared_elements": ["Xx"]},
    )
    assert r_bad.status_code == 400



