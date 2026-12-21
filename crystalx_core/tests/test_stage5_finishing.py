"""Stage 5 tests: SFAC-aware HFIX (no exec(), no X001 prefix bug), auto-H SFAC/UNIT, and budgeted finishing stage."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from crystalx_core.app.hydrogen_stage import (
    FinishingPolicy,
    hfix_instructions_for_model,
    write_hydrogen_input,
)
from crystalx_core.io.shelx_res import read_res


def test_sfac_aware_hfix_handles_x001_provisional_labels_and_skips_disordered_parts(tmp_path: Path) -> None:
    res = tmp_path / "xlabels.res"
    res.write_text(
        """
TITL xlabels
CELL 0.71073 10 10 10 90 90 90
LATT -1
SFAC C N O
UNIT 10 2 2
FVAR 1.00000 0.75000
X001 1 0.1 0.1 0.1 11.0 0.03
X002 1 0.2 0.1 0.1 11.0 0.03
X003 3 0.3 0.1 0.1 11.0 0.03
X004 2 0.4 0.1 0.1 11.0 0.03
PART 1
C9A  1 0.5 0.5 0.5 21.0 0.04
PART 2
C9B  1 0.5 0.5 0.55 -21.0 0.04
PART 0
HKLF 4
END
""".strip()
        + "\n",
        encoding="utf-8",
    )
    model = read_res(res)
    graph = {
        "X001": ["X002", "X004"],  # C degree 2, 1 H -> HFIX 43
        "X002": ["X001"],          # C degree 1, 3 H -> HFIX 137
        "X003": ["X001"],          # O degree 1, 1 H -> HFIX 147
        "X004": ["X001"],          # N degree 1, 2 H -> HFIX 93
        "C9A": ["X001"],           # PART 1 -> skipped
        "C9B": ["X001"],           # PART 2 -> skipped
    }
    counts = [1, 3, 1, 2, 3, 3]
    lines, expected = hfix_instructions_for_model(model, counts, graph, skip_disordered_parts=True)
    assert set(lines) == {
        "HFIX 43 X001",
        "HFIX 93 X004",
        "HFIX 137 X002",
        "HFIX 147 X003",
    }
    assert expected == {"X001": 1, "X002": 3, "X003": 1, "X004": 2}
    assert "C9A" not in expected and "C9B" not in expected


def test_write_hydrogen_input_inserts_anis_and_auto_adds_h_to_sfac_and_unit(tmp_path: Path) -> None:
    src = tmp_path / "no_h.res"
    src.write_text(
        """
TITL no_h
CELL 0.71073 10 10 10 90 90 90
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT 1
SFAC C N O
UNIT 10 2 4
FVAR 1.00000
X001 1 0.1 0.1 0.1 11.0 0.03
HKLF 4
END
""".strip()
        + "\n",
        encoding="utf-8",
    )
    out_anis = tmp_path / "anis.ins"
    write_hydrogen_input(src, out_anis, insert_anis=True)
    anis_text = out_anis.read_text()
    assert "\nANIS\n" in anis_text
    assert anis_text.index("ANIS") < anis_text.index("FVAR")

    out_hfix = tmp_path / "hfix.ins"
    write_hydrogen_input(
        src,
        out_hfix,
        hfix=["HFIX 137 X001"],
        ensure_h_in_sfac=True,
        predicted_h_total=3,
    )
    hfix_text = out_hfix.read_text()
    assert "SFAC C N O H\n" in hfix_text
    assert "UNIT 10 2 4 6\n" in hfix_text  # 3 predicted H * Z=2 -> 6!
    assert "HFIX 137 X001\n" in hfix_text
    assert "BOND $H\n" in hfix_text

    # When SFAC already contains H, must NOT append a duplicate H!
    src_with_h = tmp_path / "with_h.res"
    src_with_h.write_text(src.read_text().replace("SFAC C N O", "SFAC C N O H").replace("UNIT 10 2 4", "UNIT 10 2 4 12"))
    out_hfix2 = tmp_path / "hfix2.ins"
    write_hydrogen_input(src_with_h, out_hfix2, hfix=["HFIX 137 X001"], ensure_h_in_sfac=True, predicted_h_total=3)
    assert "SFAC C N O H\n" in out_hfix2.read_text()
    assert "SFAC C N O H H" not in out_hfix2.read_text()
    assert "UNIT 10 2 4 12\n" in out_hfix2.read_text()


def test_finishing_policy_validation() -> None:
    p = FinishingPolicy(enabled=True, cycles_per_step=12, apply_anis=True, place_hydrogens=True)
    assert p.to_dict()["cycles_per_step"] == 12
    with pytest.raises(ValueError):
        FinishingPolicy(cycles_per_step=0)


def test_finishing_stage_recovers_from_bad_afix_connectivity_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("gemmi")
    pytest.importorskip("scipy")
    from crystalx_core.app import hydrogen_stage

    base_res = tmp_path / "heavy.res"
    base_res.write_text(
        """
TITL afix_recover
CELL 0.71073 10 10 10 90 90 90
ZERR 2 0.001 0.001 0.001 0.01 0.01 0.01
LATT 1
SFAC C O
UNIT 10 4
WGHT 0.1 0.0
FVAR 1.00000
C1 1 0.10 0.10 0.10 11.0 0.03
C6 1 0.25 0.10 0.10 11.0 0.03
O1 2 0.40 0.10 0.10 11.0 0.03
HKLF 4
END
WGHT 0.05 0.10
""".strip()
        + "\n",
        encoding="utf-8",
    )
    hkl = tmp_path / "case.hkl"
    hkl.write_text("   1   0   0  100.00    2.00\n   0   0   0    0.00    0.00\n", encoding="utf-8")
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    written_jsons: dict[str, dict] = {}
    workspace = SimpleNamespace(
        layout=SimpleNamespace(root=ws_root),
        write_json=lambda rel, payload, **kw: written_jsons.__setitem__(rel, payload),
    )

    class _FakePredictor:
        def predict_hydrogen_counts(self, inp, *, device):
            return {"site_ids": list(inp.site_ids), "counts": [3, 2, 0], "device": device.value}

    calls: list[str] = []

    def _fake_refine_file(*, model_path: Path, hkl_path: Path, directory: Path, **kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        calls.append(directory.name)
        lst = directory / "trial.lst"
        out_res = directory / "model.res"
        if directory.name == "02-hfix":
            lst.write_text(
                "** BAD AFIX  23  CONNECTIVITY OR PART NUMBERS: C6 BONDS TO O1_$3 C8_$3 C13_$3\n"
                "** TERMINATING BECAUSE OF BAD HFIX OR AFIX INSTRUCTIONS **\n",
                encoding="utf-8",
            )
            raise RuntimeError("shelxl terminated on bad afix")
        lst.write_text(
            "Covalent radii and connectivity table for afix_recover\n"
            "C1 - C6\n"
            "C6 - C1 O1\n"
            "O1 - C6\n"
            "Reflections\n"
            "Maximum shift/esd = 0.001\n",
            encoding="utf-8",
        )
        out_res.write_text(base_res.read_text(encoding="utf-8"), encoding="utf-8")
        return SimpleNamespace(
            model_path=out_res,
            raw_res_path=out_res,
            cif_path=None,
            fcf_path=None,
            r1=0.042,
            wr2=0.11,
            goof=1.03,
            n_reflections=500,
            n_parameters=30,
        )

    monkeypatch.setattr(hydrogen_stage, "refine_file", _fake_refine_file)
    _res, summary = hydrogen_stage.run_finishing_stage(
        heavy_model_path=base_res,
        hkl=hkl,
        adapter=object(),
        repository=tmp_path,
        workspace=workspace,
        policy=FinishingPolicy(enabled=True, apply_anis=True, place_hydrogens=True, apply_recommended_weight=True),
        hydro_predictor=_FakePredictor(),
    )
    assert calls == ["01-anis", "02-hfix", "02-hfix-retry", "03-final-weighted"]
    assert summary["hydrogen"]["dropped_incompatible_hfix_atoms"] == ["C6"]
    assert summary["hydrogen"]["fallback_to_anis"] is False
    assert summary["hydrogen"]["hfix_lines"] == ["HFIX 137 C1"]
    assert summary["hydrogen"]["placed_riding_h"] == 3
    assert summary["r1"] == pytest.approx(0.042)

