"""Stage 6-8 unit tests: pure-PyTorch MIT GraPhAI-v1, InitialStrategy.GRAPHAI planning, and native_engine upgrades."""

from __future__ import annotations

from pathlib import Path

import pytest

from crystalx_core.app.graphai_phasing import (
    GRAPHAI_MODELS,
    GraPhAIConfig,
    build_graphai_model,
    build_p1bar_lattice_graph,
)
from crystalx_core.app.solve_routes import InitialRouteConfig, InitialStrategy, plan_initial_route
from crystalx_core.native_engine.model import (
    MAX_REFLECTIONS,
    NativeInputError,
    parse_hkl,
    parse_model,
    write_model,
)


def test_analytic_p1bar_lattice_graph_matches_official_10_v1_topology() -> None:
    nodes, edges = build_p1bar_lattice_graph(10)
    # Exact upstream latt_21_21_11 topology: (21^3 - 1)/2 = 4630 nodes, 31084 directed edges (incl. self loops).
    assert len(nodes) == 4630
    assert len(edges) == 31084
    assert nodes[0] == (-10, -10, 0)
    assert nodes[-1] == (10, 10, 10)
    assert (0, 0, 0) not in set(nodes)
    # Every edge is symmetric (undirected lattice + Friedel hemisphere wrapping).
    edge_set = set(edges)
    assert all((v, u) in edge_set for u, v in edges)


def test_pure_pytorch_graphai_10_v1_state_dict_schema_and_forward() -> None:
    torch = pytest.importorskip("torch")
    spec = GRAPHAI_MODELS["10-v1"]
    model = build_graphai_model(spec)
    sd = model.state_dict()
    assert len(sd) == 157
    assert tuple(sd["net_a.module_0.lin_rel.weight"].shape) == (256, 2)
    assert tuple(sd["net_a.module_0.lin_root.weight"].shape) == (256, 2)
    assert tuple(sd["net_a.module_1.weight"].shape) == (256,)
    assert tuple(sd["conv_layers.8.conv.lin_rel.weight"].shape) == (256, 256)
    assert tuple(sd["net_projection_layer.1.weight"].shape) == (1024, 21 * 21 * 11)
    assert tuple(sd["net_output.3.weight"].shape) == (4630, 1024)

    nodes, edges = build_p1bar_lattice_graph(10)
    n_sub = 40
    x = torch.rand(n_sub, 2)
    pp = torch.zeros(n_sub)
    pos = torch.tensor(nodes[:n_sub], dtype=torch.long)
    src = torch.tensor([u for u, v in edges if u < n_sub and v < n_sub], dtype=torch.long)
    dst = torch.tensor([v for u, v in edges if u < n_sub and v < n_sub], dtype=torch.long)
    fidx = torch.arange(n_sub, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        out = model(x, pp, pos, src, dst, fidx)
    assert tuple(out.shape) == (n_sub,)
    assert torch.isfinite(out).all()


def test_solve_routes_graphai_planning_centrosymmetric_guard(tmp_path: Path) -> None:
    hkl = tmp_path / "case.hkl"
    hkl.write_text("   1   0   0   100.00     2.00   1\n   0   0   0     0.00     0.00   0\n", encoding="utf-8")

    # Centrosymmetric P-1 -> clean plan with 0 external SHELX binary steps!
    ins_centro = tmp_path / "centro.ins"
    ins_centro.write_text(
        "TITL c\nCELL 0.71073 10 10 10 90 90 90\nLATT 1\nSFAC C N O\nUNIT 10 2 4\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    plan_ok = plan_initial_route(
        InitialRouteConfig(strategy=InitialStrategy.GRAPHAI, graphai_model="10-v1"),
        ins_path=ins_centro,
        hkl_path=hkl,
        work_dir=tmp_path / "work_ok",
    )
    assert plan_ok.blockers == ()
    assert plan_ok.steps == ()

    # Non-centrosymmetric P1 -> blocked cleanly!
    ins_acentro = tmp_path / "acentro.ins"
    ins_acentro.write_text(
        "TITL a\nCELL 0.71073 10 10 10 90 90 90\nLATT -1\nSFAC C N O\nUNIT 10 2 4\nHKLF 4\nEND\n",
        encoding="utf-8",
    )
    plan_blk = plan_initial_route(
        InitialRouteConfig(strategy=InitialStrategy.GRAPHAI),
        ins_path=ins_acentro,
        hkl_path=hkl,
        work_dir=tmp_path / "work_blk",
    )
    assert "graphai_requires_centrosymmetric_space_group" in plan_blk.blockers


def test_native_engine_stage8_disp_positive_batch_and_vendor_trailer() -> None:
    assert MAX_REFLECTIONS >= 500000

    def _row(h: int, k: int, l: int, intensity: float, sigma: float, batch: int) -> str:
        return f"{h:4d}{k:4d}{l:4d}{intensity:8.2f}{sigma:8.2f}{batch:4d}\n"

    # Positive batch column + vendor trailer after 0 0 0 terminator now accepted!
    hkl_text = (
        _row(1, 0, 0, 120.50, 3.20, 1)
        + _row(-1, 2, 3, 45.10, 2.10, 2)
        + _row(0, 0, 0, 0.00, 0.00, 0)
        + "TITL vendor footer\n"
        + "HKLF 4\n"
        + "END\n"
        + "_diffrn_source synchrotron\n"
    )
    refls = parse_hkl(hkl_text)
    assert len(refls.rows) == 2
    assert [r.batch for r in refls.rows] == [1, 2]

    # Negative held-out batch still blocks cleanly!
    with pytest.raises(NativeInputError, match="native_batch_or_heldout"):
        parse_hkl(_row(1, 0, 0, 120.50, 3.20, -1) + _row(0, 0, 0, 0.00, 0.00, 0))

    # Reflection row after 0 0 0 still blocks cleanly!
    with pytest.raises(NativeInputError, match="native_hkl_data_after_terminator"):
        parse_hkl(
            _row(1, 0, 0, 120.50, 3.20, 1)
            + _row(0, 0, 0, 0.00, 0.00, 0)
            + _row(2, 0, 0, 50.00, 2.00, 1)
        )

    # DISP parsing with allow_disp=True round-trips cleanly while allow_disp=False stays strict.
    model_text = (
        "TITL disp_test\nCELL 0.71073 10 10 10 90 90 90\nLATT 1\nSFAC C O Zn\n"
        "DISP Zn 0.2219 1.4301 0.0\nUNIT 10 4 2\nFVAR 1.0\n"
        "Zn1 3 0.1 0.2 0.3 11.0 0.02\nHKLF 4\nEND\n"
    )
    with pytest.raises(NativeInputError, match="native_unsupported_instruction"):
        parse_model(model_text, allow_disp=False)
    m = parse_model(model_text, allow_disp=True)
    assert m.dispersion == (("Zn", 0.2219, 1.4301),)
    rt = parse_model(write_model(m, include_disp=True), allow_disp=True)
    assert rt.dispersion == m.dispersion
