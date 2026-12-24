"""Session, project, run, revision, interactive edit, and local PLATON management for CrystalX API."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import threading
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from crystalx_core.app.graphai_phasing import GRAPHAI_MODELS, default_graphai_cache_dir
from crystalx_core.app.hydrogen_stage import FinishingPolicy, run_finishing_stage
from crystalx_core.app.models import RunMode
from crystalx_core.app.reconstruction_backend import (
    ChemicalPriorInput,
    ReconstructionBackendService,
    ReconstructionRequest,
)
from crystalx_core.app.reconstruction_runtime_inference import OFFICIAL_HYDRO_SHA256
from crystalx_core.app.solve_routes import InitialRouteConfig, InitialStrategy
from crystalx_core.app.toolchain import RealToolchain
from crystalx_core.domain.symmetry import (
    ChiralityCompatibility,
    analyse_symmetry,
    proper_subgroup,
)
from crystalx_core.domain.tools import ToolKind
from crystalx_core.io.shelx_reader import read_ins_header, scan_hkl
from crystalx_core.io.shelx_res import read_res
from crystalx_core.io.shelxl_lst import parse_lst_text
from crystalx_core.refinement.cycle import refine_file
from crystalx_core.tools.resolver import ResolverConfig, ToolResolver
from crystalx_core.tools.runner import CancelToken
from crystalx_core.validation.platon import parse_chk_text
from crystalx_core.workflow.blocks.acceptance_judge import evaluate_completion_checklist
from crystalx_core.workflow.refinement_cycle import CyclePolicy
from crystalx_core.workspace.hashing import sha256_file

from crystalx_api import __version__
from crystalx_api.crystallography import (
    build_scene_from_res,
    cell_matrices,
    compute_electron_density_grid,
    extract_alert_atoms,
    mutate_delete_atoms,
    mutate_invert_hand,
    mutate_promote_q_peak,
    mutate_reassign_element,
    mutate_split_disorder,
    mutate_toggle_anis,
)
from crystalx_api.schemas import (
    ChemicalPriorRequest,
    CreateRunRequest,
    EditActionRequest,
)

# Public COD W17 benchmark structures only (NEVER private data!)
PUBLIC_DEMO_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "cod-1565985",
        "cod_id": "1565985",
        "title": "COD 1565985 — Cu(II) Metal-Organic Complex (P-1)",
        "elements": ["C", "H", "Cu", "N", "O"],
        "space_group": "P-1",
        "supports_graphai": True,
        "recommended_strategy": "graphai",
        "description": "Public COD metal-organic structure; solves end-to-end in ~7s via zero-SHELXT GraPhAI-10-v1 (MPS) -> ledger_v1 -> ANIS + HFIX + WGHT.",
    },
    {
        "id": "cod-1560235",
        "cod_id": "1560235",
        "title": "COD 1560235 — Pure Organic Small Molecule (P-1)",
        "elements": ["C", "H", "N", "O"],
        "space_group": "P-1",
        "supports_graphai": True,
        "recommended_strategy": "graphai",
        "description": "Public COD light-atom organic crystal (C/N/O/H); ideal test for zero-SHELXT GraPhAI neural phasing + hydrogen placement.",
    },
    {
        "id": "cod-1565987",
        "cod_id": "1565987",
        "title": "COD 1565987 — Zn(II) Complex with Split-Atom Check (P-1)",
        "elements": ["C", "H", "N", "O", "Zn"],
        "space_group": "P-1",
        "supports_graphai": True,
        "recommended_strategy": "graphai",
        "description": "Public COD Zn complex showcasing BAD AFIX recovery, residual density inspection, and interactive disorder modeling.",
    },
    {
        "id": "cod-2022727",
        "cod_id": "2022727",
        "title": "COD 2022727 — Chiral Cu(II) Complex (P212121 · GWEN Showcase)",
        "elements": ["C", "H", "Cu", "N", "O"],
        "space_group": "P212121",
        "supports_graphai": False,
        "recommended_strategy": "gwen",
        "description": "Public COD non-centrosymmetric Sohncke crystal (GraPhAI-v1 incompatible); solves end-to-end in ~9s via GWEN (2 Cu nuclei → 38 non-H + 24 H, R1 = 2.75%).",
    },
)


@dataclass
class ProjectRecord:
    project_id: str
    label: str
    root: Path
    ins_path: Path
    hkl_path: Path
    res_path: Path | None = None
    fcf_path: Path | None = None


class WorkbenchStore:
    """Thread-safe local project, run, revision, and density-cache store for CrystalX Workbench."""

    def __init__(
        self,
        *,
        repository: Path,
        workbench_root: Path,
    ) -> None:
        self.repository = Path(repository).resolve()
        self.workbench_root = Path(workbench_root).resolve()
        self.projects_root = self.workbench_root / "projects"
        self.runs_root = self.workbench_root / "runs"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self.runs_root.mkdir(parents=True, exist_ok=True)

        self.backend = ReconstructionBackendService(self.repository, self.runs_root)
        self._lock = threading.Lock()
        self._projects: dict[str, ProjectRecord] = {}
        self._density_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._load_existing_projects()

    def _load_existing_projects(self) -> None:
        for meta in sorted(self.projects_root.glob("*/project.json")):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                root = meta.parent
                ins = root / data["ins_filename"]
                hkl = root / data["hkl_filename"]
                if ins.is_file() and hkl.is_file():
                    res = root / data["res_filename"] if data.get("res_filename") else None
                    fcf = root / data["fcf_filename"] if data.get("fcf_filename") else None
                    self._projects[data["project_id"]] = ProjectRecord(
                        project_id=data["project_id"],
                        label=data.get("label", data["project_id"]),
                        root=root,
                        ins_path=ins,
                        hkl_path=hkl,
                        res_path=res if res and res.is_file() else None,
                        fcf_path=fcf if fcf and fcf.is_file() else None,
                    )
            except Exception:
                continue

    def _demo_source_dir(self, cod_id: str) -> Path | None:
        candidates = (
            self.repository / "runs/20261122_execution/W17/solve_inputs" / cod_id,
            self.repository / "examples/public_cod" / cod_id,
        )
        for c in candidates:
            if (c / "case.ins").is_file() and (c / "case.hkl").is_file():
                return c
        return None

    def _toolbox_dir(self) -> Path | None:
        env_tb = os.environ.get("CRYSTALX_TOOLBOX", "").strip()
        if env_tb:
            p = Path(env_tb).expanduser()
            if p.is_dir():
                return p
        toolbox = self.repository / "toolbox"
        return toolbox if toolbox.is_dir() else None

    def capabilities(self) -> dict[str, Any]:
        toolbox = self._toolbox_dir()
        resolver = ToolResolver(ResolverConfig(toolbox_dir=toolbox))
        report = resolver.resolve_all()
        usable = sorted(k.value for k in report.usable_kinds)

        try:
            import torch

            mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        except Exception:
            mps_avail = False

        try:
            import gemmi  # noqa: F401

            gemmi_avail = True
        except Exception:
            gemmi_avail = False

        from crystalx_core.app.assets import resolve_crystalx_checkpoint, resolve_crystalx_source_root

        cx_source = resolve_crystalx_source_root(self.repository)
        cx_weights = resolve_crystalx_checkpoint("heavy", repository=self.repository)
        hydro_weights = resolve_crystalx_checkpoint("hydro", repository=self.repository)
        graphai_weights = (default_graphai_cache_dir() / GRAPHAI_MODELS["10-v1"].filename)

        demos = []
        for entry in PUBLIC_DEMO_CATALOG:
            src = self._demo_source_dir(entry["cod_id"])
            demos.append({**entry, "available": src is not None})

        return {
            "version": __version__,
            "tools_usable": usable,
            "graphai_10_v1_ready": graphai_weights.is_file(),
            "crystalx_weights_ready": bool(cx_source and cx_weights and cx_weights.is_file()),
            "crystalx_hydro_ready": bool(cx_source and hydro_weights and hydro_weights.is_file()),
            "mps_available": mps_avail,
            "gemmi_available": gemmi_avail,
            "demos": demos,
        }

    def diagnose_project(
        self, project: ProjectRecord, prior: ChemicalPriorRequest | None = None
    ) -> dict[str, Any]:
        header = read_ins_header(project.ins_path)
        hkl_info = scan_hkl(project.hkl_path)
        sym = analyse_symmetry(header.latt, header.symm)
        cell_dto = None
        if header.cell is not None:
            m, _, vol, _ = cell_matrices(
                header.cell.a,
                header.cell.b,
                header.cell.c,
                header.cell.alpha,
                header.cell.beta,
                header.cell.gamma,
            )
            cell_dto = {
                "a": round(header.cell.a, 4),
                "b": round(header.cell.b, 4),
                "c": round(header.cell.c, 4),
                "alpha": round(header.cell.alpha, 3),
                "beta": round(header.cell.beta, 3),
                "gamma": round(header.cell.gamma, 3),
                "volume": round(vol, 2),
                "frac_to_cart": [[round(float(v), 6) for v in row] for row in m.tolist()],
            }

        enantiopure = bool(prior.enantiopure) if prior and prior.enantiopure is not None else False
        is_sohncke = sym.compatibility is ChiralityCompatibility.SOHNCKE
        blocked_chiral = bool(enantiopure and sym.compatibility is ChiralityCompatibility.CONTAINS_IMPROPER)
        sub = (
            proper_subgroup(header.latt, header.symm)
            if sym.compatibility is ChiralityCompatibility.CONTAINS_IMPROPER
            else None
        )
        chirality_dto = {
            "compatibility": sym.compatibility.value,
            "is_centrosymmetric": sym.is_centrosymmetric,
            "is_sohncke": is_sohncke,
            "blocked_under_enantiopure": blocked_chiral,
            "warning": (
                "Enantiopure sample declared in an improper/centrosymmetric space group; "
                f"recommended chiral Sohncke subgroup: {sub.subgroup_hm_name} (LATT {sub.subgroup_latt})."
                if blocked_chiral and sub is not None
                else (
                    "Enantiopure sample declared in an improper space group."
                    if blocked_chiral
                    else None
                )
            ),
            "proper_subgroup_hm": sub.subgroup_hm_name if sub is not None else None,
            "proper_subgroup_latt": sub.subgroup_latt if sub is not None else None,
            "proper_subgroup_symm": list(sub.subgroup_symm) if sub is not None else [],
            "candidate_twin_laws": list(sub.candidate_twin_laws) if sub is not None else [],
        }

        from crystalx_core.app.gwen_phasing import assess_gwen_suitability

        gwen_suit = assess_gwen_suitability(
            header.sfac,
            header.unit,
            latt=header.latt,
            symm=header.symm,
            cell_volume_a3=(cell_dto["volume"] if cell_dto else None),
        )
        recommended: list[str] = []
        warnings: list[str] = []
        if gwen_suit["suitable"] and header.hklf_format == 4:
            recommended.append("gwen")
        if sym.is_centrosymmetric and header.hklf_format == 4 and (default_graphai_cache_dir() / GRAPHAI_MODELS["10-v1"].filename).is_file():
            recommended.append("graphai")
        recommended.extend(["shelxt", "shelxs", "shelxd"])
        if not sym.is_centrosymmetric:
            if gwen_suit["suitable"] and header.hklf_format == 4:
                warnings.append("Non-centrosymmetric space group: GraPhAI-v1 is centrosymmetric-only; GWEN (heavy-atom nuclei expansion), SHELXT, or SHELXS are supported.")
            else:
                warnings.append("Non-centrosymmetric space group: GraPhAI-v1 is centrosymmetric-only; use SHELXT or SHELXS.")
            if hkl_info.n_friedel_pairs == 0:
                warnings.append("HKL appears merged (0 Friedel pairs): absolute-structure Flack/Hooft parameters will be unavailable.")

        return {
            "project_id": project.project_id,
            "label": project.label,
            "ins_filename": project.ins_path.name,
            "hkl_filename": project.hkl_path.name,
            "has_initial_res": project.res_path is not None,
            "cell": cell_dto,
            "latt": header.latt,
            "symm": list(header.symm),
            "sfac": list(header.sfac),
            "unit": list(header.unit),
            "hklf_format": header.hklf_format,
            "n_reflections": hkl_info.n_reflections,
            "n_friedel_pairs": hkl_info.n_friedel_pairs,
            "has_unmerged_friedel": hkl_info.n_friedel_pairs > 0,
            "chirality": chirality_dto,
            "gwen_suitable": bool(gwen_suit["suitable"]),
            "gwen_heavy_share": float(gwen_suit["heavy_share_all"]),
            "gwen_heavy_elements": list(gwen_suit["heavy_elements"]),
            "gwen_reason": str(gwen_suit["reason"]),
            "recommended_strategies": recommended,
            "warnings": warnings,
        }

    def create_project_from_bytes(
        self,
        *,
        label: str,
        ins_name: str,
        ins_bytes: bytes,
        hkl_name: str,
        hkl_bytes: bytes,
        res_name: str | None = None,
        res_bytes: bytes | None = None,
        fcf_name: str | None = None,
        fcf_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        pid = f"proj-{uuid.uuid4().hex[:10]}"
        root = self.projects_root / pid
        root.mkdir(parents=True, exist_ok=False)
        safe_ins = re.sub(r"[^A-Za-z0-9._-]", "_", Path(ins_name).name or "case.ins")
        if not safe_ins.lower().endswith(".ins"):
            safe_ins += ".ins"
        safe_hkl = Path(safe_ins).with_suffix(".hkl").name
        ins_path = root / safe_ins
        hkl_path = root / safe_hkl
        ins_path.write_bytes(ins_bytes)
        hkl_path.write_bytes(hkl_bytes)
        res_path: Path | None = None
        fcf_path: Path | None = None
        if res_bytes:
            res_path = root / (re.sub(r"[^A-Za-z0-9._-]", "_", Path(res_name or "model.res").name))
            res_path.write_bytes(res_bytes)
        if fcf_bytes:
            fcf_path = root / (re.sub(r"[^A-Za-z0-9._-]", "_", Path(fcf_name or "model.fcf").name))
            fcf_path.write_bytes(fcf_bytes)

        rec = ProjectRecord(
            project_id=pid,
            label=label.strip() or Path(safe_ins).stem,
            root=root,
            ins_path=ins_path,
            hkl_path=hkl_path,
            res_path=res_path,
            fcf_path=fcf_path,
        )
        (root / "project.json").write_text(
            json.dumps(
                {
                    "project_id": pid,
                    "label": rec.label,
                    "ins_filename": ins_path.name,
                    "hkl_filename": hkl_path.name,
                    "res_filename": res_path.name if res_path else None,
                    "fcf_filename": fcf_path.name if fcf_path else None,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        with self._lock:
            self._projects[pid] = rec
        return self.diagnose_project(rec)

    def create_project_from_demo(self, demo_id: str) -> dict[str, Any]:
        entry = next((d for d in PUBLIC_DEMO_CATALOG if d["id"] == demo_id), None)
        if entry is None:
            raise KeyError(f"Unknown public demo: {demo_id}")
        src = self._demo_source_dir(entry["cod_id"])
        if src is None:
            raise FileNotFoundError(f"Public demo dataset files not found locally for {demo_id}")
        return self.create_project_from_bytes(
            label=entry["title"],
            ins_name=f"cod_{entry['cod_id']}.ins",
            ins_bytes=(src / "case.ins").read_bytes(),
            hkl_name=f"cod_{entry['cod_id']}.hkl",
            hkl_bytes=(src / "case.hkl").read_bytes(),
        )

    def get_project(self, project_id: str) -> ProjectRecord:
        with self._lock:
            rec = self._projects.get(project_id)
        if rec is None:
            raise KeyError(f"Unknown project_id: {project_id}")
        return rec

    def apply_subgroup_to_project(self, project_id: str) -> dict[str, Any]:
        """Rewrite a project's .ins LATT/SYMM to its proper chiral Sohncke subgroup."""
        rec = self.get_project(project_id)
        header = read_ins_header(rec.ins_path)
        sub = proper_subgroup(header.latt, header.symm)
        if sub is None:
            raise ValueError("No proper chiral Sohncke subgroup applicable for this space group")
        raw = rec.ins_path.read_text(encoding="utf-8", errors="replace").splitlines()
        out_lines: list[str] = []
        latt_written = False
        for ln in raw:
            tok = ln.strip().split()[0].upper() if ln.strip() else ""
            if tok == "LATT":
                out_lines.append(f"LATT {sub.subgroup_latt}")
                for s in sub.subgroup_symm:
                    out_lines.append(f"SYMM {s}")
                latt_written = True
                continue
            if tok == "SYMM":
                continue
            out_lines.append(ln)
        if not latt_written:
            out_lines.insert(2, f"LATT {sub.subgroup_latt}")
            for i, s in enumerate(sub.subgroup_symm):
                out_lines.insert(3 + i, f"SYMM {s}")
        rec.ins_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return self.diagnose_project(rec, ChemicalPriorRequest(enantiopure=True))

    def apply_composition_to_project(
        self, project_id: str, prior: ChemicalPriorRequest
    ) -> dict[str, Any]:
        """Rewrite a project's working .ins SFAC/UNIT from Chemical Prior declared elements."""
        from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
        from crystalx_core.domain.symmetry import expand_space_group

        rec = self.get_project(project_id)
        header = read_ins_header(rec.ins_path)

        # Normalize & validate declared elements (preserving user order, deduplicating)
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_el in prior.declared_elements:
            for tok in re.split(r"[\s,;]+", str(raw_el).strip()):
                if not tok:
                    continue
                sym = tok.strip().capitalize()
                if sym not in ATOMIC_NUMBERS:
                    raise ValueError(f"Unknown chemical element symbol: {tok!r}")
                if sym not in seen:
                    seen.add(sym)
                    cleaned.append(sym)
        if not cleaned:
            raise ValueError("Provide at least one valid chemical element symbol (e.g. C H N O Ag)")

        # Map existing SFAC -> UNIT counts so preserved elements keep their existing estimates
        old_counts: dict[str, float] = {}
        if len(header.sfac) == len(header.unit):
            for el, cnt in zip(header.sfac, header.unit):
                old_counts[el.strip().capitalize()] = float(cnt)

        vol = 1500.0
        if header.cell is not None:
            _, _, vol, _ = cell_matrices(
                header.cell.a,
                header.cell.b,
                header.cell.c,
                header.cell.alpha,
                header.cell.beta,
                header.cell.gamma,
            )
        sg_order = max(
            1,
            len(expand_space_group(header.latt, list(header.symm), include_centring=True))
            if header.latt is not None
            else 1,
        )

        new_units: list[int] = []
        for sym in cleaned:
            if sym in old_counts and old_counts[sym] > 0:
                new_units.append(max(1, int(round(old_counts[sym]))))
                continue
            z = ATOMIC_NUMBERS[sym]
            if z >= 20:
                # Heavy metal / heavy scatterer (e.g. Ag, Zn, I, Au): conservative volume-based Z*N estimate
                est = max(sg_order, int(round(vol / 1800.0)))
            elif z >= 15:
                # Medium-heavy non-metal (P, S, Cl): counter-ion / ligand hetero-atom estimate
                est = max(sg_order * 2, int(round(vol / 900.0)))
            elif sym == "H":
                est = max(sg_order * 8, int(round(vol / 45.0)))
            else:
                # Light organic / halogen (C, N, O, F, B)
                est = max(sg_order * 4, int(round(vol / 180.0)))
            new_units.append(max(1, est))

        raw = rec.ins_path.read_text(encoding="utf-8", errors="replace").splitlines()
        out_lines: list[str] = []
        sfac_written = False
        for ln in raw:
            tok = ln.strip().split()[0].upper() if ln.strip() else ""
            if tok == "SFAC":
                if not sfac_written:
                    out_lines.append("SFAC " + " ".join(cleaned))
                    out_lines.append("UNIT " + " ".join(str(u) for u in new_units))
                    sfac_written = True
                continue
            if tok == "UNIT":
                continue
            out_lines.append(ln)
        if not sfac_written:
            insert_idx = min(len(out_lines), 4)
            out_lines.insert(insert_idx, "SFAC " + " ".join(cleaned))
            out_lines.insert(insert_idx + 1, "UNIT " + " ".join(str(u) for u in new_units))
        rec.ins_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return self.diagnose_project(rec, prior)

    def start_run(self, req_dto: CreateRunRequest) -> dict[str, Any]:
        project = self.get_project(req_dto.project_id)
        if req_dto.strategy == "graphai":
            route = InitialRouteConfig(
                strategy=InitialStrategy.GRAPHAI,
                graphai_model=req_dto.graphai_model,
                graphai_cycles=req_dto.graphai_cycles,
                graphai_random_starts=req_dto.graphai_random_starts,
                graphai_device="auto",
                timeout_s=req_dto.phasing_timeout_s,
            )
        elif req_dto.strategy == "gwen":
            route = InitialRouteConfig(
                strategy=InitialStrategy.GWEN,
                gwen_max_shells=req_dto.gwen_max_shells,
                gwen_nuclei_finder=req_dto.gwen_nuclei_finder,
                gwen_max_new_peaks_per_shell=req_dto.gwen_max_new_peaks_per_shell,
                timeout_s=req_dto.phasing_timeout_s,
            )
        elif req_dto.strategy == "shelxt":
            route = InitialRouteConfig(
                strategy=InitialStrategy.SHELXT,
                timeout_s=req_dto.phasing_timeout_s,
            )
        elif req_dto.strategy == "shelxs":
            route = InitialRouteConfig(
                strategy=InitialStrategy.SMALL_MOLECULE,
                small_solver="shelxs",
                small_method=req_dto.small_method,
                timeout_s=req_dto.phasing_timeout_s,
            )
        else:
            n_find = max(2, int(req_dto.find_sites))
            route = InitialRouteConfig(
                strategy=InitialStrategy.SMALL_MOLECULE,
                small_solver="shelxd",
                small_method=req_dto.small_method,
                find_sites=n_find,
                plop=(n_find, min(400, n_find * 2)),
                timeout_s=req_dto.phasing_timeout_s,
            )

        prior = ChemicalPriorInput(
            elements=tuple(req_dto.prior.declared_elements),
            enantiopure=req_dto.prior.enantiopure,
            amino_acid_hand=(req_dto.prior.amino_acid_hand or None),
        )
        cycle = CyclePolicy(
            growth_engine=req_dto.growth_engine,
            max_rounds=req_dto.max_rounds,
            cross_validate_growth=req_dto.cross_validate_growth,
            finishing_stage=req_dto.finishing_stage,
            finishing_place_hydrogens=req_dto.finishing_place_hydrogens,
            finishing_run_platon=req_dto.finishing_run_platon,
            neighbor_cap_policy="lock_dense_sites",
            auto_scale_plan_peaks=True,
        )
        safe_label = re.sub(r"[^A-Za-z0-9._-]", "-", req_dto.label.strip() or project.label)[:48]
        req = ReconstructionRequest(
            ins_path=project.ins_path,
            hkl_path=project.hkl_path,
            route=route,
            cycle=cycle,
            prior=prior,
            metal_only=req_dto.metal_only,
            anchor_elements=tuple(req_dto.prior.anchor_elements),
            mode=RunMode.REAL,
            strict_native=False,
            device=req_dto.device,
            label=safe_label,
        )
        handle = self.backend.submit(req)
        return self.get_run_snapshot(handle.run_id)

    def _live_activity(self, run_root: Path, st: dict[str, Any], req: dict[str, Any]) -> tuple[str, float, str, list[str]]:
        """Detect active sub-stage, elapsed seconds, and tail of the active engine stdout/listing log."""
        import time as _time

        phase = str(st.get("phase") or "queued")
        strat = str((req.get("route") or {}).get("strategy") or "phasing").upper()
        started_ts = (run_root / "request.json").stat().st_mtime if (run_root / "request.json").is_file() else _time.time()
        if phase in {"completed", "failed", "blocked", "cancelled"}:
            end_ts = (run_root / "state.json").stat().st_mtime
            elapsed_s = max(0.0, round(end_ts - started_ts, 1))
        else:
            elapsed_s = max(0.0, round(_time.time() - started_ts, 1))

        # Locate most recently updated live log file across initial/, cycles/, finishing-stage/
        log_candidates: list[Path] = []
        for pat in (
            "initial/*.stdout.log",
            "initial/*.stderr.log",
            "initial/*.lxt",
            "initial/*.lst",
            "initial/gwen/**/trial.lst",
            "initial/gwen/**/*.lst",
            "cycles/**/trial.lst",
            "cycles/**/*.stdout.log",
            "finishing-stage/**/trial.lst",
        ):
            for p in run_root.glob(pat):
                if p.is_file() and p.stat().st_size > 0:
                    log_candidates.append(p)
        log_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        log_source = ""
        log_tail: list[str] = []
        if log_candidates:
            newest = log_candidates[0]
            log_source = str(newest.relative_to(run_root))
            try:
                raw_lines = newest.read_text(encoding="utf-8", errors="replace").splitlines()
                non_empty = [ln.rstrip() for ln in raw_lines if ln.strip()]
                log_tail = non_empty[-22:]
            except Exception:
                log_tail = []

        if phase == "queued":
            stage_label = "Queued (waiting for worker)"
        elif phase != "running":
            stage_label = f"{phase.capitalize()} ({st.get('stop_code') or 'done'})"
        elif (run_root / "finishing-stage").is_dir():
            stage_label = "Stage 4/4 · Publication Finishing (ANIS / HFIX / WGHT)"
        elif (run_root / "cycles/baseline").is_dir():
            rnd = int(st.get("round") or 0)
            stage_label = f"Stage 3/4 · CrystalX + SHELXL Shell Expansion (Round {rnd})" if rnd > 0 else "Stage 2/4 · Baseline SHELXL Refinement"
        elif (run_root / "initial").is_dir():
            if strat == "GWEN":
                gwen_shells = sorted((run_root / "initial/gwen").glob("shell-*")) if (run_root / "initial/gwen").is_dir() else []
                if gwen_shells:
                    latest_sh = gwen_shells[-1].name.replace("-", " ").title()
                    stage_label = f"Stage 1/4 · GWEN Heavy-Atom Expansion ({latest_sh})"
                else:
                    stage_label = "Stage 1/4 · GWEN Patterson Heavy-Atom Localization"
            elif strat == "SMALL_MOLECULE":
                solver = str((req.get("route") or {}).get("small_solver") or "shelxs").upper()
                method = str((req.get("route") or {}).get("small_method") or "direct")
                stage_label = f"Stage 1/4 · Initial Phasing ({solver} {method})"
            else:
                stage_label = f"Stage 1/4 · Initial Phasing ({strat})"
        else:
            stage_label = f"Stage 1/4 · Initializing {strat}"

        return stage_label, elapsed_s, log_source, log_tail

    def list_runs(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for d in sorted(self.runs_root.iterdir(), reverse=True):
            if not d.is_dir() or d.is_symlink():
                continue
            st_file = d / "state.json"
            if not st_file.is_file():
                continue
            try:
                st = json.loads(st_file.read_text(encoding="utf-8"))
                req = json.loads((d / "request.json").read_text(encoding="utf-8")) if (d / "request.json").is_file() else {}
                fin = json.loads((d / "finishing-stage/result.json").read_text(encoding="utf-8")) if (d / "finishing-stage/result.json").is_file() else {}
                history = st.get("history") or []
                retained = [h for h in history if h.get("decision") == "RETAIN_UNVALIDATED"]
                last_r1 = fin.get("r1") or (retained[-1].get("r1") if retained else None)
                rows.append(
                    {
                        "run_id": st.get("run_id"),
                        "label": req.get("label", d.name),
                        "strategy": (req.get("route") or {}).get("strategy"),
                        "phase": st.get("phase"),
                        "stop_code": st.get("stop_code"),
                        "round": st.get("round", 0),
                        "r1": last_r1,
                        "wr2": fin.get("wr2"),
                        "goof": fin.get("goof"),
                        "ready_for_checkcif": (fin.get("completion_checklist") or {}).get("ready_for_checkcif"),
                    }
                )
            except Exception:
                continue
        return rows

    def get_run_snapshot(self, run_id: str) -> dict[str, Any]:
        run_root = self.backend.run_root(run_id)
        st = json.loads((run_root / "state.json").read_text(encoding="utf-8"))
        req = json.loads((run_root / "request.json").read_text(encoding="utf-8")) if (run_root / "request.json").is_file() else {}
        init = json.loads((run_root / "initial-result.json").read_text(encoding="utf-8")) if (run_root / "initial-result.json").is_file() else {}
        fin = json.loads((run_root / "finishing-stage/result.json").read_text(encoding="utf-8")) if (run_root / "finishing-stage/result.json").is_file() else {}
        baseline = json.loads((run_root / "cycles/baseline/result.json").read_text(encoding="utf-8")) if (run_root / "cycles/baseline/result.json").is_file() else {}
        gwen_sum_p = run_root / "initial/gwen/gwen-summary.json"
        gwen_void_p = run_root / "initial/gwen/gwen-void-report.json"
        gwen_summary = json.loads(gwen_sum_p.read_text(encoding="utf-8")) if gwen_sum_p.is_file() else None
        gwen_void_report = json.loads(gwen_void_p.read_text(encoding="utf-8")) if gwen_void_p.is_file() else None
        events: list[dict[str, Any]] = []
        ev_file = run_root / "events.ndjson"
        if ev_file.is_file():
            for line in ev_file.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]:
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
        revisions = self._discover_revisions(run_root)
        live_stage, elapsed_s, log_source, log_tail = self._live_activity(run_root, st, req)
        return {
            "run_id": run_id,
            "label": req.get("label", run_id),
            "strategy": (req.get("route") or {}).get("strategy"),
            "phase": st.get("phase"),
            "live_stage": live_stage,
            "elapsed_s": elapsed_s,
            "live_log_source": log_source,
            "live_log_tail": log_tail,
            "stop_code": st.get("stop_code"),
            "stop_detail": st.get("stop_detail"),
            "round": st.get("round", 0),
            "inference_calls": st.get("inference_calls", 0),
            "tool_calls": st.get("tool_calls", 0),
            "device_used": st.get("device_used"),
            "engine_used": st.get("engine_used"),
            "baseline": baseline or None,
            "history": st.get("history") or [],
            "initial_evidence": (init.get("evidence") or None),
            "gwen_summary": gwen_summary,
            "gwen_void_report": gwen_void_report,
            "finishing": fin or None,
            "revisions": [r["summary"] for r in revisions],
            "events": events,
            "scientifically_validated": False,
        }

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        self.backend.cancel(run_id)
        return self.get_run_snapshot(run_id)

    def _discover_revisions(self, run_root: Path) -> list[dict[str, Any]]:
        """Collect all immutable model snapshots for a run in chronological order."""
        revs: list[dict[str, Any]] = []

        def _add(rev_id: str, label: str, kind: Literal["initial", "cycle", "finishing", "manual"], res_p: Path, fcf_p: Path | None = None, cif_p: Path | None = None, lst_p: Path | None = None, meta: dict[str, Any] | None = None):
            if not res_p.is_file() or res_p.stat().st_size < 40:
                return
            r1 = (meta or {}).get("r1")
            wr2 = (meta or {}).get("wr2")
            goof = (meta or {}).get("goof")
            n_non_h = None
            n_h = None
            try:
                m = read_res(res_p)
                if r1 is None and m.r_factors:
                    r1 = m.r_factors.r1_observed
                if wr2 is None and m.r_factors:
                    wr2 = m.r_factors.wr2
                if goof is None and m.r_factors:
                    goof = m.r_factors.goof
                n_non_h = sum(1 for a in m.atoms if m.element_of(a) != "H")
                n_h = sum(1 for a in m.atoms if m.element_of(a) == "H")
            except Exception:
                return
            revs.append(
                {
                    "res_path": res_p,
                    "fcf_path": fcf_p if fcf_p and fcf_p.is_file() else None,
                    "cif_path": cif_p if cif_p and cif_p.is_file() else None,
                    "lst_path": lst_p if lst_p and lst_p.is_file() else None,
                    "meta": meta or {},
                    "summary": {
                        "id": rev_id,
                        "label": label,
                        "kind": kind,
                        "r1": r1,
                        "wr2": wr2,
                        "goof": goof,
                        "n_non_h": n_non_h,
                        "n_h": n_h,
                    },
                }
            )

        # Live GWEN shell revisions (Shell 0 heavy nuclei -> Shell 1..K bonded expansion)
        gwen_dir = run_root / "initial/gwen"
        if gwen_dir.is_dir():
            for sh_dir in sorted(gwen_dir.glob("shell-*")):
                if not sh_dir.is_dir():
                    continue
                cand_res = None
                for rel in (
                    "shelxl_pruned/model.res",
                    "shelxl_pruned/pruned.res",
                    "shelxl_anis/model.res",
                    "shelxl_anis/model_anis.res",
                    "shelxl_locked_iso/model.res",
                    "shelxl/model.res",
                    "shelxl/trial.res",
                ):
                    p = sh_dir / rel
                    if p.is_file():
                        cand_res = p
                        break
                if cand_res is not None:
                    pretty = "GWEN · Shell 0 (Nuclei)" if sh_dir.name.startswith("shell-00") else f"GWEN · {sh_dir.name.replace('-', ' ').title()}"
                    _add(
                        f"gwen-{sh_dir.name}",
                        pretty,
                        "initial",
                        cand_res,
                        cand_res.with_suffix(".fcf"),
                        cand_res.with_suffix(".cif"),
                        cand_res.with_suffix(".lst"),
                    )

        seed_res = run_root / "seed.res"
        if seed_res.is_file():
            _add("initial", "Initial Phasing", "initial", seed_res)

        base_res = run_root / "cycles/baseline/shelxl/model.res"
        base_meta = json.loads((run_root / "cycles/baseline/result.json").read_text()) if (run_root / "cycles/baseline/result.json").is_file() else {}
        if base_res.is_file():
            _add(
                "baseline",
                "Baseline L.S.",
                "cycle",
                base_res,
                base_res.parent / "trial.fcf",
                base_res.parent / "trial.cif",
                base_res.parent / "trial.lst",
                base_meta,
            )

        # Cycle round models (annotate rejected/rolled-back rounds so the Workbench
        # never silently displays a rejected R1-regression trial as the latest model).
        for cand_dir in sorted((run_root / "cycles").glob("round-*")):
            if not cand_dir.is_dir():
                continue
            dec_path = cand_dir / "decision.json"
            dec_meta = {}
            is_rejected = False
            if dec_path.is_file():
                try:
                    dec_meta = json.loads(dec_path.read_text())
                    dec_label = str(dec_meta.get("decision") or "").upper()
                    is_rejected = dec_label.startswith("REJECT")
                except Exception:
                    dec_meta = {}
            for res_p in sorted(cand_dir.rglob("model.res")):
                rid = f"{cand_dir.name}"
                if any(r["summary"]["id"] == rid for r in revs):
                    continue
                if is_rejected:
                    # Do not expose rejected rollback trials as active timeline models
                    # that override the best accepted round.
                    continue
                _add(
                    rid,
                    cand_dir.name.replace("-", " ").title(),
                    "cycle",
                    res_p,
                    res_p.parent / "trial.fcf",
                    res_p.parent / "trial.cif",
                    res_p.parent / "trial.lst",
                    dec_meta,
                )

        # Finishing stage steps
        fin_dir = run_root / "finishing-stage"
        fin_meta = json.loads((fin_dir / "result.json").read_text()) if (fin_dir / "result.json").is_file() else {}
        for sub_name, pretty in (
            ("01-anis", "Finishing · ANIS"),
            ("02-hfix", "Finishing · HFIX"),
            ("02-hfix-retry", "Finishing · HFIX (Recovered)"),
            ("03-final-weighted", "Finishing · Final WGHT"),
        ):
            rp = fin_dir / sub_name / "model.res"
            if rp.is_file():
                _add(
                    f"fin-{sub_name}",
                    pretty,
                    "finishing",
                    rp,
                    rp.parent / "trial.fcf",
                    rp.parent / "trial.cif",
                    rp.parent / "trial.lst",
                    fin_meta if sub_name == "03-final-weighted" else {},
                )

        # Manual workbench edits
        edits_dir = run_root / "workbench-edits"
        if edits_dir.is_dir():
            for ed in sorted(edits_dir.iterdir()):
                if not ed.is_dir():
                    continue
                em = json.loads((ed / "edit.json").read_text()) if (ed / "edit.json").is_file() else {}
                rp = ed / "model.res"
                if rp.is_file():
                    _add(
                        ed.name,
                        em.get("label", ed.name),
                        "manual",
                        rp,
                        ed / "trial.fcf",
                        ed / "trial.cif",
                        ed / "trial.lst",
                        em,
                    )
        return revs

    def _resolve_revision(self, run_root: Path, revision_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        revs = self._discover_revisions(run_root)
        if not revs:
            raise FileNotFoundError("No model revision available yet for this run")
        if revision_id in ("", "latest"):
            return revs[-1], revs
        match = next((r for r in revs if r["summary"]["id"] == revision_id), None)
        if match is None:
            raise KeyError(f"Revision not found: {revision_id}")
        return match, revs

    def _run_hkl_path(self, run_root: Path) -> Path | None:
        # Prefer paired initial matching reflections if present, else staged measured reflections
        inputs_dir = run_root / "inputs"
        if inputs_dir.is_dir():
            for p in sorted(inputs_dir.glob("initial_matching_reflections__*.hkl")):
                return p
            for p in sorted(inputs_dir.glob("*.hkl")):
                return p
        req_file = run_root / "request.json"
        if req_file.is_file():
            req = json.loads(req_file.read_text(encoding="utf-8"))
            hp = Path(req.get("hkl_path", ""))
            if hp.is_file():
                return hp
        return None

    def _load_site_confidences(self, run_root: Path, rev: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Load per-site CrystalX softmax probabilities from the matching or most recent inference.json."""
        from crystalx_core.domain.chemistry import ATOMIC_NUMBERS

        z_to_sym = {z: sym for sym, z in ATOMIC_NUMBERS.items()}
        candidates: list[Path] = []
        # 1. Exact revision folder inference.json (e.g. cycles/round-002/inference.json or workbench-edits/manual-01/inference.json)
        res_dir = rev["res_path"].parent
        for check in (res_dir / "inference.json", res_dir.parent / "inference.json"):
            if check.is_file():
                candidates.append(check)
        # 2. Fallback to latest inference.json across cycles/ and workbench-edits/
        if not candidates:
            all_infs = [
                p
                for p in list(run_root.glob("workbench-edits/*/inference.json"))
                + list(run_root.glob("cycles/round-*/inference.json"))
                if p.is_file()
            ]
            all_infs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            candidates.extend(all_infs[:1])

        if not candidates:
            return {}
        try:
            raw = json.loads(candidates[0].read_text(encoding="utf-8"))
            preds = (raw.get("result") or {}).get("predictions") or []
            out: dict[str, dict[str, Any]] = {}
            for row in preds:
                sid = str(row.get("site_id") or "")
                topk = row.get("topk") or []
                if not sid or not topk:
                    continue
                top_list = []
                for item in topk[:4]:
                    z = int(item.get("atomic_number", 0))
                    prob = float(item.get("probability", 0.0))
                    sym = z_to_sym.get(z)
                    if sym:
                        top_list.append({"element": sym, "probability": round(prob, 4)})
                if top_list:
                    out[sid] = {
                        "confidence": top_list[0]["probability"],
                        "top_predictions": top_list,
                    }
            return out
        except Exception:
            return {}

    def get_scene(
        self,
        run_id: str,
        *,
        revision_id: str = "latest",
        mode: Literal["asymmetric", "molecule", "packing"] = "molecule",
    ) -> dict[str, Any]:
        run_root = self.backend.run_root(run_id)
        rev, revs = self._resolve_revision(run_root, revision_id)
        fin_json = run_root / "finishing-stage/result.json"
        fin = json.loads(fin_json.read_text()) if fin_json.is_file() else {}
        checklist = rev["meta"].get("completion_checklist") or fin.get("completion_checklist")
        if checklist is None:
            try:
                model = read_res(rev["res_path"])
                lst_obj = (
                    parse_lst_text(rev["lst_path"].read_text(errors="replace"), source=rev["lst_path"])
                    if rev["lst_path"] is not None
                    else None
                )
                chk = evaluate_completion_checklist(
                    model,
                    r1=rev["summary"]["r1"],
                    wr2=rev["summary"]["wr2"],
                    goof=rev["summary"]["goof"],
                    max_shift_su=lst_obj.max_shift_su if lst_obj else None,
                )
                checklist = chk.to_dict() if hasattr(chk, "to_dict") else None
            except Exception:
                checklist = None

        hkl_p = self._run_hkl_path(run_root)
        has_density = bool((rev["fcf_path"] is not None) or (hkl_p is not None))
        extra_metrics = {}
        if fin.get("absolute_structure"):
            ab = fin["absolute_structure"]
            extra_metrics["flack_x"] = ab.get("flack_x")
            extra_metrics["flack_su"] = ab.get("flack_su")
            extra_metrics["hooft_y"] = ab.get("hooft_y")
            extra_metrics["hooft_su"] = ab.get("hooft_su")
            extra_metrics["absolute_structure_status"] = ab.get("status")
        if rev["meta"].get("max_shift_su") is not None:
            extra_metrics["max_shift_su"] = rev["meta"]["max_shift_su"]
        elif fin.get("max_shift_su") is not None:
            extra_metrics["max_shift_su"] = fin["max_shift_su"]

        site_confidences = self._load_site_confidences(run_root, rev)

        return build_scene_from_res(
            rev["res_path"],
            run_id=run_id,
            revision_id=rev["summary"]["id"],
            mode=mode,
            metrics=extra_metrics,
            checklist=checklist,
            revisions=[r["summary"] for r in revs],
            site_confidences=site_confidences,
            has_density_source=has_density,
        )

    def get_density_grid(
        self,
        run_id: str,
        *,
        revision_id: str = "latest",
        map_type: Literal["fofc", "2fofc"] = "fofc",
    ) -> dict[str, Any]:
        run_root = self.backend.run_root(run_id)
        rev, _ = self._resolve_revision(run_root, revision_id)
        hkl_p = self._run_hkl_path(run_root)
        res_sha = sha256_file(rev["res_path"])
        refl_sha = sha256_file(rev["fcf_path"]) if rev["fcf_path"] else (sha256_file(hkl_p) if hkl_p else "none")
        cache_key = (res_sha, refl_sha, map_type)
        with self._lock:
            cached = self._density_cache.get(cache_key)
        if cached is not None:
            return {"run_id": run_id, "revision_id": rev["summary"]["id"], **cached}
        grid = compute_electron_density_grid(
            rev["res_path"],
            fcf_path=rev["fcf_path"],
            hkl_path=hkl_p,
            map_type=map_type,
        )
        with self._lock:
            if len(self._density_cache) > 16:
                self._density_cache.clear()
            self._density_cache[cache_key] = grid
        return {"run_id": run_id, "revision_id": rev["summary"]["id"], **grid}

    def _shelxl_toolchain(self) -> RealToolchain:
        return RealToolchain(
            toolbox_dir=self._toolbox_dir(),
            allow_translation=True,
        )

    def apply_edit(self, run_id: str, req: EditActionRequest) -> dict[str, Any]:
        """Apply an interactive crystallographer edit, refine with real SHELXL, and return the new 3D scene."""
        run_root = self.backend.run_root(run_id)
        rev, _ = self._resolve_revision(run_root, req.base_revision)
        hkl_p = self._run_hkl_path(run_root)
        if hkl_p is None:
            raise ValueError("Reflection HKL file missing for this run")

        edits_dir = run_root / "workbench-edits"
        edits_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(edits_dir.glob("manual-*"))
        next_num = len(existing) + 1
        rev_id = f"manual-{next_num:02d}"
        edit_dir = edits_dir / rev_id
        edit_dir.mkdir(parents=True, exist_ok=False)

        tc = self._shelxl_toolchain()
        shelxl_adapter = tc.adapter(ToolKind.SHELXL)
        cancel = CancelToken()

        if req.action == "finishing":
            ws_stub = type(
                "_WS",
                (),
                {
                    "layout": type("_L", (), {"root": edit_dir})(),
                    "write_json": lambda _s, rel, payload, **kw: (
                        (edit_dir / rel).parent.mkdir(parents=True, exist_ok=True),
                        (edit_dir / rel).write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"),
                    ),
                },
            )()
            fin_res, fin_summary = run_finishing_stage(
                heavy_model_path=rev["res_path"],
                hkl=hkl_p,
                adapter=shelxl_adapter,
                repository=self.repository,
                workspace=ws_stub,
                policy=FinishingPolicy(
                    enabled=True,
                    cycles_per_step=req.cycles,
                    apply_anis=True,
                    place_hydrogens=req.place_hydrogens,
                    apply_recommended_weight=True,
                    run_platon_checkcif=False,
                    allow_disorder=True,
                ),
                device_str="cpu",
                cancel=cancel,
            )
            shutil.copy2(fin_res.model_path, edit_dir / "model.res")
            for suffix in ("trial.fcf", "trial.cif", "trial.lst"):
                sp = fin_res.model_path.parent / suffix
                if sp.is_file():
                    shutil.copy2(sp, edit_dir / suffix)
            (edit_dir / "edit.json").write_text(
                json.dumps(
                    {
                        "label": f"Manual {next_num:02d} · Finishing",
                        "action": req.action,
                        "r1": fin_summary.get("r1"),
                        "wr2": fin_summary.get("wr2"),
                        "goof": fin_summary.get("goof"),
                        "max_shift_su": fin_summary.get("max_shift_su"),
                        "completion_checklist": fin_summary.get("completion_checklist"),
                        "finishing_summary": fin_summary,
                    },
                    indent=2,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
            return self.get_scene(run_id, revision_id=rev_id)

        # Build mutated .ins for targeted SHELXL refinement
        extra_note: dict[str, Any] = {}
        allow_disorder = False
        if req.action == "reassign_element":
            if not req.atom_labels or not req.new_element:
                raise ValueError("reassign_element requires atom_labels and new_element")
            ins_text = mutate_reassign_element(rev["res_path"], req.atom_labels, req.new_element)
            pretty = f"Manual {next_num:02d} · {','.join(req.atom_labels[:2])} → {req.new_element}"
        elif req.action == "delete_atoms":
            if not req.atom_labels:
                raise ValueError("delete_atoms requires atom_labels")
            ins_text = mutate_delete_atoms(rev["res_path"], req.atom_labels)
            pretty = f"Manual {next_num:02d} · Del {','.join(req.atom_labels[:2])}"
        elif req.action == "promote_q_peak":
            if not req.q_label or not req.new_element:
                raise ValueError("promote_q_peak requires q_label and new_element")
            ins_text = mutate_promote_q_peak(rev["res_path"], req.q_label, req.new_element)
            pretty = f"Manual {next_num:02d} · +{req.q_label} as {req.new_element}"
        elif req.action == "split_disorder":
            ins_text, extra_note = mutate_split_disorder(
                rev["res_path"],
                atom_labels=req.atom_labels,
                template_name=req.template_name,
            )
            allow_disorder = True
            pretty = f"Manual {next_num:02d} · Split PART 1/2"
        elif req.action == "invert_hand":
            ins_text = mutate_invert_hand(rev["res_path"])
            pretty = f"Manual {next_num:02d} · Invert Hand"
        elif req.action == "toggle_anis":
            ins_text = mutate_toggle_anis(rev["res_path"])
            pretty = f"Manual {next_num:02d} · Toggle ANIS/ISO"
        elif req.action == "refine":
            ins_text = rev["res_path"].read_text(encoding="utf-8")
            pretty = f"Manual {next_num:02d} · L.S. {req.cycles}"
        elif req.action == "crystalx_assign":
            from crystalx_core._serde import to_jsonable
            from crystalx_core.app.reconstruction_runtime_inference import RuntimeElementAssigner
            from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
            from crystalx_core.domain.inference import InferenceDevice
            from crystalx_core.refinement.adaptive import METALS
            from crystalx_core.workflow.blocks.element_assigner import write_atoms_only_model

            src_model = read_res(rev["res_path"])
            atoms_only_p = edit_dir / "atoms-only.res"
            write_atoms_only_model(
                src_model,
                atoms_only_p,
                allow_anisotropic=True,
                allow_disorder=True,
            )
            from crystalx_core.app.assets import resolve_crystalx_checkpoint, resolve_crystalx_source_root

            source_root = resolve_crystalx_source_root(self.repository)
            ckpt = resolve_crystalx_checkpoint("heavy", repository=self.repository)
            if source_root is None or ckpt is None or not ckpt.is_file():
                raise ValueError(
                    "CrystalX inference_repo or crystalx-heavy.pth not found. "
                    "Run `crystalx setup --weights --crystalx-upstream` or set CRYSTALX_INFERENCE_REPO / CRYSTALX_WEIGHTS_DIR."
                )
            cand_els = tuple(e for e in src_model.header.sfac if e != "H" and e in ATOMIC_NUMBERS)
            if len(cand_els) < 2:
                raise ValueError("CrystalX assignment requires at least two non-H elements in SFAC")
            assigner = RuntimeElementAssigner(
                source_root,
                ckpt,
                device=InferenceDevice.CPU,
                allow_anisotropic_metals=True,
            )
            assignment = assigner.assign_atoms_only_32a(atoms_only_p, candidate_elements=cand_els)
            (edit_dir / "inference.json").write_text(
                json.dumps(
                    {
                        "site_ids": list(assignment.site_ids),
                        "model_sha256": assignment.model_sha256,
                        "result": to_jsonable(assignment.result),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            z_to_sym = {z: sym for sym, z in ATOMIC_NUMBERS.items()}
            pred_map = {
                row.site_id.casefold(): (z_to_sym.get(row.topk[0].atomic_number), float(row.topk[0].probability))
                for row in assignment.result.predictions
                if row.topk
            }
            sfac_list = list(src_model.header.sfac)
            changed_count = 0
            pairs = []
            for a in src_model.atoms:
                cur_el = src_model.element_of(a)
                if cur_el == "H" or cur_el in METALS:
                    pairs.append((a, None))
                    continue
                pred_el, prob = pred_map.get(a.label.casefold(), (None, 0.0))
                if pred_el and pred_el != cur_el and prob >= 0.60 and pred_el in sfac_list:
                    pairs.append((a, sfac_list.index(pred_el) + 1))
                    changed_count += 1
                else:
                    pairs.append((a, None))
            # Also promote up to 2 strong bonded Q-peaks (>= 1.5 e/A^3) as C for skeleton onion-peeling
            from crystalx_api.crystallography import _emit_atoms_with_parts, _rebuild_shelx_file, cell_matrices
            from crystalx_core.io.shelx_res import ResAtom
            import numpy as np

            promoted_q: list[str] = []
            if src_model.header.cell and src_model.q_peaks and "C" in sfac_list:
                m_mat, _, _, _ = cell_matrices(
                    src_model.header.cell.a, src_model.header.cell.b, src_model.header.cell.c,
                    src_model.header.cell.alpha, src_model.header.cell.beta, src_model.header.cell.gamma,
                )
                existing_fracs = [np.array([a.x, a.y, a.z], dtype=np.float64) for a in src_model.atoms if src_model.element_of(a) != "H"]
                existing_labels = {a.label.casefold() for a in src_model.atoms}
                c_idx = sfac_list.index("C") + 1
                next_c = 1
                for q in sorted(src_model.q_peaks, key=lambda x: -x.height):
                    if len(promoted_q) >= 2 or q.height < 1.5:
                        break
                    qf = np.array([q.x, q.y, q.z], dtype=np.float64)
                    dists = [float(np.linalg.norm(m_mat @ ((qf - ef) - np.round(qf - ef)))) for ef in existing_fracs]
                    min_d = min(dists) if dists else 99.0
                    if 1.15 <= min_d <= 2.25:
                        while f"C{next_c}".casefold() in existing_labels:
                            next_c += 1
                        lbl = f"C{next_c}"
                        existing_labels.add(lbl.casefold())
                        existing_fracs.append(qf)
                        pairs.append((ResAtom(label=lbl, sfac_index=c_idx, x=q.x, y=q.y, z=q.z, occupancy_code=11.0, u_values=(0.04,), part=0), c_idx))
                        promoted_q.append(q.label)
            ins_text = _rebuild_shelx_file(
                rev["res_path"],
                sfac=sfac_list,
                unit=src_model.header.unit,
                atom_lines=_emit_atoms_with_parts(pairs),
            )
            extra_note = {"element_changes": changed_count, "promoted_q_peaks": promoted_q}
            pretty = f"Manual {next_num:02d} · AI Assign ({changed_count}Δ, +{len(promoted_q)}Q)"
        else:
            raise ValueError(f"Unsupported edit action: {req.action}")

        staged_ins = edit_dir / "input.ins"
        staged_ins.write_text(ins_text, encoding="utf-8")
        res_model = read_res(staged_ins)
        has_aniso = any(len(a.u_values) == 6 for a in res_model.atoms) or ("\nANIS\n" in ins_text)
        has_parts = allow_disorder or any((a.part or 0) != 0 for a in res_model.atoms)
        has_h = any(res_model.element_of(a) == "H" for a in res_model.atoms)

        ref_dir = edit_dir / "shelxl"
        ref = refine_file(
            model_path=staged_ins,
            hkl_path=hkl_p,
            directory=ref_dir,
            adapter=shelxl_adapter,
            cycles=req.cycles,
            timeout_s=180.0,
            cancel=cancel,
            isotropic=not has_aniso,
            fourier_map=2,
            allow_disorder=has_parts,
            riding_h_counts=None,
        )
        shutil.copy2(ref.model_path, edit_dir / "model.res")
        for suffix in ("trial.fcf", "trial.cif", "trial.lst"):
            sp = ref.model_path.parent / suffix
            if sp.is_file():
                shutil.copy2(sp, edit_dir / suffix)

        lst_p = edit_dir / "trial.lst"
        lst_obj = parse_lst_text(lst_p.read_text(errors="replace"), source=lst_p) if lst_p.is_file() else None
        chk = evaluate_completion_checklist(
            read_res(edit_dir / "model.res"),
            r1=ref.r1,
            wr2=ref.wr2,
            goof=ref.goof,
            max_shift_su=lst_obj.max_shift_su if lst_obj else None,
            n_reflections=ref.n_reflections,
            n_parameters=ref.n_parameters,
        )
        (edit_dir / "edit.json").write_text(
            json.dumps(
                {
                    "label": pretty,
                    "action": req.action,
                    "base_revision": rev["summary"]["id"],
                    "r1": ref.r1,
                    "wr2": ref.wr2,
                    "goof": ref.goof,
                    "max_shift_su": lst_obj.max_shift_su if lst_obj else None,
                    "had_hydrogens": has_h,
                    "extra": extra_note,
                    "completion_checklist": chk.to_dict() if hasattr(chk, "to_dict") else None,
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        return self.get_scene(run_id, revision_id=rev_id)

    def run_platon(self, run_id: str, *, revision_id: str = "latest") -> dict[str, Any]:
        """Run local PLATON checkCIF on the selected revision's .cif + .fcf (strictly offline)."""
        run_root = self.backend.run_root(run_id)
        rev, _ = self._resolve_revision(run_root, revision_id)
        if rev["cif_path"] is None or rev["fcf_path"] is None:
            return {
                "executed": False,
                "status": "MISSING_CIF_OR_FCF",
                "counts": {"A": 0, "B": 0, "C": 0, "G": 0},
                "alerts": [],
                "summary_text": "Selected revision does not have both .cif and .fcf files (run SHELXL refinement with ACTA first).",
                "scientifically_validated": False,
            }

        tc = self._shelxl_toolchain()
        platon_res = tc.platon()
        if platon_res is None or not platon_res.is_usable:
            return {
                "executed": False,
                "status": "PLATON_UNAVAILABLE",
                "counts": {"A": 0, "B": 0, "C": 0, "G": 0},
                "alerts": [],
                "summary_text": "No usable local PLATON executable found.",
                "scientifically_validated": False,
            }

        adapter = tc.platon_adapter()
        platon_dir = run_root / "workbench-platon" / f"{rev['summary']['id']}-{uuid.uuid4().hex[:6]}"
        platon_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rev["cif_path"], platon_dir / "model.cif")
        shutil.copy2(rev["fcf_path"], platon_dir / "model.fcf")

        outcome, _rec = adapter.run(
            args=["-u", "model.cif"],
            cwd=platon_dir,
            timeout_s=180.0,
            declared_inputs=("model.cif", "model.fcf"),
            expected_outputs=("model.chk",),
            env_unset=("DISPLAY", "CHECKDEF"),
            label="workbench-platon",
        )
        chk_file = platon_dir / "model.chk"
        if not chk_file.is_file():
            return {
                "executed": True,
                "status": "NO_CHK_OUTPUT",
                "counts": {"A": 0, "B": 0, "C": 0, "G": 0},
                "alerts": [],
                "summary_text": f"PLATON exited ({outcome.exit_code}) without producing model.chk.",
                "scientifically_validated": False,
            }
        chk_text = chk_file.read_text(errors="replace")
        report = parse_chk_text(chk_text, source=chk_file)
        model = read_res(rev["res_path"])
        known_labels = [a.label for a in model.atoms]
        alerts_dto = [
            {
                "code": al.code,
                "alert_type": al.alert_type,
                "level": al.level,
                "message": al.text,
                "related_atoms": extract_alert_atoms(al.text, known_labels),
            }
            for al in report.alerts
        ]
        hooft_dict = None
        if report.hooft is not None:
            hooft_dict = {
                "y": report.hooft.y,
                "su": report.hooft.su,
                "p2_true": report.hooft.p2_true,
                "p3_true": report.hooft.p3_true,
                "p3_rac_twin": report.hooft.p3_rac_twin,
                "p3_false": report.hooft.p3_false,
                "bijvoet_pairs": report.hooft.n_bijvoet_pairs,
            }
        return {
            "executed": True,
            "status": "ALERTS_RECORDED",
            "counts": dict(report.counts),
            "alerts": alerts_dto,
            "hooft": hooft_dict,
            "summary_text": f"Local PLATON checkCIF completed (A:{report.counts['A']} B:{report.counts['B']} C:{report.counts['C']} G:{report.counts['G']}). Advisory only; not official IUCr checkCIF.",
            "scientifically_validated": False,
        }

    def export_artifact(self, run_id: str, artifact: str, *, revision_id: str = "latest") -> tuple[bytes, str, str]:
        run_root = self.backend.run_root(run_id)
        rev, _ = self._resolve_revision(run_root, revision_id)
        stem = f"{run_id}_{rev['summary']['id']}"
        if artifact == "res":
            return rev["res_path"].read_bytes(), "text/plain; charset=utf-8", f"{stem}.res"
        if artifact == "cif":
            if rev["cif_path"] is None:
                raise FileNotFoundError("No .cif generated for this revision yet")
            return rev["cif_path"].read_bytes(), "chemical/x-cif; charset=utf-8", f"{stem}.cif"
        if artifact == "fcf":
            if rev["fcf_path"] is None:
                raise FileNotFoundError("No .fcf generated for this revision yet")
            return rev["fcf_path"].read_bytes(), "text/plain; charset=utf-8", f"{stem}.fcf"
        if artifact == "lst":
            if rev["lst_path"] is None:
                raise FileNotFoundError("No .lst generated for this revision yet")
            return rev["lst_path"].read_bytes(), "text/plain; charset=utf-8", f"{stem}.lst"
        if artifact == "bundle":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(rev["res_path"], arcname=f"{stem}.res")
                if rev["cif_path"]:
                    zf.write(rev["cif_path"], arcname=f"{stem}.cif")
                if rev["fcf_path"]:
                    zf.write(rev["fcf_path"], arcname=f"{stem}.fcf")
                if rev["lst_path"]:
                    zf.write(rev["lst_path"], arcname=f"{stem}.lst")
                for fname in ("state.json", "request.json", "initial-result.json", "finishing-stage/result.json"):
                    fp = run_root / fname
                    if fp.is_file():
                        zf.write(fp, arcname=f"provenance/{fname}")
            return buf.getvalue(), "application/zip", f"{stem}_audit_bundle.zip"
        raise ValueError(f"Unsupported artifact: {artifact}")
