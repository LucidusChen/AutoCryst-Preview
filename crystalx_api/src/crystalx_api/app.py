"""FastAPI application for the CrystalX Scientific Crystallography Workbench."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from crystalx_api import __version__
from crystalx_api.schemas import (
    CapabilitiesResponse,
    ChemicalPriorRequest,
    CreateRunRequest,
    DataDiagnosisDTO,
    DensityGridResponse,
    EditActionRequest,
    PlatonResultDTO,
    SceneResponse,
)
from crystalx_api.session_store import WorkbenchStore


def _default_repo_root() -> Path:
    env = os.environ.get("CRYSTALX_REPO")
    if env:
        return Path(env).resolve()
    # Walk up from crystalx_api/src/crystalx_api/app.py -> repo root
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "crystalx_core").is_dir():
        return candidate
    return Path.cwd().resolve()


def create_app(
    *,
    repository: Path | None = None,
    workbench_root: Path | None = None,
    ui_dist: Path | None = None,
) -> FastAPI:
    repo = (repository or _default_repo_root()).resolve()
    wb_root = (
        workbench_root
        or Path(os.environ.get("CRYSTALX_WORKBENCH_ROOT", str(repo / "runs" / "workbench")))
    ).resolve()
    dist_dir = (
        ui_dist
        or Path(os.environ.get("CRYSTALX_UI_DIST", str(repo / "crystalx_ui" / "dist")))
    ).resolve()

    store = WorkbenchStore(repository=repo, workbench_root=wb_root)

    app = FastAPI(
        title="CrystalX Scientific Crystallography Workbench",
        version=__version__,
        description="AI-assisted single-crystal X-ray diffraction phasing, refinement, ORTEP/FFT 3D inspection, and publication checkCIF API.",
    )
    app.state.store = store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8765",
            "http://localhost:8765",
        ],
        allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/system/capabilities", response_model=CapabilitiesResponse)
    def system_capabilities():
        return store.capabilities()

    @app.post("/api/projects/upload", response_model=DataDiagnosisDTO)
    async def upload_project(
        ins_file: UploadFile = File(...),
        hkl_file: UploadFile = File(...),
        label: str = Form(""),
        res_file: UploadFile | None = File(None),
        fcf_file: UploadFile | None = File(None),
    ):
        try:
            ins_bytes = await ins_file.read()
            hkl_bytes = await hkl_file.read()
            res_bytes = await res_file.read() if res_file is not None else None
            fcf_bytes = await fcf_file.read() if fcf_file is not None else None
            return store.create_project_from_bytes(
                label=label or (ins_file.filename or "dataset"),
                ins_name=ins_file.filename or "case.ins",
                ins_bytes=ins_bytes,
                hkl_name=hkl_file.filename or "case.hkl",
                hkl_bytes=hkl_bytes,
                res_name=res_file.filename if res_file else None,
                res_bytes=res_bytes,
                fcf_name=fcf_file.filename if fcf_file else None,
                fcf_bytes=fcf_bytes,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/demo/{demo_id}", response_model=DataDiagnosisDTO)
    def load_demo_project(demo_id: str):
        try:
            return store.create_project_from_demo(demo_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/diagnose-prior", response_model=DataDiagnosisDTO)
    def diagnose_project_prior(project_id: str, prior: ChemicalPriorRequest):
        try:
            proj = store.get_project(project_id)
            return store.diagnose_project(proj, prior)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/apply-subgroup", response_model=DataDiagnosisDTO)
    def apply_subgroup(project_id: str):
        try:
            return store.apply_subgroup_to_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/apply-composition", response_model=DataDiagnosisDTO)
    def apply_composition(project_id: str, prior: ChemicalPriorRequest):
        try:
            return store.apply_composition_to_project(project_id, prior)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs")
    def list_runs():
        return {"runs": store.list_runs()}

    @app.post("/api/runs")
    def create_run(req: CreateRunRequest):
        try:
            return store.start_run(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        try:
            return store.get_run_snapshot(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        try:
            return store.cancel_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run(run_id: str):
        try:
            store.backend.run_root(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _event_gen():
            last_digest = ""
            terminal = {"completed", "failed", "blocked", "cancelled"}
            while True:
                snap = store.get_run_snapshot(run_id)
                payload = json.dumps(snap, default=str)
                if payload != last_digest:
                    last_digest = payload
                    yield f"data: {payload}\n\n"
                if snap.get("phase") in terminal:
                    break
                await asyncio.sleep(0.35)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/runs/{run_id}/scene", response_model=SceneResponse)
    def get_scene(
        run_id: str,
        revision: str = Query("latest"),
        mode: Literal["asymmetric", "molecule", "packing"] = Query("molecule"),
    ):
        try:
            return store.get_scene(run_id, revision_id=revision, mode=mode)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/density", response_model=DensityGridResponse)
    def get_density(
        run_id: str,
        revision: str = Query("latest"),
        map_type: Literal["fofc", "2fofc"] = Query("fofc"),
    ):
        try:
            return store.get_density_grid(run_id, revision_id=revision, map_type=map_type)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id}/edit", response_model=SceneResponse)
    def apply_edit(run_id: str, req: EditActionRequest):
        try:
            return store.apply_edit(run_id, req)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id}/platon", response_model=PlatonResultDTO)
    def run_platon(run_id: str, revision: str = Query("latest")):
        try:
            return store.run_platon(run_id, revision_id=revision)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/export/{artifact}")
    def export_artifact(
        run_id: str,
        artifact: Literal["cif", "res", "fcf", "lst", "bundle"],
        revision: str = Query("latest"),
    ):
        try:
            content, media_type, filename = store.export_artifact(run_id, artifact, revision_id=revision)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # Mount compiled React/Vite production bundle if present
    index_html = dist_dir / "index.html"
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="ui-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        if index_html.is_file():
            candidate = dist_dir / full_path
            if full_path and candidate.is_file() and candidate.resolve().is_relative_to(dist_dir):
                return FileResponse(candidate)
            return FileResponse(index_html)
        return {
            "service": "CrystalX Scientific Crystallography Workbench API",
            "docs": "/docs",
            "note": "Frontend dist not built yet; run `npm run build` in crystalx_ui/ or launch Vite dev server.",
        }

    return app


app = create_app()
