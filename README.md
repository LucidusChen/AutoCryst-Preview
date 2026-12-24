# AutoCryst (preview)

AutoCryst is a local, AI-assisted workflow for small-molecule crystal structure solution and
refinement on Apple silicon Macs. It combines **GWEN v2.5** (Guided Weighted Expansion from
Nuclei), **GraPhAI-10-v1** neural phasing, the pretrained
[CrystalX](https://doi.org/10.1021/jacs.5c21832) element-assignment & hydrogen models,
SHELX/PLATON toolchains, and a standalone **Scientific Crystallography Workbench** (`crystalx_api`
+ `crystalx_ui` + native macOS desktop wrapper). Every step stays auditable: inputs are never
modified, each run is sealed, and final scientific judgement stays with the crystallographer.

This repository is a **developer preview** — a sanitized source snapshot of the private
development repository, without internal records, experimental data, model weights, or upstream
third-party code.

## Status (v2.5 Preview)

What works:

* **Scientific Crystallography Workbench (`crystalx_api` + `crystalx_ui`) & macOS Desktop App**:
  * Interactive 3D WebGL viewport (ball-and-stick, ORTEP 50% probability ellipsoids, symmetry
    expansion/packing, live `Fo-Fc` / `2Fo-Fc` marching-cubes difference maps).
  * Chemical Prior controls: enantiopure Sohncke chirality guard (with one-click proper chiral
    subgroup conversion) and Declared Elements (`SFAC`) override for raw instrument `.ins` files.
  * Native macOS standalone desktop app builder (`sh scripts/build_macos_app.sh` ->
    `CrystalX Workbench.app`) plus fallback double-click launcher (`Start CrystalX Workbench.command`).
* **GWEN v2.5 — Guided Weighted Expansion from Nuclei** (`crystalx_core/app/gwen_phasing.py`,
  `gwen_v2_engine.py`):
  * Heteronuclear multi-element heavy-atom core localization (`Z >= 15`, sorted by scattering power)
    via sharpened Patterson FFT / SHELXS PATT / SHELXD with phase-convergence verification,
    adaptive `Z`-tiering, Sim/Read `sigma_A` weighted difference maps, coordination-sphere growth,
    VLD/CF phase-recovery fallback, and honest residual-void accounting.
* **Chemical-Prior & Physics-Guarded Element Assignment** (`workflow/blocks/element_assigner.py`,
  `ledger_v1`):
  * Heavy-element preservation guard, multi-element heavy-core ratio & coordination geometry priors,
    anisotropic finishing (`ANIS -> HFIX -> WGHT -> ACTA`), prospective `R_free` cross-validation,
    and local PLATON/checkCIF reporting.
* **GraPhAI-10-v1 Neural Phasing (MPS/CPU)** & **CrystalX Heavy/Hydrogen Stages** on Apple silicon.

Not yet done or still experimental:

* Low-resolution (`d_min > 1.0 Å`), high-`R_int`, or heavily disordered supramolecular clusters
  remain active research targets.
* SHELX programs for macOS are `x86_64` builds running via Rosetta 2; the native `cctbx/smtbx`
  backup engine remains experimental.

## Repository layout

| Directory | Contents |
| --- | --- |
| `crystalx_core/` | Workflow engine: GWEN v2.5, GraPhAI, SHELXT/S/D routes, `ledger_v1` growth, CrystalX assignment boundary, chemical-prior guards, SHELXL refinement, sealed run workspaces |
| `crystalx_api/` | FastAPI Workbench backend (`session_store`, 3D ORTEP/FFT crystallography engine, SSE streaming, export bundles) |
| `crystalx_ui/` | React + TypeScript + Three.js WebGL Scientific Crystallography Workbench UI |
| `crystalx_web/` | Legacy Gradio Web GUI |
| `crystalx_engine_apple_silicon/` | Runs the CrystalX model on Apple silicon (CPU or MPS) from a separately supplied upstream checkout |
| `crystalx_native_tools/` | Discovers and inspects SHELX/PLATON installations with `OSError`-resilient dependency probing |
| `crystalx_bridge/` | JSON-lines helper for native frontends |
| `scripts/` | Launchers, native macOS `.app` builder (`scripts/build_macos_app.sh`, `scripts/macos_app/CrystalXWorkbench.swift`), and preflight checks |
| `toolbox/` | Empty placeholder for your own SHELX/PLATON executables |

## What you must supply

None of the following is included or redistributed here:

* **SHELX** (`shelxt`, `shelxl`, and optionally `shelxs`, `shelxd`, `shelxc`, `shelxe`) from the
  official SHELX distribution after registration.
* **PLATON** (for local checkCIF).
* **CrystalX upstream inference code & weights** from
  [InternScience/CrystalX](https://github.com/InternScience/CrystalX) placed under the git-ignored
  `crystalx_engine/inference_repo/` directory.
* **Python 3.12** (recommended) and **Node.js / npm** (to build `crystalx_ui/dist`).

## Quick start (macOS, Apple silicon)

```sh
git clone https://github.com/LucidusChen/AutoCryst-Preview.git
cd AutoCryst-Preview
# 1. Install Python packages into .venv
python3.12 -m venv .venv
.venv/bin/pip install -e crystalx_core -e crystalx_native_tools -e crystalx_engine_apple_silicon -e crystalx_api
# 2. Build the Workbench UI bundle
npm --prefix crystalx_ui install && npm --prefix crystalx_ui run build
# 3. Build the double-clickable macOS desktop app (optional)
sh scripts/build_macos_app.sh
# 4. Launch directly via Finder ("CrystalX Workbench.app") or terminal:
sh scripts/launch_workbench.sh --open
```

## Scientific scope

A numerical stop, or a low `R1`, is not a validated structure. Candidates remain unvalidated until
a crystallographer inspects the model, difference density, and checkCIF report. AutoCryst never
uses a reference structure as a solving input.

## Attribution

AutoCryst builds on CrystalX: K. Zheng, W. Huang, W. Ouyang, H.-S. Zhong, Y. Li, "CrystalX:
High-Accuracy Crystal Structure Analysis Using Deep Learning", *J. Am. Chem. Soc.* 2026, 148,
20412–20421, doi:[10.1021/jacs.5c21832](https://doi.org/10.1021/jacs.5c21832). The upstream code
is at [InternScience/CrystalX](https://github.com/InternScience/CrystalX). This project is not
affiliated with or endorsed by the CrystalX authors. See [NOTICE](NOTICE).

SHELX is by G. M. Sheldrick, PLATON by A. L. Spek, and cctbx/smtbx by their respective authors;
they are separate programs under their own terms.

## License

This project's own code is released under the [MIT License](LICENSE). The license does not cover
CrystalX upstream code or weights, SHELX, PLATON or any other third-party program; they keep their
own terms.
