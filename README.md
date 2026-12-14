# AutoCryst (preview) — Scientific Crystallography Workbench

An open, modular single-crystal X-ray diffraction (SC-XRD) structure solution, iterative skeleton reconstruction, publication finishing, and interactive 3D WebGL workbench built around a zero-dependency platform-neutral Python core, interoperating with [CrystalX](https://doi.org/10.1021/jacs.5c21832), MIT [GraPhAI-v1](https://github.com/Project-Lonsdale/GraPhAI-v1), SHELX, and PLATON.

> **Scientific Honesty Notice:** Automated solutions and refinements produced by this pipeline are explicitly sealed as `scientifically_validated: false`. Reference CIFs are **never** accepted as solve inputs. Every structure intended for publication must be inspected by a crystallographer and verified with checkCIF / PLATON.

---

## Architecture

```text
crystalx_core/                  # Zero mandatory dependencies (pure stdlib; optional [geo])
  ├── io/                       # SHELX .ins/.res/.hkl/.lst/.fcf parsers & strict writers
  ├── domain/                   # Sohncke homochirality guard, Flack/Hooft, symmetry, chemistry
  ├── solvers/                  # Strategy selector, SHELXT / SHELXS / SHELXD / GraPhAI-v1
  ├── refinement/               # Bounded SHELXL cycles, adaptive controls, disorder PART 1/2
  ├── workflow/                 # ledger_v1 Q-peak skeleton growth, free_set R_free, pseudo-sym guard
  ├── validation/               # Offline local PLATON checkCIF parser & CompletionChecklist
  └── app/                      # Pure-PyTorch MIT GraPhAI-v1, finishing stage, asset setup CLI
crystalx_engine_apple_silicon/  # Clean-room native PyTorch CPU/MPS adapter (zero torch_geometric)
crystalx_native_tools/          # Static Mach-O/ELF inspection & Apple Silicon strict-native policy
crystalx_api/                   # FastAPI backend: ORTEP ellipsoids, gemmi 3D FFT maps, SSE runs
crystalx_ui/                    # React 19 + TypeScript + Three.js 60 FPS WebGL crystallographic GUI
examples/public_cod/            # 3 public-domain (CC0) COD benchmark cases (1565985, 1560235, 1565987)
```

---

## Key Scientific Capabilities

1. **Multi-Route Initial Phasing (Including Zero-SHELXT Pure-PyTorch Neural Phasing)**
   - **MIT GraPhAI-v1 (`10-v1`, `20-v1-A`, `20-v1-B`)**: Pure-PyTorch CPU & Apple Silicon MPS implementation with analytic $P\bar{1}$ hemisphere lattice graph construction and answer-free electron-density skewness candidate selection.
   - **SHELXT** intrinsic phasing and **SHELXS / SHELXD** Patterson & Direct methods, with configurable `FIND` sites, timeouts, and automatic Sohncke subgroup safety checks for enantiopure samples.

2. **Ledger-Driven Iterative Skeleton Reconstruction (`ledger_v1`)**
   - Persistent Q-peak tracking across SHELXL difference-Fourier rounds, prospective `free_set` $R_{\text{free}}$ rollback gating, heavy-atom anchor pseudo-symmetry guard, and CrystalX element reassignment.
   - Supports large/dense metal clusters via `neighbor_cap_policy="lock_dense_sites"` and dynamic `PLAN` peak scaling so light-atom ligands continue to grow past heavy-atom Fourier ripples.

3. **Budgeted Publication Finishing Stage**
   - `ANIS` anisotropic thermal refinement → SFAC-aware `crystalx-hydro` riding hydrogen placement (`HFIX`, with automatic `BAD AFIX` post-ANIS connectivity recovery) → recommended `WGHT` → `ACTA` CIF generation → `CompletionChecklist` & offline local PLATON `checkCIF`.

4. **Interactive 3D Scientific WebGL Workbench (`crystalx_api` + `crystalx_ui`)**
   - **60 FPS Three.js Viewport**: 50%-probability ORTEP thermal ellipsoids (exact eigen-decomposition of $U_{\text{cart}} = (M N) U_{\text{cif}} (M N)^T$ with NPD detection), Ball & Stick / Wireframe modes, Asymmetric Unit / Grown Molecule / Unit-Cell Packing.
   - **Focus & AI Confidence Overlays**: One-click **Metals** or **Heavy ($Z > 8$)** highlight, **CrystalX Confidence Opacity (`Conf α`)** fading uncertain sites, and automatic **3D FFT $F_o - F_c$ / $2F_o - F_c$** isosurface rendering via `gemmi` + Marching Cubes with live $\sigma$ contour slider.
   - **Live Structure Editing & Refinement**: Click any atom or Q-peak to inspect CrystalX top-4 element probabilities, reassign elements, promote Q-peaks, delete spurious sites, split `PART 1/2` disorder, invert absolute configuration (`MOVE 1 1 1 -1`), trigger additional AI skeleton assignment rounds, refine live with SHELXL, run offline local PLATON `checkCIF` with clickable alert-to-atom focus, and export `.cif` / `.res` / `.fcf` / `.lst` / full Audit ZIP.

---

## Quickstart

### Prerequisites
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (recommended)
- **Node.js 20+** (only needed to build the `crystalx_ui` static bundle)
- **Local crystallographic binaries** (your own legally installed `shelxl`, and optionally `shelxt`, `shelxs`, `shelxd`, `platon` on `PATH` or placed in `./toolbox/`)

### 1. Install Python Workspace & Build Frontend

```bash
# Install all workspace packages (core, apple-silicon adapter, native tools, API) + scientific extras
uv sync --all-packages --extra geo --extra ml --extra dev

# Build the React + Three.js frontend static bundle
npm --prefix crystalx_ui ci
npm --prefix crystalx_ui run build
```

### 2. Inspect Environment & Fetch SHA-256 Verified Model Weights

No model weights or upstream CrystalX source files are bundled in git. Use `crystalx setup` to inspect your environment and fetch verified checkpoints into `~/.cache/crystalx/`:

```bash
# Inspect tools, GPU/MPS, packages, and cached weights (offline, zero network calls)
uv run crystalx setup

# Download MIT GraPhAI-v1 (10-v1.pt, ~40 MB, SHA-256 verified)
uv run crystalx setup --graphai 10-v1

# Optional: download upstream CrystalX heavy/hydro checkpoints + pinned inference_repo
uv run crystalx setup --weights --crystalx-upstream
# Or if you already have a local CrystalX inference_repo checkout:
# uv run crystalx setup --link-local /path/to/inference_repo
```

You can also point to existing assets via environment variables:
- `CRYSTALX_CACHE_DIR` (default: `~/.cache/crystalx`)
- `CRYSTALX_INFERENCE_REPO` (path to upstream `inference_repo`)
- `CRYSTALX_WEIGHTS_DIR` (directory containing `crystalx-heavy.pth` and `crystalx-hydro.pth`)

### 3. Launch the Scientific Web Workbench

```bash
sh scripts/launch_workbench.sh --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` in your browser and try any of the **3 bundled public COD demos** (`COD 1565985`, `COD 1560235`, `COD 1565987`) with one click, or upload your own `.ins` + `.hkl` dataset.

---

## CLI Reference

```bash
uv run crystalx doctor                      # Detect local SHELX/PLATON binaries & host architecture
uv run crystalx setup                       # Full readiness check (tools, MPS/CUDA, gemmi, weights)
uv run crystalx diagnose --ins a.ins --hkl a.hkl
uv run crystalx plan --ins a.ins --hkl a.hkl --metal Cu
uv run crystalx solve --demo                # Offline synthetic smoke run (zero external binaries)
uv run crystalx verify-run runs/r-...       # Verify sealed real-tool acceptance record
```

---

## Testing & Public Hygiene Verification

```bash
# 1. Core library tests (strict warning filter; works even with zero optional packages)
uv run pytest crystalx_core/tests -q

# 2. Apple Silicon adapter, native binary auditor, API & preflight tests
uv run pytest crystalx_engine_apple_silicon/tests crystalx_native_tools/tests crystalx_api/tests tests/test_git_preflight.py -q

# 3. Frontend TypeScript + production bundle check
npm --prefix crystalx_ui run build

# 4. Repository hygiene & zero-leak audit
python3 scripts/verify_public_hygiene.py
```

---

## Citations & License

This repository's original source code is released under the **MIT License** (see [`LICENSE`](LICENSE)). Please review [`NOTICE`](NOTICE) for full third-party attribution and licensing boundaries, and cite the underlying scientific methods when publishing structures solved with this workbench:

- **CrystalX:** *J. Am. Chem. Soc.*, DOI: [`10.1021/jacs.5c21832`](https://doi.org/10.1021/jacs.5c21832)
- **GraPhAI-v1:** D. M. Melgalvis & T. Rekis (2026), *Project-Lonsdale/GraPhAI-v1* (MIT License); incorporating MLP-Mixer blocks from **PhAI** (Larsen et al., *Science* 2024)
- **SHELX:** G. M. Sheldrick, *Acta Cryst.* **2015**, A71, 3–8 (SHELXT); *Acta Cryst.* **2015**, C71, 3–8 (SHELXL)
- **PLATON:** A. L. Spek, *Acta Cryst.* **2020**, E76, 1–11
- **gemmi:** M. Wojdyr, *J. Open Source Softw.* **2022**, 7(73), 4200
- **Crystallography Open Database (COD):** S. Gražulis et al., *Nucleic Acids Res.* **2012**, 40, D420–D427 (CC0 1.0 Public Domain)
