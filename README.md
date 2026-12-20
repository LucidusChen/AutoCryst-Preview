# AutoCryst (preview) — Scientific Crystallography Workbench

An out-of-the-box, modular single-crystal X-ray diffraction (SC-XRD) structure solution, neural phasing, iterative skeleton reconstruction, publication finishing, and interactive 3D WebGL workbench built around a zero-dependency platform-neutral Python core, interoperating with [CrystalX](https://doi.org/10.1021/jacs.5c21832), MIT [GraPhAI-v1](https://github.com/Project-Lonsdale/GraPhAI-v1), SHELX, and PLATON.

> **Scientific Honesty Notice:** Automated solutions and refinements produced by this pipeline are explicitly sealed as `scientifically_validated: false`. Reference CIFs are **never** accepted as solve inputs. Every structure intended for publication must be inspected by a crystallographer and verified with checkCIF / PLATON.

---

## Out-of-the-Box Quickstart / 一键开箱运行

**Zero Node.js required.** This repository ships with a locked Python environment (`uv.lock` + `.python-version`), pre-built static 3D WebGL frontend (`crystalx_ui/dist/`), 3 public CC0 COD benchmark cases (`examples/public_cod/`), and one-command auto-bootstrap launchers.

### macOS & Linux (1 command)

```bash
git clone https://github.com/LucidusChen/AutoCryst-Preview.git
cd AutoCryst-Preview
sh start.sh
```

On **macOS**, you can also simply **double-click `AutoCryst.command`** in Finder — it automatically provisions the isolated Python 3.12 virtual environment (`.venv/`) with all pinned packages (`torch`, `gemmi`, `scipy`, `numpy`, `fastapi`, `uvicorn`, plus all 4 AutoCryst packages), downloads the SHA-256 verified neural weights into `~/.cache/crystalx/`, starts the Workbench at `http://127.0.0.1:8765/`, and opens your browser.

> **中国大陆用户加速提示（可选）：** 如果下载 Hugging Face 权重较慢，可指定镜像：
> ```bash
> HF_ENDPOINT=https://hf-mirror.com sh start.sh
> ```
> 若仅先创建环境而不启动服务，运行 `sh scripts/bootstrap.sh`。

### Connecting Your Local SHELX / PLATON Binaries (Optional, Never Bundled)

Licensed third-party binaries (`shelxl`, `shelxt`, `shelxs`, `shelxd`, `platon`) are never bundled. AutoCryst discovers your own local installations automatically in this order:
1. `./toolbox/` inside the repository (just drop or symlink your binaries there)
2. `$CRYSTALX_TOOLBOX` environment variable (e.g., `CRYSTALX_TOOLBOX=/path/to/toolbox sh start.sh`)
3. System `PATH` (including `/usr/local/bin` and `/opt/homebrew/bin`)
4. Installed **Olex2** application directories (`/Applications/Olex2.app/...`)

Check what was detected at any time:

```bash
.venv/bin/crystalx setup
.venv/bin/crystalx doctor
```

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
crystalx_ui/                    # React 19 + TypeScript + Three.js 60 FPS WebGL UI (+ prebuilt dist/)
examples/public_cod/            # 3 public-domain (CC0) COD benchmark cases (1565985, 1560235, 1565987)
start.sh / AutoCryst.command    # One-command self-bootstrapping environment & Workbench launchers
uv.lock / pyproject.toml        # Deterministic cross-platform Python 3.12 dependency lockfile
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

## CLI & Development Commands

```bash
# Bootstrap isolated .venv + verified weights without starting the server
sh scripts/bootstrap.sh

# Inspect environment & download optional extra checkpoints
.venv/bin/crystalx setup
.venv/bin/crystalx setup --graphai 10-v1 20-v1-A 20-v1-B
.venv/bin/crystalx setup --weights --crystalx-upstream
.venv/bin/crystalx setup --link-local /path/to/inference_repo

# Offline synthetic smoke test (requires zero external SHELX binaries)
.venv/bin/crystalx solve --demo

# Run full test suites (after `uv sync --frozen`)
uv run pytest crystalx_core/tests -q
uv run pytest crystalx_engine_apple_silicon/tests crystalx_native_tools/tests crystalx_api/tests tests/test_git_preflight.py -q

# Rebuild frontend bundle after editing crystalx_ui/src/ (requires Node.js 20+)
npm --prefix crystalx_ui ci && npm --prefix crystalx_ui run build

# Public hygiene & zero-leak audit
python3 scripts/verify_public_hygiene.py
```

---

## Citations & License

Original source code in this repository is released under the **MIT License** (see [`LICENSE`](LICENSE)). Please review [`NOTICE`](NOTICE) for third-party attribution and licensing boundaries, and cite the underlying scientific methods:

- **CrystalX:** Zheng et al., *J. Am. Chem. Soc.* **2026**, DOI: [`10.1021/jacs.5c21832`](https://doi.org/10.1021/jacs.5c21832)
- **GraPhAI-v1:** D. M. Melgalvis & T. Rekis (2026), *Project-Lonsdale/GraPhAI-v1* (MIT License); incorporating MLP-Mixer blocks from **PhAI** (Larsen et al., *Science* 2024)
- **SHELX:** G. M. Sheldrick, *Acta Cryst.* **2015**, A71, 3–8 (SHELXT); *Acta Cryst.* **2015**, C71, 3–8 (SHELXL)
- **PLATON:** A. L. Spek, *Acta Cryst.* **2020**, E76, 1–11
- **gemmi:** M. Wojdyr, *J. Open Source Softw.* **2022**, 7(73), 4200
- **Crystallography Open Database (COD):** S. Gražulis et al., *Nucleic Acids Res.* **2012**, 40, D420–D427 (CC0 1.0 Public Domain)
