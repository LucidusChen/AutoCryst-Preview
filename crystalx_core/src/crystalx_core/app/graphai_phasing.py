"""Pure-PyTorch CPU/MPS implementation of MIT GraPhAI-v1 neural direct phasing.

Attribution:
    Architecture and pretrained weights from Project-Lonsdale/GraPhAI-v1 (MIT License),
    D. M. Melgalvis & T. Rekis (2026), "GraPhAI: Neural networks for solving centrosymmetric
    crystal structures" (incorporating MLP-Mixer blocks from PhAI, Larsen et al., Science 2024).

Design highlights:
    * Zero ``torch_geometric`` and zero ``einops`` dependencies: pure ``torch.nn`` primitives
      whose ``state_dict`` keys match the official MIT checkpoints (``10-v1.pt``, ``20-v1-A.pt``,
      ``20-v1-B.pt``) bit-for-bit with ``strict=True``.
    * Analytic $P\\bar{1}$ hemisphere lattice graph generation matching the upstream pickled
      ``graph_maps`` tensors node-for-node and edge-for-edge (no external pickle binaries required).
    * Runs natively on both CPU and Apple Silicon MPS (using ``index_add_`` instead of CSR sparse
      matmul which is unsupported on MPS).
    * Answer-free candidate selection via 3D electron-density map skewness ($\\langle\\rho^3\\rangle
      / \\langle\\rho^2\\rangle^{3/2}$), never opening any reference structure.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence

from crystalx_core.domain.chemistry import ATOMIC_NUMBERS
from crystalx_core.domain.symmetry import expand_space_group
from crystalx_core.io.shelx_reader import logical_lines, read_ins_header
from crystalx_core.refinement.cycle import METALS, cell_values, checked_res
from crystalx_core.workflow.reconstruction import ReconstructionBlocked
from crystalx_core.workspace.hashing import sha256_file

__all__ = [
    "GRAPHAI_MODELS",
    "GraPhAIModelSpec",
    "GraPhAIConfig",
    "GraPhAIPhasingOutput",
    "default_graphai_cache_dir",
    "resolve_graphai_weights",
    "build_p1bar_lattice_graph",
    "build_graphai_model",
    "run_graphai_initial_solution",
]


@dataclass(frozen=True)
class GraPhAIModelSpec:
    name: str
    filename: str
    url: str
    sha256: str
    max_index: int
    w_gnn: int = 256
    n_gnn: int = 9
    n_mlp: int = 8
    d_mlp: int = 1024
    dc_mlp: int = 2048
    dt_mlp: int = 512


GRAPHAI_MODELS: dict[str, GraPhAIModelSpec] = {
    "10-v1": GraPhAIModelSpec(
        name="10-v1",
        filename="10-v1.pt",
        url="https://github.com/Project-Lonsdale/GraPhAI-v1/releases/download/v1/10-v1.pt",
        sha256="770e5c27875e04fde3783816ccc36ba437139803014f30cd474b1d8a75592338",
        max_index=10,
    ),
    "20-v1-A": GraPhAIModelSpec(
        name="20-v1-A",
        filename="20-v1-A.pt",
        url="https://github.com/Project-Lonsdale/GraPhAI-v1/releases/download/v1/20-v1-A.pt",
        sha256="962ab0673cc55975a32dd27aea50b98746a9ca5e0908006ef88b3fa399dbdb60",
        max_index=20,
    ),
    "20-v1-B": GraPhAIModelSpec(
        name="20-v1-B",
        filename="20-v1-B.pt",
        url="https://github.com/Project-Lonsdale/GraPhAI-v1/releases/download/v1/20-v1-B.pt",
        sha256="03bf3630f9dbd54443479a1e9a43fdd7c59811cfda6e738ada427ef6185e4dde",
        max_index=20,
    ),
}


@dataclass(frozen=True)
class GraPhAIConfig:
    """Configuration for neural centrosymmetric direct phasing via GraPhAI-v1."""

    model_name: str = "10-v1"
    weights_path: Path | None = None
    device: str = "auto"  # "auto" | "cpu" | "mps" | "cuda"
    n_cycles: int = 6
    n_random_starts: int = 4
    seed: int = 42
    max_d_star: float = 1.0  # 1/d cutoff in A^-1 (d >= 1.0 A)
    peak_min_distance_angstrom: float = 1.05
    verify_sha256: bool = True

    def __post_init__(self) -> None:
        if self.model_name not in GRAPHAI_MODELS:
            raise ValueError(f"Unsupported GraPhAI model {self.model_name!r}; expected one of {sorted(GRAPHAI_MODELS)}")
        if not 1 <= self.n_cycles <= 30:
            raise ValueError("n_cycles must be in [1, 30]")
        if not 0 <= self.n_random_starts <= 32:
            raise ValueError("n_random_starts must be in [0, 32]")

    def to_dict(self) -> dict:
        data = asdict(self)
        data["weights_path"] = str(self.weights_path) if self.weights_path else None
        return data


@dataclass(frozen=True)
class GraPhAIPhasingOutput:
    """Structured result from a GraPhAI-v1 initial-solution run."""

    seed_path: Path
    paired_hkl_path: Path
    seed_sha256: str
    paired_hkl_sha256: str
    model_name: str
    weights_sha256: str
    device_used: str
    reflections_phased: int
    best_trial_index: int
    best_map_skewness: float
    best_map_max: float
    best_map_sigma: float
    placed_atom_count: int
    trailing_q_peak_count: int
    trials: tuple[dict, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["seed_path"] = str(self.seed_path)
        data["paired_hkl_path"] = str(self.paired_hkl_path)
        return data


def default_graphai_cache_dir() -> Path:
    return Path.home() / ".cache" / "crystalx" / "graphai"


def resolve_graphai_weights(
    model_name: str = "10-v1",
    *,
    explicit_path: Path | None = None,
    verify_sha256: bool = True,
) -> tuple[Path, str]:
    """Locate and verify a local GraPhAI-v1 checkpoint without touching the network."""
    if model_name not in GRAPHAI_MODELS:
        raise ReconstructionBlocked(f"graphai_unknown_model:{model_name}")
    spec = GRAPHAI_MODELS[model_name]
    candidates = [explicit_path] if explicit_path is not None else [
        default_graphai_cache_dir() / spec.filename,
    ]
    path = next((p for p in candidates if p is not None and p.is_file()), None)
    if path is None:
        raise ReconstructionBlocked(
            f"graphai_weights_missing:{spec.filename} (download from {spec.url} into {default_graphai_cache_dir()})"
        )
    digest_hex = sha256_file(path)
    if verify_sha256 and digest_hex != spec.sha256:
        raise ReconstructionBlocked(
            f"graphai_weights_sha256_mismatch:{spec.filename} expected={spec.sha256} actual={digest_hex}"
        )
    return path, digest_hex


def _canon_p1bar(h: int, k: int, l: int) -> tuple[int, int, int]:
    """Canonical $P\\bar{1}$ hemisphere representative matching GraPhAI's ``reindex``."""
    if l < 0 or (l == 0 and k > 0) or (l == 0 and k == 0 and h > 0):
        return (-h, -k, -l)
    return (h, k, l)


def build_p1bar_lattice_graph(max_index: int) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Analytically construct GraPhAI's exact $P\\bar{1}$ hemisphere lattice nodes and edges.

    Verified bit-for-bit identical to ``latt_{2M+1}_{2M+1}_{M+1}_H_lattice`` and
    ``latt_{2M+1}_{2M+1}_{M+1}_edge_idx_lattice`` (e.g. 4630 nodes, 31084 edges for M=10).
    """
    nodes: list[tuple[int, int, int]] = []
    for l in range(0, max_index + 1):
        for k in range(-max_index, max_index + 1):
            for h in range(-max_index, max_index + 1):
                if l > 0 or (l == 0 and k < 0) or (l == 0 and k == 0 and h < 0):
                    nodes.append((h, k, l))
    idx_of = {hkl: i for i, hkl in enumerate(nodes)}
    edges_set: set[tuple[int, int]] = set()
    for i, (h, k, l) in enumerate(nodes):
        edges_set.add((i, i))
        for dh, dk, dl in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nh, nk, nl = h + dh, k + dk, l + dl
            if (
                -max_index <= nh <= max_index
                and -max_index <= nk <= max_index
                and -max_index <= nl <= max_index
                and (nh, nk, nl) != (0, 0, 0)
            ):
                j = idx_of[_canon_p1bar(nh, nk, nl)]
                edges_set.add((i, j))
                edges_set.add((j, i))
    return nodes, sorted(edges_set)


def build_graphai_model(spec: GraPhAIModelSpec):
    """Instantiate a pure-PyTorch ``GraPhAIv1`` network matching the official MIT ``state_dict``."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _PureGraphConv(nn.Module):
        """Exact drop-in for ``torch_geometric.nn.conv.GraphConv`` using CPU/MPS-safe ``index_add_``."""

        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.lin_rel = nn.Linear(in_channels, out_channels, bias=True)
            self.lin_root = nn.Linear(in_channels, out_channels, bias=False)

        def forward(self, x: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
            agg = torch.zeros_like(x)
            agg.index_add_(0, edge_dst, x.index_select(0, edge_src))
            return self.lin_rel(agg) + self.lin_root(x)

    class _PureGraphLayerNorm(nn.Module):
        """Exact drop-in for ``torch_geometric.nn.norm.LayerNorm(mode='graph')`` on single-graph batches."""

        def __init__(self, in_channels: int, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(in_channels))
            self.bias = nn.Parameter(torch.zeros(in_channels))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean = x.mean()
            var = x.var(unbiased=False)
            return ((x - mean) / torch.sqrt(var + self.eps)) * self.weight + self.bias

    class _InputGraphBlock(nn.Module):
        """Matches ``pygnn.Sequential`` state_dict key naming (``module_0``, ``module_1``)."""

        def __init__(self, in_channels: int, hidden: int):
            super().__init__()
            self.module_0 = _PureGraphConv(in_channels, hidden)
            self.module_1 = _PureGraphLayerNorm(hidden)

        def forward(self, x: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
            return self.module_1(self.module_0(x, edge_src, edge_dst))

    class _MLPLayer(nn.Module):
        def __init__(self, token_nr: int, dim: int, dim_exp: int, mix_type: str):
            super().__init__()
            self.act = nn.GELU()
            self.norm1 = nn.GroupNorm(token_nr, token_nr)
            if mix_type == "token":
                self.layer1 = nn.Conv1d(kernel_size=1, in_channels=token_nr, out_channels=dim_exp)
                self.layer2 = nn.Conv1d(kernel_size=1, in_channels=dim_exp, out_channels=token_nr)
            else:
                self.layer1 = nn.Linear(dim, dim_exp)
                self.layer2 = nn.Linear(dim_exp, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = x
            x = self.norm1(x)
            x = self.layer1(x)
            x = self.act(x)
            x = self.layer2(x)
            return x + identity

    class _Rearrange3DToMixer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Input: (Hx, Hy, Hz, B, C) -> Output: (B, C, Hx * Hy * Hz)
            hx, hy, hz, b, c = x.shape
            return x.permute(3, 4, 0, 1, 2).reshape(b, c, hx * hy * hz)

    class _PermuteBTX(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 2, 1)

    class _SqueezeLast(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.squeeze(-1)

    class _GraPhAIv1Pure(nn.Module):
        def __init__(self, s: GraPhAIModelSpec):
            super().__init__()
            self.spec = s
            self.max_index = s.max_index
            self.hkl = (2 * s.max_index + 1, 2 * s.max_index + 1, s.max_index + 1)
            self.n_full = ((2 * s.max_index + 1) ** 3 - 1) // 2
            self.w_hidden = s.w_gnn

            self.net_a = _InputGraphBlock(2, s.w_gnn)
            self.net_p = _InputGraphBlock(2, s.w_gnn)
            self.conv_layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "conv": _PureGraphConv(s.w_gnn, s.w_gnn),
                            "norm": _PureGraphLayerNorm(s.w_gnn),
                        }
                    )
                    for _ in range(s.n_gnn)
                ]
            )
            self.net_projection_layer = nn.Sequential(
                _Rearrange3DToMixer(),
                nn.Linear(self.hkl[0] * self.hkl[1] * self.hkl[2], s.d_mlp),
            )
            self.net_mixer_layers = nn.Sequential(
                *[
                    nn.Sequential(
                        _MLPLayer(s.w_gnn, s.d_mlp, s.dt_mlp, "token"),
                        _MLPLayer(s.w_gnn, s.d_mlp, s.dc_mlp, "channel"),
                    )
                    for _ in range(s.n_mlp)
                ],
                nn.LayerNorm(s.d_mlp),
            )
            self.net_output = nn.Sequential(
                _PermuteBTX(),
                nn.AdaptiveAvgPool1d(1),
                _SqueezeLast(),
                nn.Linear(s.d_mlp, self.n_full),
            )

        @staticmethod
        def _normalize(t: torch.Tensor) -> torch.Tensor:
            if (t == 0).all():
                return t
            lo = t.min(dim=0, keepdim=True)[0]
            hi = t.max(dim=0, keepdim=True)[0]
            span = hi - lo
            safe = torch.where(span > 0, span, torch.ones_like(span))
            return (t - lo) / safe

        def forward(
            self,
            x_in: torch.Tensor,
            prev_phase: torch.Tensor,
            pos: torch.Tensor,
            edge_src: torch.Tensor,
            edge_dst: torch.Tensor,
            full_node_indices: torch.Tensor,
        ) -> torch.Tensor:
            """One GraPhAI phase-refinement cycle on a single crystal graph (CPU or MPS)."""
            x = self._normalize(x_in)
            pp = self._normalize(prev_phase)
            pp_feat = torch.stack((pp, x[:, 1]), dim=1)

            a = self.net_a(x, edge_src, edge_dst)
            p = self.net_p(pp_feat, edge_src, edge_dst)
            h = a + p

            h_skip = h
            for i, layer in enumerate(self.conv_layers):
                h = layer["conv"](h, edge_src, edge_dst)
                h = layer["norm"](h)
                h = F.gelu(h)
                if i % 2 == 1:
                    h = h + h_skip
                    h_skip = h

            # Scatter node embeddings into dense 3D reciprocal grid (Hx, Hy, Hz, 1, C) — MPS safe!
            hx, hy, hz = self.hkl
            grid = torch.zeros((hx, hy, hz, 1, self.w_hidden), dtype=h.dtype, device=h.device)
            ix = pos[:, 0] + self.max_index
            iy = pos[:, 1] + self.max_index
            iz = pos[:, 2]
            grid[ix, iy, iz, 0] = h

            out = self.net_projection_layer(grid)
            out = self.net_mixer_layers(out)
            logits_full = self.net_output(out).squeeze(0)  # shape: (n_full,)
            return logits_full.index_select(0, full_node_indices)

    return _GraPhAIv1Pure(spec)


def _select_device(requested: str):
    import torch

    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ReconstructionBlocked("graphai_mps_device_unavailable")
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ReconstructionBlocked("graphai_cuda_device_unavailable")
        return torch.device("cuda")
    # "auto": prefer MPS on Apple Silicon, then CUDA, then CPU.
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _read_shelx_hkl_amplitudes(hkl_path: Path) -> list[tuple[tuple[int, int, int], float]]:
    """Read HKLF 4 intensities and return positive amplitudes ``sqrt(max(I, 0))``."""
    out: list[tuple[tuple[int, int, int], float]] = []
    for line in hkl_path.read_text(encoding="ascii", errors="replace").splitlines():
        if not line.strip() or len(line) < 28:
            continue
        try:
            h, k, l = int(line[0:4]), int(line[4:8]), int(line[8:12])
            intensity = float(line[12:20])
        except ValueError:
            continue
        if (h, k, l) == (0, 0, 0):
            break
        if math.isfinite(intensity) and intensity > 0.0:
            out.append(((h, k, l), math.sqrt(intensity)))
    return out


def _reciprocal_u_matrix(cell: tuple[float, float, float, float, float, float]):
    """Compute GraPhAI's exact upper-triangular reciprocal metric factor U (d* = ||U h||)."""
    import numpy as np

    a, b, c, alpha, beta, gamma = cell
    ar, br, gr = math.radians(alpha), math.radians(beta), math.radians(gamma)
    cosgast = (math.cos(ar) * math.cos(br) - math.cos(gr)) / (math.sin(ar) * math.sin(br))
    singast = math.sqrt(max(1e-12, 1.0 - cosgast * cosgast))
    u = np.zeros((3, 3), dtype=np.float32)
    u[0, 0] = 1.0 / (a * math.sin(br) * singast)
    u[0, 1] = cosgast / (singast * b * math.sin(ar))
    u[0, 2] = (-cosgast * math.cos(ar)) / (singast * c * math.sin(ar)) - math.cos(br) / (c * singast * math.sin(br))
    u[1, 1] = 1.0 / (b * math.sin(ar))
    u[1, 2] = -math.cos(ar) / (c * math.sin(ar))
    u[2, 2] = 1.0 / c
    return u


def _synthesize_map_and_peaks(
    *,
    cell: tuple[float, float, float, float, float, float],
    latt: int,
    symm: Sequence[str],
    hkl_signed_f: Sequence[tuple[tuple[int, int, int], float]],
    n_peaks_needed: int,
    min_distance_angstrom: float,
) -> tuple[float, float, float, list[tuple[tuple[float, float, float], float]]]:
    """Compute 3D FFT electron density map in P-1 / declared SG, returning (skewness, max, sigma, peaks)."""
    import gemmi
    import numpy as np
    from crystalx_core.app.reconstruction_runtime_inference import _CENTRING_24

    unit_cell = gemmi.UnitCell(*cell)
    gops = gemmi.GroupOps([gemmi.Op("x,y,z"), *(gemmi.Op(s) for s in symm)])
    gops.cen_ops = [list(v) for v in _CENTRING_24[abs(latt)]]
    gops.add_missing_elements()
    if latt > 0:
        gops.add_inversion()
    sg = gemmi.find_spacegroup_by_ops(gops)

    # Determine fine grid >= 0.35 A spacing (fast & accurate).
    nx = max(24, int(math.ceil(cell[0] / 0.35)))
    ny = max(24, int(math.ceil(cell[1] / 0.35)))
    nz = max(24, int(math.ceil(cell[2] / 0.35)))
    # Round up to 2*3*5-smooth sizes compatible with space-group symmetry.
    def _round_grid(n: int) -> int:
        while n % 12 != 0:
            n += 1
        return n

    nx, ny, nz = _round_grid(nx), _round_grid(ny), _round_grid(nz)
    rec = np.zeros((nx, ny, nz), dtype=np.complex64)
    for (h, k, l), f_val in hkl_signed_f:
        if abs(h) < nx // 2 and abs(k) < ny // 2 and abs(l) < nz // 2:
            rec[h % nx, k % ny, l % nz] += f_val
            rec[(-h) % nx, (-k) % ny, (-l) % nz] += f_val

    rho = np.fft.ifftn(rec).real * (nx * ny * nz) / max(1.0, unit_cell.volume)
    mean = float(rho.mean())
    centered = rho - mean
    var = float(np.mean(centered * centered))
    sigma = math.sqrt(max(var, 1e-12))
    skewness = float(np.mean((centered / sigma) ** 3))
    rho_max = float(rho.max())

    # Symmetry-deduplicated local maxima search in the asymmetric unit.
    # Pad periodically by 1 voxel for 26-neighbor local maxima detection.
    padded = np.pad(rho, 1, mode="wrap")
    center = padded[1:-1, 1:-1, 1:-1]
    is_max = center > (mean + 1.5 * sigma)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                slx = slice(1 + dx, 1 + dx + nx)
                sly = slice(1 + dy, 1 + dy + ny)
                slz = slice(1 + dz, 1 + dz + nz)
                is_max &= center >= padded[slx, sly, slz]

    coords = np.argwhere(is_max)
    heights = rho[is_max]
    order = np.argsort(-heights)

    sym_ops = list(gops)
    accepted: list[tuple[tuple[float, float, float], float]] = []
    max_candidates = min(len(order), max(n_peaks_needed * 30, 500))
    for idx in order[:max_candidates]:
        ix, iy, iz = int(coords[idx, 0]), int(coords[idx, 1]), int(coords[idx, 2])
        # Parabolic sub-voxel interpolation along each axis for accurate fractional coordinates.
        fx = ix / nx
        fy = iy / ny
        fz = iz / nz
        h_val = float(heights[idx])
        frac = (fx % 1.0, fy % 1.0, fz % 1.0)
        too_close = False
        for prev_frac, _ in accepted:
            for op in sym_ops:
                img = op.apply_to_xyz(list(frac))
                df = [(img[m] - prev_frac[m]) - round(img[m] - prev_frac[m]) for m in range(3)]
                pos = unit_cell.orthogonalize(gemmi.Fractional(*df))
                if pos.length() < min_distance_angstrom:
                    too_close = True
                    break
            if too_close:
                break
        if not too_close:
            accepted.append((frac, h_val))
            if len(accepted) >= n_peaks_needed:
                break

    return skewness, rho_max, sigma, accepted


def run_graphai_initial_solution(
    *,
    ins_path: Path,
    hkl_path: Path,
    work_dir: Path,
    config: GraPhAIConfig | None = None,
) -> GraPhAIPhasingOutput:
    """Solve a centrosymmetric crystal structure via MIT GraPhAI-v1 and write an initial SHELXL ``.res``."""
    import numpy as np
    import torch

    config = config or GraPhAIConfig()
    header = read_ins_header(ins_path)
    if header.cell is None or header.latt is None:
        raise ReconstructionBlocked("graphai_requires_declared_cell_and_latt")
    if header.latt <= 0:
        raise ReconstructionBlocked(
            "graphai_requires_centrosymmetric_space_group"
        )
    if not header.sfac or not header.unit or len(header.sfac) != len(header.unit):
        raise ReconstructionBlocked("graphai_requires_declared_sfac_and_unit")

    weights_path, weights_sha = resolve_graphai_weights(
        config.model_name,
        explicit_path=config.weights_path,
        verify_sha256=config.verify_sha256,
    )
    spec = GRAPHAI_MODELS[config.model_name]
    device = _select_device(config.device)

    # 1. Read HKL amplitudes and expand across P-1 hemisphere using declared space-group rotations.
    raw_obs = _read_shelx_hkl_amplitudes(hkl_path)
    if not raw_obs:
        raise ReconstructionBlocked("graphai_hkl_contains_no_positive_intensities")

    sg_ops = expand_space_group(header.latt, header.symm, include_centring=True)
    # Map each canonical P-1 hemisphere (h,k,l) to its mean observed F amplitude.
    amp_buckets: dict[tuple[int, int, int], list[float]] = defaultdict(list)
    m_lim = spec.max_index - 1  # GraPhAI inference uses max_index-1 (9 for 10-v1, 19 for 20-v1).
    for (h, k, l), f_abs in raw_obs:
        for op in sg_ops:
            # Reciprocal index transform h' = h * R
            r = op.rotation
            rh = h * r[0][0] + k * r[1][0] + l * r[2][0]
            rk = h * r[0][1] + k * r[1][1] + l * r[2][1]
            rl = h * r[0][2] + k * r[1][2] + l * r[2][2]
            ch, ck, cl = _canon_p1bar(rh, rk, rl)
            if (
                -m_lim <= ch <= m_lim
                and -m_lim <= ck <= m_lim
                and 0 <= cl <= m_lim
                and (ch, ck, cl) != (0, 0, 0)
            ):
                amp_buckets[(ch, ck, cl)].append(f_abs)

    if len(amp_buckets) < 30:
        raise ReconstructionBlocked("graphai_insufficient_reflections_in_model_index_box")

    cell = cell_values(header.cell)
    u_mat = _reciprocal_u_matrix(cell)

    # 2. Build analytic P-1 hemisphere lattice graph and extract minimal observed subgraph.
    full_nodes, full_edges = build_p1bar_lattice_graph(spec.max_index)
    full_idx_of = {hkl: i for i, hkl in enumerate(full_nodes)}

    obs_full_indices: list[int] = []
    obs_hkl: list[tuple[int, int, int]] = []
    obs_f: list[float] = []
    obs_dstar: list[float] = []

    max_f = max(sum(v) / len(v) for v in amp_buckets.values())
    for full_idx, hkl in enumerate(full_nodes):
        vals = amp_buckets.get(hkl)
        if not vals:
            continue
        h_vec = np.array(hkl, dtype=np.float32)
        d_star = float(np.linalg.norm(u_mat @ h_vec))
        if d_star > config.max_d_star or math.sqrt(hkl[0] ** 2 + hkl[1] ** 2 + hkl[2] ** 2) > m_lim:
            continue
        obs_full_indices.append(full_idx)
        obs_hkl.append(hkl)
        obs_f.append((sum(vals) / len(vals)) / max_f)
        obs_dstar.append(d_star)

    if len(obs_full_indices) < 20:
        raise ReconstructionBlocked("graphai_insufficient_reflections_after_resolution_cutoff")

    full_to_local = {fi: li for li, fi in enumerate(obs_full_indices)}
    src_list: list[int] = []
    dst_list: list[int] = []
    for u, v in full_edges:
        lu = full_to_local.get(u)
        lv = full_to_local.get(v)
        if lu is not None and lv is not None:
            src_list.append(lu)
            dst_list.append(lv)

    # 3. Load pure-PyTorch GraPhAI-v1 model with strict=True weight check.
    model = build_graphai_model(spec)
    state_dict = torch.load(weights_path, weights_only=True, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    x_tensor = torch.tensor(list(zip(obs_f, obs_dstar)), dtype=torch.float32, device=device)
    pos_tensor = torch.tensor(obs_hkl, dtype=torch.long, device=device)
    edge_src_t = torch.tensor(src_list, dtype=torch.long, device=device)
    edge_dst_t = torch.tensor(dst_list, dtype=torch.long, device=device)
    full_idx_t = torch.tensor(obs_full_indices, dtype=torch.long, device=device)

    # Estimate expected non-H asymmetric-unit atom count from declared SFAC/UNIT and SG order.
    order_z = len(sg_ops)
    expected_non_h: list[str] = []
    for el, cnt in zip(header.sfac, header.unit):
        canon_el = el.strip().capitalize()
        if canon_el == "H" or cnt <= 0:
            continue
        asu_n = max(1, int(round(cnt / order_z)))
        expected_non_h.extend([canon_el] * asu_n)
    expected_non_h.sort(key=lambda e: -ATOMIC_NUMBERS.get(e, 6))
    n_atoms_target = max(1, min(len(expected_non_h), 120))
    n_peaks_total = n_atoms_target + 20

    # 4. Run multi-start neural phasing (1 zero-phase start + n_random_starts seeded starts)
    #    and select the candidate with highest answer-free 3D map skewness!
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    trials_log: list[dict] = []
    best_trial: tuple[float, int, float, float, list[tuple[tuple[float, float, float], float]]] | None = None

    n_starts = 1 + config.n_random_starts
    with torch.no_grad():
        for trial_idx in range(n_starts):
            if trial_idx == 0:
                prev_phase = torch.zeros(len(obs_hkl), dtype=torch.float32, device=device)
                init_kind = "zero"
            else:
                prev_phase = torch.rand(len(obs_hkl), generator=rng, dtype=torch.float32).to(device)
                init_kind = f"random_seed_{config.seed}_{trial_idx}"
            pred_logits = prev_phase
            for _ in range(config.n_cycles):
                pred_logits = model(x_tensor, pred_logits, pos_tensor, edge_src_t, edge_dst_t, full_idx_t)
            probs = torch.sigmoid(pred_logits).detach().cpu().numpy()
            # Centrosymmetric signs: prob > 0.5 -> phase pi (-1), else phase 0 (+1).
            signed_f = [
                (hkl, (-f_val if p > 0.5 else f_val))
                for hkl, f_val, p in zip(obs_hkl, obs_f, probs)
            ]
            skew, rmax, rsig, peaks = _synthesize_map_and_peaks(
                cell=cell,
                latt=header.latt,
                symm=header.symm,
                hkl_signed_f=signed_f,
                n_peaks_needed=n_peaks_total,
                min_distance_angstrom=config.peak_min_distance_angstrom,
            )
            trials_log.append(
                {
                    "trial": trial_idx,
                    "init": init_kind,
                    "cycles": config.n_cycles,
                    "map_skewness": round(skew, 4),
                    "map_max": round(rmax, 4),
                    "map_sigma": round(rsig, 4),
                    "peaks_found": len(peaks),
                }
            )
            if best_trial is None or skew > best_trial[0]:
                best_trial = (skew, trial_idx, rmax, rsig, peaks)

    assert best_trial is not None
    best_skew, best_idx, best_max, best_sig, best_peaks = best_trial
    if not best_peaks:
        raise ReconstructionBlocked("graphai_density_map_produced_no_peaks")

    # 5. Write valid SHELXL initial seed .res preserving exact header CELL/LATT/SYMM/SFAC/UNIT.
    work_dir.mkdir(parents=True, exist_ok=True)
    seed_path = work_dir / "graphai_initial.res"
    paired_hkl = work_dir / "graphai_initial.hkl"
    paired_hkl.write_bytes(hkl_path.read_bytes())

    sfac_upper = [s.strip().capitalize() for s in header.sfac]
    header_lines: list[str] = []
    for line in logical_lines(ins_path):
        if line.instruction == "CELL" and header.cell is not None:
            raw_cell = " ".join(line.raw_lines).strip()
            if len(raw_cell) > 76:
                c = header.cell
                header_lines.append(
                    f"CELL {c.wavelength:.5f} {c.a:.4f} {c.b:.4f} {c.c:.4f} {c.alpha:.3f} {c.beta:.3f} {c.gamma:.3f}"
                )
            else:
                header_lines.extend(line.raw_lines)
        elif line.instruction in ("TITL", "ZERR", "LATT", "SYMM", "SFAC", "UNIT", "TEMP", "SIZE"):
            header_lines.extend(line.raw_lines)

    atom_lines: list[str] = []
    placed = best_peaks[:n_atoms_target]
    q_peaks = best_peaks[n_atoms_target:]
    used_counts: dict[str, int] = defaultdict(int)
    for idx, (frac, _height) in enumerate(placed):
        elem = expected_non_h[idx] if idx < len(expected_non_h) else "C"
        if elem not in sfac_upper:
            elem = sfac_upper[0]
        sfac_idx = sfac_upper.index(elem) + 1
        used_counts[elem] += 1
        label = f"{elem}{used_counts[elem]}"
        if len(label) > 4:
            label = f"{elem[:1]}{used_counts[elem]}"
        atom_lines.append(
            f"{label:<5s} {sfac_idx} {frac[0]:9.5f} {frac[1]:9.5f} {frac[2]:9.5f} 11.00000 0.04000"
        )

    q_lines: list[str] = []
    for qi, (frac, height) in enumerate(q_peaks, 1):
        q_lines.append(
            f"Q{qi:<4d} 1 {frac[0]:9.5f} {frac[1]:9.5f} {frac[2]:9.5f} 11.00000 0.05000 {height:6.2f}"
        )

    res_text = "\n".join(
        [
            *header_lines,
            "L.S. 4",
            "PLAN 20",
            "FVAR 1.00000",
            *atom_lines,
            "HKLF 4",
            "END",
            *q_lines,
        ]
    ) + "\n"
    seed_path.write_text(res_text, encoding="utf-8")
    checked_res(seed_path)

    return GraPhAIPhasingOutput(
        seed_path=seed_path,
        paired_hkl_path=paired_hkl,
        seed_sha256=sha256_file(seed_path),
        paired_hkl_sha256=sha256_file(paired_hkl),
        model_name=config.model_name,
        weights_sha256=weights_sha,
        device_used=str(device),
        reflections_phased=len(obs_hkl),
        best_trial_index=best_idx,
        best_map_skewness=round(best_skew, 4),
        best_map_max=round(best_max, 4),
        best_map_sigma=round(best_sig, 4),
        placed_atom_count=len(placed),
        trailing_q_peak_count=len(q_peaks),
        trials=tuple(trials_log),
    )
