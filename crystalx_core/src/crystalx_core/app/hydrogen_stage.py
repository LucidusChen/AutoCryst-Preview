"""Published hydrogen-count forward, SFAC-aware HFIX placement, and budgeted publication finishing stage.

Supports both the legacy ``run_hydrogen_stage`` entry point and the Stage 5
``run_finishing_stage`` pipeline (global ANIS -> SFAC-aware crystalx-hydro HFIX with
automatic SFAC/UNIT H insertion -> recommended WGHT -> final unflagged L.S. + FMAP 2 + ACTA
-> CompletionChecklist + optional local PLATON checkCIF).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

from crystalx_core.app.reconstruction_runtime_inference import OFFICIAL_HYDRO_SHA256
from crystalx_core.app.upstream_heavy import upstream_context
from crystalx_core.domain.chemistry import atomic_number
from crystalx_core.domain.chirality import assess_absolute_structure
from crystalx_core.domain.inference import ElementInferenceRequest, InferenceDevice
from crystalx_core.io.shelx_reader import logical_lines
from crystalx_core.io.shelx_res import ResFile
from crystalx_core.io.shelxl_lst import parse_lst_text
from crystalx_core.refinement.cycle import checked_res, refine_file
from crystalx_core.workflow.blocks.acceptance_judge import evaluate_completion_checklist
from crystalx_core.workflow.reconstruction import ReconstructionBlocked, digest
from crystalx_core.workspace.hashing import sha256_file

__all__ = [
    "HYDRO_HELPER_SHA",
    "HFIX_COUNTS",
    "FinishingPolicy",
    "listing_connectivity",
    "hfix_code_for_site",
    "hfix_instructions_for_model",
    "hfix_instructions",
    "hydro_request",
    "write_hydrogen_input",
    "run_hydrogen_stage",
    "run_finishing_stage",
]

HYDRO_HELPER_SHA = "66178c396b9d6a8c1ddae535ca87d2b43b63560f573e57c4c837351bc0e194c4"
HFIX_COUNTS = {13: 1, 23: 2, 43: 1, 93: 2, 137: 3, 147: 1, 153: 1, 163: 1}


@dataclass(frozen=True)
class FinishingPolicy:
    """Budgeted publication finishing-stage switches (ANIS -> HFIX -> WGHT -> ACTA -> checkCIF)."""

    enabled: bool = False
    cycles_per_step: int = 12
    apply_anis: bool = True
    place_hydrogens: bool = True
    apply_recommended_weight: bool = True
    run_platon_checkcif: bool = False
    allow_disorder: bool = False
    allow_hydrogen_skip_if_weights_missing: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.cycles_per_step <= 50:
            raise ValueError("cycles_per_step must be between 1 and 50")

    def to_dict(self) -> dict:
        return asdict(self)


def listing_connectivity(listing: Path, names: Sequence[str]) -> dict[str, list[str]]:
    """Preserve symmetry-related partners in the printed SHELXL coordination degree."""
    text = listing.read_text(errors="replace")
    header = "Covalent radii and connectivity table"
    if text.count(header) != 1:
        raise ReconstructionBlocked("hydrogen_unique_listing_connectivity_table_required")
    table = re.split(
        r"Operators for generating equivalent atoms|Reflections",
        text.split(header)[1],
        maxsplit=1,
    )[0]
    graph: dict[str, list[str]] = {}
    labels = {name.casefold(): name for name in names}
    for line in table.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[1] != "-":
            continue
        label = labels.get(fields[0].casefold(), fields[0])
        if label in graph:
            raise ReconstructionBlocked("hydrogen_duplicate_listing_bond_row")
        graph[label] = [] if fields[2:] == ["no", "bonds", "found"] else fields[2:]
    if set(graph) != set(names):
        raise ReconstructionBlocked("hydrogen_bond_table_does_not_cover_all_heavy_sites")
    return graph


def hfix_code_for_site(element: str, h_count: int, degree: int) -> int | None:
    """Pure-Python SHELXL HFIX code mapping from true SFAC element, predicted H count, and heavy degree."""
    el = element.strip().capitalize()
    if h_count <= 0:
        return None
    if el == "C":
        if h_count == 3 and degree == 1:
            return 137  # idealized rotating -CH3
        if h_count == 2 and degree == 2:
            return 23  # secondary -CH2-
        if h_count == 2 and degree == 1:
            return 93  # terminal =CH2
        if h_count == 1 and degree == 3:
            return 13  # tertiary >CH-
        if h_count == 1 and degree == 2:
            return 43  # aromatic / alkenyl =CH-
        if h_count == 1 and degree == 1:
            return 163  # terminal acetylenic #CH
        return None
    if el == "N":
        if h_count == 3 and degree == 1:
            return 137  # -NH3+
        if h_count == 2 and degree == 1:
            return 93  # planar -NH2 / amide
        if h_count == 2 and degree == 2:
            return 23  # >NH2+
        if h_count == 1 and degree == 2:
            return 43  # aromatic / amide >NH
        if h_count == 1 and degree == 3:
            return 13  # R3NH+
        return None
    if el == "O":
        if h_count == 1 and degree == 1:
            return 147  # rotating -OH
        return None
    if el == "B":
        if h_count == 3 and degree == 1:
            return 137
        if h_count == 2 and degree == 2:
            return 23
        if h_count == 1 and degree == 3:
            return 13
        return None
    if el == "S":
        if h_count == 1 and degree == 1:
            return 147  # -SH
        return None
    return None


def _build_hfix_lines(
    names: Sequence[str],
    elements: Sequence[str],
    counts: Sequence[int],
    graph: Mapping[str, Sequence[str]],
    *,
    skip_labels: frozenset[str] = frozenset(),
) -> tuple[list[str], dict[str, int]]:
    if (
        len(names) != len(counts)
        or len(names) != len(elements)
        or len(names) != len(set(names))
        or set(graph) != set(names)
        or any(type(v) is not int or not 0 <= v < 8 for v in counts)
    ):
        raise ReconstructionBlocked("hydrogen_model_and_bond_table_identity_mismatch")

    grouped: dict[int, list[str]] = defaultdict(list)
    expected: dict[str, int] = {}
    for name, elem, h_count in zip(names, elements, counts):
        if name in skip_labels:
            continue
        degree = len(graph[name])
        code = hfix_code_for_site(elem, h_count, degree)
        if code is None:
            continue
        grouped[code].append(name)
        expected[name] = HFIX_COUNTS[code]

    lines: list[str] = []
    for code in sorted(grouped):
        sites = grouped[code]
        # Wrap HFIX commands cleanly at <= 72 chars using separate HFIX lines (valid in all SHELXL versions).
        chunk: list[str] = []
        prefix = f"HFIX {code}"
        cur_len = len(prefix)
        for site in sites:
            if chunk and cur_len + 1 + len(site) > 72:
                lines.append(f"{prefix} {' '.join(chunk)}")
                chunk = [site]
                cur_len = len(prefix) + 1 + len(site)
            else:
                chunk.append(site)
                cur_len += 1 + len(site)
        if chunk:
            lines.append(f"{prefix} {' '.join(chunk)}")
    return lines, expected


def hfix_instructions_for_model(
    model: ResFile,
    counts: Sequence[int],
    graph: Mapping[str, Sequence[str]],
    *,
    skip_disordered_parts: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Build SHELXL HFIX instructions using true SFAC elements (eliminating X001 -> 'X' label-prefix bugs)."""
    heavy_atoms = [a for a in model.atoms if model.element_of(a) != "H"]
    names = [a.label for a in heavy_atoms]
    elements = [model.element_of(a) for a in heavy_atoms]
    skip = frozenset(
        a.label for a in heavy_atoms if skip_disordered_parts and a.part not in (None, 0)
    )
    return _build_hfix_lines(names, elements, counts, graph, skip_labels=skip)


def hfix_instructions(
    source_root: Path | None,
    names: Sequence[str],
    counts: Sequence[int],
    graph: Mapping[str, Sequence[str]],
    *,
    elements: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Pure-Python HFIX generator (backward-compatible signature; zero dynamic ``exec()``).

    When ``elements`` is provided, resolves element identity from ``elements`` (preferred).
    Otherwise extracts the alphabetical prefix of each atom name for legacy callers.
    """
    _ = source_root  # Retained for backward-compatible signature; no upstream exec() needed.
    if elements is None:
        inferred: list[str] = []
        for name in names:
            m = re.match(r"[A-Za-z]+", name)
            inferred.append(m.group(0) if m else "")
        elements = inferred
    return _build_hfix_lines(names, elements, counts, graph)


def hydro_request(model: ResFile) -> ElementInferenceRequest:
    atoms = model.atoms
    if len(atoms) > 20000 or any(model.element_of(a) == "H" for a in atoms):
        raise ReconstructionBlocked("hydrogen_stage_requires_bounded_nonhydrogen_template")
    z = [atomic_number(model.element_of(a)) for a in atoms]
    pos, z, _, _, _ = upstream_context(model, atoms, z, max_image_candidates=1_000_000, max_sites=20000)
    ids = [a.label for a in atoms] + [f"hydro-image-{i}" for i in range(len(z) - len(atoms))]
    return ElementInferenceRequest(tuple(ids), tuple(z), tuple(pos), main_site_count=len(atoms))


def _has_recommended_weight(model_path: Path) -> list[str] | None:
    lines = list(logical_lines(model_path))
    after = False
    weights: list[list[str]] = []
    for l in lines:
        if l.instruction == "END":
            after = True
            continue
        if after and l.instruction == "WGHT":
            weights.append(list(l.tokens[1:]))
    if (
        len(weights) == 1
        and 1 <= len(weights[0]) <= 6
        and all(math.isfinite(float(n)) for n in weights[0])
    ):
        return weights[0]
    return None


def write_hydrogen_input(
    model_path: Path,
    target: Path,
    *,
    hfix: Sequence[str] | None = None,
    apply_weight: bool = False,
    insert_anis: bool = False,
    ensure_h_in_sfac: bool = True,
    predicted_h_total: int = 0,
) -> list[str] | None:
    """Rewrite a SHELXL ``.res`` for ANIS, HFIX riding hydrogens, and/or recommended WGHT."""
    lines = list(logical_lines(model_path))
    after = False
    weights: list[list[str]] = []
    sfac_has_h = False
    z_value = 1.0
    for l in lines:
        if l.instruction == "END":
            after = True
            continue
        if after and l.instruction == "WGHT":
            weights.append(list(l.tokens[1:]))
        if not after and l.instruction == "SFAC":
            if any(tok.strip().upper() == "H" for tok in l.tokens[1:]):
                sfac_has_h = True
        if not after and l.instruction == "ZERR" and len(l.tokens) >= 2:
            try:
                z_value = max(1.0, float(l.tokens[1]))
            except ValueError:
                pass

    if apply_weight and (
        len(weights) != 1
        or not 1 <= len(weights[0]) <= 6
        or not all(math.isfinite(float(n)) for n in weights[0])
    ):
        raise ReconstructionBlocked("hydrogen_recommended_weight_missing_or_ambiguous")

    need_add_h = bool(ensure_h_in_sfac and hfix and not sfac_has_h)
    est_h_unit = max(1, int(round(max(1, predicted_h_total) * z_value)))

    out: list[str] = []
    inserted = False
    anis_inserted = False
    weight_used = False
    for l in lines:
        if l.instruction == "END":
            break
        if need_add_h and l.instruction == "SFAC":
            out.append(" ".join([*l.tokens, "H"]))
            continue
        if need_add_h and l.instruction == "UNIT":
            out.append(" ".join([*l.tokens, str(est_h_unit)]))
            continue
        if insert_anis and l.instruction == "ANIS":
            anis_inserted = True
            out.extend(l.raw_lines)
            continue
        if hfix is not None and l.instruction in ("BOND", "CONF", "HTAB"):
            continue
        if l.instruction in ("FVAR", "HKLF"):
            if insert_anis and not anis_inserted:
                out.append("ANIS")
                anis_inserted = True
            if hfix is not None and not inserted:
                out.extend([*hfix, "BOND $H", "CONF", "HTAB"])
                inserted = True
        if apply_weight and l.instruction == "WGHT":
            if weight_used:
                raise ReconstructionBlocked("hydrogen_multiple_active_weight_records")
            out.append("WGHT " + " ".join(weights[0]))
            weight_used = True
        else:
            out.extend(l.raw_lines)

    if apply_weight and not weight_used:
        raise ReconstructionBlocked("hydrogen_baseline_weight_missing")
    if hfix is not None and not inserted:
        raise ReconstructionBlocked("hydrogen_hfix_not_written")
    target.write_text("\n".join([*out, "END"]) + "\n", encoding="utf-8")
    return weights[0] if apply_weight else None


def run_hydrogen_stage(
    *,
    heavy,
    hkl: Path,
    adapter,
    repository: Path,
    workspace,
    request,
    cancel,
    deadline: float,
    clock: Callable[[], float],
    checkpoint: Callable[[], None],
    progress: Callable[[str, str], None],
    hydro_predictor=None,
):
    """Legacy published-hydrogen stage (now pure-Python SFAC-aware HFIX with zero exec())."""
    path = workspace.layout.root / "hydrogen-stage"
    path.mkdir()
    pins = dict(heavy.artifact_sha256s)
    if sha256_file(heavy.model_path) != pins.get(heavy.model_path.name):
        raise ReconstructionBlocked("hydrogen_heavy_template_changed")
    from crystalx_core.app.assets import resolve_crystalx_checkpoint, resolve_crystalx_source_root

    source = resolve_crystalx_source_root(repository) or (repository / "crystalx_engine/inference_repo")
    weights = (
        resolve_crystalx_checkpoint("hydro", repository=repository)
        or (source / "weights/crystalx-hydro.pth")
    )
    device = InferenceDevice(request.device)
    model = checked_res(heavy.model_path, allow_anisotropic=True)

    def refine(src: Path, role: str, *, riding=None):
        checkpoint()
        progress("shelxl", role)
        return refine_file(
            model_path=src,
            hkl_path=hkl,
            directory=path / role,
            adapter=adapter,
            cycles=16,
            isotropic=False,
            cancel=cancel,
            riding_h_counts=riding,
            timeout_s=min(request.cycle.trial_timeout_s, deadline - clock()),
        )

    bond = refine(heavy.model_path, "bond-listing")
    listing = bond.model_path.parent / "trial.lst"
    if sha256_file(listing) != dict(bond.artifact_sha256s).get("trial.lst"):
        raise ReconstructionBlocked("hydrogen_listing_changed")
    names = tuple(a.label for a in model.atoms)
    graph = listing_connectivity(listing, names)
    inp = hydro_request(model)
    if hydro_predictor is None:
        from crystalx_engine_apple_silicon.backend import AppleSiliconBackend

        hydro_predictor = AppleSiliconBackend(source, weights, expected_sha256=OFFICIAL_HYDRO_SHA256)
    checkpoint()
    progress("inference", "hydrogen-counts")
    prediction = hydro_predictor.predict_hydrogen_counts(inp, device=device)
    if (
        tuple(prediction["site_ids"]) != names
        or prediction["device"] != request.device
        or sha256_file(heavy.model_path) != model.sha256
    ):
        raise ReconstructionBlocked("hydrogen_inference_identity_changed")
    if weights.is_file() and sha256_file(weights) != OFFICIAL_HYDRO_SHA256:
        raise ReconstructionBlocked("hydrogen_inference_identity_changed")

    lines, expected = hfix_instructions_for_model(model, prediction["counts"], graph)
    workspace.write_json(
        "hydrogen-stage/prediction.json",
        {
            **prediction,
            "input_sha256": digest(inp),
            "source_model_sha256": model.sha256,
            "listing_sha256": sha256_file(listing),
            "bond_graph": graph,
            "hfix": lines,
            "hfix_counts_by_parent": expected,
            "hfix_mapping_mode": "pure_python_sfac_aware",
        },
    )
    assigned = path / "hfix.ins"
    write_hydrogen_input(
        heavy.model_path,
        assigned,
        hfix=lines,
        ensure_h_in_sfac=True,
        predicted_h_total=sum(expected.values()),
    )
    hydrated = refine(assigned, "hfix-refinement", riding=expected)
    weighted = path / "weighted.ins"
    weight = write_hydrogen_input(hydrated.raw_res_path, weighted, apply_weight=True)
    final = refine(weighted, "weight-refinement", riding=expected)
    checkpoint()
    stage = {
        "stage": "published_hydrogen",
        "weights_sha256": OFFICIAL_HYDRO_SHA256,
        "device_used": device.value,
        "heavy_parents": len(names),
        "predicted_h": sum(prediction["counts"]),
        "hfix_h": sum(expected.values()),
        "verified_riding_h": sum(expected.values()),
        "counts_agree_per_parent": all(
            expected.get(n, 0) == c for n, c in zip(names, prediction["counts"])
        ),
        "prediction_sha256": sha256_file(path / "prediction.json"),
        "weight_parameters": weight,
        "shelxl_cycles_per_stage": 16,
        "shelxl_calls": 3,
        "inference_calls": 1,
        "r1": final.r1,
        "wr2": final.wr2,
        "goof": final.goof,
        "parameters": final.n_parameters,
        "scientifically_validated": False,
    }
    workspace.write_json("hydrogen-stage/result.json", stage)
    return final, stage


def run_finishing_stage(
    *,
    heavy_model_path: Path,
    hkl: Path,
    adapter,
    repository: Path,
    workspace,
    policy: FinishingPolicy,
    device_str: str = "cpu",
    trial_timeout_s: float = 300.0,
    cancel=None,
    deadline: float | None = None,
    clock: Callable[[], float] | None = None,
    checkpoint: Callable[[], None] | None = None,
    progress: Callable[[str, str], None] | None = None,
    hydro_predictor=None,
    platon_adapter=None,
    enantiopure: bool = False,
    has_unmerged_friedel_pairs: bool | None = None,
) -> tuple[object, dict]:
    """Execute budgeted Stage 5 publication finishing: ANIS -> SFAC-aware HFIX -> WGHT -> ACTA -> checklist/PLATON."""
    import time as _time
    from crystalx_core.tools.runner import CancelToken

    cancel = cancel or CancelToken()
    clock = clock or _time.monotonic
    deadline = deadline if deadline is not None else clock() + trial_timeout_s * 6
    checkpoint = checkpoint or (lambda: None)
    progress = progress or (lambda _tool, _role: None)

    stage_dir = workspace.layout.root / "finishing-stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    shelxl_calls = 0
    inference_calls = 0

    def _refine(src: Path, role: str, *, isotropic: bool = False, riding: dict[str, int] | None = None):
        nonlocal shelxl_calls
        checkpoint()
        progress("shelxl", role)
        shelxl_calls += 1
        return refine_file(
            model_path=src,
            hkl_path=hkl,
            directory=stage_dir / role,
            adapter=adapter,
            cycles=policy.cycles_per_step,
            isotropic=isotropic,
            fourier_map=2,
            cancel=cancel,
            riding_h_counts=riding,
            allow_disorder=policy.allow_disorder,
            timeout_s=max(10.0, min(trial_timeout_s, deadline - clock())),
        )

    # Step 1: Global ANIS refinement (produces anisotropic ADPs + SHELXL connectivity table).
    current_src = heavy_model_path
    if policy.apply_anis:
        anis_ins = stage_dir / "anis.ins"
        write_hydrogen_input(current_src, anis_ins, insert_anis=True)
        anis_result = _refine(anis_ins, "01-anis", isotropic=False)
    else:
        anis_result = _refine(current_src, "01-bond-listing", isotropic=True)

    current_result = anis_result
    riding_expected: dict[str, int] | None = None
    hydrogen_summary: dict[str, object] = {"executed": False, "reason": "disabled"}

    # Step 2: SFAC-aware crystalx-hydro hydrogen count prediction + HFIX riding H refinement.
    if policy.place_hydrogens:
        anis_model = checked_res(
            anis_result.model_path,
            allow_anisotropic=True,
            allow_disorder=policy.allow_disorder,
        )
        already_has_h = any(anis_model.element_of(a) == "H" for a in anis_model.atoms)
        if already_has_h:
            hydrogen_summary = {"executed": False, "reason": "model_already_contains_hydrogens"}
        else:
            listing = anis_result.model_path.parent / "trial.lst"
            heavy_names = tuple(a.label for a in anis_model.atoms)
            graph = listing_connectivity(listing, heavy_names)
            from crystalx_core.app.assets import resolve_crystalx_checkpoint, resolve_crystalx_source_root

            source = resolve_crystalx_source_root(repository)
            weights = resolve_crystalx_checkpoint("hydro", repository=repository)
            predictor = hydro_predictor
            if predictor is None:
                if source is not None and weights is not None and weights.is_file():
                    from crystalx_engine_apple_silicon.backend import AppleSiliconBackend

                    predictor = AppleSiliconBackend(
                        source, weights, expected_sha256=OFFICIAL_HYDRO_SHA256
                    )
                elif policy.allow_hydrogen_skip_if_weights_missing:
                    hydrogen_summary = {
                        "executed": False,
                        "reason": "crystalx_hydro_weights_unavailable",
                    }
                else:
                    raise ReconstructionBlocked("hydrogen_weights_missing")

            if predictor is not None:
                inp = hydro_request(anis_model)
                device = InferenceDevice(device_str)
                checkpoint()
                progress("inference", "hydrogen-counts")
                prediction = predictor.predict_hydrogen_counts(inp, device=device)
                inference_calls += 1
                if tuple(prediction["site_ids"]) != heavy_names:
                    raise ReconstructionBlocked("hydrogen_inference_identity_changed")
                hfix_lines, expected = hfix_instructions_for_model(
                    anis_model,
                    prediction["counts"],
                    graph,
                    skip_disordered_parts=True,
                )
                workspace.write_json(
                    "finishing-stage/hydrogen-prediction.json",
                    {
                        **prediction,
                        "input_sha256": digest(inp),
                        "source_model_sha256": anis_model.sha256,
                        "bond_graph": graph,
                        "hfix": hfix_lines,
                        "hfix_counts_by_parent": expected,
                        "hfix_mapping_mode": "pure_python_sfac_aware",
                    },
                )
                if hfix_lines:
                    def _strip_hfix_atoms(
                        lines_in: Sequence[str],
                        expected_in: Mapping[str, int],
                        drop_labels: set[str],
                    ) -> tuple[list[str], dict[str, int]]:
                        drop_cf = {lbl.casefold() for lbl in drop_labels}
                        out_lines: list[str] = []
                        for ln in lines_in:
                            toks = ln.split()
                            if len(toks) >= 3 and toks[0].upper() == "HFIX":
                                kept = [t for t in toks[2:] if t.casefold() not in drop_cf]
                                if kept:
                                    out_lines.append(" ".join([toks[0], toks[1], *kept]))
                            else:
                                out_lines.append(ln)
                        out_exp = {k: v for k, v in expected_in.items() if k.casefold() not in drop_cf}
                        return out_lines, out_exp

                    def _parse_bad_afix_atoms(lst_path: Path) -> set[str]:
                        if not lst_path.is_file():
                            return set()
                        txt = lst_path.read_text(errors="replace")
                        return {
                            m.group(1).strip()
                            for m in re.finditer(
                                r"BAD\s+AFIX\s+\d+\s+CONNECTIVITY[^:]*:\s*(\S+)",
                                txt,
                                flags=re.IGNORECASE,
                            )
                        }

                    hfix_ins = stage_dir / "hfix.ins"
                    write_hydrogen_input(
                        anis_result.model_path,
                        hfix_ins,
                        hfix=hfix_lines,
                        ensure_h_in_sfac=True,
                        predicted_h_total=sum(expected.values()),
                    )
                    dropped_hfix: list[str] = []
                    hfix_fallback_reason: str | None = None
                    active_hfix = list(hfix_lines)
                    active_expected = dict(expected)
                    try:
                        current_result = _refine(
                            hfix_ins,
                            "02-hfix",
                            isotropic=not policy.apply_anis,
                            riding=active_expected,
                        )
                        riding_expected = active_expected
                    except Exception as exc:
                        bad_atoms = _parse_bad_afix_atoms(stage_dir / "02-hfix" / "trial.lst")
                        if bad_atoms:
                            dropped_hfix = sorted(bad_atoms)
                            active_hfix, active_expected = _strip_hfix_atoms(
                                active_hfix, active_expected, bad_atoms
                            )
                            if active_hfix:
                                hfix_retry_ins = stage_dir / "hfix_retry.ins"
                                write_hydrogen_input(
                                    anis_result.model_path,
                                    hfix_retry_ins,
                                    hfix=active_hfix,
                                    ensure_h_in_sfac=True,
                                    predicted_h_total=sum(active_expected.values()),
                                )
                                try:
                                    current_result = _refine(
                                        hfix_retry_ins,
                                        "02-hfix-retry",
                                        isotropic=not policy.apply_anis,
                                        riding=active_expected,
                                    )
                                    riding_expected = active_expected
                                except Exception as retry_exc:
                                    current_result = anis_result
                                    riding_expected = None
                                    hfix_fallback_reason = f"hfix_retry_failed:{type(retry_exc).__name__}"
                            else:
                                current_result = anis_result
                                riding_expected = None
                                hfix_fallback_reason = "all_hfix_atoms_incompatible_connectivity"
                        else:
                            current_result = anis_result
                            riding_expected = None
                            hfix_fallback_reason = f"hfix_failed:{type(exc).__name__}"

                    hydrogen_summary = {
                        "executed": True,
                        "predicted_h": int(sum(prediction["counts"])),
                        "placed_riding_h": int(sum(riding_expected.values())) if riding_expected else 0,
                        "hfix_lines": active_hfix if riding_expected else [],
                        "dropped_incompatible_hfix_atoms": dropped_hfix,
                        "fallback_to_anis": hfix_fallback_reason is not None,
                        "fallback_reason": hfix_fallback_reason,
                    }
                else:
                    hydrogen_summary = {
                        "executed": True,
                        "predicted_h": 0,
                        "placed_riding_h": 0,
                        "reason": "zero_hydrogens_predicted",
                    }

    # Step 3: Apply SHELXL recommended WGHT and run final unflagged L.S. + FMAP 2 + ACTA.
    applied_weight: list[str] | None = None
    if policy.apply_recommended_weight:
        rec_w = _has_recommended_weight(current_result.raw_res_path)
        if rec_w is not None:
            weighted_ins = stage_dir / "weighted.ins"
            applied_weight = write_hydrogen_input(
                current_result.raw_res_path,
                weighted_ins,
                apply_weight=True,
            )
            current_result = _refine(
                weighted_ins,
                "03-final-weighted",
                isotropic=not policy.apply_anis,
                riding=riding_expected,
            )

    # Step 4: Parse final listing, optional local PLATON checkCIF, and evaluate CompletionChecklist.
    final_lst = current_result.model_path.parent / "trial.lst"
    listing_obj = parse_lst_text(final_lst.read_text(errors="replace"), source=final_lst) if final_lst.is_file() else None
    platon_report = None
    platon_record = None
    if policy.run_platon_checkcif and platon_adapter is not None and current_result.cif_path is not None:
        from crystalx_core.validation.platon import run_platon_checkcif

        checkpoint()
        progress("platon", "checkcif")
        platon_dir = stage_dir / "04-platon"
        platon_dir.mkdir(parents=True, exist_ok=True)
        platon_report = run_platon_checkcif(
            cif_path=current_result.cif_path,
            fcf_path=current_result.fcf_path,
            workdir=platon_dir,
            adapter=platon_adapter,
            cancel=cancel,
        )
        platon_record = platon_report.to_record() if hasattr(platon_report, "to_record") else None

    abs_verdict = assess_absolute_structure(
        listing_obj,
        platon_report=platon_report,
        enantiopure=enantiopure,
        has_unmerged_friedel_pairs=has_unmerged_friedel_pairs,
    )
    final_model = checked_res(
        current_result.model_path,
        allow_anisotropic=True,
        allow_riding_h=riding_expected is not None,
        allow_disorder=policy.allow_disorder,
    )
    checklist = evaluate_completion_checklist(
        final_model,
        r1=current_result.r1,
        wr2=current_result.wr2,
        goof=current_result.goof,
        max_shift_su=listing_obj.max_shift_su if listing_obj is not None else None,
        n_reflections=current_result.n_reflections,
        n_parameters=current_result.n_parameters,
        absolute_structure=abs_verdict,
    )
    stage_record = {
        "stage": "finishing_stage",
        "policy": policy.to_dict(),
        "shelxl_calls": shelxl_calls,
        "inference_calls": inference_calls,
        "anis_applied": policy.apply_anis,
        "hydrogen": hydrogen_summary,
        "weight_parameters": applied_weight,
        "r1": current_result.r1,
        "wr2": current_result.wr2,
        "goof": current_result.goof,
        "n_reflections": current_result.n_reflections,
        "n_parameters": current_result.n_parameters,
        "max_shift_su": listing_obj.max_shift_su if listing_obj is not None else None,
        "final_model_path": str(current_result.model_path),
        "final_cif_path": str(current_result.cif_path) if current_result.cif_path else None,
        "final_fcf_path": str(current_result.fcf_path) if current_result.fcf_path else None,
        "absolute_structure": abs_verdict.to_dict(),
        "completion_checklist": checklist.to_dict(),
        "platon": platon_record,
        "scientifically_validated": False,
    }
    workspace.write_json("finishing-stage/result.json", stage_record)
    return current_result, stage_record
