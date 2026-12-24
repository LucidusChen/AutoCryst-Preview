"""Strict Pydantic v2 schemas for the CrystalX Scientific Crystallography Workbench API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class CapabilitiesResponse(BaseModel):
    version: str
    tools_usable: list[str]
    graphai_10_v1_ready: bool
    crystalx_weights_ready: bool
    crystalx_hydro_ready: bool
    mps_available: bool
    gemmi_available: bool
    demos: list[dict[str, Any]]


class UnitCellDTO(BaseModel):
    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    volume: float
    frac_to_cart: list[list[float]]  # 3x3 matrix


class ChiralityPrecheckDTO(BaseModel):
    compatibility: str
    is_centrosymmetric: bool
    is_sohncke: bool
    blocked_under_enantiopure: bool
    warning: str | None = None
    proper_subgroup_hm: str | None = None
    proper_subgroup_latt: int | None = None
    proper_subgroup_symm: list[str] = Field(default_factory=list)
    candidate_twin_laws: list[str] = Field(default_factory=list)


class DataDiagnosisDTO(BaseModel):
    project_id: str
    label: str
    ins_filename: str
    hkl_filename: str
    has_initial_res: bool = False
    cell: UnitCellDTO | None = None
    latt: int | None = None
    symm: list[str] = Field(default_factory=list)
    sfac: list[str] = Field(default_factory=list)
    unit: list[float] = Field(default_factory=list)
    hklf_format: int | None = None
    n_reflections: int = 0
    n_friedel_pairs: int = 0
    has_unmerged_friedel: bool = False
    chirality: ChiralityPrecheckDTO
    gwen_suitable: bool = False
    gwen_heavy_share: float = 0.0
    gwen_heavy_elements: list[str] = Field(default_factory=list)
    gwen_reason: str = ""
    recommended_strategies: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ChemicalPriorRequest(BaseModel):
    enantiopure: bool | None = None
    amino_acid_hand: Literal["L", "D", ""] | None = None
    declared_elements: list[str] = Field(default_factory=list)
    anchor_elements: list[str] = Field(default_factory=list)
    free_text_notes: str = ""


class CreateRunRequest(BaseModel):
    project_id: str
    label: str = "workbench-run"
    strategy: Literal["graphai", "gwen", "shelxt", "shelxs", "shelxd"] = "graphai"
    small_method: Literal["direct", "patterson"] = "direct"
    find_sites: int = Field(default=16, ge=1, le=200)
    phasing_timeout_s: float = Field(default=900.0, ge=30.0, le=3600.0)
    graphai_model: Literal["10-v1", "20-v1-A", "20-v1-B"] = "10-v1"
    graphai_cycles: int = Field(default=6, ge=1, le=20)
    graphai_random_starts: int = Field(default=4, ge=0, le=16)
    gwen_max_shells: int = Field(default=12, ge=1, le=24)
    gwen_nuclei_finder: Literal["auto", "patterson_fft", "shelxs_patt", "shelxd"] = "auto"
    gwen_max_new_peaks_per_shell: int = Field(default=24, ge=1, le=120)
    growth_engine: Literal["ledger_v1", "legacy"] = "ledger_v1"
    max_rounds: int = Field(default=10, ge=1, le=25)
    cross_validate_growth: bool = False
    finishing_stage: bool = True
    finishing_place_hydrogens: bool = True
    finishing_run_platon: bool = False
    metal_only: bool = False
    device: Literal["auto", "cpu", "mps"] = "cpu"
    prior: ChemicalPriorRequest = Field(default_factory=ChemicalPriorRequest)


class EllipsoidDTO(BaseModel):
    radii_50pct: list[float]  # [r1, r2, r3] in Angstrom (50% probability ORTEP)
    axes: list[list[float]]  # 3x3 orthonormal columns, det = +1
    eigenvalues: list[float]  # [lam1, lam2, lam3] in A^2
    is_npd: bool


class AtomDTO(BaseModel):
    id: str
    label: str
    element: str
    atomic_number: int
    frac: list[float]
    cart: list[float]
    occupancy: float
    occupancy_code: float
    part: int
    is_anisotropic: bool
    u_iso: float
    u_ij: list[float] | None = None
    ellipsoid: EllipsoidDTO | None = None
    symop_index: int = 0
    is_asymmetric: bool = True
    is_metal: bool = False
    is_heavy_atom: bool = False
    confidence: float | None = None
    top_predictions: list[dict[str, Any]] = Field(default_factory=list)
    color_hex: str
    covalent_radius: float
    display_radius: float


class BondDTO(BaseModel):
    a: str
    b: str
    length_angstrom: float
    is_metal_coord: bool = False
    part: int = 0


class QPeakDTO(BaseModel):
    id: str
    label: str
    height_e_a3: float
    frac: list[float]
    cart: list[float]
    nearest_atom: str | None = None
    nearest_distance: float | None = None
    category: str = "unclassified"
    ledger_status: str = "listed"
    rounds_seen: int = 1


class RevisionSummaryDTO(BaseModel):
    id: str
    label: str
    kind: Literal["initial", "cycle", "finishing", "manual"]
    r1: float | None = None
    wr2: float | None = None
    goof: float | None = None
    n_non_h: int | None = None
    n_h: int | None = None


class SceneResponse(BaseModel):
    run_id: str
    revision_id: str
    mode: Literal["asymmetric", "molecule", "packing"]
    unit_cell: UnitCellDTO
    symmetry: dict[str, Any]
    sfac: list[str]
    atoms: list[AtomDTO]
    bonds: list[BondDTO]
    q_peaks: list[QPeakDTO]
    metrics: dict[str, Any]
    checklist: dict[str, Any] | None = None
    revisions: list[RevisionSummaryDTO]
    has_density_source: bool = False
    has_confidence: bool = False
    scientifically_validated: bool = False


class DensityGridResponse(BaseModel):
    run_id: str
    revision_id: str
    map_type: Literal["fofc", "2fofc"]
    source: str
    nx: int
    ny: int
    nz: int
    mean: float
    sigma: float
    min_val: float
    max_val: float
    frac_to_cart: list[list[float]]
    values_b64_f32: str


class EditActionRequest(BaseModel):
    action: Literal[
        "reassign_element",
        "delete_atoms",
        "promote_q_peak",
        "split_disorder",
        "invert_hand",
        "toggle_anis",
        "refine",
        "finishing",
        "crystalx_assign",
    ]
    base_revision: str = "latest"
    atom_labels: list[str] = Field(default_factory=list)
    q_label: str | None = None
    new_element: str | None = None
    template_name: str | None = None
    cycles: int = Field(default=6, ge=1, le=30)
    apply_weight: bool = False
    place_hydrogens: bool = True
    run_platon: bool = False


class PlatonAlertDTO(BaseModel):
    code: str
    alert_type: int
    level: str
    message: str
    related_atoms: list[str] = Field(default_factory=list)


class PlatonResultDTO(BaseModel):
    executed: bool
    status: str
    counts: dict[str, int] = Field(default_factory=dict)
    alerts: list[PlatonAlertDTO] = Field(default_factory=list)
    hooft: dict[str, Any] | None = None
    summary_text: str | None = None
    scientifically_validated: bool = False
