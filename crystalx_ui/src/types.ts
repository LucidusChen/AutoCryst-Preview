export interface DemoCatalogItem {
  id: string;
  cod_id: string;
  title: string;
  elements: string[];
  space_group: string;
  supports_graphai: boolean;
  recommended_strategy: string;
  description: string;
  available: boolean;
}

export interface Capabilities {
  version: string;
  tools_usable: string[];
  graphai_10_v1_ready: boolean;
  crystalx_weights_ready: boolean;
  crystalx_hydro_ready: boolean;
  mps_available: boolean;
  gemmi_available: boolean;
  demos: DemoCatalogItem[];
}

export interface UnitCell {
  a: number;
  b: number;
  c: number;
  alpha: number;
  beta: number;
  gamma: number;
  volume: number;
  frac_to_cart: number[][];
}

export interface ChiralityPrecheck {
  compatibility: string;
  is_centrosymmetric: boolean;
  is_sohncke: boolean;
  blocked_under_enantiopure: boolean;
  warning: string | null;
  proper_subgroup_hm: string | null;
  proper_subgroup_latt: number | null;
  proper_subgroup_symm: string[];
  candidate_twin_laws: string[];
}

export interface DataDiagnosis {
  project_id: string;
  label: string;
  ins_filename: string;
  hkl_filename: string;
  has_initial_res: boolean;
  cell: UnitCell | null;
  latt: number | null;
  symm: string[];
  sfac: string[];
  unit: number[];
  hklf_format: number | null;
  n_reflections: number;
  n_friedel_pairs: number;
  has_unmerged_friedel: boolean;
  chirality: ChiralityPrecheck;
  gwen_suitable?: boolean;
  gwen_heavy_share?: number;
  gwen_heavy_elements?: string[];
  gwen_reason?: string;
  recommended_strategies: string[];
  warnings: string[];
}

export interface EllipsoidData {
  radii_50pct: [number, number, number];
  axes: number[][];
  eigenvalues: [number, number, number];
  is_npd: boolean;
}

export interface AtomData {
  id: string;
  label: string;
  element: string;
  atomic_number: number;
  frac: [number, number, number];
  cart: [number, number, number];
  occupancy: number;
  occupancy_code: number;
  part: number;
  is_anisotropic: boolean;
  u_iso: number;
  u_ij: number[] | null;
  ellipsoid: EllipsoidData | null;
  symop_index: number;
  is_asymmetric: boolean;
  is_metal: boolean;
  is_heavy_atom: boolean;
  confidence: number | null;
  top_predictions: Array<{ element: string; probability: number }>;
  color_hex: string;
  covalent_radius: number;
  display_radius: number;
}

export interface BondData {
  a: string;
  b: string;
  length_angstrom: number;
  is_metal_coord: boolean;
  part: number;
}

export interface QPeakData {
  id: string;
  label: string;
  height_e_a3: number;
  frac: [number, number, number];
  cart: [number, number, number];
  nearest_atom: string | null;
  nearest_distance: number | null;
  category: string;
  ledger_status: string;
  rounds_seen: number;
}

export interface RevisionSummary {
  id: string;
  label: string;
  kind: 'initial' | 'cycle' | 'finishing' | 'manual';
  r1: number | null;
  wr2: number | null;
  goof: number | null;
  n_non_h: number | null;
  n_h: number | null;
}

export interface ChecklistItem {
  code: string;
  status: 'pass' | 'warn' | 'fail' | 'not_applicable';
  value: unknown;
  threshold: string;
  detail: string;
}

export interface CompletionChecklist {
  ready_for_finishing: boolean;
  ready_for_checkcif: boolean;
  items: ChecklistItem[];
  blocking_codes: string[];
  warning_codes: string[];
  scientifically_validated: boolean;
}

export interface ScenePayload {
  run_id: string;
  revision_id: string;
  mode: 'asymmetric' | 'molecule' | 'packing';
  unit_cell: UnitCell;
  symmetry: {
    latt: number | null;
    symm: string[];
    is_centrosymmetric: boolean;
    compatibility: string;
    operator_count: number;
  };
  sfac: string[];
  atoms: AtomData[];
  bonds: BondData[];
  q_peaks: QPeakData[];
  metrics: {
    r1?: number | null;
    r1_all?: number | null;
    wr2?: number | null;
    goof?: number | null;
    max_shift_su?: number | null;
    n_parameters?: number | null;
    n_restraints?: number | null;
    residual_max?: number | null;
    residual_min?: number | null;
    n_non_h?: number;
    n_h?: number;
    n_aniso?: number;
    n_npd?: number;
    flack_x?: number | null;
    flack_su?: number | null;
    hooft_y?: number | null;
    hooft_su?: number | null;
    absolute_structure_status?: string | null;
  };
  checklist: CompletionChecklist | null;
  revisions: RevisionSummary[];
  has_density_source: boolean;
  has_confidence: boolean;
  scientifically_validated: boolean;
}

export interface DensityGridPayload {
  run_id: string;
  revision_id: string;
  map_type: 'fofc' | '2fofc';
  source: string;
  nx: number;
  ny: number;
  nz: number;
  mean: number;
  sigma: number;
  min_val: number;
  max_val: number;
  frac_to_cart: number[][];
  values_b64_f32: string;
}

export interface RunListItem {
  run_id: string;
  label: string;
  strategy: string | null;
  phase: string;
  stop_code: string | null;
  round: number;
  r1: number | null;
  wr2: number | null;
  goof: number | null;
  ready_for_checkcif: boolean | null;
}

export interface GWENShellRecord {
  shell: number;
  role: string;
  d_min_a: number | null;
  atoms_before: number;
  proposed_new: number;
  pruned_high_u: number;
  atoms_after: number;
  r1: number | null;
  wr2: number | null;
  r_work_calc: number | null;
  r_free_calc: number | null;
  mean_fom: number | null;
  mean_sigma_a: number | null;
  accepted: boolean;
  reason: string;
}

export interface GWENVoidCluster {
  cluster_id: string;
  centroid_frac: [number, number, number];
  centroid_cart: [number, number, number];
  n_peaks: number;
  max_height_sigma: number;
  max_height_e_a3: number;
  bounding_radius_a: number;
  nearest_skeleton_atom: string | null;
  nearest_skeleton_distance_a: number | null;
  estimated_electrons: number;
  classification: string;
  recommended_action: string;
}

export interface GWENVoidReport {
  schema: string;
  disconnected_peak_count: number;
  void_cluster_count: number;
  total_estimated_void_electrons: number;
  policy: string;
  clusters: GWENVoidCluster[];
  scientifically_validated: boolean;
}

export interface GWENSummary {
  schema: string;
  nuclei_finder_used: string;
  heavy_atom_share: number;
  heavy_elements: string[];
  nuclei_count: number;
  final_atom_count: number;
  trailing_q_peak_count: number;
  final_r1: number | null;
  final_r_free_calc: number | null;
  shells: GWENShellRecord[];
  void_clusters: GWENVoidCluster[];
  total_estimated_void_electrons: number;
  anchor_pseudo_symmetry?: {
    has_extra_improper?: boolean;
    space_group_is_centrosymmetric?: boolean;
    polar_axes?: string[];
  } | null;
  scientifically_validated: boolean;
}

export interface RunSnapshot {
  run_id: string;
  label: string;
  strategy: string | null;
  phase: string;
  live_stage?: string;
  elapsed_s?: number;
  live_log_source?: string;
  live_log_tail?: string[];
  stop_code: string | null;
  stop_detail: string | null;
  round: number;
  inference_calls: number;
  tool_calls: number;
  device_used: string | null;
  engine_used: string | null;
  baseline: {
    r1?: number;
    wr2?: number;
    goof?: number;
  } | null;
  history: Array<{
    round?: number;
    r1?: number;
    wR2?: number;
    wr2?: number;
    goof?: number;
    decision?: string;
    added_peaks?: number;
    demoted_sites?: number;
  }>;
  initial_evidence: Record<string, unknown> | null;
  gwen_summary?: GWENSummary | null;
  gwen_void_report?: GWENVoidReport | null;
  finishing: {
    r1?: number;
    wr2?: number;
    goof?: number;
    max_shift_su?: number;
    anis_applied?: boolean;
    hydrogen?: {
      executed?: boolean;
      predicted_h?: number;
      placed_riding_h?: number;
      hfix_lines?: string[];
      dropped_incompatible_hfix_atoms?: string[];
    };
    weight_parameters?: string[];
    completion_checklist?: CompletionChecklist;
  } | null;
  revisions: RevisionSummary[];
  events: Array<{ ts?: string; kind?: string; message?: string }>;
  scientifically_validated: boolean;
}

export interface PlatonAlert {
  code: string;
  alert_type: number;
  level: 'A' | 'B' | 'C' | 'G' | string;
  message: string;
  related_atoms: string[];
}

export interface PlatonResult {
  executed: boolean;
  status: string;
  counts: Record<string, number>;
  alerts: PlatonAlert[];
  hooft?: {
    y?: number | null;
    su?: number | null;
    p2_true?: number | null;
    p3_true?: number | null;
    p3_rac_twin?: number | null;
    p3_false?: number | null;
    bijvoet_pairs?: number | null;
  } | null;
  summary_text?: string | null;
  scientifically_validated: boolean;
}

export interface CreateRunPayload {
  project_id: string;
  label: string;
  strategy: 'graphai' | 'gwen' | 'shelxt' | 'shelxs' | 'shelxd';
  small_method?: 'direct' | 'patterson';
  find_sites?: number;
  phasing_timeout_s?: number;
  graphai_model: '10-v1' | '20-v1-A' | '20-v1-B';
  graphai_cycles: number;
  graphai_random_starts: number;
  gwen_max_shells?: number;
  gwen_nuclei_finder?: 'auto' | 'patterson_fft' | 'shelxs_patt' | 'shelxd';
  gwen_max_new_peaks_per_shell?: number;
  growth_engine: 'ledger_v1' | 'legacy';
  max_rounds: number;
  cross_validate_growth: boolean;
  finishing_stage: boolean;
  finishing_place_hydrogens: boolean;
  finishing_run_platon: boolean;
  metal_only: boolean;
  device: 'auto' | 'cpu' | 'mps';
  prior: {
    enantiopure: boolean | null;
    amino_acid_hand: 'L' | 'D' | '' | null;
    declared_elements: string[];
    anchor_elements: string[];
    free_text_notes: string;
  };
}

export interface EditActionPayload {
  action:
    | 'reassign_element'
    | 'delete_atoms'
    | 'promote_q_peak'
    | 'split_disorder'
    | 'invert_hand'
    | 'toggle_anis'
    | 'refine'
    | 'finishing'
    | 'crystalx_assign';
  base_revision: string;
  atom_labels?: string[];
  q_label?: string | null;
  new_element?: string | null;
  template_name?: string | null;
  cycles?: number;
  place_hydrogens?: boolean;
}
