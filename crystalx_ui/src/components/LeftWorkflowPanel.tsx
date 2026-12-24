import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FileUp,
  FlaskConical,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  XCircle,
} from 'lucide-react';
import type {
  Capabilities,
  CreateRunPayload,
  DataDiagnosis,
  PlatonResult,
  QPeakData,
  RunListItem,
  RunSnapshot,
  ScenePayload,
} from '../types';
import { api } from '../api';
import { ConvergenceChart } from './ConvergenceChart';

interface Props {
  activeTab: 'setup' | 'solve' | 'publish';
  onTabChange: (t: 'setup' | 'solve' | 'publish') => void;
  capabilities: Capabilities | null;
  project: DataDiagnosis | null;
  runs: RunListItem[];
  activeRun: RunSnapshot | null;
  scene: ScenePayload | null;
  platonResult: PlatonResult | null;
  busy: boolean;
  onUploadFiles: (ins: File, hkl: File, label: string) => void;
  onLoadDemo: (demoId: string) => void;
  onPriorChange: (enantiopure: boolean | null, aminoHand: 'L' | 'D' | '') => void;
  onApplySubgroup: () => void;
  onApplyComposition: (elements: string[], enantiopure: boolean | null, aminoHand: 'L' | 'D' | '') => void;
  onLaunchRun: (payload: CreateRunPayload) => void;
  onCancelRun: () => void;
  onSelectRun: (runId: string) => void;
  onSelectQPeak: (q: QPeakData) => void;
  onPromoteQPeak: (qLabel: string, el: string) => void;
  onRunFinishing: () => void;
  onRunPlaton: () => void;
  onJumpToAtoms: (labels: string[]) => void;
  onFocusCart: (cart: [number, number, number]) => void;
}

export const LeftWorkflowPanel: React.FC<Props> = ({
  activeTab,
  onTabChange,
  capabilities,
  project,
  runs,
  activeRun,
  scene,
  platonResult,
  busy,
  onUploadFiles,
  onLoadDemo,
  onPriorChange,
  onApplySubgroup,
  onApplyComposition,
  onLaunchRun,
  onCancelRun,
  onSelectRun,
  onSelectQPeak,
  onPromoteQPeak,
  onRunFinishing,
  onRunPlaton,
  onJumpToAtoms,
  onFocusCart,
}) => {
  const [insFile, setInsFile] = useState<File | null>(null);
  const [hklFile, setHklFile] = useState<File | null>(null);
  const [uploadLabel, setUploadLabel] = useState<string>('');

  // Solve config state
  const [strategy, setStrategy] = useState<'graphai' | 'gwen' | 'shelxt' | 'shelxs' | 'shelxd'>('graphai');
  const [smallMethod, setSmallMethod] = useState<'direct' | 'patterson'>('patterson');
  const [findSites, setFindSites] = useState<number>(12);
  const [gwenMaxShells, setGwenMaxShells] = useState<number>(12);
  const [gwenNucleiFinder, setGwenNucleiFinder] = useState<'auto' | 'patterson_fft' | 'shelxs_patt' | 'shelxd'>('auto');
  const [gwenPeaksPerShell, setGwenPeaksPerShell] = useState<number>(24);
  const [phasingTimeout, setPhasingTimeout] = useState<number>(900);
  const [growthEngine, setGrowthEngine] = useState<'ledger_v1' | 'legacy'>('ledger_v1');
  const [maxRounds, setMaxRounds] = useState<number>(12);
  const [crossVal, setCrossVal] = useState<boolean>(false);
  const [finishing, setFinishing] = useState<boolean>(true);
  const [placeH, setPlaceH] = useState<boolean>(true);
  const [enantiopure, setEnantiopure] = useState<boolean>(false);
  const [aminoHand, setAminoHand] = useState<'L' | 'D' | ''>('');
  const [sfacInput, setSfacInput] = useState<string>('');

  React.useEffect(() => {
    if (!project) return;
    setSfacInput(project.sfac.join(' '));
  }, [project?.project_id, project?.sfac.join(' ')]);

  React.useEffect(() => {
    if (!project) return;
    if (!project.chirality.is_centrosymmetric && strategy === 'graphai') {
      setStrategy(project.gwen_suitable ? 'gwen' : 'shelxt');
    } else if (strategy === 'gwen' && !project.gwen_suitable) {
      setStrategy(project.chirality.is_centrosymmetric ? 'graphai' : 'shelxt');
    }
  }, [project?.project_id, project?.chirality.is_centrosymmetric, project?.gwen_suitable]);

  const handleToggleEnantiopure = (checked: boolean) => {
    setEnantiopure(checked);
    if (project) {
      onPriorChange(checked ? true : null, aminoHand);
    }
  };

  const handleSubmitComposition = () => {
    if (!project) return;
    const tokens = sfacInput
      .split(/[\s,;]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (tokens.length === 0) return;
    onApplyComposition(tokens, enantiopure ? true : null, aminoHand);
  };

  const handleStartSolve = () => {
    if (!project) return;
    let effectiveStrategy = strategy;
    if (effectiveStrategy === 'graphai' && !project.chirality.is_centrosymmetric) {
      effectiveStrategy = project.gwen_suitable ? 'gwen' : 'shelxt';
    }
    if (effectiveStrategy === 'gwen' && !project.gwen_suitable) {
      effectiveStrategy = project.chirality.is_centrosymmetric ? 'graphai' : 'shelxt';
    }
    onLaunchRun({
      project_id: project.project_id,
      label: project.label.slice(0, 42),
      strategy: effectiveStrategy,
      small_method: smallMethod,
      find_sites: findSites,
      phasing_timeout_s: phasingTimeout,
      graphai_model: '10-v1',
      graphai_cycles: 6,
      graphai_random_starts: 4,
      gwen_max_shells: gwenMaxShells,
      gwen_nuclei_finder: gwenNucleiFinder,
      gwen_max_new_peaks_per_shell: gwenPeaksPerShell,
      growth_engine: growthEngine,
      max_rounds: maxRounds,
      cross_validate_growth: crossVal,
      finishing_stage: finishing,
      finishing_place_hydrogens: placeH,
      finishing_run_platon: false,
      metal_only: false,
      device: 'cpu',
      prior: {
        enantiopure: enantiopure ? true : null,
        amino_acid_hand: aminoHand || null,
        declared_elements: project.sfac,
        anchor_elements: [],
        free_text_notes: '',
      },
    });
  };

  const formatElapsed = (sec?: number) => {
    if (sec == null) return '00:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };

  const isRunning = activeRun != null && ['queued', 'running'].includes(activeRun.phase);
  const checklist = scene?.checklist ?? activeRun?.finishing?.completion_checklist ?? null;

  return (
    <aside className="panel panel-left">
      <div className="step-tabs">
        <button className={`step-tab ${activeTab === 'setup' ? 'active' : ''}`} onClick={() => onTabChange('setup')}>
          1. Data &amp; Prior
        </button>
        <button className={`step-tab ${activeTab === 'solve' ? 'active' : ''}`} onClick={() => onTabChange('solve')}>
          2. Solve &amp; Q
        </button>
        <button className={`step-tab ${activeTab === 'publish' ? 'active' : ''}`} onClick={() => onTabChange('publish')}>
          3. Finish &amp; CIF
        </button>
      </div>

      <div className="panel-scroll">
        {/* ================= STEP 1: DATA & PRIOR ================= */}
        {activeTab === 'setup' && (
          <div className="stack">
            <div className="sub-card">
              <div className="sub-title">
                <FileUp size={13} /> Upload Diffraction Dataset (.ins + .hkl)
              </div>
              <div className="file-inputs">
                <label className="file-drop">
                  <span>{insFile ? insFile.name : 'Choose .ins file'}</span>
                  <input
                    type="file"
                    accept=".ins,.res"
                    onChange={(e) => setInsFile(e.target.files?.[0] ?? null)}
                  />
                </label>
                <label className="file-drop">
                  <span>{hklFile ? hklFile.name : 'Choose .hkl file'}</span>
                  <input
                    type="file"
                    accept=".hkl"
                    onChange={(e) => setHklFile(e.target.files?.[0] ?? null)}
                  />
                </label>
              </div>
              <div className="row-inline">
                <input
                  type="text"
                  placeholder="Optional dataset label"
                  className="input-sm"
                  value={uploadLabel}
                  onChange={(e) => setUploadLabel(e.target.value)}
                />
                <button
                  disabled={!insFile || !hklFile || busy}
                  className="btn-primary btn-sm"
                  onClick={() => {
                    if (insFile && hklFile) onUploadFiles(insFile, hklFile, uploadLabel);
                  }}
                >
                  Load
                </button>
              </div>
            </div>

            <div className="sub-card">
              <div className="sub-title">
                <FlaskConical size={13} /> Public COD Benchmark Demos
              </div>
              <div className="demo-list">
                {(capabilities?.demos ?? []).map((d) => (
                  <button
                    key={d.id}
                    disabled={!d.available || busy}
                    className={`demo-card ${project?.label === d.title ? 'active' : ''}`}
                    onClick={() => onLoadDemo(d.id)}
                  >
                    <div className="demo-card-head">
                      <strong>{d.title}</strong>
                      <span className="pill-info">{d.space_group}</span>
                    </div>
                    <div className="demo-card-desc">{d.description}</div>
                  </button>
                ))}
              </div>
            </div>

            {project && (
              <>
                <div className="sub-card">
                  <div className="sub-title">Data Diagnosis · {project.ins_filename}</div>
                  <div className="kv-grid">
                    <span>Unit Cell</span>
                    <code>
                      {project.cell
                        ? `${project.cell.a.toFixed(2)} ${project.cell.b.toFixed(2)} ${project.cell.c.toFixed(2)} Å`
                        : 'Missing'}
                    </code>
                    <span>Angles / Vol</span>
                    <code>
                      {project.cell
                        ? `${project.cell.alpha.toFixed(1)}° ${project.cell.beta.toFixed(1)}° ${project.cell.gamma.toFixed(1)}° (${project.cell.volume.toFixed(0)} Å³)`
                        : '—'}
                    </code>
                    <span>SFAC</span>
                    <code>{project.sfac.join(' ') || '—'}</code>
                    <span>Reflections</span>
                    <code>
                      {project.n_reflections.toLocaleString()} ({project.n_friedel_pairs} Friedel)
                    </code>
                    <span>Symmetry</span>
                    <code>
                      LATT {project.latt ?? '?'} · {project.chirality.is_centrosymmetric ? 'Centro' : 'Non-centro'} (
                      {project.chirality.compatibility})
                    </code>
                    <span>GWEN Heavy Share</span>
                    <code>
                      {project.gwen_suitable
                        ? `${((project.gwen_heavy_share ?? 0) * 100).toFixed(1)}% (${(project.gwen_heavy_elements ?? []).join(', ')}) · Ready`
                        : `${((project.gwen_heavy_share ?? 0) * 100).toFixed(1)}% · No Z≥15 in SFAC`}
                    </code>
                  </div>

                  {/* Declared Elements (SFAC Chemical Prior) — unlocks GWEN when vendor .ins omits metals */}
                  <div className="field-label" style={{ marginTop: 8 }}>
                    <span>Declared Elements (SFAC Prior)</span>
                    <div className="row-inline" style={{ marginTop: 4 }}>
                      <input
                        type="text"
                        className="input-sm"
                        style={{ flex: 1 }}
                        value={sfacInput}
                        onChange={(e) => setSfacInput(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            handleSubmitComposition();
                          }
                        }}
                        placeholder="e.g. C H N O Ag S F"
                      />
                      <button
                        type="button"
                        disabled={busy || !sfacInput.trim()}
                        className="btn-secondary btn-xs"
                        onClick={handleSubmitComposition}
                      >
                        Apply SFAC
                      </button>
                    </div>
                  </div>

                  {!project.gwen_suitable && (
                    <div className="alert-strip alert-warn">
                      <AlertTriangle size={13} />
                      <span>
                        GWEN is locked because the raw <code>.ins</code> SFAC contains no heavy element (Z≥15). Add expected metals/heavy elements above (e.g. <code>Ag S F</code> or <code>Zn I</code>) and click <b>Apply SFAC</b> to unlock GWEN.
                      </span>
                    </div>
                  )}

                  {/* Chemical Prior & Sohncke Chirality Guard */}
                  <div className="prior-row">
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={enantiopure}
                        onChange={(e) => handleToggleEnantiopure(e.target.checked)}
                      />
                      <span>Enantiopure sample (Sohncke guard)</span>
                    </label>
                    {enantiopure && (
                      <select
                        className="input-xs"
                        value={aminoHand}
                        onChange={(e) => {
                          const h = e.target.value as 'L' | 'D' | '';
                          setAminoHand(h);
                          onPriorChange(true, h);
                        }}
                      >
                        <option value="">Any hand</option>
                        <option value="L">L-amino acid</option>
                        <option value="D">D-amino acid</option>
                      </select>
                    )}
                  </div>

                  {project.chirality.blocked_under_enantiopure && (
                    <div className="alert-strip alert-danger">
                      <ShieldAlert size={15} />
                      <div className="alert-body">
                        <div>{project.chirality.warning}</div>
                        {project.chirality.proper_subgroup_latt != null && (
                          <button disabled={busy} className="btn-primary btn-xs" onClick={onApplySubgroup}>
                            Apply Proper Chiral Subgroup ({project.chirality.proper_subgroup_hm})
                          </button>
                        )}
                      </div>
                    </div>
                  )}

                  {project.warnings.map((w, idx) => (
                    <div key={idx} className="alert-strip alert-warn">
                      <AlertTriangle size={13} />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>

                <div className="sub-card">
                  <div className="sub-title">
                    <Cpu size={13} /> Phasing &amp; Refinement Configuration
                  </div>
                  <label className="field-label">
                    Initial Phasing Engine
                    <select
                      className="input-sm"
                      value={strategy}
                      onChange={(e) => setStrategy(e.target.value as typeof strategy)}
                    >
                      <option value="gwen" disabled={!project.gwen_suitable}>
                        GWEN · Heavy-Atom Nuclei Expansion (Sim/Read σA · Centro &amp; Non-Centro)
                      </option>
                      <option value="graphai" disabled={!project.chirality.is_centrosymmetric || !capabilities?.graphai_10_v1_ready}>
                        GraPhAI-10-v1 Neural (MPS · Zero-SHELXT · Centro)
                      </option>
                      <option value="shelxt">SHELXT Intrinsic Phasing</option>
                      <option value="shelxs">SHELXS (Direct / Heavy-Atom Patterson)</option>
                      <option value="shelxd">SHELXD (Dual-Space / Heavy-Atom PATS)</option>
                    </select>
                  </label>

                  {strategy === 'gwen' && (
                    <div className="row-inline">
                      <label className="field-label">
                        Nuclei Finder
                        <select
                          className="input-sm"
                          value={gwenNucleiFinder}
                          onChange={(e) => setGwenNucleiFinder(e.target.value as typeof gwenNucleiFinder)}
                        >
                          <option value="auto">Auto (Patterson FFT + SHELXS/D)</option>
                          <option value="patterson_fft">Pure Patterson FFT (Zero-SHELXS)</option>
                          <option value="shelxs_patt">SHELXS PATT Accelerator</option>
                          <option value="shelxd">SHELXD Heavy-Atom Substructure</option>
                        </select>
                      </label>
                      <label className="field-label">
                        Shells
                        <input
                          type="number"
                          min={1}
                          max={20}
                          className="input-xs"
                          value={gwenMaxShells}
                          onChange={(e) => setGwenMaxShells(Math.max(1, parseInt(e.target.value, 10) || 8))}
                        />
                      </label>
                      <label className="field-label">
                        Peaks/Sh
                        <input
                          type="number"
                          min={2}
                          max={60}
                          className="input-xs"
                          value={gwenPeaksPerShell}
                          onChange={(e) => setGwenPeaksPerShell(Math.max(2, parseInt(e.target.value, 10) || 12))}
                        />
                      </label>
                    </div>
                  )}

                  {(strategy === 'shelxs' || strategy === 'shelxd') && (
                    <div className="row-inline">
                      <label className="field-label">
                        Method
                        <select
                          className="input-sm"
                          value={smallMethod}
                          onChange={(e) => setSmallMethod(e.target.value as 'direct' | 'patterson')}
                        >
                          <option value="patterson">Patterson (Heavy-Metal Clusters)</option>
                          <option value="direct">Direct Methods (TREF)</option>
                        </select>
                      </label>
                      {strategy === 'shelxd' && (
                        <label className="field-label">
                          FIND Sites
                          <input
                            type="number"
                            min={2}
                            max={150}
                            className="input-xs"
                            value={findSites}
                            onChange={(e) => setFindSites(Math.max(2, parseInt(e.target.value, 10) || 12))}
                          />
                        </label>
                      )}
                    </div>
                  )}

                  <div className="row-inline">
                    <label className="field-label">
                      Growth Engine
                      <select
                        className="input-sm"
                        value={growthEngine}
                        onChange={(e) => setGrowthEngine(e.target.value as 'ledger_v1' | 'legacy')}
                      >
                        <option value="ledger_v1">ledger_v1 (Recommended)</option>
                        <option value="legacy">legacy</option>
                      </select>
                    </label>
                    <label className="field-label">
                      Rounds
                      <input
                        type="number"
                        min={1}
                        max={20}
                        className="input-xs"
                        value={maxRounds}
                        onChange={(e) => setMaxRounds(Math.max(1, parseInt(e.target.value, 10) || 8))}
                      />
                    </label>
                    <label className="field-label">
                      Timeout(s)
                      <input
                        type="number"
                        min={60}
                        max={3600}
                        step={60}
                        className="input-xs"
                        value={phasingTimeout}
                        onChange={(e) => setPhasingTimeout(Math.max(60, parseInt(e.target.value, 10) || 900))}
                      />
                    </label>
                  </div>

                  <label className="check-row">
                    <input type="checkbox" checked={finishing} onChange={(e) => setFinishing(e.target.checked)} />
                    <span>Publication Finishing (ANIS → HFIX → WGHT → ACTA)</span>
                  </label>
                  {finishing && (
                    <label className="check-row indent">
                      <input type="checkbox" checked={placeH} onChange={(e) => setPlaceH(e.target.checked)} />
                      <span>Place riding hydrogens (crystalx-hydro.pth)</span>
                    </label>
                  )}
                  <label className="check-row">
                    <input type="checkbox" checked={crossVal} onChange={(e) => setCrossVal(e.target.checked)} />
                    <span>Prospective free_set R_free CV gate</span>
                  </label>

                  <button
                    disabled={busy || isRunning || project.chirality.blocked_under_enantiopure}
                    className="btn-primary btn-full launch-btn"
                    onClick={handleStartSolve}
                  >
                    <Play size={14} /> Launch Structure Solution
                  </button>
                </div>
              </>
            )}
          </div>
        )}

        {/* ================= STEP 2: LIVE SOLVE & Q-LEDGER ================= */}
        {activeTab === 'solve' && (
          <div className="stack">
            {runs.length > 0 && (
              <div className="sub-card">
                <div className="sub-title">Workbench Runs ({runs.length})</div>
                <select
                  className="input-sm"
                  value={activeRun?.run_id ?? ''}
                  onChange={(e) => onSelectRun(e.target.value)}
                >
                  {runs.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.label} · {r.phase} {r.r1 != null ? `(R1 ${(r.r1 * 100).toFixed(2)}%)` : ''}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {activeRun ? (
              <>
                <div className="sub-card">
                  <div className="run-status-head">
                    <span className={`phase-pill phase-${activeRun.phase}`}>{activeRun.phase}</span>
                    <span className="mono-xs">
                      {formatElapsed(activeRun.elapsed_s)} · {activeRun.strategy?.toUpperCase()}
                    </span>
                    {isRunning && (
                      <button className="btn-danger-outline btn-xs" onClick={onCancelRun}>
                        <Square size={11} /> Cancel
                      </button>
                    )}
                  </div>
                  {activeRun.live_stage && (
                    <div className={`live-stage-bar ${isRunning ? 'pulsing' : ''}`}>
                      {activeRun.live_stage}
                    </div>
                  )}
                  <div className="kv-grid">
                    <span>Stop Reason</span>
                    <code>{activeRun.stop_code ?? 'running…'}</code>
                    <span>Rounds / Tool Calls</span>
                    <code>
                      {activeRun.round} rounds · {activeRun.tool_calls} SHELXL · {activeRun.inference_calls} AI
                    </code>
                    {activeRun.initial_evidence?.best_map_skewness != null && (
                      <>
                        <span>GraPhAI Skewness</span>
                        <code>
                          {Number(activeRun.initial_evidence.best_map_skewness).toFixed(3)} (
                          {String(activeRun.initial_evidence.device_used ?? 'cpu').toUpperCase()})
                        </code>
                      </>
                    )}
                    {activeRun.gwen_summary && (
                      <>
                        <span>GWEN Expansion</span>
                        <code>
                          {activeRun.gwen_summary.nuclei_count} nuclei → {activeRun.gwen_summary.final_atom_count} sites
                          {activeRun.gwen_summary.final_r1 != null
                            ? ` (R1 ${(activeRun.gwen_summary.final_r1 * 100).toFixed(1)}%)`
                            : ''}
                        </code>
                        <span>Nuclei Finder</span>
                        <code>{activeRun.gwen_summary.nuclei_finder_used}</code>
                      </>
                    )}
                  </div>
                  {activeRun.gwen_summary?.anchor_pseudo_symmetry?.has_extra_improper && (
                    <div className="alert-strip alert-warn">
                      <AlertTriangle size={13} />
                      <span>
                        Shell-0 heavy nuclei exhibit extra improper pseudo-symmetry in a non-centrosymmetric space group; inspect enantiomorph hand carefully.
                      </span>
                    </div>
                  )}
                  {activeRun.stop_detail && (
                    <div className="alert-strip alert-danger">
                      <AlertTriangle size={13} />
                      <span>{activeRun.stop_detail}</span>
                    </div>
                  )}
                </div>

                {/* Honest GWEN Unmodeled Residual Void / Solvent Clusters */}
                {activeRun.gwen_void_report && (
                  <div className="sub-card">
                    <div className="sub-title">
                      Unmodeled Void / Solvent Clouds ({activeRun.gwen_void_report.void_cluster_count} · ~
                      {activeRun.gwen_void_report.total_estimated_void_electrons.toFixed(0)} e⁻)
                    </div>
                    <div className="mini-note">
                      GWEN policy: disconnected residual density (&gt; 2.35 Å from skeleton) is NEVER forced into fabricated atoms. Click any cloud to focus the 3D Fo−Fc map.
                    </div>
                    {activeRun.gwen_void_report.clusters.length > 0 ? (
                      <div className="q-table">
                        {activeRun.gwen_void_report.clusters.map((vc) => (
                          <div
                            key={vc.cluster_id}
                            className="q-row"
                            onClick={() => onFocusCart(vc.centroid_cart)}
                            title="Fly 3D camera to this unmodeled residual density cloud"
                          >
                            <div className="q-row-main">
                              <strong>{vc.cluster_id}</strong>
                              <code className="q-height">
                                {vc.max_height_sigma.toFixed(1)}σ · ~{vc.estimated_electrons.toFixed(0)} e⁻
                              </code>
                              <span className="q-cat cat-void">
                                {vc.n_peaks} peak{vc.n_peaks > 1 ? 's' : ''}
                              </span>
                            </div>
                            <div className="q-row-sub">
                              <span>
                                {vc.nearest_skeleton_atom
                                  ? `${vc.nearest_skeleton_distance_a?.toFixed(2) ?? '—'} Å from ${vc.nearest_skeleton_atom}`
                                  : 'Isolated channel void'}
                              </span>
                              <span className="jump-tag">Focus 3D Fo−Fc</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="empty-mini">
                        0 disconnected void clusters detected (&gt; 2.5σ) — clean residual channel map.
                      </div>
                    )}
                  </div>
                )}

                {/* Live Subprocess Output Console */}
                {activeRun.live_log_tail && activeRun.live_log_tail.length > 0 && (
                  <div className="sub-card">
                    <div className="sub-title">
                      Live Engine Output · <code>{activeRun.live_log_source}</code>
                    </div>
                    <pre className="engine-console">
                      {activeRun.live_log_tail.join('\n')}
                    </pre>
                  </div>
                )}

                <ConvergenceChart run={activeRun} />

                <div className="sub-card">
                  <div className="sub-title">Q-Peak Ledger ({scene?.q_peaks.length ?? 0})</div>
                  {scene && scene.q_peaks.length > 0 ? (
                    <div className="q-table">
                      {scene.q_peaks.slice(0, 15).map((q) => (
                        <div key={q.id} className="q-row" onClick={() => onSelectQPeak(q)}>
                          <div className="q-row-main">
                            <strong>{q.label}</strong>
                            <code className="q-height">{q.height_e_a3.toFixed(2)} e/Å³</code>
                            <span className={`q-cat cat-${q.category}`}>{q.category.replace('_', ' ')}</span>
                          </div>
                          <div className="q-row-sub">
                            <span>
                              near {q.nearest_atom ?? '—'} ({q.nearest_distance?.toFixed(2) ?? '—'} Å)
                            </span>
                            <button
                              disabled={busy}
                              className="btn-ghost-xs"
                              onClick={(e) => {
                                e.stopPropagation();
                                onPromoteQPeak(q.label, 'C');
                              }}
                              title="Promote Q-Peak as Carbon & Refine"
                            >
                              +C
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="empty-mini">No residual Q-peaks listed in active revision.</div>
                  )}
                </div>
              </>
            ) : (
              <div className="empty-mini">No run active yet. Configure and launch a structure in Step 1.</div>
            )}
          </div>
        )}

        {/* ================= STEP 3: FINISH, CHECKCIF & PUBLICATION ================= */}
        {activeTab === 'publish' && (
          <div className="stack">
            {!activeRun ? (
              <div className="empty-mini">Solve or select a run first to review completion checks and export CIF.</div>
            ) : (
              <>
                <div className="alert-strip alert-info">
                  <ShieldCheck size={15} />
                  <span>
                    <strong>Scientific Honesty Notice:</strong> Automated metrics &amp; local PLATON alerts are advisory diagnostics (<code>scientifically_validated: false</code>). Official IUCr checkCIF and crystallographer sign-off are required prior to deposition.
                  </span>
                </div>

                <div className="action-grid">
                  <button disabled={busy || isRunning} className="btn-primary btn-sm" onClick={onRunFinishing}>
                    <Sparkles size={13} /> Run Finishing (ANIS+H)
                  </button>
                  <button disabled={busy || isRunning} className="btn-secondary btn-sm" onClick={onRunPlaton}>
                    <ShieldCheck size={13} /> Run Local PLATON
                  </button>
                </div>

                {platonResult && (
                  <div className="sub-card">
                    <div className="sub-title">
                      Local PLATON CheckCIF · A:{platonResult.counts.A ?? 0} B:{platonResult.counts.B ?? 0} C:{platonResult.counts.C ?? 0} G:{platonResult.counts.G ?? 0}
                    </div>
                    {platonResult.summary_text && <div className="mini-note">{platonResult.summary_text}</div>}
                    {platonResult.hooft?.y != null && (
                      <div className="kv-grid">
                        <span>Hooft y</span>
                        <code>
                          {platonResult.hooft.y.toFixed(3)}({platonResult.hooft.su?.toFixed(3) ?? '?'})
                        </code>
                        {platonResult.hooft.p2_true != null && (
                          <>
                            <span>P2(true)</span>
                            <code>{platonResult.hooft.p2_true.toFixed(3)}</code>
                          </>
                        )}
                      </div>
                    )}
                    <div className="platon-list">
                      {platonResult.alerts.slice(0, 20).map((al, i) => (
                        <div
                          key={`${al.code}-${i}`}
                          className={`platon-row level-${al.level}`}
                          onClick={() => {
                            if (al.related_atoms.length > 0) onJumpToAtoms(al.related_atoms);
                          }}
                        >
                          <div className="platon-head">
                            <span className={`alert-pill lvl-${al.level}`}>{al.level}</span>
                            <strong>{al.code}</strong>
                            {al.related_atoms.length > 0 && (
                              <span className="jump-tag">Locate: {al.related_atoms.join(', ')}</span>
                            )}
                          </div>
                          <div className="platon-msg">{al.message}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {checklist && (
                  <div className="sub-card">
                    <div className="sub-title">
                      Completion Checklist ·{' '}
                      <span className={checklist.ready_for_checkcif ? 'text-ok' : 'text-warn'}>
                        {checklist.ready_for_checkcif ? 'Ready for checkCIF' : 'Needs Review'}
                      </span>
                    </div>
                    <div className="checklist-list">
                      {checklist.items.map((it) => (
                        <div key={it.code} className="chk-row">
                          <span className="chk-icon">
                            {it.status === 'pass' ? (
                              <CheckCircle2 size={13} className="text-ok" />
                            ) : it.status === 'fail' ? (
                              <XCircle size={13} className="text-danger" />
                            ) : it.status === 'warn' ? (
                              <AlertTriangle size={13} className="text-warn" />
                            ) : (
                              <span className="muted-dot">·</span>
                            )}
                          </span>
                          <div className="chk-text">
                            <div className="chk-head">
                              <strong>{it.code}</strong>
                              <code>
                                {it.value != null && !Array.isArray(it.value) ? String(it.value) : it.status}
                              </code>
                            </div>
                            <div className="chk-detail">{it.detail}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="sub-card">
                  <div className="sub-title">
                    <Download size={13} /> Publication &amp; Audit Exports
                  </div>
                  <div className="export-grid">
                    {(['cif', 'res', 'fcf', 'lst', 'bundle'] as const).map((art) => (
                      <a
                        key={art}
                        className="btn-secondary btn-sm export-link"
                        href={api.exportUrl(activeRun.run_id, art, scene?.revision_id ?? 'latest')}
                        download
                      >
                        {art === 'bundle' ? 'Audit ZIP' : `.${art.toUpperCase()}`}
                      </a>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
