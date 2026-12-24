import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Atom, Download, Moon, Sun } from 'lucide-react';
import { api } from './api';
import { CrystalViewport } from './components/CrystalViewport';
import { InspectorPanel } from './components/InspectorPanel';
import { LeftWorkflowPanel } from './components/LeftWorkflowPanel';
import { decodeDensityGrid, type DecodedDensityGrid } from './marchingCubes';
import type {
  AtomData,
  Capabilities,
  CreateRunPayload,
  DataDiagnosis,
  EditActionPayload,
  PlatonResult,
  QPeakData,
  RunListItem,
  RunSnapshot,
  ScenePayload,
} from './types';

export const App: React.FC = () => {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [activeTab, setActiveTab] = useState<'setup' | 'solve' | 'publish'>('setup');
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [project, setProject] = useState<DataDiagnosis | null>(null);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [activeRun, setActiveRun] = useState<RunSnapshot | null>(null);
  const [scene, setScene] = useState<ScenePayload | null>(null);
  const [revisionId, setRevisionId] = useState<string>('latest');
  const [packingMode, setPackingMode] = useState<'asymmetric' | 'molecule' | 'packing'>('molecule');

  // 3D selection & camera fly-to
  const [selectedAtomIds, setSelectedAtomIds] = useState<string[]>([]);
  const [selectedQPeakId, setSelectedQPeakId] = useState<string | null>(null);
  const [highlightedAtomLabels, setHighlightedAtomLabels] = useState<string[]>([]);
  const [focusCart, setFocusCart] = useState<[number, number, number] | null>(null);

  // Live 3D FFT Electron Density state (auto-enabled Fo-Fc immediately after initial phasing!)
  const [densityMapType, setDensityMapType] = useState<'off' | 'fofc' | '2fofc'>('fofc');
  const [densityGrid, setDensityGrid] = useState<DecodedDensityGrid | null>(null);
  const [densityLoading, setDensityLoading] = useState<boolean>(false);
  const [sigmaLevel, setSigmaLevel] = useState<number>(3.0);

  // Local PLATON checkCIF result
  const [platonResult, setPlatonResult] = useState<PlatonResult | null>(null);

  // Busy & toast notifications
  const [busy, setBusy] = useState<boolean>(false);
  const [toast, setToast] = useState<{ kind: 'info' | 'error'; msg: string } | null>(null);
  const esRef = useRef<EventSource | null>(null);

  const notify = useCallback((msg: string, kind: 'info' | 'error' = 'info') => {
    setToast({ kind, msg });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 5500);
    return () => window.clearTimeout(t);
  }, [toast]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // Initial load: system capabilities + existing runs
  useEffect(() => {
    api.capabilities().then(setCapabilities).catch((e) => notify(String(e), 'error'));
    api.listRuns().then(setRuns).catch(() => {});
  }, [notify]);

  // Refresh scene whenever activeRun revision or packingMode changes
  const fetchScene = useCallback(
    async (runId: string, rev: string, mode: 'asymmetric' | 'molecule' | 'packing') => {
      try {
        const sc = await api.getScene(runId, rev, mode);
        setScene(sc);
      } catch {
        // Run might still be in initial phasing before first .res exists
      }
    },
    []
  );

  // Fetch density grid whenever map type or active scene revision changes
  useEffect(() => {
    if (!scene || densityMapType === 'off') {
      setDensityGrid(null);
      return;
    }
    let cancelled = false;
    setDensityLoading(true);
    api
      .getDensity(scene.run_id, scene.revision_id, densityMapType)
      .then((payload) => {
        if (!cancelled) {
          setDensityGrid(decodeDensityGrid(payload));
          if (densityMapType === '2fofc' && sigmaLevel > 2.4) {
            setSigmaLevel(1.5);
          } else if (densityMapType === 'fofc' && sigmaLevel < 2.2) {
            setSigmaLevel(3.0);
          }
        }
      })
      .catch((e) => {
        if (!cancelled) notify(`Density FFT failed: ${String(e)}`, 'error');
      })
      .finally(() => {
        if (!cancelled) setDensityLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [scene?.run_id, scene?.revision_id, densityMapType, notify]);

  // Subscribe to SSE stream for active run
  const attachStream = useCallback(
    (runId: string) => {
      esRef.current?.close();
      let lastRevCount = -1;
      esRef.current = api.streamRun(
        runId,
        (snap) => {
          setActiveRun(snap);
          if (snap.revisions.length > 0 && snap.revisions.length !== lastRevCount) {
            lastRevCount = snap.revisions.length;
            setRevisionId('latest');
            fetchScene(runId, 'latest', packingMode);
          }
          if (['completed', 'blocked', 'failed', 'cancelled'].includes(snap.phase)) {
            api.listRuns().then(setRuns).catch(() => {});
            fetchScene(runId, 'latest', packingMode);
            if (snap.phase === 'completed') {
              notify(`Run completed (${snap.stop_code ?? 'converged'})`);
            } else if (snap.phase === 'blocked' || snap.phase === 'failed') {
              notify(`Run ${snap.phase}: ${snap.stop_detail ?? snap.stop_code ?? 'check log'}`, 'error');
            }
          }
        },
        () => {
          api.listRuns().then(setRuns).catch(() => {});
        }
      );
    },
    [fetchScene, packingMode, notify]
  );

  useEffect(() => () => esRef.current?.close(), []);

  const handleUploadFiles = async (ins: File, hkl: File, label: string) => {
    setBusy(true);
    try {
      const diag = await api.uploadProject(ins, hkl, label);
      setProject(diag);
      notify(`Loaded dataset ${diag.ins_filename} (${diag.n_reflections} reflections)`);
    } catch (e) {
      notify(`Upload failed: ${String(e)}`, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleLoadDemo = async (demoId: string) => {
    setBusy(true);
    try {
      const diag = await api.loadDemo(demoId);
      setProject(diag);
      notify(`Loaded public benchmark: ${diag.label}`);
    } catch (e) {
      notify(`Failed to load demo: ${String(e)}`, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handlePriorChange = async (enantiopure: boolean | null, aminoHand: 'L' | 'D' | '') => {
    if (!project) return;
    try {
      const diag = await api.diagnosePrior(project.project_id, {
        enantiopure,
        amino_acid_hand: aminoHand || null,
      });
      setProject(diag);
    } catch (e) {
      notify(String(e), 'error');
    }
  };

  const handleApplySubgroup = async () => {
    if (!project) return;
    setBusy(true);
    try {
      const diag = await api.applySubgroup(project.project_id);
      setProject(diag);
      notify(`Applied chiral Sohncke subgroup (LATT ${diag.latt})`);
    } catch (e) {
      notify(String(e), 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleApplyComposition = async (
    elements: string[],
    enantiopure: boolean | null,
    aminoHand: 'L' | 'D' | ''
  ) => {
    if (!project) return;
    setBusy(true);
    try {
      const diag = await api.applyComposition(project.project_id, {
        declared_elements: elements,
        enantiopure,
        amino_acid_hand: aminoHand || null,
      });
      setProject(diag);
      notify(
        diag.gwen_suitable
          ? `Updated SFAC (${diag.sfac.join(' ')}) — GWEN Ready (${((diag.gwen_heavy_share ?? 0) * 100).toFixed(1)}% heavy)`
          : `Updated SFAC (${diag.sfac.join(' ')})`
      );
    } catch (e) {
      notify(String(e), 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleLaunchRun = async (payload: CreateRunPayload) => {
    setBusy(true);
    setPlatonResult(null);
    setSelectedAtomIds([]);
    setSelectedQPeakId(null);
    setHighlightedAtomLabels([]);
    try {
      const snap = await api.createRun(payload);
      setActiveRun(snap);
      setRevisionId('latest');
      setActiveTab('solve');
      notify(`Launched ${payload.strategy.toUpperCase()} reconstruction…`);
      attachStream(snap.run_id);
      api.listRuns().then(setRuns).catch(() => {});
    } catch (e) {
      notify(`Failed to start run: ${String(e)}`, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleCancelRun = async () => {
    if (!activeRun) return;
    try {
      const snap = await api.cancelRun(activeRun.run_id);
      setActiveRun(snap);
      notify('Cancellation requested');
    } catch (e) {
      notify(String(e), 'error');
    }
  };

  const handleSelectRun = async (runId: string) => {
    setBusy(true);
    setPlatonResult(null);
    setSelectedAtomIds([]);
    setSelectedQPeakId(null);
    setHighlightedAtomLabels([]);
    try {
      const snap = await api.getRun(runId);
      setActiveRun(snap);
      setRevisionId('latest');
      await fetchScene(runId, 'latest', packingMode);
      if (['queued', 'running'].includes(snap.phase)) {
        attachStream(runId);
      }
    } catch (e) {
      notify(String(e), 'error');
    } finally {
      setBusy(false);
    }
  };

  const handlePackingModeChange = (mode: 'asymmetric' | 'molecule' | 'packing') => {
    setPackingMode(mode);
    if (activeRun) {
      fetchScene(activeRun.run_id, revisionId, mode);
    }
  };

  const handleRevisionChange = (rev: string) => {
    setRevisionId(rev);
    setSelectedAtomIds([]);
    setSelectedQPeakId(null);
    if (activeRun) {
      fetchScene(activeRun.run_id, rev, packingMode);
    }
  };

  const handleEdit = async (payload: Omit<EditActionPayload, 'base_revision'>) => {
    if (!activeRun) return;
    setBusy(true);
    try {
      const nextScene = await api.applyEdit(activeRun.run_id, {
        ...payload,
        base_revision: scene?.revision_id ?? 'latest',
      });
      setScene(nextScene);
      setRevisionId(nextScene.revision_id);
      setSelectedAtomIds([]);
      setSelectedQPeakId(null);
      const updatedRun = await api.getRun(activeRun.run_id);
      setActiveRun(updatedRun);
      notify(
        `Applied ${payload.action} → ${nextScene.revision_id}${
          nextScene.metrics.r1 != null ? ` (R1 ${(nextScene.metrics.r1 * 100).toFixed(2)}%)` : ''
        }`
      );
    } catch (e) {
      notify(`Edit failed: ${String(e)}`, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleRunPlaton = async () => {
    if (!activeRun) return;
    setBusy(true);
    try {
      const res = await api.runPlaton(activeRun.run_id, scene?.revision_id ?? 'latest');
      setPlatonResult(res);
      setActiveTab('publish');
      notify(res.summary_text ?? `PLATON status: ${res.status}`);
    } catch (e) {
      notify(`PLATON failed: ${String(e)}`, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleSelectAtom = useCallback((atom: AtomData, additive: boolean) => {
    setSelectedQPeakId(null);
    setHighlightedAtomLabels([]);
    setSelectedAtomIds((prev) => {
      if (!additive) return [atom.id];
      if (prev.includes(atom.id)) return prev.filter((id) => id !== atom.id);
      return [...prev.slice(-3), atom.id];
    });
  }, []);

  const handleSelectQPeak = useCallback((q: QPeakData) => {
    setSelectedAtomIds([]);
    setHighlightedAtomLabels([]);
    setSelectedQPeakId(q.id);
    setFocusCart(q.cart);
  }, []);

  const handleClearSelection = useCallback(() => {
    setSelectedAtomIds([]);
    setSelectedQPeakId(null);
    setHighlightedAtomLabels([]);
  }, []);

  const handleJumpToAtoms = useCallback(
    (labels: string[]) => {
      setHighlightedAtomLabels(labels);
      if (!scene) return;
      const lower = new Set(labels.map((s) => s.toLowerCase()));
      const hit = scene.atoms.find((a) => a.is_asymmetric && lower.has(a.label.toLowerCase()));
      if (hit) {
        setSelectedAtomIds([hit.id]);
        setSelectedQPeakId(null);
        setFocusCart(hit.cart);
      }
    },
    [scene]
  );

  const selectedAtoms = useMemo(() => {
    if (!scene) return [];
    const byId = new Map(scene.atoms.map((a) => [a.id, a]));
    return selectedAtomIds.map((id) => byId.get(id)).filter((a): a is AtomData => Boolean(a));
  }, [scene, selectedAtomIds]);

  const selectedQPeak = useMemo(() => {
    if (!scene || !selectedQPeakId) return null;
    return scene.q_peaks.find((q) => q.id === selectedQPeakId) ?? null;
  }, [scene, selectedQPeakId]);

  return (
    <div className="workbench-root">
      {/* Top Scientific Telemetry Header */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Atom size={18} />
          </div>
          <div>
            <div className="brand-name">CrystalX Workbench</div>
            <div className="brand-sub">AI Single-Crystal Structure Solution &amp; Refinement</div>
          </div>
        </div>

        {/* Live Crystallographic Metrics Strip */}
        <div className="metrics-strip">
          {scene ? (
            <>
              <div className="metric-chip">
                <span>R1</span>
                <strong>{scene.metrics.r1 != null ? `${(scene.metrics.r1 * 100).toFixed(2)}%` : '—'}</strong>
              </div>
              <div className="metric-chip">
                <span>wR2</span>
                <strong>{scene.metrics.wr2 != null ? `${(scene.metrics.wr2 * 100).toFixed(2)}%` : '—'}</strong>
              </div>
              <div className="metric-chip">
                <span>GooF</span>
                <strong>{scene.metrics.goof != null ? scene.metrics.goof.toFixed(3) : '—'}</strong>
              </div>
              <div className="metric-chip">
                <span>Atoms</span>
                <strong>
                  {scene.metrics.n_non_h ?? 0}+{scene.metrics.n_h ?? 0}H
                </strong>
              </div>
              <div className="metric-chip">
                <span>Cell</span>
                <strong>
                  {scene.unit_cell.a.toFixed(2)}×{scene.unit_cell.b.toFixed(2)}×{scene.unit_cell.c.toFixed(2)} Å
                </strong>
              </div>
            </>
          ) : (
            <div className="cap-strip">
              {capabilities?.graphai_10_v1_ready && (
                <span className="pill-ok">
                  GraPhAI-10-v1 {capabilities.mps_available ? 'MPS' : 'CPU'}
                </span>
              )}
              {capabilities?.tools_usable.includes('shelxl') && <span className="pill-info">SHELXL</span>}
              {capabilities?.tools_usable.includes('platon') && <span className="pill-info">PLATON</span>}
              {capabilities?.gemmi_available && <span className="pill-info">gemmi FFT</span>}
            </div>
          )}
        </div>

        {/* Right Header Controls: Revision Scrubber, Quick CIF Export, Theme */}
        <div className="topbar-actions">
          {scene && scene.revisions.length > 0 && (
            <select
              className="rev-select"
              value={scene.revision_id}
              onChange={(e) => handleRevisionChange(e.target.value)}
              title="Scrub Structure Revision History"
            >
              {scene.revisions.map((rev) => (
                <option key={rev.id} value={rev.id}>
                  {rev.label} {rev.r1 != null ? `(${(rev.r1 * 100).toFixed(2)}%)` : ''}
                </option>
              ))}
            </select>
          )}
          {activeRun && scene && (
            <a
              className="btn-secondary btn-sm export-link"
              href={api.exportUrl(activeRun.run_id, 'bundle', scene.revision_id)}
              download
              title="Download Publication & Audit Bundle ZIP"
            >
              <Download size={13} /> Bundle
            </a>
          )}
          <button
            className="icon-btn"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            title="Toggle Dark/Light Theme (Light Mode for Paper Figures)"
          >
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </header>

      {/* Main 3-Column Scientific Workbench Body */}
      <main className="workbench-grid">
        <LeftWorkflowPanel
          activeTab={activeTab}
          onTabChange={setActiveTab}
          capabilities={capabilities}
          project={project}
          runs={runs}
          activeRun={activeRun}
          scene={scene}
          platonResult={platonResult}
          busy={busy}
          onUploadFiles={handleUploadFiles}
          onLoadDemo={handleLoadDemo}
          onPriorChange={handlePriorChange}
          onApplySubgroup={handleApplySubgroup}
          onApplyComposition={handleApplyComposition}
          onLaunchRun={handleLaunchRun}
          onCancelRun={handleCancelRun}
          onSelectRun={handleSelectRun}
          onSelectQPeak={handleSelectQPeak}
          onPromoteQPeak={(qLabel, el) => handleEdit({ action: 'promote_q_peak', q_label: qLabel, new_element: el, cycles: 6 })}
          onRunFinishing={() => handleEdit({ action: 'finishing', cycles: 12, place_hydrogens: true })}
          onRunPlaton={handleRunPlaton}
          onJumpToAtoms={handleJumpToAtoms}
          onFocusCart={(c) => {
            setFocusCart([...c]);
            if (densityMapType === 'off') setDensityMapType('fofc');
          }}
        />

        <section className="viewport-col">
          <CrystalViewport
            scene={scene}
            theme={theme}
            packingMode={packingMode}
            onPackingModeChange={handlePackingModeChange}
            selectedAtomIds={selectedAtomIds}
            selectedQPeakId={selectedQPeakId}
            highlightedAtomLabels={highlightedAtomLabels}
            focusCart={focusCart}
            onSelectAtom={handleSelectAtom}
            onSelectQPeak={handleSelectQPeak}
            onClearSelection={handleClearSelection}
            densityGrid={densityGrid}
            densityMapType={densityMapType}
            onDensityMapTypeChange={setDensityMapType}
            densityLoading={densityLoading}
            sigmaLevel={sigmaLevel}
            onSigmaLevelChange={setSigmaLevel}
          />
        </section>

        <InspectorPanel
          scene={scene}
          selectedAtoms={selectedAtoms}
          selectedQPeak={selectedQPeak}
          busy={busy}
          onEdit={handleEdit}
          onFocusCart={(c) => setFocusCart([...c])}
        />
      </main>

      {/* Non-blocking status toast */}
      {toast && (
        <div className={`toast toast-${toast.kind}`} role="status">
          {toast.msg}
        </div>
      )}
    </div>
  );
};
