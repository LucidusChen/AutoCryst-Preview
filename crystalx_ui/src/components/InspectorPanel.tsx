import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Atom,
  FlipHorizontal2,
  GitFork,
  Play,
  PlusCircle,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type { AtomData, EditActionPayload, QPeakData, ScenePayload } from '../types';

const QUICK_ELEMENTS = ['C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'Cu', 'Zn', 'Ni', 'Fe', 'Co', 'Mn', 'Rb'];
const COUNTER_ION_TEMPLATES = ['', 'BF4', 'PF6', 'ClO4', 'NO3', 'OTf', 'NTf2'];

interface Props {
  scene: ScenePayload | null;
  selectedAtoms: AtomData[];
  selectedQPeak: QPeakData | null;
  busy: boolean;
  onEdit: (payload: Omit<EditActionPayload, 'base_revision'>) => void;
  onFocusCart: (cart: [number, number, number]) => void;
}

export const InspectorPanel: React.FC<Props> = ({
  scene,
  selectedAtoms,
  selectedQPeak,
  busy,
  onEdit,
  onFocusCart,
}) => {
  const [promoteEl, setPromoteEl] = useState<string>('C');
  const [templateName, setTemplateName] = useState<string>('');
  const [cycles, setCycles] = useState<number>(6);

  const primaryAtom = selectedAtoms.length > 0 ? selectedAtoms[selectedAtoms.length - 1] : null;
  const asymLabels = useMemo(
    () =>
      selectedAtoms
        .filter((a) => a.is_asymmetric)
        .map((a) => a.label),
    [selectedAtoms]
  );

  const neighborBonds = useMemo(() => {
    if (!scene || !primaryAtom) return [];
    const byId = new Map(scene.atoms.map((a) => [a.id, a]));
    return scene.bonds
      .filter((b) => b.a === primaryAtom.id || b.b === primaryAtom.id)
      .map((b) => {
        const other = byId.get(b.a === primaryAtom.id ? b.b : b.a);
        return other ? { label: other.label, element: other.element, dist: b.length_angstrom, cart: other.cart } : null;
      })
      .filter((v): v is NonNullable<typeof v> => v !== null)
      .sort((a, b) => a.dist - b.dist);
  }, [scene, primaryAtom]);

  return (
    <aside className="panel panel-right">
      <div className="panel-header">
        <Atom size={15} />
        <span>Structure Inspector</span>
      </div>

      <div className="panel-scroll">
        {!scene ? (
          <div className="empty-mini">
            Select or solve a structure to inspect atomic coordinates, ADP ellipsoids, and perform interactive refinement edits.
          </div>
        ) : primaryAtom ? (
          <div className="inspector-section">
            <div className="site-title-row">
              <span className="el-badge" style={{ backgroundColor: primaryAtom.color_hex }}>
                {primaryAtom.element}
              </span>
              <div>
                <div className="site-label">
                  {primaryAtom.label}
                  {!primaryAtom.is_asymmetric && <span className="pill-muted">Sym Eq</span>}
                  {primaryAtom.part !== 0 && <span className="pill-warn">PART {primaryAtom.part}</span>}
                </div>
                <div className="site-sub">
                  Z={primaryAtom.atomic_number} · Occ={primaryAtom.occupancy.toFixed(3)} ·{' '}
                  {primaryAtom.is_anisotropic ? 'Anisotropic' : 'Isotropic'}
                </div>
              </div>
            </div>

            {primaryAtom.ellipsoid?.is_npd && (
              <div className="alert-strip alert-danger">
                <AlertTriangle size={14} />
                <span>Non-Positive Definite (NPD) ADP tensor detected! Check element assignment or split disorder.</span>
              </div>
            )}

            <div className="kv-grid">
              <span>Fractional</span>
              <code>
                ({primaryAtom.frac[0].toFixed(4)}, {primaryAtom.frac[1].toFixed(4)}, {primaryAtom.frac[2].toFixed(4)})
              </code>
              <span>Cartesian (Å)</span>
              <code>
                ({primaryAtom.cart[0].toFixed(3)}, {primaryAtom.cart[1].toFixed(3)}, {primaryAtom.cart[2].toFixed(3)})
              </code>
              <span>U_eq / U_iso</span>
              <code>{primaryAtom.u_iso.toFixed(5)} Å²</code>
              {primaryAtom.ellipsoid && (
                <>
                  <span>ADP λ₁,λ₂,λ₃</span>
                  <code>
                    {primaryAtom.ellipsoid.eigenvalues.map((v) => v.toFixed(4)).join(', ')}
                  </code>
                </>
              )}
            </div>

            {primaryAtom.top_predictions && primaryAtom.top_predictions.length > 0 && (
              <div className="sub-card">
                <div className="sub-title">
                  CrystalX Confidence{' '}
                  {primaryAtom.confidence != null && (
                    <span className="pill-info">{(primaryAtom.confidence * 100).toFixed(1)}%</span>
                  )}
                </div>
                <div className="conf-list">
                  {primaryAtom.top_predictions.slice(0, 4).map((p) => (
                    <button
                      key={p.element}
                      disabled={busy || !primaryAtom.is_asymmetric}
                      className={`conf-row ${p.element === primaryAtom.element ? 'active' : ''}`}
                      onClick={() =>
                        primaryAtom.is_asymmetric &&
                        onEdit({
                          action: 'reassign_element',
                          atom_labels: [primaryAtom.label],
                          new_element: p.element,
                          cycles,
                        })
                      }
                      title={`Click to assign ${primaryAtom.label} as ${p.element} and refine`}
                    >
                      <span className="conf-el">{p.element}</span>
                      <div className="conf-bar-track">
                        <div className="conf-bar-fill" style={{ width: `${Math.max(2, p.probability * 100)}%` }} />
                      </div>
                      <code className="conf-pct">{(p.probability * 100).toFixed(1)}%</code>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {neighborBonds.length > 0 && (
              <div className="sub-card">
                <div className="sub-title">Bonded Neighbors ({neighborBonds.length})</div>
                <div className="neighbor-list">
                  {neighborBonds.map((nb) => (
                    <button
                      key={nb.label}
                      className="neighbor-row"
                      onClick={() => onFocusCart(nb.cart)}
                    >
                      <span>
                        <strong>{nb.label}</strong> ({nb.element})
                      </span>
                      <code>{nb.dist.toFixed(3)} Å</code>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {asymLabels.length > 0 && (
              <>
                <div className="sub-card">
                  <div className="sub-title">
                    Reassign Element ({asymLabels.join(', ')}) → SHELXL Refine
                  </div>
                  <div className="el-grid">
                    {QUICK_ELEMENTS.map((el) => (
                      <button
                        key={el}
                        disabled={busy}
                        className={`el-chip ${primaryAtom.element === el ? 'active' : ''}`}
                        onClick={() =>
                          onEdit({
                            action: 'reassign_element',
                            atom_labels: asymLabels,
                            new_element: el,
                            cycles,
                          })
                        }
                      >
                        {el}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="sub-card">
                  <div className="sub-title">Positional Disorder Split (PART 1 / PART 2)</div>
                  <div className="row-inline">
                    <select
                      className="input-sm"
                      value={templateName}
                      onChange={(e) => setTemplateName(e.target.value)}
                    >
                      {COUNTER_ION_TEMPLATES.map((t) => (
                        <option key={t} value={t}>
                          {t ? `Template: ${t}` : 'Manual SIMU/DELU Split'}
                        </option>
                      ))}
                    </select>
                    <button
                      disabled={busy}
                      className="btn-secondary btn-sm"
                      onClick={() =>
                        onEdit({
                          action: 'split_disorder',
                          atom_labels: asymLabels,
                          template_name: templateName || null,
                          cycles,
                        })
                      }
                    >
                      <GitFork size={13} /> Split
                    </button>
                  </div>
                </div>

                <button
                  disabled={busy}
                  className="btn-danger-outline btn-full"
                  onClick={() =>
                    onEdit({
                      action: 'delete_atoms',
                      atom_labels: asymLabels,
                      cycles,
                    })
                  }
                >
                  <Trash2 size={13} /> Delete {asymLabels.join(', ')} & Refine
                </button>
              </>
            )}
          </div>
        ) : selectedQPeak ? (
          <div className="inspector-section">
            <div className="site-title-row">
              <span className="el-badge" style={{ backgroundColor: '#f59e0b' }}>
                Q
              </span>
              <div>
                <div className="site-label">
                  {selectedQPeak.label}
                  <span className="pill-info">{selectedQPeak.height_e_a3.toFixed(2)} e/Å³</span>
                </div>
                <div className="site-sub">
                  Category: <strong>{selectedQPeak.category}</strong>
                </div>
              </div>
            </div>

            <div className="kv-grid">
              <span>Fractional</span>
              <code>
                ({selectedQPeak.frac[0].toFixed(4)}, {selectedQPeak.frac[1].toFixed(4)}, {selectedQPeak.frac[2].toFixed(4)})
              </code>
              <span>Nearest Atom</span>
              <code>
                {selectedQPeak.nearest_atom
                  ? `${selectedQPeak.nearest_atom} (${selectedQPeak.nearest_distance?.toFixed(3)} Å)`
                  : '—'}
              </code>
            </div>

            <div className="sub-card">
              <div className="sub-title">Promote Q-Peak to Atom & Refine</div>
              <div className="row-inline">
                <select
                  className="input-sm"
                  value={promoteEl}
                  onChange={(e) => setPromoteEl(e.target.value)}
                >
                  {QUICK_ELEMENTS.map((el) => (
                    <option key={el} value={el}>
                      {el}
                    </option>
                  ))}
                </select>
                <button
                  disabled={busy}
                  className="btn-primary btn-sm"
                  onClick={() =>
                    onEdit({
                      action: 'promote_q_peak',
                      q_label: selectedQPeak.label,
                      new_element: promoteEl,
                      cycles,
                    })
                  }
                >
                  <PlusCircle size={13} /> Promote
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="inspector-section">
            <div className="sub-card">
              <div className="sub-title">Model Summary</div>
              <div className="kv-grid">
                <span>SFAC</span>
                <code>{scene.sfac.join(' ')}</code>
                <span>Heavy Atoms</span>
                <code>
                  {scene.metrics.n_non_h ?? 0} ({scene.metrics.n_aniso ?? 0} aniso)
                </code>
                <span>Hydrogens</span>
                <code>{scene.metrics.n_h ?? 0}</code>
                <span>NPD Sites</span>
                <code className={(scene.metrics.n_npd ?? 0) > 0 ? 'text-danger' : ''}>
                  {scene.metrics.n_npd ?? 0}
                </code>
                <span>Q-Peaks Listed</span>
                <code>{scene.q_peaks.length}</code>
                <span>Max Residual</span>
                <code>
                  {scene.metrics.residual_max != null
                    ? `+${scene.metrics.residual_max.toFixed(2)} e/Å³`
                    : '—'}
                </code>
                <span>Symmetry Ops</span>
                <code>
                  {scene.symmetry.operator_count} ({scene.symmetry.is_centrosymmetric ? 'Centro' : 'Non-centro'})
                </code>
              </div>
            </div>
            <div className="empty-mini">
              Click any atom or Q-peak in the 3D viewport to inspect coordinates, U_ij eigenvalues, or edit directly.
            </div>
          </div>
        )}

        {/* Global Targeted Crystallographer Actions */}
        {scene && (
          <div className="sub-card global-actions">
            <div className="sub-title">Targeted SHELXL Operations</div>
            <div className="row-inline">
              <label className="mini-label">
                L.S. Cycles
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={cycles}
                  onChange={(e) => setCycles(Math.max(1, parseInt(e.target.value, 10) || 6))}
                  className="input-xs"
                />
              </label>
              <button
                disabled={busy}
                className="btn-primary btn-sm"
                onClick={() => onEdit({ action: 'refine', cycles })}
              >
                <Play size={12} /> Refine
              </button>
            </div>
            <button
              disabled={busy}
              className="btn-primary btn-full btn-sm"
              onClick={() => onEdit({ action: 'crystalx_assign', cycles })}
              title="Run CrystalX element re-identification + Q-peak skeleton growth + SHELXL refinement"
            >
              <Sparkles size={13} /> AI Skeleton Assign &amp; Grow (+1 Round)
            </button>
            <div className="action-grid">
              <button
                disabled={busy}
                className="btn-secondary btn-sm"
                onClick={() => onEdit({ action: 'toggle_anis', cycles })}
              >
                <Sparkles size={12} /> Toggle ANIS
              </button>
              <button
                disabled={busy}
                className="btn-secondary btn-sm"
                onClick={() => onEdit({ action: 'invert_hand', cycles })}
              >
                <FlipHorizontal2 size={12} /> Invert Hand
              </button>
              <button
                disabled={busy}
                className="btn-secondary btn-sm"
                onClick={() => onEdit({ action: 'split_disorder', atom_labels: [], cycles })}
              >
                <GitFork size={12} /> Auto Disorder
              </button>
              <button
                disabled={busy}
                className="btn-secondary btn-sm"
                onClick={() => onEdit({ action: 'finishing', cycles: 12, place_hydrogens: true })}
              >
                <Sparkles size={12} /> Finish + H
              </button>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
