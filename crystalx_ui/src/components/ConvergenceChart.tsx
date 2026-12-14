import React from 'react';
import type { RunSnapshot } from '../types';

interface Props {
  run: RunSnapshot | null;
}

interface Point {
  label: string;
  r1: number;
  wr2: number | null;
  retained: boolean;
}

export const ConvergenceChart: React.FC<Props> = ({ run }) => {
  const points: Point[] = [];
  if (run?.baseline?.r1 != null) {
    points.push({
      label: 'Base',
      r1: run.baseline.r1 * 100,
      wr2: run.baseline.wr2 != null ? run.baseline.wr2 * 100 : null,
      retained: true,
    });
  }
  for (const h of run?.history ?? []) {
    if (h.r1 != null) {
      const wr2Raw = h.wR2 ?? h.wr2 ?? null;
      points.push({
        label: `R${h.round ?? points.length}`,
        r1: h.r1 * 100,
        wr2: wr2Raw != null ? wr2Raw * 100 : null,
        retained: h.decision === 'RETAIN_UNVALIDATED',
      });
    }
  }
  if (run?.finishing?.r1 != null) {
    points.push({
      label: 'Fin',
      r1: run.finishing.r1 * 100,
      wr2: run.finishing.wr2 != null ? run.finishing.wr2 * 100 : null,
      retained: true,
    });
  }

  if (points.length === 0) {
    return <div className="empty-mini">No refinement cycles recorded yet.</div>;
  }

  const W = 310;
  const H = 132;
  const padL = 34;
  const padR = 12;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxY = Math.max(
    12,
    ...points.map((p) => p.r1),
    ...points.map((p) => (p.wr2 != null ? Math.min(95, p.wr2) : 0))
  );

  const xOf = (i: number) =>
    points.length === 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW;
  const yOf = (val: number) => padT + plotH * (1 - Math.min(maxY, Math.max(0, val)) / maxY);

  const r1Path = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(p.r1).toFixed(1)}`).join(' ');
  const wr2Pts = points
    .map((p, i) => (p.wr2 != null ? { x: xOf(i), y: yOf(Math.min(maxY, p.wr2)) } : null))
    .filter((v): v is { x: number; y: number } => v !== null);
  const wr2Path = wr2Pts.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(' ');

  return (
    <div className="chart-box">
      <div className="chart-legend">
        <span><i className="dot-r1" /> R1 (%)</span>
        <span><i className="dot-wr2" /> wR2 (%)</span>
        <span className="chart-last">
          Latest R1: <strong>{points[points.length - 1].r1.toFixed(2)}%</strong>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="convergence-svg">
        {[0, 0.5, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          const lbl = (maxY * frac).toFixed(0);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} className="chart-grid" />
              <text x={padL - 5} y={y + 3} textAnchor="end" className="chart-axis-text">
                {lbl}%
              </text>
            </g>
          );
        })}
        {wr2Path && <path d={wr2Path} fill="none" stroke="#818cf8" strokeWidth={1.6} strokeDasharray="3 2" />}
        <path d={r1Path} fill="none" stroke="#38bdf8" strokeWidth={2.2} />
        {points.map((p, i) => (
          <g key={i}>
            <circle
              cx={xOf(i)}
              cy={yOf(p.r1)}
              r={p.retained ? 3.5 : 2.6}
              fill={p.retained ? '#38bdf8' : '#64748b'}
              stroke="#0f172a"
              strokeWidth={1}
            >
              <title>{`${p.label}: R1=${p.r1.toFixed(2)}%${p.wr2 != null ? ` wR2=${p.wr2.toFixed(2)}%` : ''}`}</title>
            </circle>
            {(i === 0 || i === points.length - 1 || points.length <= 7 || i % 2 === 0) && (
              <text x={xOf(i)} y={H - 5} textAnchor="middle" className="chart-axis-text">
                {p.label}
              </text>
            )}
          </g>
        ))}
      </svg>
    </div>
  );
};
