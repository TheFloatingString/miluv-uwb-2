"use client";

import { useState } from "react";
import type { DeltStats, FeatureSummary, ClassSummary } from "@/lib/delt";

const FORMULA: Record<string, string> = {
  del_t1: "rx2 − tx1",
  del_t2: "tx2 − rx1",
  del_t3: "rx3 − rx2",
  del_t4: "tx3 − tx2",
};

const SERIES = [
  { key: "los", label: "LOS", color: "var(--los)" },
  { key: "nlos", label: "NLOS", color: "var(--nlos)" },
] as const;

const W = 360;
const H = 230;
const M = { top: 10, right: 12, bottom: 30, left: 12 };
const PW = W - M.left - M.right;
const HIST_H = 120;
const BOX_ROW = 18;

function fmt(v: number): string {
  if (!Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 2 : 4) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
  return v.toFixed(1);
}

function Panel({ f }: { f: FeatureSummary }) {
  const [hoverBin, setHoverBin] = useState<number | null>(null);
  const edges = f.binEdges;
  const lo = edges[0];
  const hi = edges[edges.length - 1];
  const x = (v: number) => M.left + ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * PW;
  const yMax = Math.max(...f.los.hist, ...f.nlos.hist) || 1;
  const y = (d: number) => M.top + HIST_H - (d / yMax) * HIST_H;
  const boxTop = M.top + HIST_H + 14;

  const stepPath = (hist: number[]) => {
    let d = `M ${x(edges[0])} ${y(0)}`;
    hist.forEach((v, i) => {
      d += ` L ${x(edges[i])} ${y(v)} L ${x(edges[i + 1])} ${y(v)}`;
    });
    return d + ` L ${x(edges[edges.length - 1])} ${y(0)} Z`;
  };

  const box = (s: ClassSummary, row: number, color: string) => {
    const cy = boxTop + row * BOX_ROW + BOX_ROW / 2;
    return (
      <g stroke={color} strokeWidth={1.5}>
        <line x1={x(s.q.p05)} x2={x(s.q.p25)} y1={cy} y2={cy} />
        <line x1={x(s.q.p75)} x2={x(s.q.p95)} y1={cy} y2={cy} />
        <line x1={x(s.q.p05)} x2={x(s.q.p05)} y1={cy - 4} y2={cy + 4} />
        <line x1={x(s.q.p95)} x2={x(s.q.p95)} y1={cy - 4} y2={cy + 4} />
        <rect
          x={x(s.q.p25)}
          y={cy - 6}
          width={Math.max(1, x(s.q.p75) - x(s.q.p25))}
          height={12}
          fill={color}
          fillOpacity={0.2}
          rx={2}
        />
        <line x1={x(s.q.p50)} x2={x(s.q.p50)} y1={cy - 6} y2={cy + 6} strokeWidth={2.5} />
      </g>
    );
  };

  const aucStrength = Math.abs(f.auc - 0.5) * 2; // 0 = none, 1 = perfect

  return (
    <div className="rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
      <div className="flex items-baseline justify-between gap-2">
        <div>
          <span className="font-mono text-sm font-medium">{f.feature}</span>
          <span className="ml-2 font-mono text-xs text-zinc-500">{FORMULA[f.feature]}</span>
        </div>
        {f.usable && (
          <span
            className="rounded px-1.5 py-0.5 text-xs tabular-nums"
            style={{ background: `color-mix(in srgb, var(--nlos) ${Math.round(aucStrength * 60)}%, transparent)` }}
            title="Mann–Whitney AUC: P(NLOS > LOS). 0.5 means no separation."
          >
            AUC {f.auc.toFixed(3)}
          </span>
        )}
      </div>

      {!f.usable ? (
        <div className="mt-3 rounded-md bg-zinc-100 p-3 text-xs text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400">
          <p className="font-medium text-zinc-800 dark:text-zinc-200">Not usable in this file</p>
          <p className="mt-1">
            Only {f.los.n + f.nlos.n} of {f.los.n + f.los.nInvalid + f.nlos.n + f.nlos.nInvalid} values are valid, even
            after unwrapping modulo the 32-bit tick counter.
          </p>
        </div>
      ) : (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} className="mt-1 h-auto w-full" role="img" aria-label={`${f.feature} LOS vs NLOS distribution`}>
            {SERIES.map(({ key, color }) => (
              <path key={key} d={stepPath(f[key].hist)} fill={color} fillOpacity={0.18} stroke={color} strokeWidth={1.5} />
            ))}
            <line x1={M.left} x2={W - M.right} y1={y(0)} y2={y(0)} stroke="var(--grid)" />
            {box(f.los, 0, "var(--los)")}
            {box(f.nlos, 1, "var(--nlos)")}
            {[lo, (lo + hi) / 2, hi].map((t, i) => (
              <text
                key={i}
                x={x(t)}
                y={H - 8}
                textAnchor={i === 0 ? "start" : i === 2 ? "end" : "middle"}
                className="fill-zinc-500 text-[10px] tabular-nums"
              >
                {fmt(t)}
              </text>
            ))}
            {hoverBin !== null && (
              <rect
                x={x(edges[hoverBin])}
                y={M.top}
                width={x(edges[hoverBin + 1]) - x(edges[hoverBin])}
                height={HIST_H}
                fill="currentColor"
                fillOpacity={0.08}
                pointerEvents="none"
              />
            )}
            {f.los.hist.map((_, i) => (
              <rect
                key={i}
                x={x(edges[i])}
                y={M.top}
                width={x(edges[i + 1]) - x(edges[i])}
                height={HIST_H}
                fill="transparent"
                onMouseEnter={() => setHoverBin(i)}
                onMouseLeave={() => setHoverBin(null)}
              />
            ))}
          </svg>
          <div className="min-h-4 text-[11px] tabular-nums text-zinc-500">
            {hoverBin !== null
              ? `${fmt(edges[hoverBin])}–${fmt(edges[hoverBin + 1])}: LOS ${(f.los.hist[hoverBin] * 100).toFixed(1)}% · NLOS ${(f.nlos.hist[hoverBin] * 100).toFixed(1)}%`
              : "Histogram: share of valid samples per bin. Box: median, IQR, 5–95%."}
          </div>
          <table className="mt-2 w-full text-[11px] tabular-nums">
            <thead className="text-zinc-500">
              <tr>
                <th className="text-left font-normal" />
                <th className="text-right font-normal">median</th>
                <th className="text-right font-normal">IQR</th>
                <th className="text-right font-normal">n valid</th>
                <th className="text-right font-normal">invalid</th>
              </tr>
            </thead>
            <tbody>
              {SERIES.map(({ key, label, color }) => {
                const s = f[key];
                return (
                  <tr key={key}>
                    <td style={{ color }} className="font-medium">
                      {label}
                    </td>
                    <td className="text-right">{fmt(s.q.p50)}</td>
                    <td className="text-right">{fmt(s.q.p75 - s.q.p25)}</td>
                    <td className="text-right">{s.n}</td>
                    <td className="text-right">{s.nInvalid}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {f.nUnwrapped > 0 && (
            <p className="mt-1 text-[11px] text-zinc-500">{f.nUnwrapped} wrapped values recovered (mod 2³² ticks)</p>
          )}
        </>
      )}
    </div>
  );
}

export default function DeltChart({ data }: { data: DeltStats }) {
  const counts = { los: data.nLos, nlos: data.nNlos };
  const reconPct = (100 * data.nReconstructed) / Math.max(1, data.nRows);
  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-950 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-lg font-medium">{data.title}</h3>
          <p className="mt-0.5 text-xs text-zinc-500">
            {data.files.length} files · {data.nRows.toLocaleString()} rows · DS-TWR range rebuilt from del_t matches
            range_raw (±5 mm) on <span className="tabular-nums">{reconPct.toFixed(1)}%</span>
            {data.nExcluded > 0 && <> · {data.nExcluded} inter-drone rows excluded</>}
          </p>
        </div>
        <div className="flex flex-wrap gap-4 text-sm">
          {SERIES.map(({ key, label, color }) => (
            <span key={key} className="inline-flex items-center gap-2">
              <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: color }} />
              {label} <span className="text-zinc-500">n={counts[key].toLocaleString()}</span>
            </span>
          ))}
        </div>
      </div>

      {data.parts.length > 0 && (
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300">
            Pooled from {data.parts.length} datasets (each row keeps its own dataset&apos;s labels)
          </summary>
          <table className="mt-2 w-full max-w-xl tabular-nums">
            <thead className="text-zinc-500">
              <tr>
                <th className="text-left font-normal">dataset</th>
                <th className="text-left font-normal">NLOS to_ids</th>
                <th className="text-right font-normal">LOS</th>
                <th className="text-right font-normal">NLOS</th>
              </tr>
            </thead>
            <tbody>
              {data.parts.map((p) => (
                <tr key={p.title}>
                  <td className="font-mono">{p.title}</td>
                  <td>{p.nlosToIds.length ? p.nlosToIds.join(", ") : "none (all LOS)"}</td>
                  <td className="text-right">{p.nLos}</td>
                  <td className="text-right">{p.nNlos}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
        {data.features.map((f) => (
          <Panel key={f.feature} f={f} />
        ))}
      </div>
    </section>
  );
}
