"use client";

import { useState } from "react";
import type { DatasetStats } from "@/lib/cir";

const W = 760;
const H = 340;
const M = { top: 16, right: 16, bottom: 40, left: 64 };
const PW = W - M.left - M.right;
const PH = H - M.top - M.bottom;
const WHISKER_EVERY = 5;

const SERIES = [
  { key: "los", label: "LOS", color: "var(--los)" },
  { key: "nlos", label: "NLOS", color: "var(--nlos)" },
] as const;

function niceTicks(max: number, count = 5): number[] {
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const ticks: number[] = [];
  for (let v = 0; v <= max + 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

function fmt(v: number, norm: boolean): string {
  return norm ? v.toFixed(2) : Math.round(v).toLocaleString();
}

function Toggle<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex rounded-md border border-zinc-300 p-0.5 text-xs dark:border-zinc-700">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          onClick={() => onChange(o.value)}
          className={`rounded px-2.5 py-1 transition-colors ${
            value === o.value
              ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
              : "text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-800"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export default function CirChart({ data }: { data: DatasetStats }) {
  const [errKind, setErrKind] = useState<"std" | "sem">("std");
  const [mode, setMode] = useState<"raw" | "norm">("raw");
  const [hover, setHover] = useState<number | null>(null);

  const stats = data[mode];
  const offsets = data.offsets;
  const isNorm = mode === "norm";

  const yMaxData = Math.max(
    ...SERIES.flatMap(({ key }) => stats[key].mean.map((m, i) => m + stats[key][errKind][i])),
  );
  const yTicks = niceTicks(yMaxData);
  const yMax = yTicks[yTicks.length - 1];

  const x = (o: number) => M.left + ((o - offsets[0]) / (offsets[offsets.length - 1] - offsets[0])) * PW;
  const y = (v: number) => M.top + PH - (Math.max(0, v) / yMax) * PH;
  const xTicks = offsets.filter((o) => o % 10 === 0);

  function onMove(e: React.MouseEvent<SVGRectElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = (e.clientX - rect.left) / rect.width;
    const i = Math.round(frac * (offsets.length - 1));
    setHover(Math.min(offsets.length - 1, Math.max(0, i)));
  }

  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-950 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-medium">{data.title}</h2>
          <p className="mt-0.5 font-mono text-xs text-zinc-500">{data.source}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Toggle
            value={errKind}
            onChange={setErrKind}
            options={[
              { value: "std", label: "±1 std" },
              { value: "sem", label: "±1 SEM" },
            ]}
          />
          <Toggle
            value={mode}
            onChange={setMode}
            options={[
              { value: "raw", label: "Raw" },
              { value: "norm", label: "Peak-normalised" },
            ]}
          />
        </div>
      </div>

      <div className="mt-3 flex flex-wrap gap-4 text-sm">
        {SERIES.map(({ key, label, color }) => (
          <span key={key} className="inline-flex items-center gap-2">
            <span className="inline-block h-0.5 w-5 rounded" style={{ background: color }} />
            {label} <span className="text-zinc-500">n={stats[key].n.toLocaleString()}</span>
          </span>
        ))}
        {data.nSkipped > 0 && <span className="text-zinc-500">({data.nSkipped} skipped: window out of range)</span>}
      </div>

      <div className="relative mt-2">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={`CIR mean and error for ${data.title}`}>
          {/* grid + y axis */}
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} stroke="var(--grid)" />
              <text x={M.left - 8} y={y(t)} textAnchor="end" dominantBaseline="middle" className="fill-zinc-500 text-[11px]">
                {fmt(t, isNorm)}
              </text>
            </g>
          ))}
          {xTicks.map((t) => (
            <text key={t} x={x(t)} y={H - M.bottom + 18} textAnchor="middle" className="fill-zinc-500 text-[11px]">
              {t}
            </text>
          ))}
          <text x={M.left + PW / 2} y={H - 4} textAnchor="middle" className="fill-zinc-500 text-[11px]">
            Tap offset from first path
          </text>
          <text
            transform={`translate(14 ${M.top + PH / 2}) rotate(-90)`}
            textAnchor="middle"
            className="fill-zinc-500 text-[11px]"
          >
            {isNorm ? "Amplitude / peak" : "CIR amplitude"}
          </text>

          {/* first-path marker */}
          <line x1={x(0)} x2={x(0)} y1={M.top} y2={M.top + PH} stroke="currentColor" strokeOpacity={0.35} strokeDasharray="4 4" />

          {SERIES.map(({ key, color }) => {
            const s = stats[key];
            const e = s[errKind];
            const upper = offsets.map((o, i) => `${x(o)},${y(s.mean[i] + e[i])}`);
            const lower = offsets.map((o, i) => `${x(o)},${y(s.mean[i] - e[i])}`).reverse();
            return (
              <g key={key}>
                <polygon points={[...upper, ...lower].join(" ")} fill={color} fillOpacity={0.16} />
                <polyline
                  points={offsets.map((o, i) => `${x(o)},${y(s.mean[i])}`).join(" ")}
                  fill="none"
                  stroke={color}
                  strokeWidth={2}
                  strokeLinejoin="round"
                />
                {offsets.map((o, i) =>
                  o % WHISKER_EVERY === 0 ? (
                    <g key={o} stroke={color} strokeWidth={1.25}>
                      <line x1={x(o)} x2={x(o)} y1={y(s.mean[i] - e[i])} y2={y(s.mean[i] + e[i])} />
                      <line x1={x(o) - 3} x2={x(o) + 3} y1={y(s.mean[i] - e[i])} y2={y(s.mean[i] - e[i])} />
                      <line x1={x(o) - 3} x2={x(o) + 3} y1={y(s.mean[i] + e[i])} y2={y(s.mean[i] + e[i])} />
                    </g>
                  ) : null,
                )}
              </g>
            );
          })}

          {hover !== null && (
            <g pointerEvents="none">
              <line x1={x(offsets[hover])} x2={x(offsets[hover])} y1={M.top} y2={M.top + PH} stroke="currentColor" strokeOpacity={0.5} />
              {SERIES.map(({ key, color }) => (
                <circle key={key} cx={x(offsets[hover])} cy={y(stats[key].mean[hover])} r={4} fill={color} stroke="var(--background)" strokeWidth={1.5} />
              ))}
            </g>
          )}

          <rect
            x={M.left}
            y={M.top}
            width={PW}
            height={PH}
            fill="transparent"
            onMouseMove={onMove}
            onMouseLeave={() => setHover(null)}
          />
        </svg>

        {hover !== null && (
          <div
            className="pointer-events-none absolute top-2 rounded-md border border-zinc-200 bg-white/95 px-3 py-2 text-xs shadow dark:border-zinc-700 dark:bg-zinc-900/95"
            style={
              x(offsets[hover]) > W / 2
                ? { right: `${((W - x(offsets[hover])) / W) * 100 + 1}%` }
                : { left: `${(x(offsets[hover]) / W) * 100 + 1}%` }
            }
          >
            <div className="mb-1 font-medium">Tap {offsets[hover]}</div>
            {SERIES.map(({ key, label, color }) => (
              <div key={key} className="flex items-center gap-2 tabular-nums">
                <span className="inline-block h-2 w-2 rounded-full" style={{ background: color }} />
                {label}: {fmt(stats[key].mean[hover], isNorm)} ± {fmt(stats[key][errKind][hover], isNorm)}
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
