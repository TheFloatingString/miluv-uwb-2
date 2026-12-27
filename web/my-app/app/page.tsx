import { Suspense } from "react";
import { connection } from "next/server";
import { getAllStats } from "@/lib/cir";
import { getAllDeltStats } from "@/lib/delt";
import CirChart from "./CirChart";
import DeltChart from "./DeltChart";

async function CirCharts() {
  await connection(); // read at request time from the server-side cache, not baked in at build
  const datasets = await getAllStats();
  return (
    <div className="flex flex-col gap-8">
      {datasets.map((d) => (
        <CirChart key={d.id} data={d} />
      ))}
    </div>
  );
}

async function DeltCharts() {
  await connection();
  const datasets = await getAllDeltStats();
  return (
    <div className="flex flex-col gap-8">
      {datasets.map((d) => (
        <DeltChart key={d.id} data={d} />
      ))}
    </div>
  );
}

const loading = <p className="text-sm text-zinc-500">Loading…</p>;

export default function Home() {
  return (
    <main className="mx-auto w-full max-w-5xl px-4 py-10 sm:px-8">
      <h1 className="text-2xl font-semibold tracking-tight">UWB channel impulse response: LOS vs NLOS</h1>
      <p className="mt-2 max-w-3xl text-sm text-zinc-600 dark:text-zinc-400">
        Each CIR is aligned on its first-path index (tap 0) and cropped to −10…+89 taps. Lines show the per-tap
        mean per class, and the shaded band and whiskers show ±1 std or ±1 SEM.
      </p>
      <div className="mt-8">
        <Suspense fallback={loading}>
          <CirCharts />
        </Suspense>
      </div>

      <h2 className="mt-16 text-2xl font-semibold tracking-tight">Timestamp deltas del_t1–del_t4: LOS vs NLOS</h2>
      <p className="mt-2 max-w-3xl text-sm text-zinc-600 dark:text-zinc-400">
        Ranging-exchange intervals from every MILUV and Husky dataset, pooled per family. Each row keeps the LOS/NLOS
        label of its own dataset (<code className="font-mono">METADATA_DICT</code>). Timestamps are DW1000 32-bit tick
        counters in ns, so values that wrapped are recovered modulo 2³² ticks (≈ 67,216,410 ns). Anything still outside (0, 10⁷) counts as invalid and is excluded. Each
        plot covers the 1st–99th percentile of valid values pooled across both classes. AUC is the chance a random NLOS
        value exceeds a random LOS value (0.5 means no separation).
      </p>
      <div className="mt-8">
        <Suspense fallback={loading}>
          <DeltCharts />
        </Suspense>
      </div>
    </main>
  );
}
