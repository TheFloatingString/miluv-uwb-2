import { readFile } from "node:fs/promises";
import path from "node:path";
import { DATA_ROOT } from "./cir";

export const DELT_FEATURES = ["del_t1", "del_t2", "del_t3", "del_t4"] as const;
export type DeltFeature = (typeof DELT_FEATURES)[number];

/**
 * Valid-value window. Raw deltas can be off by multiples of the counter wrap (e.g. ≈ -6.7e7, or ≈ -6e10
 * for Husky del_t3 where rx2 is stored unwrapped but rx3 is not); real delays are positive and well below this bound.
 */
const VALID_MIN = 0;
const VALID_MAX = 1e7;
const BINS = 40;
/**
 * Timestamps are DW1000 32-bit tick counters converted to ns (1 tick = 1/(499.2 MHz·128) ≈ 15.65 ps),
 * so they wrap every 2^32 ticks ≈ 67,216,410 ns. Deltas that crossed a wrap are recovered modulo this.
 * (Not 2^26 = 67,108,864: that is ~107.5 µs short per wrap and corrupts deltas against unwrapped timestamps.)
 */
const WRAP = (2 ** 32 / (499.2e6 * 128)) * 1e9;
/** Below this valid fraction a feature is reported as unusable rather than plotted. */
const MIN_VALID_FRACTION = 0.5;
/** Speed of light in m/ns, for the DS-TWR range check. */
const C_M_PER_NS = 0.299792458;
/** A DS-TWR range rebuilt from the del_t values counts as matching range_raw within this tolerance (m). */
const RECON_TOL_M = 0.005;
/** MILUV anchors are 0–5; ids ≥ 10 are tags on drones (inter-drone ranges have no anchor LOS/NLOS label). */
const MAX_ANCHOR_ID = 9;

type Family = "miluv" | "husky";
type RangeDef = { id: string; family: Family; title: string; files: string[]; nlosToIds: number[] };

// Mirrors METADATA_DICT in src/miluv_uwb_2/dataloader.py
const DATASETS: RangeDef[] = [
  {
    id: "miluv_cirObstacles_1_random3_0",
    family: "miluv",
    title: "cirObstacles_1_random3_0",
    files: ["miluv/cirObstacles_1_random3_0/ifo001/uwb_range.csv"],
    nlosToIds: [1, 3, 4],
  },
  {
    id: "miluv_cirObstacles_3_random_0",
    family: "miluv",
    title: "cirObstacles_3_random_0",
    files: [
      "miluv/cirObstacles_3_random_0/ifo001/uwb_range.csv",
      "miluv/cirObstacles_3_random_0/ifo002/uwb_range.csv",
      "miluv/cirObstacles_3_random_0/ifo003/uwb_range.csv",
    ],
    nlosToIds: [1, 3, 4],
  },
  {
    id: "miluv_cirObstaclesOneTag_1_static_0",
    family: "miluv",
    title: "cirObstaclesOneTag_1_static_0",
    files: ["miluv/cirObstaclesOneTag_1_static_0/ifo001/uwb_range.csv"],
    nlosToIds: [1, 3, 4],
  },
  { id: "husky_uwb_los_all", family: "husky", title: "uwb_los_all", files: ["husky/calibrated_uwb_los_all.csv"], nlosToIds: [] },
  { id: "husky_uwb_nlos_0_1_4", family: "husky", title: "uwb_nlos_0_1_4", files: ["husky/calibrated_uwb_nlos_0_1_4.csv"], nlosToIds: [0, 1, 4] },
  { id: "husky_uwb_nlos_2_3_11", family: "husky", title: "uwb_nlos_2_3_11", files: ["husky/calibrated_uwb_nlos_2_3_11.csv"], nlosToIds: [2, 3, 11] },
  { id: "husky_uwb_nlos_3_5_11", family: "husky", title: "uwb_nlos_3_5_11", files: ["husky/calibrated_uwb_nlos_3_5_11.csv"], nlosToIds: [3, 5, 11] },
  {
    id: "husky_uwb_nlos_all_nonsevere",
    family: "husky",
    title: "uwb_nlos_all_nonsevere",
    files: ["husky/calibrated_uwb_nlos_all_nonsevere.csv"],
    nlosToIds: [0, 1, 2, 3, 4, 5, 11],
  },
];

export type ClassSummary = {
  n: number;
  nInvalid: number;
  mean: number;
  std: number;
  q: { p05: number; p25: number; p50: number; p75: number; p95: number };
  hist: number[]; // density (fraction of valid values per bin)
};

export type FeatureSummary = {
  feature: DeltFeature;
  binEdges: number[];
  los: ClassSummary;
  nlos: ClassSummary;
  /** P(NLOS value > LOS value); 0.5 = no separation; NaN if a class is empty. */
  auc: number;
  /** Rows whose raw delta was out of range but recovered by unwrapping modulo the 32-bit tick wrap. */
  nUnwrapped: number;
  usable: boolean;
};

export type DeltStats = {
  id: string;
  family: Family;
  title: string;
  /** "file" = one METADATA_DICT dataset; "pooled" = all datasets of a family, each with its own labels. */
  kind: "file" | "pooled";
  files: string[];
  nRows: number;
  nLos: number;
  nNlos: number;
  /** Inter-drone rows (to_id is a tag, not an anchor) dropped before analysis. */
  nExcluded: number;
  /** Rows where c/2·(del_t1 − del_t3/del_t4·del_t2), after unwrapping, is within RECON_TOL_M of range_raw. */
  nReconstructed: number;
  /** null for pooled datasets (labels differ per source file). */
  nlosToIds: number[] | null;
  /** For pooled datasets: the per-dataset breakdown that went into it. */
  parts: { title: string; nLos: number; nNlos: number; nlosToIds: number[] }[];
  features: FeatureSummary[];
};

type Row = { nlos: boolean; del: [number, number, number, number]; rangeRaw: number };

/** Split one CSV line, honouring double-quoted fields (e.g. "[0. 0. 0.]", "(21, 3)"). */
function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') {
      if (inQ && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else inQ = !inQ;
    } else if (c === "," && !inQ) {
      out.push(cur);
      cur = "";
    } else cur += c;
  }
  out.push(cur);
  return out;
}

function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return NaN;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** Mann–Whitney AUC: P(b > a) + 0.5·P(b = a), via rank sum. */
function auc(a: number[], b: number[]): number {
  if (!a.length || !b.length) return NaN;
  const all = [...a.map((v) => ({ v, g: 0 })), ...b.map((v) => ({ v, g: 1 }))].sort((x, y) => x.v - y.v);
  let rankSumB = 0;
  for (let i = 0; i < all.length; ) {
    let j = i;
    while (j < all.length && all[j].v === all[i].v) j++;
    const avgRank = (i + j + 1) / 2; // 1-based average rank for ties
    for (let k = i; k < j; k++) if (all[k].g === 1) rankSumB += avgRank;
    i = j;
  }
  return (rankSumB - (b.length * (b.length + 1)) / 2) / (a.length * b.length);
}

const isValid = (v: number) => Number.isFinite(v) && v > VALID_MIN && v < VALID_MAX;
const unwrap = (v: number) => ((v % WRAP) + WRAP) % WRAP;

function summarize(values: number[], nInvalid: number, edges: number[]): ClassSummary {
  const s = [...values].sort((x, y) => x - y);
  const n = s.length;
  const mean = n ? s.reduce((acc, v) => acc + v, 0) / n : NaN;
  const std = n > 1 ? Math.sqrt(s.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (n - 1)) : 0;
  const hist = new Array<number>(BINS).fill(0);
  const lo = edges[0];
  const width = (edges[BINS] - lo) / BINS;
  for (const v of s) {
    const b = Math.floor((v - lo) / width);
    if (b >= 0 && b < BINS) hist[b]++;
    else if (b === BINS) hist[BINS - 1]++;
  }
  return {
    n,
    nInvalid,
    mean,
    std,
    q: { p05: quantile(s, 0.05), p25: quantile(s, 0.25), p50: quantile(s, 0.5), p75: quantile(s, 0.75), p95: quantile(s, 0.95) },
    hist: hist.map((c) => (n ? c / n : 0)),
  };
}

function summarizeFeature(feature: DeltFeature, los: number[], nlos: number[]): FeatureSummary {
  let nUnwrapped = 0;
  const clean = (xs: number[]) =>
    xs
      .map((v) => {
        if (isValid(v) || !Number.isFinite(v)) return v;
        const u = unwrap(v);
        if (isValid(u)) nUnwrapped++;
        return u;
      })
      .filter(isValid);
  const losV = clean(los);
  const nlosV = clean(nlos);
  const usable = (losV.length + nlosV.length) / Math.max(1, los.length + nlos.length) >= MIN_VALID_FRACTION;
  // Shared display range: 1st–99th percentile of the pooled valid values (keeps rare spikes from flattening the plot).
  const pooled = [...losV, ...nlosV].sort((x, y) => x - y);
  let lo = quantile(pooled, 0.01);
  let hi = quantile(pooled, 0.99);
  if (!(hi - lo > 1e-6)) {
    lo = (Number.isFinite(lo) ? lo : 0) - 1;
    hi = (Number.isFinite(hi) ? hi : 0) + 1;
  }
  const edges = Array.from({ length: BINS + 1 }, (_, i) => lo + ((hi - lo) * i) / BINS);
  return {
    feature,
    binEdges: edges,
    los: summarize(losV, los.length - losV.length, edges),
    nlos: summarize(nlosV, nlos.length - nlosV.length, edges),
    auc: auc(losV, nlosV),
    nUnwrapped,
    usable,
  };
}

function reconstructs(r: Row): boolean {
  const [t1, t2, t3, t4] = r.del.map(unwrap);
  const range = 0.5 * (t1 - (t3 / t4) * t2) * C_M_PER_NS;
  return Math.abs(range - r.rangeRaw) < RECON_TOL_M;
}

function buildStats(
  meta: Pick<DeltStats, "id" | "family" | "title" | "kind" | "files" | "nlosToIds" | "parts">,
  rows: Row[],
  nExcluded: number,
): DeltStats {
  const los = rows.filter((r) => !r.nlos);
  const nlos = rows.filter((r) => r.nlos);
  return {
    ...meta,
    nRows: rows.length,
    nLos: los.length,
    nNlos: nlos.length,
    nExcluded,
    nReconstructed: rows.filter(reconstructs).length,
    features: DELT_FEATURES.map((f, k) =>
      summarizeFeature(
        f,
        los.map((r) => r.del[k]),
        nlos.map((r) => r.del[k]),
      ),
    ),
  };
}

async function loadRows(def: RangeDef): Promise<{ rows: Row[]; nExcluded: number }> {
  const nlosSet = new Set(def.nlosToIds);
  const rows: Row[] = [];
  let nExcluded = 0;
  for (const file of def.files) {
    const text = await readFile(path.join(/*turbopackIgnore: true*/ DATA_ROOT, file), "utf8");
    const lines = text.split(/\r?\n/).filter((l) => l.length > 0);
    const header = splitCsvLine(lines[0]);
    const toIdx = header.indexOf("to_id");
    const rangeIdx = header.indexOf("range_raw");
    const featIdx = DELT_FEATURES.map((f) => header.indexOf(f));
    for (let i = 1; i < lines.length; i++) {
      const cells = splitCsvLine(lines[i]);
      const toId = Number(cells[toIdx]);
      if (def.family === "miluv" && toId > MAX_ANCHOR_ID) {
        nExcluded++;
        continue;
      }
      rows.push({
        nlos: nlosSet.has(toId),
        del: featIdx.map((fi) => Number(cells[fi])) as Row["del"],
        rangeRaw: Number(cells[rangeIdx]),
      });
    }
  }
  return { rows, nExcluded };
}

async function loadAll(): Promise<DeltStats[]> {
  const t0 = performance.now();
  const loaded = await Promise.all(DATASETS.map(loadRows));
  // One pooled dataset per family; every row keeps the LOS/NLOS label of its own source dataset.
  const all = (["miluv", "husky"] as const).map((family) => {
    const idx = DATASETS.flatMap((d, i) => (d.family === family ? [i] : []));
    return buildStats(
      {
        id: `${family}_all`,
        family,
        title: `${family === "miluv" ? "MILUV" : "Husky"}: all ${idx.length} datasets`,
        kind: "pooled",
        files: idx.flatMap((i) => DATASETS[i].files),
        nlosToIds: null,
        parts: idx.map((i) => ({
          title: DATASETS[i].title,
          nLos: loaded[i].rows.filter((r) => !r.nlos).length,
          nNlos: loaded[i].rows.filter((r) => r.nlos).length,
          nlosToIds: DATASETS[i].nlosToIds,
        })),
      },
      idx.flatMap((i) => loaded[i].rows),
      idx.reduce((acc, i) => acc + loaded[i].nExcluded, 0),
    );
  });
  for (const d of all) {
    console.log(
      `[delt] ${d.id}: ${d.nRows} rows (LOS ${d.nLos}, NLOS ${d.nNlos}, excluded ${d.nExcluded}), range rebuilt ${d.nReconstructed}/${d.nRows}`,
    );
  }
  console.log(`[delt] loaded ${DATASETS.length} datasets in ${Math.round(performance.now() - t0)} ms`);
  return all;
}

const g = globalThis as typeof globalThis & { __deltAll?: Promise<DeltStats[]> };

export function getAllDeltStats(): Promise<DeltStats[]> {
  if (!g.__deltAll) {
    g.__deltAll = loadAll();
    g.__deltAll.catch(() => {
      g.__deltAll = undefined; // allow retry after a failed read
    });
  }
  return g.__deltAll;
}
