import { readFile } from "node:fs/promises";
import path from "node:path";

/** Taps kept around the first-path index: [PRE before, POST after). */
const PRE = 10;
const POST = 90;

export const DATA_ROOT =
  process.env.DATA_ROOT ?? path.resolve(/*turbopackIgnore: true*/ process.cwd(), "../../data/source_data");

/** to_ids that are behind obstacles in MILUV (mirrors is_nlos_miluv in src/miluv_uwb_2/utils.py). */
const MILUV_NLOS_TO_IDS = new Set([1, 3, 4]);

type CirRow = { label: 0 | 1; fp: number; cir: number[] };

export type ClassStats = { n: number; mean: number[]; std: number[]; sem: number[] };
export type ModeStats = { los: ClassStats; nlos: ClassStats };
export type DatasetStats = {
  id: string;
  title: string;
  source: string;
  nRows: number;
  nSkipped: number;
  offsets: number[];
  raw: ModeStats;
  norm: ModeStats;
};

type DatasetDef = { id: string; title: string; file: string; load: (text: string) => CirRow[] };

const DATASETS: DatasetDef[] = [
  {
    id: "miluv",
    title: "MILUV · cirObstacles_1_random3_0 (ifo001)",
    file: "miluv/cirObstacles_1_random3_0/ifo001/uwb_cir.csv",
    load: parseMiluv,
  },
  {
    id: "ewine",
    title: "eWINE · 2016 paper, part 1",
    file: "ewine/2016_paper/uwb_dataset_part1.csv",
    load: parseEwine,
  },
];

function splitLines(text: string): string[] {
  return text.split(/\r?\n/).filter((l) => l.length > 0);
}

/** MILUV uwb_cir.csv: timestamp,my_id,from_id,to_id,idx,"[c0, c1, ...]" (cir is the quoted last field). */
function parseMiluv(text: string): CirRow[] {
  const lines = splitLines(text);
  const header = lines[0].split(",");
  const toIdx = header.indexOf("to_id");
  const fpIdx = header.indexOf("idx");
  const rows: CirRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    const q = line.indexOf('"');
    if (q < 0) continue;
    const head = line.slice(0, q).split(",");
    const cir = JSON.parse(line.slice(q + 1, line.lastIndexOf('"'))) as number[];
    rows.push({
      label: MILUV_NLOS_TO_IDS.has(Number(head[toIdx])) ? 1 : 0,
      fp: Number(head[fpIdx]),
      cir,
    });
  }
  return rows;
}

/** eWINE 2016: NLOS,RANGE,FP_IDX,...,CIR0..CIR1015 (plain numeric CSV). */
function parseEwine(text: string): CirRow[] {
  const lines = splitLines(text);
  const header = lines[0].split(",");
  const nlosIdx = header.indexOf("NLOS");
  const fpIdx = header.indexOf("FP_IDX");
  const cirStart = header.indexOf("CIR0");
  const rows: CirRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(",");
    const cir = new Array<number>(cells.length - cirStart);
    for (let j = cirStart; j < cells.length; j++) cir[j - cirStart] = Number(cells[j]);
    rows.push({ label: Number(cells[nlosIdx]) >= 0.5 ? 1 : 0, fp: Number(cells[fpIdx]), cir });
  }
  return rows;
}

function classStats(windows: number[][]): ClassStats {
  const n = windows.length;
  const len = PRE + POST;
  const mean = new Array<number>(len).fill(0);
  const std = new Array<number>(len).fill(0);
  for (const w of windows) for (let t = 0; t < len; t++) mean[t] += w[t] / n;
  for (const w of windows) for (let t = 0; t < len; t++) std[t] += (w[t] - mean[t]) ** 2;
  for (let t = 0; t < len; t++) std[t] = n > 1 ? Math.sqrt(std[t] / (n - 1)) : 0;
  const sem = std.map((s) => (n > 0 ? s / Math.sqrt(n) : 0));
  return { n, mean, std, sem };
}

function computeStats(def: DatasetDef, rows: CirRow[]): DatasetStats {
  const raw: [number[][], number[][]] = [[], []];
  const norm: [number[][], number[][]] = [[], []];
  let nSkipped = 0;
  for (const r of rows) {
    const start = Math.floor(r.fp) - PRE;
    if (!Number.isFinite(start) || start < 0 || start + PRE + POST > r.cir.length) {
      nSkipped++;
      continue;
    }
    const w = r.cir.slice(start, start + PRE + POST);
    const peak = Math.max(...w) || 1;
    raw[r.label].push(w);
    norm[r.label].push(w.map((v) => v / peak));
  }
  return {
    id: def.id,
    title: def.title,
    source: def.file,
    nRows: rows.length,
    nSkipped,
    offsets: Array.from({ length: PRE + POST }, (_, i) => i - PRE),
    raw: { los: classStats(raw[0]), nlos: classStats(raw[1]) },
    norm: { los: classStats(norm[0]), nlos: classStats(norm[1]) },
  };
}

async function loadDataset(def: DatasetDef): Promise<DatasetStats> {
  const t0 = performance.now();
  const text = await readFile(path.join(/*turbopackIgnore: true*/ DATA_ROOT, def.file), "utf8");
  const stats = computeStats(def, def.load(text));
  console.log(
    `[cir] ${def.id}: ${stats.nRows} rows (LOS ${stats.raw.los.n}, NLOS ${stats.raw.nlos.n}, skipped ${stats.nSkipped}) in ${Math.round(performance.now() - t0)} ms`,
  );
  return stats;
}

// Shared across module instances (instrumentation + route bundles) in the same server process.
const g = globalThis as typeof globalThis & { __cirCache?: Map<string, Promise<DatasetStats>> };
const cache = (g.__cirCache ??= new Map());

function getDataset(def: DatasetDef): Promise<DatasetStats> {
  let p = cache.get(def.id);
  if (!p) {
    p = loadDataset(def);
    p.catch(() => cache.delete(def.id)); // allow retry after a failed read
    cache.set(def.id, p);
  }
  return p;
}

export function getAllStats(): Promise<DatasetStats[]> {
  return Promise.all(DATASETS.map(getDataset));
}
