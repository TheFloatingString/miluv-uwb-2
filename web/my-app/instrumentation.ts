// Runs once when the Next.js server starts: parse the CSVs and warm the in-memory stats caches.
export async function register() {
  if (process.env.NEXT_RUNTIME === "nodejs") {
    const { getAllStats } = await import("./lib/cir");
    const { getAllDeltStats } = await import("./lib/delt");
    getAllStats().catch((err) => console.error("[cir] failed to load source data:", err));
    getAllDeltStats().catch((err) => console.error("[delt] failed to load source data:", err));
  }
}
