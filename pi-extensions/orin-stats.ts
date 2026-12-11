// orin-stats — Live TPS / TTFT / context-window status bar for the orin-server engine.
//
// Shows, in Pi's status bar (like DeepSeek-harness footers):
//   orin: 7.9 t/s | TTFT 2.4s | pp 11.4 t/s | cache 76% | ctx 1.9k/16k (12%)
//
// During streaming it displays a live token rate; after each assistant message it
// switches to the authoritative per-request metrics from GET /metrics.
import { type ExtensionAPI } from "@earendil-works/pi-coding-agent";

const METRICS_URL = "http://127.0.0.1:8082/metrics";

interface OrinMetrics {
  req_id: number;
  prompt_tokens: number;
  cached_tokens: number;
  new_prefill_tokens: number;
  gen_tokens: number;
  ttft_ms: number;
  prefill_sec: number;
  prefill_tps: number;
  gen_sec: number;
  gen_tps: number;
  cache_hit_pct: number;
  ctx_max: number;
  ctx_used: number;
  gpu_slots: number;
  ts_ms: number;
}

async function fetchMetrics(): Promise<OrinMetrics | null> {
  try {
    const res = await fetch(METRICS_URL, { signal: AbortSignal.timeout(2000) });
    if (!res.ok) return null;
    return (await res.json()) as OrinMetrics;
  } catch {
    return null;
  }
}

function fmtK(n: number): string {
  if (n >= 10000) return `${Math.round(n / 1000)}k`;
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
}

function fmtSec(ms: number): string {
  return ms >= 10000 ? `${(ms / 1000).toFixed(0)}s` : `${(ms / 1000).toFixed(1)}s`;
}

export default function (pi: ExtensionAPI) {
  let t0 = 0;          // assistant request start (message_start)
  let ttftMs = 0;      // time to first streamed update
  let updates = 0;     // streamed update count (~tokens)
  let lastPaint = 0;   // throttle for live status paints

  const ctxWindowOf = (ctx: any): number => ctx?.model?.contextWindow ?? 16384;

  const ctxUsageOf = (ctx: any): number | null => {
    try {
      const u = ctx.getContextUsage();
      if (u == null) return null;
      if (typeof u === "number") return u;
      if (typeof u.tokens === "number") return u.tokens;
    } catch {
      /* ignore */
    }
    return null;
  };

  const finalStatus = async (ctx: any) => {
    const [m, usedPi] = [await fetchMetrics(), ctxUsageOf(ctx)];
    const used = m?.ctx_used ?? usedPi ?? 0;
    const max = m?.ctx_max ?? ctxWindowOf(ctx);
    const pct = max > 0 ? Math.round((100 * used) / max) : 0;
    let text: string;
    if (m) {
      const ttft = m.ttft_ms > 0 ? ` | TTFT ${fmtSec(m.ttft_ms)}` : "";
      const pp = m.new_prefill_tokens > 0 ? ` | pp ${m.prefill_tps.toFixed(1)} t/s` : "";
      text =
        `orin: ${m.gen_tps.toFixed(1)} t/s${ttft}${pp}` +
        ` | cache ${m.cache_hit_pct.toFixed(0)}% | ctx ${fmtK(used)}/${fmtK(max)} (${pct}%)`;
    } else {
      text = `orin: done | ctx ${fmtK(used)}/${fmtK(max)} (${max > 0 ? Math.round((100 * used) / max) : 0}%)`;
    }
    if (ctx.hasUI) ctx.ui.setStatus("orin", text);
  };

  pi.on("session_start", async (_event, ctx) => {
    const max = ctxWindowOf(ctx);
    if (ctx.hasUI) ctx.ui.setStatus("orin", `orin: idle | ctx 0/${fmtK(max)}`);
  });

  pi.on("message_start", async (event, ctx) => {
    if (event.message?.role !== "assistant") return;
    t0 = Date.now();
    ttftMs = 0;
    updates = 0;
    lastPaint = 0;
    if (ctx.hasUI) ctx.ui.setStatus("orin", "orin: prefilling...");
  });

  pi.on("message_update", async (event, ctx) => {
    if (!t0 || !ctx.hasUI) return;
    updates++;
    const now = Date.now();
    if (!ttftMs) ttftMs = now - t0;
    if (now - lastPaint < 500) return;
    lastPaint = now;
    const genMs = now - t0 - ttftMs;
    const tps = updates > 2 && genMs > 100 ? (updates - 1) / (genMs / 1000) : 0;
    if (tps > 0) {
      ctx.ui.setStatus("orin", `orin: ${tps.toFixed(1)} t/s | TTFT ${fmtSec(ttftMs)}`);
    } else {
      ctx.ui.setStatus("orin", `orin: TTFT ${fmtSec(ttftMs)} | warming up`);
    }
  });

  pi.on("message_end", async (event, ctx) => {
    if (event.message?.role !== "assistant") return;
    await finalStatus(ctx);
    t0 = 0;
  });
}
