export interface BenchTarget {
  provider: string;
  model: string;
  baseUrl: string;
  key?: string;
}

export interface BenchResult {
  provider: string;
  model: string;
  status: "ok" | "partial" | "failed" | "skipped";
  score: number;
  accuracy: number;
  reliability: number;
  latency: number | null;
  tps: number | null;
}

const clean = (text: string) => text.replace(/<think>[\s\S]*?<\/think>/g, "").replace(/```\w*\n?|```/g, "").trim();

export const TESTS: [string, (text: string) => boolean][] = [
  ["What is 17 * 23? Reply with only the number.", (t) => (clean(t).match(/-?\d+/g) ?? []).pop() === "391"],
  [
    "All bloops are razzies and all razzies are lazzies. Are all bloops lazzies? Answer with only yes or no.",
    (t) => clean(t).toLowerCase().replace(/^[\s*]+/, "").startsWith("yes"),
  ],
  [
    'Reply with exactly this JSON and nothing else: {"status": "ok", "count": 3}',
    (t) => {
      try {
        const v = JSON.parse(clean(t));
        return v.status === "ok" && v.count === 3 && Object.keys(v).length === 2;
      } catch {
        return false;
      }
    },
  ],
  [
    "What does this Python code print? print(len([x for x in range(10) if x % 3 == 0])) Reply with only the output.",
    (t) => clean(t).replace(/`/g, "").trim() === "4",
  ],
];

export function score(accuracy: number, reliability: number, tps: number | null): number {
  const speed = tps === null ? 0 : Math.min(1, tps / 100);
  return Math.round(1000 * (0.6 * accuracy + 0.2 * speed + 0.2 * reliability)) / 10;
}

export async function benchmarkModel(target: BenchTarget, deadline: number, timeoutMs: number): Promise<BenchResult> {
  let passed = 0;
  let ok = 0;
  const latencies: number[] = [];
  const speeds: number[] = [];
  for (const [prompt, check] of TESTS) {
    const remaining = Math.min(timeoutMs, deadline - Date.now());
    if (remaining <= 0) break;
    const start = Date.now();
    try {
      const res = await fetch(`${target.baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", ...(target.key ? { authorization: `Bearer ${target.key}` } : {}) },
        body: JSON.stringify({ model: target.model, messages: [{ role: "user", content: prompt }], temperature: 0, max_tokens: 512 }),
        signal: AbortSignal.timeout(remaining),
      });
      if (!res.ok) {
        if ([401, 403, 404].includes(res.status)) break;
        continue;
      }
      const data: any = await res.json();
      const seconds = (Date.now() - start) / 1000;
      const text = data?.choices?.[0]?.message?.content ?? "";
      ok++;
      latencies.push(seconds);
      const tokens = data?.usage?.completion_tokens;
      if (tokens && seconds > 0) speeds.push(tokens / seconds);
      if (text && check(text)) passed++;
    } catch {
      continue;
    }
  }
  const total = TESTS.length;
  const accuracy = passed / total;
  const reliability = ok / total;
  const tps = speeds.length ? speeds.reduce((a, b) => a + b, 0) / speeds.length : null;
  const latency = latencies.length ? latencies.reduce((a, b) => a + b, 0) / latencies.length : null;
  const status = ok === 0 ? (latencies.length === 0 && Date.now() >= deadline ? "skipped" : "failed") : ok === total ? "ok" : "partial";
  return {
    provider: target.provider,
    model: target.model,
    status,
    score: ok === 0 ? 0 : score(accuracy, reliability, tps),
    accuracy,
    reliability,
    latency,
    tps,
  };
}

export function formatResults(results: BenchResult[], at: number, ageText: string): string {
  const lines = results.map((r, i) => {
    const s = r.status === "ok" || r.status === "partial" ? r.score.toFixed(0) : r.status.toUpperCase();
    const tps = r.tps === null ? "-" : r.tps.toFixed(0);
    const lat = r.latency === null ? "-" : `${r.latency.toFixed(1)}s`;
    return `${i + 1}. ${r.model} (${r.provider}) score ${s}, latency ${lat}, ${tps} tok/s, accuracy ${Math.round(r.accuracy * 100)}%`;
  });
  return [`Benchmark from ${ageText} (${new Date(at).toISOString()})`, "Score = 60% accuracy + 20% speed + 20% reliability", ...lines].join("\n");
}
