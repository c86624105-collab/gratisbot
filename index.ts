import { benchmarkModel, BenchResult, formatResults } from "./benchmark";
import { age, freeAlternative, ModelList, status, toEntries } from "./models";
import { PROVIDERS, ProviderPreset } from "./providers";

export interface Env {
  KV: KVNamespace;
  RATE_LIMITER: DurableObjectNamespace;
  TELEGRAM_BOT_TOKEN: string;
  WEBHOOK_SECRET?: string;
  TELEGRAM_API?: string;
  ADMIN_USER_IDS?: string;
  ALLOWED_USER_IDS?: string;
  DEFAULT_PROVIDER: string;
  REPLY_TIMEOUT_MS: string;
  HISTORY_LENGTH: string;
  SYSTEM_PROMPT: string;
  MODEL_CACHE_TTL_S?: string;
  BENCHMARK_MAX_MODELS?: string;
  BENCHMARK_CRON_MAX_MODELS?: string;
  BENCHMARK_ACCESS?: string;
  BENCHMARK_COOLDOWN_S?: string;
  [key: string]: unknown;
}

interface Settings {
  provider?: string;
  model?: string;
  prompt?: string;
  ack?: string;
}

interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

interface TgMessage {
  message_id: number;
  text?: string;
  chat: { id: number; type: string };
  from?: { id: number };
  reply_to_message?: { from?: { id: number } };
}

const HELP = `Send a message to chat. In groups, mention me or reply to me.

/provider - show the only provider (Groq)
/model - show the fixed Groq model
/persona <text> - set a system prompt, /persona to reset
/reset - clear this conversation`;

function ids(raw?: string): Set<number> {
  return new Set((raw ?? "").split(",").map((s) => Number(s.trim())).filter((n) => Number.isInteger(n) && n !== 0));
}

function apiKey(env: Env, p: ProviderPreset): string | undefined {
  const value = env[p.keyVar];
  return typeof value === "string" && value ? value : undefined;
}

function available(env: Env, id: string): boolean {
  const p = PROVIDERS[id];
  return !!p && (!!apiKey(env, p) || !!p.keyOptional);
}

async function cachedModels(env: Env, id: string): Promise<ModelList | null> {
  const raw = await env.KV.get(`models:${id}`);
  return raw ? JSON.parse(raw) : null;
}

async function refreshModels(env: Env, id: string): Promise<ModelList | null> {
  const p = PROVIDERS[id];
  const key = apiKey(env, p);
  const previous = await cachedModels(env, id);
  try {
    const res = await fetch(`${p.baseUrl}/models`, { headers: key ? { authorization: `Bearer ${key}` } : {} });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data: any = await res.json();
    const models = toEntries(p, !!key, data.data ?? []);
    if (!models.length) throw new Error("empty model list");
    const list: ModelList = { at: Date.now(), models };
    await env.KV.put(`models:${id}`, JSON.stringify(list));
    return list;
  } catch (e) {
    return previous ? { ...previous, error: (e as Error).message } : null;
  }
}

async function models(env: Env, id: string): Promise<ModelList | null> {
  const list = await cachedModels(env, id);
  const ttl = Number(env.MODEL_CACHE_TTL_S ?? "3600") * 1000;
  return list && Date.now() - list.at < ttl ? list : refreshModels(env, id);
}

function listAge(list: ModelList | null): string {
  if (!list) return "Model list: not available";
  return `Model list: updated ${age(list.at)}${list.error ? ` (refresh failed: ${list.error}, showing last good list)` : ""}`;
}

async function telegram(env: Env, method: string, body: unknown): Promise<any> {
  const base = env.TELEGRAM_API ?? "https://api.telegram.org";
  const res = await fetch(`${base}/bot${env.TELEGRAM_BOT_TOKEN}/${method}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

async function reply(env: Env, chatId: number, text: string): Promise<void> {
  for (let i = 0; i < text.length || i === 0; i += 4096) {
    await telegram(env, "sendMessage", { chat_id: chatId, text: text.slice(i, i + 4096) || "(empty)" });
  }
}

async function complete(env: Env, settings: Settings, messages: ChatMessage[]): Promise<string> {
  const p = PROVIDERS.groq;
  const key = apiKey(env, p);
  if (!key) return "خدمة Groq غير متاحة مؤقتًا. إعداد الخدمة غير مكتمل.";
  try {
    const res = await fetch(`${p.baseUrl}/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
      body: JSON.stringify({ model: p.model, messages }),
      signal: AbortSignal.timeout(Number(env.REPLY_TIMEOUT_MS)),
    });
    if (!res.ok) {
      console.error(`Groq request failed: HTTP ${res.status}`);
      return "خدمة Groq غير متاحة مؤقتًا. حاول مرة تانية لاحقًا.";
    }
    const data: any = await res.json();
    const answer = data?.choices?.[0]?.message?.content;
    return typeof answer === "string" && answer.trim()
      ? answer
      : "خدمة Groq لم ترجع ردًا حاليًا. حاول مرة تانية.";
  } catch (e) {
    console.error("Groq request error:", (e as Error).name);
    return "خدمة Groq غير متاحة مؤقتًا. حاول مرة تانية لاحقًا.";
  }
}

async function handleCommand(env: Env, msg: TgMessage, userId: number, settings: Settings): Promise<string> {
  const [command, ...rest] = (msg.text ?? "").split(/\s+/);
  const arg = rest.join(" ").trim();
  const name = command.split("@")[0];
  const save = () => env.KV.put(`user:${userId}`, JSON.stringify(settings));
  switch (name) {
    case "/start":
    case "/help":
      return HELP;
    case "/reset":
      await env.KV.delete(`hist:${msg.chat.id}:${userId}`);
      return "Conversation cleared.";
    case "/provider":
      if (!arg) {
        const current = "groq";
        return Object.keys(PROVIDERS)
          .filter((id) => available(env, id))
          .map((id) => `${id === current ? "* " : "  "}${id} (${PROVIDERS[id].name})`)
          .join("\n");
      }
      if (arg !== "groq" || !available(env, "groq")) return "المتاح حاليًا هو Groq فقط.";
      settings.provider = arg;
      delete settings.model;
      delete settings.ack;
      await save();
      return `Provider set to ${PROVIDERS[arg].name}, model ${PROVIDERS[arg].model}`;
    case "/model":
      return `Groq model: ${PROVIDERS.groq.model} (fixed)`;
    case "/benchmark":
      return "Benchmark is disabled; the bot uses one fixed Groq model.";
    case "/refresh": {
      if (!ids(env.ADMIN_USER_IDS).has(userId)) return "Admins only.";
      const lines = await refreshAll(env);
      return lines.join("\n") || "No provider configured.";
    }
    case "/persona":
      if (arg) settings.prompt = arg;
      else delete settings.prompt;
      await save();
      return arg ? "Persona saved." : "Persona reset to default.";
    default:
      return "Unknown command. /help";
  }
}

async function handleMessage(env: Env, msg: TgMessage, botUsername: string, botId: number, updateId: number): Promise<void> {
  const userId = msg.from?.id;
  let text = msg.text ?? "";
  if (!userId || !text) return;
  if (msg.chat.type !== "private") {
    const mention = `@${botUsername}`.toLowerCase();
    const index = text.toLowerCase().indexOf(mention);
    if (index >= 0) text = (text.slice(0, index) + text.slice(index + mention.length)).trim();
    else if (msg.reply_to_message?.from?.id !== botId) return;
  }
  if (!text.trim()) return;
  const admins = ids(env.ADMIN_USER_IDS);
  const allowed = ids(env.ALLOWED_USER_IDS);
  if (!admins.has(userId) && allowed.size > 0 && !allowed.has(userId)) {
    await reply(env, msg.chat.id, `You are not on this bot's allowlist (your id: ${userId}).`);
    return;
  }
  const settings: Settings = JSON.parse((await env.KV.get(`user:${userId}`)) ?? "{}");
  if (text.startsWith("/")) {
    await reply(env, msg.chat.id, await handleCommand(env, msg, userId, settings));
    return;
  }
  if (!apiKey(env, PROVIDERS.groq)) {
    await reply(env, msg.chat.id, "خدمة Groq غير متاحة مؤقتًا. إعداد الخدمة غير مكتمل.");
    return;
  }
  let quota: { allowed: boolean; remaining: number; duplicate?: boolean };
  try {
    const limiter = env.RATE_LIMITER.get(env.RATE_LIMITER.idFromName("global-daily-100"));
    const quotaResponse = await limiter.fetch("https://counter/consume", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ updateId }),
    });
    if (!quotaResponse.ok) throw new Error(`quota HTTP ${quotaResponse.status}`);
    quota = await quotaResponse.json() as { allowed: boolean; remaining: number; duplicate?: boolean };
  } catch (e) {
    console.error("Daily quota unavailable:", (e as Error).name);
    await reply(env, msg.chat.id, "الخدمة غير متاحة مؤقتًا. حاول مرة تانية لاحقًا.");
    return;
  }
  if (quota.duplicate) return;
  if (!quota.allowed) {
    await reply(env, msg.chat.id, "وصلنا للحد اليومي: 100 رسالة لكل مستخدمي البوت معًا. الحد بيتجدد يوميًا عند منتصف الليل بتوقيت UTC.");
    return;
  }
  const historyKey = `hist:${msg.chat.id}:${userId}`;
  const history: ChatMessage[] = JSON.parse((await env.KV.get(historyKey)) ?? "[]");
  const limit = Number(env.HISTORY_LENGTH);
  await telegram(env, "sendChatAction", { chat_id: msg.chat.id, action: "typing" });
  const answer = await complete(env, settings, [
    { role: "system", content: settings.prompt ?? env.SYSTEM_PROMPT },
    ...history.slice(-limit),
    { role: "user", content: text },
  ]);
  await reply(env, msg.chat.id, answer);
  history.push({ role: "user", content: text }, { role: "assistant", content: answer });
  await env.KV.put(historyKey, JSON.stringify(history.slice(-limit)));
}

async function refreshAll(env: Env): Promise<string[]> {
  const targets = Object.keys(PROVIDERS).filter((id) => available(env, id));
  const lists = await Promise.all(targets.map((id) => refreshModels(env, id)));
  return targets.map((id, i) => {
    const list = lists[i];
    if (!list) return `${PROVIDERS[id].name}: failed, no saved list`;
    const free = list.models.filter((m) => m.free).length;
    return `${PROVIDERS[id].name}: ${list.models.length} chat models, ${free} free${list.error ? ` (refresh failed: ${list.error}, kept list from ${age(list.at)})` : ""}`;
  });
}

async function runBenchmark(env: Env, cap: number, budgetMs: number): Promise<BenchResult[]> {
  const deadline = Date.now() + budgetMs;
  const targets = [];
  for (const id of Object.keys(PROVIDERS).filter((id) => available(env, id))) {
    const list = await models(env, id);
    const free = (list?.models ?? []).filter((m) => m.free).map((m) => m.id);
    const ordered = [PROVIDERS[id].model, ...free].filter((m, i, all) => free.includes(m) && all.indexOf(m) === i);
    if (ordered.length) targets.push({ id, ordered });
  }
  const picked: { provider: string; model: string; baseUrl: string; key?: string }[] = [];
  for (let round = 0; picked.length < cap && targets.some((t) => t.ordered.length > round); round++) {
    for (const t of targets) {
      if (picked.length >= cap || !t.ordered[round]) continue;
      picked.push({ provider: t.id, model: t.ordered[round], baseUrl: PROVIDERS[t.id].baseUrl, key: apiKey(env, PROVIDERS[t.id]) });
    }
  }
  const results: BenchResult[] = [];
  for (const target of picked) results.push(await benchmarkModel(target, deadline, 8000));
  results.sort((a, b) => b.score - a.score);
  await env.KV.put("benchmark", JSON.stringify({ at: Date.now(), results }));
  return results;
}

async function benchmarkCommand(env: Env, userId: number, arg: string): Promise<string> {
  const allowed = env.BENCHMARK_ACCESS === "all" || ids(env.ADMIN_USER_IDS).has(userId);
  if (!allowed) return "Benchmarks are limited to admins.";
  const last = JSON.parse((await env.KV.get("benchmark")) ?? "null");
  if (arg !== "run") {
    return last ? formatResults(last.results, last.at, age(last.at)) : "No benchmark results yet. Send /benchmark run";
  }
  const cooldown = Number(env.BENCHMARK_COOLDOWN_S ?? "1800") * 1000;
  if (last && Date.now() - last.at < cooldown) return `Please wait ${Math.ceil((last.at + cooldown - Date.now()) / 60000)} min.`;
  const results = await runBenchmark(env, Number(env.BENCHMARK_MAX_MODELS ?? "2"), 20000);
  return formatResults(results, Date.now(), "just now");
}

async function botIdentity(env: Env): Promise<{ username: string; id: number }> {
  const cached = await env.KV.get("bot:me");
  if (cached) return JSON.parse(cached);
  const me = (await telegram(env, "getMe", {})).result;
  const identity = { username: me.username, id: me.id };
  await env.KV.put("bot:me", JSON.stringify(identity));
  return identity;
}

// A single Durable Object serializes all users' quota consumption atomically.
export class DailyCounter {
  constructor(private state: DurableObjectState) {}

  async fetch(request: Request): Promise<Response> {
    if (request.method !== "POST") return new Response("method not allowed", { status: 405 });
    const body = await request.json() as { updateId?: number };
    const updateId = Number(body.updateId ?? 0);
    const day = new Date().toISOString().slice(0, 10); // UTC day boundary
    const result = await this.state.storage.transaction(async (txn) => {
      const saved = await txn.get<{ day: string; count: number; seen: number[] }>("daily");
      const current = saved?.day === day ? saved : { day, count: 0, seen: [] };
      if (updateId && current.seen.includes(updateId)) {
        return { allowed: false, duplicate: true, remaining: Math.max(0, 100 - current.count) };
      }
      if (current.count >= 100) return { allowed: false, remaining: 0 };
      current.count += 1;
      if (updateId) current.seen.push(updateId);
      await txn.put("daily", current);
      return { allowed: true, remaining: 100 - current.count };
    });
    return Response.json(result);
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method !== "POST") return new Response("bot webhook is running");
    if (env.WEBHOOK_SECRET && request.headers.get("x-telegram-bot-api-secret-token") !== env.WEBHOOK_SECRET) {
      return new Response("forbidden", { status: 403 });
    }
    const update: any = await request.json();
    if (update.message) {
      const me = await botIdentity(env);
      try {
        await handleMessage(env, update.message, me.username, me.id, Number(update.update_id ?? 0));
      } catch (e) {
        console.error(e);
      }
    }
    return new Response("ok");
  },

  async scheduled(controller: ScheduledController, env: Env, ctx: ExecutionContext): Promise<void> {
    console.log((await refreshAll(env)).join("\n"));
    const cap = Number(env.BENCHMARK_CRON_MAX_MODELS ?? "0");
    if (cap > 0) console.log(formatResults(await runBenchmark(env, cap, 600000), Date.now(), "just now"));
  },
};
