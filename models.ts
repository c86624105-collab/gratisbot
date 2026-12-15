import { PROVIDERS, ProviderPreset } from "./providers";

export interface ModelEntry {
  id: string;
  free: boolean | null;
}

export interface ModelList {
  at: number;
  models: ModelEntry[];
  error?: string;
}

export type ModelStatus = "ok" | "paid" | "missing" | "unknown";

const NON_CHAT = /embed|rerank|safety|guard|moderation|reward|tts|whisper|voxtral|transcri|audio|speech|ocr|parse|diffusion|image|seedance|kling|bge|-fim|clip/i;

function zero(value: unknown): boolean {
  return value !== undefined && value !== null && value !== "" && Number(value) === 0;
}

export function isFree(p: ProviderPreset, hasKey: boolean, raw: any): boolean | null {
  if (p.free === "all") return true;
  if (p.free === "keyless") return !hasKey;
  if (String(raw.id).endsWith(":free")) return true;
  if ("tier" in raw) return raw.tier === "turbo";
  const pricing = raw.pricing;
  if (pricing && "prompt" in pricing && "completion" in pricing) return zero(pricing.prompt) && zero(pricing.completion);
  return null;
}

export function isChat(raw: any): boolean {
  if (NON_CHAT.test(raw.id)) return false;
  if (raw.model_type && raw.model_type !== "chat") return false;
  if (raw.capabilities?.completion_chat === false) return false;
  const outputs = raw.architecture?.output_modalities;
  return !outputs || (outputs.length === 1 && outputs[0] === "text");
}

export function toEntries(p: ProviderPreset, hasKey: boolean, raws: any[]): ModelEntry[] {
  return raws
    .filter(isChat)
    .map((raw) => ({ id: String(raw.id), free: isFree(p, hasKey, raw) }))
    .sort((a, b) => Number(b.free === true) - Number(a.free === true) || a.id.localeCompare(b.id));
}

export function status(list: ModelList | null, model: string): ModelStatus {
  if (!list) return "unknown";
  const entry = list.models.find((m) => m.id === model);
  if (!entry) return "missing";
  return entry.free === false ? "paid" : "ok";
}

export function freeAlternative(id: string, list: ModelList | null): string | undefined {
  if (!list) return undefined;
  const preferred = list.models.find((m) => m.id === PROVIDERS[id].model && m.free);
  return preferred?.id ?? list.models.find((m) => m.free)?.id;
}

export function age(at: number, now = Date.now()): string {
  const minutes = Math.floor((now - at) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 2880) return `${Math.floor(minutes / 60)} h ago`;
  return `${Math.floor(minutes / 1440)} days ago`;
}
