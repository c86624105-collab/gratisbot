export interface ProviderPreset {
  name: string;
  baseUrl: string;
  keyVar: string;
  model: string;
  keyOptional?: boolean;
  free: "all" | "keyless" | "data";
}

// Groq is intentionally the only configured provider. No fallback providers.
export const PROVIDERS: Record<string, ProviderPreset> = {
  groq: {
    name: "Groq",
    baseUrl: "https://api.groq.com/openai/v1",
    keyVar: "GROQ_API_KEY",
    model: "openai/gpt-oss-120b",
    free: "all",
  },
};
