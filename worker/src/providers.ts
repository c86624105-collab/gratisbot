export interface ProviderPreset {
  name: string;
  baseUrl: string;
  keyVar: string;
  model: string;
  keyOptional?: boolean;
  free: "all" | "keyless" | "data";
}

export const PROVIDERS: Record<string, ProviderPreset> = {
  nim: { name: "NVIDIA NIM", baseUrl: "https://integrate.api.nvidia.com/v1", keyVar: "NVIDIA_API_KEY", model: "google/gemma-4-31b-it", free: "all" },
  openrouter: { name: "OpenRouter", baseUrl: "https://openrouter.ai/api/v1", keyVar: "OPENROUTER_API_KEY", model: "nvidia/nemotron-3-super-120b-a12b:free", free: "data" },
  mistral: { name: "Mistral", baseUrl: "https://api.mistral.ai/v1", keyVar: "MISTRAL_API_KEY", model: "ministral-14b-latest", free: "all" },
  ovh: { name: "OVHcloud", baseUrl: "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1", keyVar: "OVH_API_KEY", model: "gpt-oss-120b", keyOptional: true, free: "keyless" },
  llm7: { name: "LLM7.io", baseUrl: "https://api.llm7.io/v1", keyVar: "LLM7_API_KEY", model: "GLM-5.3-Flash", keyOptional: true, free: "data" },
  groq: { name: "Groq", baseUrl: "https://api.groq.com/openai/v1", keyVar: "GROQ_API_KEY", model: "llama-3.3-70b-versatile", free: "all" },
  gemini: { name: "Gemini", baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai", keyVar: "GEMINI_API_KEY", model: "gemini-2.5-flash", free: "data" },
};
