import type { RetrievalEvidence } from "./evidence-notes";

export type MemoryJob = {
  id: string; memory_id: string; action: "replay" | "ask"; status: "queued" | "running" | "completed" | "failed";
  phase: string; completed: number; total: number; error?: string; revision?: number;
  question?: string; date?: string; stage?: "retrieval" | "answer" | "update";
  session_id?: string;
  turn_id?: string;
  /** Chat model the question was answered with */
  model?: string;
  answer_partial?: string;
  images?: { id: string; name: string }[];
  result?: { answer?: string; reader_output?: string; evidence?: RetrievalEvidence; update?: { committing: string[]; open_cache: number };
    /** Remembered images the answer names by ID, in order of first mention */
    answer_images?: { id: string; turn_id: string | null }[] };
};
export type SavedMemory = {
  id: string; name: string; source: string; status: string; revision: number; scenario: string;
  /** Ties the memories one history import created for each method */
  group?: string;
  /** Chat model used when a request names none: background commits, insights, titles */
  model?: string;
  updated_at: string; counts: Record<string, number>; total_turns?: number; total_images?: number; pending?: number; job?: MemoryJob;
  /** Topic caches the service is committing in the background */
  update?: { active: number; last: { status: string; reason: string; error?: string } | null };
};
export type EntityRecord = { id: string; name: string; aliases: string[]; source_turn_ids: string[]; manual_revision?: { revision: number } };
export type EpisodeRecord = { id: string; description: string; type: string; source_turn_ids: string[]; bindings: { entity_id: string; role: string }[]; manual_revision?: { revision: number } };
export type FactRecord = { id: string; subject_id: string; object_id: string; relation_id: string; predicate: string; text: string; valid_time: { date?: string; start?: string | null; end?: string | null; precision?: string; resolution?: string } | null; evidence: { source_turn_id: string; source_quote?: string; observed_date?: string }[] };
export type CropRecord = { id: string; parent_id: string; labels: string[]; box: number[] };
export type ImageRecord = { id: string; root_id: string; caption: string; turn_id: string; crops: CropRecord[]; manual_revision?: { revision: number } };
export type MemorySnapshot = {
  memory: SavedMemory; revision: number;
  graph: { entity: EntityRecord[]; episode: EpisodeRecord[]; fact: FactRecord[]; relation: { id: string; name: string }[]; image: ImageRecord[]; alignment: { id: string; entity_id: string; image_id: string; crop_id: string }[];
    groups?: { kind: "episode" | "segment"; id: string; name: string }[];
    associations?: { id: string; subject: string; object: string; relation: string }[] };
  turns: { id: string; date: string; session_id: string; summary: string }[];
};
export type RecordSelection = { kind: "entity" | "episode" | "fact" | "image" | "crop"; id: string; cropId?: string };
export type ChatSession = {
  id: string; title: string; title_status: "pending" | "ready" | "fallback";
  created_at: string; updated_at: string;
};
export type SessionHistory = {
  session: ChatSession;
  job?: MemoryJob | null;
  messages: {
    turn_id: string; id: string; role: "user" | "agent"; text: string; date: string;
    images: { id: string; role: string; src?: string }[];
    evidence?: RetrievalEvidence | null; evidence_job_id?: string;
  }[];
};
export type SearchMode = "episodes" | "entities" | "facts" | "images";
export type ImageSearchScope = "regions" | "images" | "both";
export type MemorySearchResult = {
  kind: "episode" | "entity" | "fact" | "image" | "region";
  id: string; title: string; subtitle?: string; score?: number;
  image_id?: string; crop_id?: string | null; turn_id?: string; date?: string; labels?: string[];
};
export type MemorySearchResponse = {
  mode: SearchMode; query: string; scope: ImageSearchScope | null;
  total: number; results: MemorySearchResult[];
};

export async function memoryGet<T>(op: string, params: Record<string, string> = {}, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api/memory?${new URLSearchParams({ op, ...params })}`, { cache: "no-store", signal });
  const result = await response.json();
  if (!result.ok) throw new Error(result.error || "Memory request failed");
  return result.data;
}

export async function memoryPost<T>(body: Record<string, unknown> | FormData): Promise<T> {
  const form = body instanceof FormData;
  const response = await fetch("/api/memory", { method: "POST", headers: form ? undefined : { "Content-Type": "application/json" }, body: form ? body : JSON.stringify(body) });
  const result = await response.json();
  if (!result.ok) throw new Error(result.error || "Memory operation failed");
  return result.data;
}

export function memoryAsset(memoryId: string, imageId: string, cropId?: string) {
  return `/api/memory?${new URLSearchParams({ op: "asset", memory_id: memoryId, image_id: imageId, ...(cropId ? { crop_id: cropId } : {}) })}`;
}

/** A real calendar date written as YYYY-MM-DD. */
export function isoDate(value: string) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(value + "T00:00:00Z");
  return !Number.isNaN(date.getTime()) && date.toISOString().slice(0, 10) === value;
}

export const jobRunning = (job?: { status: string } | null) => !!job && (job.status === "queued" || job.status === "running");
