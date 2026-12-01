import type { StepState } from "./mock";

/** The baselines served by baselines.web_memory, by their names in the method switch. */
export const BASELINES: Record<string, string> = { MMA: "mma", M2A: "m2a", "Omni-SimpleMem": "omni", VisualMem: "visualmem" };

/** Optional repository features; all methods share the same chat, job and import lifecycle. */
export const baselineCapabilities = (method: string) => ({ structure: method === "omni", memoryArchive: method === "omni" });

/** One stage of a question's retrieval as the method's adapter recorded it, in order. */
export type BaselineStage = { key: string; label: string; seconds: number; summary: string };
/** One retrieved memory: image is its path inside the memory, read through the asset route. */
export type BaselineItem = {
  id: string; kind: string; title: string; text: string; image: string | null;
  meta: Record<string, unknown>; stage: string; score: number | null;
};
export type BaselineRun = {
  question: string; query_images: { id: string; image: string | null; caption?: string }[];
  stages: BaselineStage[]; items: BaselineItem[]; reader: { seconds: number } | null;
  /** Optional graph evidence from methods with a structured memory. */
  graph?: { seconds: number; matched: string[]; related: { id: string }[]; relations: string[] } | null;
};
export type BaselineJob = {
  id: string; memory_id: string; action: "ingest" | "ask"; status: "queued" | "running" | "completed" | "failed";
  phase: string; completed: number; total: number; error?: string; question?: string;
  stage?: "retrieval" | "answer" | "update";
  answer_partial?: string;
  result?: { answer?: string; evidence?: BaselineRun };
};
export type BaselineMemory = {
  /** Ties the memories one history import created for each method. */
  group?: string;
  id: string; method: string; name: string; source: string;
  status: "ready" | "history_ready" | "ingesting" | "importing" | "failed"; updated_at: string;
  user?: string | null; counts: Record<string, number>; total_turns?: number; total_images?: number; turns_done?: number;
  job?: BaselineJob | null;
  update?: { active: number; last: { status: string; reason?: string | null; error?: string } | null };
};

export async function baselineGet<T>(method: string, op: string, params: Record<string, string> = {}): Promise<T> {
  const response = await fetch(`/api/baseline?${new URLSearchParams({ method, op, ...params })}`, { cache: "no-store" });
  const result = await response.json();
  if (!result.ok) throw new Error(result.error || "Memory request failed");
  return result.data;
}

export async function baselinePost<T>(method: string, body: Record<string, unknown> | FormData): Promise<T> {
  if (body instanceof FormData) body.set("method", method);
  const response = await fetch("/api/baseline", body instanceof FormData ? { method: "POST", body }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, method }) });
  const result = await response.json();
  if (!result.ok) throw new Error(result.error || "Memory operation failed");
  return result.data;
}

export const baselineUrl = (method: string, op: string, params: Record<string, string> = {}) =>
  `/api/baseline?${new URLSearchParams({ method, op, ...params })}`;
export const baselineAsset = (method: string, memoryId: string, path: string) =>
  baselineUrl(method, "asset", { memory_id: memoryId, path });
export const baselineUnitAsset = (method: string, memoryId: string, unitId: string) =>
  baselineUrl(method, "asset", { memory_id: memoryId, unit_id: unitId });

/** One step of a baseline's query path as the console draws it; a list of steps sits side by side. */
export type BaselineStep = { label: string; state: StepState; note?: string };
export type BaselineFlow = {
  rows: (BaselineStep | BaselineStep[])[];
  generate: StepState; ingest: StepState;
  /** Every step, for the collapsed pipeline's status bar */
  steps: Record<string, StepState>;
};

/** A step drawn from the stages its adapter recorded (matched by stage key); optional steps the question did not
 *  use show as skipped. */
type Spec = { label: string; match: (key: string) => boolean; optional?: boolean;
  ms?: (all: BaselineStage[], matched: BaselineStage[]) => number | undefined; note?: (matched: BaselineStage[]) => string | undefined };

const total = (stages: BaselineStage[]) => stages.reduce((sum, stage) => sum + stage.seconds, 0);
const calls = (matched: BaselineStage[]) => (matched.length > 1 ? `×${matched.length}` : undefined);

/** Each method's query path, as its question answering runs it (src/baselines/<method>.py records the stages). */
const FLOWS: Record<string, (Spec | Spec[])[]> = {
  omni: [
    { label: "Query Analysis", match: (k) => k === "analysis" },
    [{ label: "Dense Search", match: (k) => k === "dense" },
      { label: "Keyword Search", match: (k) => k === "bm25", optional: true }],
    { label: "Graph Retrieval", match: (k) => k === "graph" || k === "query_entities", optional: true },
    { label: "Pyramid Expansion", match: (k) => k === "expand" },
  ],
  // A chat agent asks M2A's memory manager, which searches the semantic store and may read raw messages.
  m2a: [
    { label: "Query Planning", match: (k) => k === "agent", ms: (all, m) => total(m) - total(all.filter((s) => s.key.startsWith("query"))) },
    { label: "Memory Manager", match: (k) => k.startsWith("query"), optional: true, note: calls },
    [{ label: "Semantic Search", match: (k) => k.startsWith("search"), optional: true, note: calls },
      { label: "Raw Message Fetch", match: (k) => k.startsWith("fetch"), optional: true, note: calls }],
  ],
  // MMA's chat agent extracts keywords, reads its memories into its prompt, and may call its search tool.
  mma: [
    { label: "Keyword Extraction", match: (k) => k === "agent", ms: () => undefined },
    { label: "Memory Lookup", match: (k) => k.startsWith("lookup-"),
      note: (m) => `${new Set(m.map((s) => s.key.replace(/^lookup-|\d+$/g, ""))).size} memory types` },
    { label: "Search Tool", match: (k) => /^search\d+$/.test(k), optional: true, note: calls },
  ],
  // VisualMem analyses the question, then reads its visual store and its MemOS text memory.
  visualmem: [
    { label: "Question Analysis", match: (k) => k === "analysis" },
    [{ label: "Visual Store", match: (k) => k === "visual" }, { label: "Text Memory", match: (k) => k === "memos" }],
  ],
};

const IDLE: StepState = { status: "pending" };
const ms = (seconds?: number | null) => (seconds == null ? undefined : Math.max(0, Math.round(seconds * 1000)));

/** A question's steps: retrieval steps run until its evidence is reported, the reader until the answer is, and
 *  ingestion while the exchange is being added to the memory. */
export function baselineFlow(method: string, job: BaselineJob | null, ingesting: boolean): BaselineFlow {
  const asking = job?.action === "ask" ? job : null, failed = asking?.status === "failed", run = asking?.result?.evidence;
  const stages = run?.stages ?? [];
  const step = (spec: Spec): BaselineStep => {
    if (!asking) return { label: spec.label, state: IDLE };
    if (!run) return { label: spec.label, state: { status: failed ? "pending" : "active" } };
    const matched = stages.filter((stage) => spec.match(stage.key));
    if (!matched.length) return { label: spec.label, state: { status: spec.optional ? "skipped" : "done" } };
    const seconds = spec.ms ? spec.ms(stages, matched) : total(matched);
    return { label: spec.label, state: { status: "done", ms: seconds == null ? undefined : ms(seconds) }, note: spec.note?.(matched) };
  };
  const rows = (FLOWS[method] ?? []).map((row) => (Array.isArray(row) ? row.map(step) : step(row)));
  const answered = asking?.result?.answer != null;
  const generate: StepState = !asking ? IDLE : answered ? { status: "done", ms: ms(run?.reader?.seconds) } : run ? { status: failed ? "pending" : "active" } : IDLE;
  const ingest: StepState = answered ? { status: ingesting ? "active" : "done" } : IDLE;
  const steps = Object.fromEntries([...rows.flat().map((s) => [s.label, s.state] as const), ["Question Answering", generate], ["Memory Ingestion", ingest]]);
  return { rows, generate, ingest, steps };
}

/** A structured baseline memory as the common repository reads it: its units, events and knowledge graph. */
export type BaselineUnit = {
  id: string; n: number; modality: "text" | "visual" | "audio" | "video"; summary: string; text: string;
  tags: { session?: string; date?: string; turn?: string; image?: string };
  tier: string; status: string; raw: boolean; trigger: number; event: string | null; dim: number;
  /** URL of a visual unit's stored image */
  image: string | null;
};
export type BaselineEvent = { id: string; summary: string; start: number | null; end: number | null; level: number; children: string[] };
export type BaselineEntity = { id: string; name: string; type: string; sources: string[]; aliases: string[] };
export type BaselineRelation = { id: string; subject: string; predicate: string; object: string; sources: string[] };
export type BaselineStructure = {
  memory: BaselineMemory;
  scenario: { id: string; name: string; user: string | null; turns: number };
  stats: { units: number; by_modality: Record<string, number>; events: number; text_vectors: number; visual_vectors: number;
    text_dim: number; visual_dim: number; bm25_docs: number; entities: number; relations: number };
  units: BaselineUnit[]; events: BaselineEvent[]; entities: BaselineEntity[]; relations: BaselineRelation[];
};

export const unitLabel = (unit: Pick<BaselineUnit, "n">) => `U${String(unit.n).padStart(2, "0")}`;
/** Lookups over a memory: records by ID, unit → event, unit → extracted entities, entity relations. */
export function baselineIndex(memory: BaselineStructure) {
  const degree = new Map<string, number>(), relationsOf = new Map<string, BaselineRelation[]>(), entitiesOf = new Map<string, BaselineEntity[]>();
  for (const relation of memory.relations) for (const id of new Set([relation.subject, relation.object])) {
    degree.set(id, (degree.get(id) ?? 0) + 1);
    relationsOf.set(id, [...(relationsOf.get(id) ?? []), relation]);
  }
  for (const entity of memory.entities) for (const id of new Set(entity.sources)) entitiesOf.set(id, [...(entitiesOf.get(id) ?? []), entity]);
  return {
    units: new Map(memory.units.map((unit) => [unit.id, unit])), events: new Map(memory.events.map((event) => [event.id, event])),
    entities: new Map(memory.entities.map((entity) => [entity.id, entity])),
    eventOf: new Map(memory.events.flatMap((event) => event.children.map((id) => [id, event.id] as const))),
    degree, relationsOf, entitiesOf,
    ranked: [...memory.entities].sort((a, b) => (degree.get(b.id) ?? 0) - (degree.get(a.id) ?? 0) || a.name.localeCompare(b.name)),
  };
}
export type BaselineIndex = ReturnType<typeof baselineIndex>;

/** Graph nodes and edges for a set of entities: every relation between them. */
export function entityGraph(index: BaselineIndex, ids: Iterable<string>, relations: BaselineRelation[]) {
  const shown = new Set(ids);
  return {
    nodes: [...shown].flatMap((id) => { const entity = index.entities.get(id); return entity ? [{ id, name: entity.name, score: index.degree.get(id) ?? 0 }] : []; }),
    edges: relations.filter((r) => shown.has(r.subject) && shown.has(r.object)).map((r) => ({ id: r.id, subject: r.subject, object: r.object, relation: r.predicate })),
  };
}

/** A dialogue-turn unit stores "<user>: ...\nAssistant: ..."; split it back into its two messages. */
export function turnMessages(text: string) {
  const split = text.indexOf("\nAssistant:");
  if (split < 0) return [{ speaker: "", text }];
  const head = text.slice(0, split), colon = head.indexOf(":");
  return [{ speaker: head.slice(0, colon), text: head.slice(colon + 1).trim() },
    { speaker: "Assistant", text: text.slice(split + "\nAssistant:".length).trim() }];
}
