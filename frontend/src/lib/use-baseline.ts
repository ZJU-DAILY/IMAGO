"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { jobRunning } from "./memory-api";
import type { ChatImage, ChatMessage } from "./mock";
import {
  BASELINES, baselineCapabilities, baselineFlow, baselineGet, baselineIndex, baselinePost, baselineUnitAsset, unitLabel,
  type BaselineJob, type BaselineMemory, type BaselineStructure,
} from "./baseline";

function nowTime() {
  return new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
}
const messageOf = (error: unknown, fallback: string) => (error instanceof Error ? error.message : fallback);
let uid = 0;
const nextId = () => `b${uid++}`;

/** Every baseline uses one memory library, job lifecycle and conversation. Methods may additionally expose
 *  a structured memory for unit details and graph evidence. */
export function useBaseline(method: string) {
  const [memories, setMemories] = useState<BaselineMemory[]>([]);
  const [memory, setMemory] = useState<BaselineMemory | null>(null);
  const [structure, setStructure] = useState<BaselineStructure | null>(null);
  const [opening, setOpening] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [job, setJob] = useState<BaselineJob | null>(null);
  const [sending, setSending] = useState(false);
  const [hovered, setHovered] = useState<string | null>(null);
  const current = useRef<string | null>(null), answered = useRef<string | null>(null), selection = useRef(0);
  const imageUrls = useRef(new Set<string>());
  const releaseImages = useCallback(() => { imageUrls.current.forEach((url) => URL.revokeObjectURL(url)); imageUrls.current.clear(); }, []);
  useEffect(() => releaseImages, [releaseImages]);

  const refreshList = useCallback(async () => { setMemories(await baselineGet<BaselineMemory[]>(method, "list")); }, [method]);
  const load = useCallback(async (id: string) => {
    if (!baselineCapabilities(method).structure) return { info: await baselineGet<BaselineMemory>(method, "info", { memory_id: id }), structure: null };
    const loaded = await baselineGet<BaselineStructure>(method, "structure", { memory_id: id });
    return { info: loaded.memory, structure: { ...loaded, units: loaded.units.map((unit) => ({ ...unit,
      image: unit.raw && unit.modality === "visual" ? baselineUnitAsset(method, id, unit.id) : null })) } };
  }, [method]);
  const open = useCallback(async (next: BaselineMemory) => {
    const version = ++selection.current;
    setOpening(next.id); setError("");
    try {
      const loaded = await load(next.id);
      if (version !== selection.current) return;
      current.current = next.id; answered.current = null;
      setMemory(loaded.info); setStructure(loaded.structure); setMessages([]); releaseImages(); setJob(null); setHovered(null);
      if (loaded.info.status === "ready") baselineGet(method, "service", { memory_id: next.id }).catch(() => {});
    } catch (e) {
      if (version === selection.current) setError(messageOf(e, "The memory could not be opened."));
      throw e; // Import must not report ready when one method failed to open.
    }
    finally { if (version === selection.current) setOpening(null); }
  }, [load, method, releaseImages]);
  const close = useCallback(() => {
    ++selection.current; current.current = null;
    setMemory(null); setStructure(null); setOpening(null); setMessages([]); releaseImages(); setJob(null); setHovered(null); setError("");
  }, [releaseImages]);
  const reload = useCallback(async () => {
    const id = current.current, version = selection.current;
    if (!id) return;
    const loaded = await load(id);
    if (version === selection.current && current.current === id) { setMemory(loaded.info); setStructure(loaded.structure); }
  }, [load]);

  const busy = sending || jobRunning(job);
  const ask = useCallback(async (text: string, images: ChatImage[]) => {
    if (busy || !memory) {
      images.forEach((image) => URL.revokeObjectURL(image.src));
      if (!memory) setError("Open a memory under Memory Management (IMAGO) before asking a question.");
      return;
    }
    const version = selection.current;
    images.forEach((image) => imageUrls.current.add(image.src));
    setMessages((old) => [...old, { id: nextId(), role: "user", text, time: nowTime(), images }]);
    setError(""); setHovered(null); setSending(true);
    try {
      const form = new FormData();
      form.set("op", "ask"); form.set("memory_id", memory.id); form.set("question", text);
      form.set("date", new Date().toLocaleDateString("en-CA"));
      images.forEach((image) => image.file && form.append("images", image.file, image.name));
      const started = await baselinePost<BaselineJob>(method, form);
      if (version === selection.current) setJob(started);
    } catch (e) { if (version === selection.current) setError(messageOf(e, "Could not send the question")); }
    finally { setSending(false); }
  }, [busy, memory, method]);

  // Follow the question's job: its evidence arrives after retrieval, the answer after the reader.
  const jobId = job?.id, running = jobRunning(job);
  useEffect(() => {
    if (!jobId || !running || !current.current) return;
    const memoryId = current.current;
    let stopped = false, timer: ReturnType<typeof setTimeout>;
    async function poll() {
      let delay = 300;
      try {
        const latest = await baselineGet<BaselineJob | null>(method, "job", { memory_id: memoryId });
        if (stopped || current.current !== memoryId || !latest || latest.id !== jobId) return;
        if (!jobRunning(latest)) {
          if (latest.status === "failed") setError(latest.error || "The question could not be answered.");
          const info = await baselineGet<BaselineMemory>(method, "info", { memory_id: memoryId });
          if (!stopped && current.current === memoryId) {
            setMemory(info);
            // A quick update may already have settled before the first info poll.
            if (!(info.update?.active ?? 0)) reload().catch(() => {});
            setJob(latest);
          }
          return;
        }
        setJob(latest);
        if (latest.answer_partial) delay = 150;
      } catch { /* retry */ }
      if (!stopped) timer = setTimeout(poll, delay);
    }
    timer = setTimeout(poll, 800);
    return () => { stopped = true; clearTimeout(timer); };
  }, [jobId, running, method, reload]);
  const index = useMemo(() => structure && baselineIndex(structure), [structure]);
  useEffect(() => {
    const answer = job?.result?.answer;
    if (!job || answer == null || answered.current === job.id) return;
    answered.current = job.id;
    const run = job.result?.evidence;
    const cited = (run?.items ?? []).slice(0, 3).flatMap((item) => {
      const unit = index?.units.get(item.id);
      return unit ? [unitLabel(unit)] : [];
    });
    setMessages((old) => [...old, { id: nextId(), role: "agent", time: nowTime(), text: answer,
      evidenceIds: [...cited, ...(run?.graph?.matched.length ? ["KG"] : [])] }]);
  }, [job, index]);

  const updating = (memory?.update?.active ?? 0) > 0;
  const ingesting = memory?.job?.action === "ingest" && jobRunning(memory.job);
  const changing = updating || ingesting, activeMemoryId = memory?.id;
  useEffect(() => {
    if (!changing || !activeMemoryId) return;
    const memoryId = activeMemoryId;
    let stopped = false, timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const info = await baselineGet<BaselineMemory>(method, "info", { memory_id: memoryId });
        if (stopped || current.current !== memoryId) return;
        setMemory(info);
        const settled = !(info.update?.active ?? 0) && !(info.job?.action === "ingest" && jobRunning(info.job));
        if (settled) { await reload(); refreshList().catch(() => {}); return; }
      } catch { /* retry */ }
      if (!stopped) timer = setTimeout(poll, 2000);
    }
    timer = setTimeout(poll, 1500);
    return () => { stopped = true; clearTimeout(timer); };
  }, [changing, activeMemoryId, method, reload, refreshList]);

  const ingest = useCallback(async () => {
    if (!memory) return;
    const id = memory.id, started = await baselinePost<BaselineJob>(method, { op: "ingest", memory_id: id });
    if (current.current === id) setMemory((old) => old && { ...old, status: "ingesting", job: started });
  }, [memory, method]);
  const clear = useCallback(() => { setMessages([]); releaseImages(); setHovered(null); if (!jobRunning(job)) setJob(null); }, [job, releaseImages]);

  return {
    method, memories, memory, structure, index, opening, error, messages, job, busy, updating, hovered, setHovered,
    refreshList, open, close, reload, ask, clear, ingest,
    flow: baselineFlow(method, job, updating), evidence: job?.result?.evidence ?? null,
    status: running ? job?.phase : sending ? "Sending…" : undefined,
  };
}

export type BaselineState = ReturnType<typeof useBaseline>;

/** Hooks are instantiated in a fixed order; the rest of the console consumes one method collection. */
export function useBaselines() {
  const mma = useBaseline("mma"), m2a = useBaseline("m2a"), omni = useBaseline("omni"), visualmem = useBaseline("visualmem");
  const { refreshList: refreshMma } = mma, { refreshList: refreshM2a } = m2a;
  const { refreshList: refreshOmni } = omni, { refreshList: refreshVisualmem } = visualmem;
  const refreshBaselines = useCallback(async () => {
    await Promise.all([refreshMma(), refreshM2a(), refreshOmni(), refreshVisualmem()]);
  }, [refreshMma, refreshM2a, refreshOmni, refreshVisualmem]);
  const states: Record<string, BaselineState> = { mma, m2a, omni, visualmem };
  const baselines = Object.fromEntries(Object.entries(BASELINES).map(([label, method]) => [label, states[method]]));
  return { baselines, refreshBaselines };
}
