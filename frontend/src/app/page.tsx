"use client";

import type { EvidenceKind } from "@/lib/mock";
import { useCallback, useEffect, useRef, useState } from "react";
import { AppVersionNotice } from "@/components/AppVersionNotice";
import { ChatPanel, MemoryPage, MethodPlaceholder, MiraArchitecture, NavRail, type Page } from "@/components/Sidebar";
import { KnowledgeNotice, MiraRecap, TodoPage } from "@/components/MiraInsights";
import { useMiraInsights, type MiraTodo } from "@/lib/use-mira-insights";
import { ImportPage } from "@/components/ImportPage";
import { BaselineChatPanel } from "@/components/baseline/BaselinePanels";
import { ChatArea } from "@/components/ChatArea";
import { jobRunning, memoryAsset, memoryGet, memoryPost, type ChatSession, type MemorySnapshot, type MemoryJob, type SavedMemory } from "@/lib/memory-api";
import { createSession, fetchSessionHistory, fetchSessions, historyMessages, requestSessionTitle, selectSession } from "@/lib/chat-sessions";
import { buildNotes, evidenceForSession, type RetrievalEvidence } from "@/lib/evidence-notes";
import { pipelineFromJob } from "@/lib/pipeline";
import { ChatMessage, ChatImage } from "@/lib/mock";
import { useBaselines } from "@/lib/use-baseline";
import { useChatModels } from "@/lib/models";
import { ModelPicker } from "@/components/ModelPicker";

function nowTime() {
  return new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
}

let uid = 100;
const nextId = () => `m${uid++}`;

function sessionMatches(stored: string | undefined, active: string | null) {
  if (!stored || !active) return false;
  return stored === (active === "default" ? "console_chat" : `console_chat:${active}`);
}

/** The Reader writes "Answer: ..." and an optional "Explanation: ..." paragraph. */
function explanation(raw?: string) {
  if (raw?.trimStart().startsWith("{")) return undefined;
  const match = raw?.match(/Explanation:\s*([\s\S]*)$/i);
  return match ? match[1].trim() : undefined;
}

function answerAttachments(job: MemoryJob, answer: string) {
  // A reply can also name the question's own uploads; map those IDs to the image it shows.
  const cited = [...(job.result?.answer_images ?? []), ...(job.images ?? []).filter((image) => answer.toLowerCase().includes(image.id.toLowerCase()))];
  return cited.filter((image, index) => cited.findIndex((item) => item.id === image.id) === index)
    .map((image) => ({ id: image.id, name: image.id, src: memoryAsset(job.memory_id, image.id) }));
}

function answerMessage(job: MemoryJob, evidence?: RetrievalEvidence): ChatMessage {
  const notes = buildNotes(evidence ?? null);
  const answer = job.result?.answer ?? "";
  const images = answerAttachments(job, answer);
  return { id: nextId(), role: "agent", time: nowTime(), text: answer, detail: evidence?.factual.blocks ? undefined : explanation(job.result?.reader_output),
    retrievalEvidence: evidence, evidenceJobId: job.id,
    evidenceIds: [...notes.factual.filter((note) => note.used), ...notes.background].map((note) => note.id),
    images };
}

export default function Home() {
  const [method, setMethod] = useState("IMAGO");
  const [page, setPage] = useState<Page>("memory");
  const [insightsEpoch, setInsightsEpoch] = useState(0);
  const [draftRequest, setDraftRequest] = useState<{ id: number; text: string } | null>(null);
  // The TODO a draft was started from; sending that draft adopts it, which closes the TODO.
  const adoptedTodo = useRef<MiraTodo | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [askJob, setAskJob] = useState<MemoryJob | null>(null);
  const [inspectedMessage, setInspectedMessage] = useState<ChatMessage | null>(null);
  const [evidence, setEvidence] = useState<RetrievalEvidence | null>(null);
  const [miraEvidenceKind, setMiraEvidenceKind] = useState<EvidenceKind>("factual");
  const [hoveredEvidence, setHoveredEvidence] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [snapshot, setSnapshot] = useState<MemorySnapshot | null>(null);
  const [dirty, setDirty] = useState(false);
  const [memoryError, setMemoryError] = useState("");
  const [openingId, setOpeningId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const selectionVersion = useRef(0);
  const sessionVersion = useRef(0);
  const titleRequests = useRef(new Set<string>());
  const startingTodo = useRef(false);
  const jobPollMs = useRef(1500);
  const currentId = useRef<string | null>(null);
  const awaited = useRef<string | null>(null);
  const answered = useRef<string | null>(null);
  const chatImageUrls = useRef(new Set<string>());
  const releaseChatImages = useCallback(() => { chatImageUrls.current.forEach((url) => URL.revokeObjectURL(url)); chatImageUrls.current.clear(); }, []);
  useEffect(() => releaseChatImages, [releaseChatImages]);
  const upsertSession = useCallback((session: ChatSession) => {
    setSessions((old) => [session, ...old.filter((item) => item.id !== session.id)]
      .sort((a, b) => b.updated_at.localeCompare(a.updated_at)));
  }, []);
  const ensureSessionTitle = useCallback(async (memoryId: string, sessionId: string) => {
    if (titleRequests.current.has(sessionId)) return;
    titleRequests.current.add(sessionId);
    const session = await requestSessionTitle(memoryId, sessionId);
    if (session && currentId.current === memoryId) upsertSession(session);
  }, [upsertSession]);
  const pipeline = pipelineFromJob(askJob);
  const { baselines } = useBaselines();
  const insights = useMiraInsights(snapshot?.memory.id ?? null, `${snapshot?.revision ?? 0}:${insightsEpoch}`);
  const chatModels = useChatModels(snapshot?.memory.id ?? null, snapshot?.memory.model ?? null);
  const { updateTodo } = insights;
  const knowledgeUpdates = (insights.data?.knowledgeUpdates ?? []).filter((item) =>
    item.status === "pending" && sessionMatches(item.session_id, activeSessionId));
  const ghostSuggestion = insights.data?.topTodo?.status === "open" ? insights.data.topTodo.prompt : undefined;
  const changeMethod = useCallback((next: string) => {
    if (dirty) return;
    setMethod(next);
    if (next !== "IMAGO") setPage("chat");
    setHoveredEvidence(null);
  }, [dirty]);

  /** Follow the console's QA job: evidence arrives after retrieval, the answer after the Reader. */
  const receiveJob = useCallback((job: MemoryJob) => {
    setSnapshot((old) => old && old.memory.id === job.memory_id ? { ...old, memory: { ...old.memory, job } } : old);
    if (job.action !== "ask" || job.id !== awaited.current) return;
    setAskJob(job);
    jobPollMs.current = job.result?.answer != null ? 1500 : job.answer_partial ? 150 : 300;
    // Evidence appears with the answer: the Reader's report moves the cards it used to the top.
    if (job.result?.evidence && (job.result.answer != null || !jobRunning(job))) setEvidence(job.result.evidence);
    // Show the answer as soon as the Reader returns; committing the exchange to memory continues after it.
    if (job.result?.answer != null && answered.current !== job.id) {
      answered.current = job.id;
      // The backend publishes the answer only after append_completed persisted the turn.
      // Pending turns do not increment the graph revision, so they need their own refresh signal.
      setInsightsEpoch((value) => value + 1);
      setMessages((old) => [...old, answerMessage(job, job.result?.evidence)]);
      if (job.session_id) void ensureSessionTitle(job.memory_id, job.session_id);
    }
    if (jobRunning(job)) return;
    awaited.current = null;
    if (job.status === "failed") setMemoryError(job.error || "The question could not be answered.");
  }, [ensureSessionTitle]);

  const openChatSession = useCallback(async (memoryId: string, sessionId: string, runningJob: MemoryJob | null = null) => {
    const version = ++sessionVersion.current;
    setSessionsLoading(true);
    setActiveSessionId(sessionId);
    setMessages([]);
    setAskJob(null); setEvidence(null); setInspectedMessage(null); setHoveredEvidence(null);
    releaseChatImages();
    awaited.current = null; answered.current = null;
    try {
      await selectSession(memoryId, sessionId);
      if (version !== sessionVersion.current || currentId.current !== memoryId) return;
      const history = await fetchSessionHistory(memoryId, sessionId);
      if (version !== sessionVersion.current || currentId.current !== memoryId) return;
      let next = historyMessages(history, memoryId);
      const restoredJob = runningJob?.session_id === sessionId ? runningJob
        : history.job?.session_id === sessionId ? history.job : null;
      if (restoredJob) {
        if (restoredJob.question && !next.some((message) => message.role === "user" && message.text === restoredJob.question)) {
          next = [...next, { id: nextId(), role: "user", text: restoredJob.question, time: "", images: [] }];
        }
        if (restoredJob.result?.answer != null && !next.some((message) => message.role === "agent" && message.text === restoredJob.result?.answer)) {
          next = [...next, answerMessage(restoredJob, evidenceForSession(restoredJob.result.evidence ?? null, sessionId) ?? undefined)];
        }
        const restoredEvidence = evidenceForSession(restoredJob.result?.evidence ?? null, sessionId);
        setAskJob({ ...restoredJob, result: { ...restoredJob.result, evidence: restoredEvidence ?? undefined } });
        if (restoredEvidence && (restoredJob.result?.answer != null || !jobRunning(restoredJob))) setEvidence(restoredEvidence);
        awaited.current = jobRunning(restoredJob) ? restoredJob.id : null;
        answered.current = restoredJob.result?.answer != null ? restoredJob.id : null;
      }
      setMessages(next);
      if (history.session.title_status === "pending" && next.length) void ensureSessionTitle(memoryId, sessionId);
    } catch (e) {
      if (version === sessionVersion.current) setMemoryError(e instanceof Error ? e.message : "Could not load this chat.");
    } finally {
      if (version === sessionVersion.current) setSessionsLoading(false);
    }
  }, [ensureSessionTitle, releaseChatImages]);

  const loadSessionsForMemory = useCallback(async (memoryId: string, preferred: string | null, runningJob: MemoryJob | null, memoryVersion: number) => {
    setSessionsLoading(true);
    try {
      const listing = await fetchSessions(memoryId);
      let items = listing.sessions;
      if (memoryVersion !== selectionVersion.current || currentId.current !== memoryId) return;
      if (!items.length) {
        const created = await createSession(memoryId);
        if (memoryVersion !== selectionVersion.current || currentId.current !== memoryId) return;
        items = [created];
      }
      setSessions(items);
      const chosenId = preferred ?? listing.active_session_id;
      const chosen = (chosenId ? items.find((item) => item.id === chosenId) : null) ?? items[0];
      if (chosen) await openChatSession(memoryId, chosen.id, runningJob?.session_id === chosen.id ? runningJob : null);
    } catch (e) {
      if (memoryVersion === selectionVersion.current) setMemoryError(e instanceof Error ? e.message : "Could not load chats.");
    } finally {
      if (memoryVersion === selectionVersion.current) setSessionsLoading(false);
    }
  }, [openChatSession]);

  const selectMemory = useCallback(async (memory: SavedMemory | null) => {
    const version = ++selectionVersion.current;
    ++sessionVersion.current;
    setOpeningId(memory?.id ?? null);
    try {
      const loaded = memory ? await memoryGet<MemorySnapshot>("graph", { memory_id: memory.id }) : null;
      if (version !== selectionVersion.current) return;
      currentId.current = memory?.id ?? null;
      setSnapshot(loaded); setDirty(false); setMemoryError(""); setDraftRequest(null); setInspectedMessage(null);
      releaseChatImages();
      setSessions([]); setActiveSessionId(null); setMessages([]);
      setAskJob(null); setEvidence(null);
      if (!loaded || !memory) return;
      const job = loaded.memory.job;
      const last = job?.action === "ask" && jobRunning(job) ? job : null;
      await loadSessionsForMemory(memory.id, last?.session_id ?? null, last, version);
      // Warm the resident model service so the first question does not wait for model loading.
      memoryGet("service", { memory_id: memory.id }).catch(() => {});
    } finally { if (version === selectionVersion.current) setOpeningId(null); }
  }, [loadSessionsForMemory, releaseChatImages]);
  const refreshMemory = useCallback(async () => {
    const id = currentId.current;
    if (!id) return;
    const loaded = await memoryGet<MemorySnapshot>("graph", { memory_id: id });
    if (currentId.current === id) setSnapshot(loaded);
  }, []);
  const jobId = snapshot?.memory.job?.id;
  const working = jobRunning(snapshot?.memory.job);
  // Closed topic caches are committed in the background; the conversation stays usable meanwhile.
  const updating = !working && !!snapshot?.memory.update?.active;
  useEffect(() => {
    if (!updating || !currentId.current) return;
    const memoryId = currentId.current;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const info = await memoryGet<SavedMemory>("info", { memory_id: memoryId });
        if (stopped || currentId.current !== memoryId) return;
        if (!info.update?.active) { await refreshMemory(); return; }
      } catch { /* retry */ }
      if (!stopped) timer = setTimeout(poll, 2500);
    }
    timer = setTimeout(poll, 2500);
    return () => { stopped = true; clearTimeout(timer); };
  }, [updating, refreshMemory]);
  useEffect(() => {
    if (!working || !currentId.current) return;
    const memoryId = currentId.current;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const job = await memoryGet<MemoryJob>("job", { memory_id: memoryId });
        if (stopped || currentId.current !== memoryId) return;
        receiveJob(job);
        if (!jobRunning(job)) {
          if (job.error && job.action !== "ask") setMemoryError(job.error);
          await refreshMemory();
          return;
        }
      } catch (e) { if (!stopped) setMemoryError(e instanceof Error ? e.message : "Could not refresh progress. Retrying…"); }
      if (!stopped) timer = setTimeout(poll, jobPollMs.current);
    }
    poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [jobId, working, receiveJob, refreshMemory]);

  const handleSend = useCallback(
    async (text: string, images: ChatImage[]) => {
      if (sending || working || dirty || sessionsLoading) { images.forEach((image) => URL.revokeObjectURL(image.src)); return; }
      const memory = snapshot?.memory;
      if (!memory) {
        images.forEach((image) => URL.revokeObjectURL(image.src));
        setMemoryError("Open a memory under Import before asking a question.");
        return;
      }
      if (!activeSessionId) {
        images.forEach((image) => URL.revokeObjectURL(image.src));
        setMemoryError("This chat is still loading. Try again in a moment.");
        return;
      }
      images.forEach((image) => chatImageUrls.current.add(image.src));
      setMessages((prev) => [...prev, { id: nextId(), role: "user", text, images, time: nowTime() }]);
      setMemoryError(""); setEvidence(null); setInspectedMessage(null); setHoveredEvidence(null); setSending(true);
      try {
        const form = new FormData();
        form.set("op", "ask"); form.set("memory_id", memory.id); form.set("question", text);
        form.set("date", new Date().toLocaleDateString("en-CA"));
        form.set("session_id", activeSessionId);
        form.set("model", chatModels.selected);
        images.forEach((image) => image.file && form.append("images", image.file, image.name));
        setSessions((old) => old.map((session) => session.id === activeSessionId
          ? { ...session, updated_at: new Date().toISOString(),
              title: session.title_status === "pending" && session.title === "New chat" ? text.trim().slice(0, 60) : session.title }
          : session).sort((a, b) => b.updated_at.localeCompare(a.updated_at)));
        const job = await memoryPost<MemoryJob>(form);
        awaited.current = job.id;
        receiveJob(job);
        const adopted = adoptedTodo.current;
        adoptedTodo.current = null;
        if (adopted) void updateTodo(adopted, "done");
      } catch (e) { setMemoryError(e instanceof Error ? e.message : "Could not send the question"); }
      finally { setSending(false); }
    },
    [sending, working, dirty, sessionsLoading, snapshot?.memory, activeSessionId, receiveJob, updateTodo, chatModels.selected]
  );

  const newChat = useCallback(async () => {
    const memory = snapshot?.memory;
    if (!memory) { setMemoryError("Open a memory under Import before starting a chat."); return; }
    if (sending || working || dirty || sessionsLoading) return;
    setSessionsLoading(true); setMemoryError("");
    try {
      const created = await createSession(memory.id);
      if (currentId.current !== memory.id) return;
      upsertSession(created);
      ++sessionVersion.current;
      setActiveSessionId(created.id);
      setMessages([]); setDraftRequest(null); adoptedTodo.current = null;
      releaseChatImages();
      setAskJob(null); setEvidence(null); setInspectedMessage(null); setHoveredEvidence(null);
      setMethod("IMAGO"); setPage("chat");
    } catch (e) {
      setMemoryError(e instanceof Error ? e.message : "Could not start a new chat.");
    } finally { setSessionsLoading(false); }
  }, [sending, working, dirty, sessionsLoading, snapshot?.memory, upsertSession, releaseChatImages]);

  const selectChatSession = useCallback((sessionId: string) => {
    const memory = snapshot?.memory;
    if (!memory || sending || working || dirty || sessionsLoading) return;
    setMethod("IMAGO"); setPage("chat");
    if (sessionId === activeSessionId) return;
    void openChatSession(memory.id, sessionId, null);
  }, [activeSessionId, openChatSession, sending, working, dirty, sessionsLoading, snapshot?.memory]);

  const startTodo = useCallback(async (todo: MiraTodo) => {
    const memory = snapshot?.memory;
    if (!memory) { setMemoryError("Open a memory under Import before starting a chat."); return; }
    if (dirty || sending || working || sessionsLoading || startingTodo.current) return;
    startingTodo.current = true;
    setSessionsLoading(true); setMemoryError("");
    try {
      const created = await createSession(memory.id, todo.title);
      if (currentId.current !== memory.id) return;
      upsertSession(created);
      ++sessionVersion.current;
      setActiveSessionId(created.id);
      setMessages([]);
      adoptedTodo.current = todo;
      setDraftRequest({ id: Date.now(), text: todo.prompt || todo.title });
      releaseChatImages();
      setAskJob(null); setEvidence(null); setInspectedMessage(null); setHoveredEvidence(null);
      setMethod("IMAGO"); setPage("chat");
    } catch (e) {
      setMemoryError(e instanceof Error ? e.message : "Could not start a chat for this suggestion.");
    } finally {
      startingTodo.current = false;
      setSessionsLoading(false);
    }
  }, [dirty, sending, working, sessionsLoading, snapshot?.memory, upsertSession, releaseChatImages]);

  const mira = method === "IMAGO";
  const baseline = baselines[method] ?? null;
  const available = mira || !!baseline;
  const chatPanel = mira
    ? <ChatPanel evidenceKind={miraEvidenceKind} onEvidenceKind={setMiraEvidenceKind} pipeline={pipeline} evidence={evidenceForSession(inspectedMessage?.retrievalEvidence ?? evidence, activeSessionId)} inspection={!!inspectedMessage} onLatestEvidence={() => { setInspectedMessage(null); setHoveredEvidence(null); }} memoryId={snapshot?.memory.id ?? null} hoveredEvidence={hoveredEvidence} onHoverEvidence={setHoveredEvidence}
        answering={!inspectedMessage && (sending || (jobRunning(askJob) && askJob?.result?.answer == null))} />
    : baseline ? <BaselineChatPanel key={method} name={method} baseline={baseline} /> : null;

  return (
    <main className="flex h-dvh min-h-0 min-w-0 flex-col overflow-hidden lg:flex-row">
      <AppVersionNotice />
      <NavRail method={method} onMethodChange={changeMethod} page={page} onPage={setPage} locked={dirty}
        sessions={mira ? sessions : []} activeSessionId={activeSessionId}
        onSelectSession={selectChatSession} onNewSession={() => void newChat()}
        sessionsLoading={sessionsLoading} sessionsDisabled={!snapshot || sending || working || dirty || sessionsLoading} />

      {/* Chat: the retrieval pipeline and evidence beside the conversation */}
      <div className={`${page === "chat" && available ? "flex" : "hidden"} min-h-0 min-w-0 flex-1`}>
        <div className="hidden min-w-0 w-[clamp(18rem,28vw,30rem)] shrink-0 border-r border-ink-line xl:block">{chatPanel}</div>
        {sidebarOpen && (
          <div className="fixed inset-0 z-40 xl:hidden" role="dialog" aria-modal="true" aria-label="Retrieval pipeline and evidence">
            <div className="absolute inset-0 bg-black/30" onClick={() => setSidebarOpen(false)} aria-hidden />
            <div className="absolute inset-y-0 left-0 flex w-[94%] max-w-[520px] min-h-0 flex-col border-r border-ink-line bg-white shadow-2xl"><div className="flex shrink-0 justify-end border-b border-ink-line px-3 py-2"><button type="button" onClick={() => setSidebarOpen(false)} className="rounded-md border border-ink-line px-3 py-1.5 text-[12px] text-[#52525B] hover:bg-[#F4F4F5]">Close panels</button></div><div className="min-h-0 flex-1">{chatPanel}</div></div>
          </div>
        )}
        <div className={`${mira ? "flex" : "hidden"} h-full min-w-0 flex-1`} aria-label="IMAGO conversation">
          <ChatArea
            key={`${snapshot?.memory.id ?? 'sample'}:${activeSessionId ?? 'loading'}`}
            messages={messages}
            inlineImageIds
            streamActive={askJob?.stage === "answer"}
            streamedImages={askJob ? answerAttachments(askJob, askJob.answer_partial ?? "") : []}
            streamedText={askJob && jobRunning(askJob) && askJob.result?.answer == null ? askJob.answer_partial ?? "" : ""}
            context={<div className="space-y-3">
              <KnowledgeNotice updates={[...knowledgeUpdates, ...(insights.data?.scheduleUpdates ?? []).filter((update) => sessionMatches(update.session_id, activeSessionId)).map((update) => ({ issue: update.message }))]} onOpen={() => setPage("todo")} hidden={sending || working} />
              <MiraRecap insights={insights} hasMemory={!!snapshot} hidden={sending || working} />
            </div>}
            suggestion={ghostSuggestion}
            draftRequest={draftRequest}
            busy={sending || working || dirty || sessionsLoading}
            memoryName={snapshot?.memory.name}
            statusText={dirty ? "Save or discard your memory edits first" : sessionsLoading ? "Loading chats…" : working ? snapshot?.memory.job?.phase : sending ? "Sending…" : undefined}
            updating={updating}
            error={memoryError}
            onHoverEvidence={(id, message) => {
              if (!id || (inspectedMessage ? inspectedMessage.id === message?.id : message?.evidenceJobId === askJob?.id)) setHoveredEvidence(id);
            }}
            onInspectEvidence={(message, id) => {
              if (!message.retrievalEvidence) return;
              setInspectedMessage(message); setHoveredEvidence(id);
              if (window.matchMedia("(max-width: 1279px)").matches) setSidebarOpen(true);
            }}
            onSend={handleSend}
            onClear={() => void newChat()}
            clearLabel="New chat"
            modelPicker={<ModelPicker state={chatModels} disabled={!snapshot || sending || working || dirty || sessionsLoading} />}
            onToggleSidebar={() => setSidebarOpen(true)}
          />
        </div>
        {baseline && <section aria-label={`${method} conversation`} className="flex h-full min-w-0 flex-1">
          <ChatArea
            key={method}
            agentName={method}
            streamActive={baseline.job?.stage === "answer"}
            messages={baseline.messages}
            streamedText={baseline.busy && baseline.job?.result?.answer == null ? baseline.job?.answer_partial ?? "" : ""}
            busy={baseline.busy}
            memoryName={baseline.memory?.name}
            statusText={baseline.status}
            error={baseline.error}
            updating={baseline.updating}
            onHoverEvidence={baseline.setHovered}
            onSend={baseline.ask}
            onClear={baseline.clear}
            onToggleSidebar={() => setSidebarOpen(true)}
          />
        </section>}
      </div>

      {/* Memory management (IMAGO): one import serves every method */}
      <div className={`${page === "memory" && mira ? "flex" : "hidden"} min-h-0 min-w-0 flex-1`}>
        <MemoryPage
          importer={<ImportPage miraMemory={snapshot?.memory ?? null} opening={openingId} onSelectMira={selectMemory} baselines={baselines} />}
          architecture={<MiraArchitecture snapshot={snapshot} onRefresh={refreshMemory} dirty={dirty} onDirty={setDirty} />} />
      </div>

      {!available && <MethodPlaceholder method={method} />}

      {page === "todo" && mira && <TodoPage insights={insights} hasMemory={!!snapshot} onStart={startTodo} onImport={() => setPage("memory")} disabled={sending || working || dirty || sessionsLoading}
        onKnowledgeApplied={async () => { await refreshMemory(); setInsightsEpoch((value) => value + 1); }} />}
    </main>
  );
}
