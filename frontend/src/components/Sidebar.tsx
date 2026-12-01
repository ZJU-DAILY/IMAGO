"use client";

import { Fragment, useCallback, useEffect, useState } from "react";
import { PipelinePanel } from "./PipelinePanel";
import { EvidencePanel } from "./EvidencePanel";
import { StoredMemoryPanel } from "./StoredMemoryPanel";
import { MemorySearchPanel } from "./MemorySearchPanel";
import { EmptyArchitecture, PipelineSection } from "./SidebarParts";
import type { ChatSession, MemorySearchResult, MemorySnapshot, RecordSelection } from "@/lib/memory-api";
import type { ArchitectureView } from "@/lib/architecture";
import type { RetrievalEvidence } from "@/lib/evidence-notes";
import { EvidenceKind, METHODS, PipelineState } from "@/lib/mock";

export type Page = "chat" | "memory" | "todo";

const PAGES: { id: Page; label: string; icon: React.ReactNode }[] = [
  { id: "chat", label: "Chat", icon: <path d="M4 5h16v10H9l-5 4V5Z" /> },
  { id: "memory", label: "Memory", icon: <><ellipse cx="12" cy="6" rx="7" ry="2.5" /><path d="M5 6v6c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5V6M5 12v6c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5v-6" /></> },
  { id: "todo", label: "TODO", icon: <path d="M5 6h14M5 12h14M5 18h9" /> },
];

function MethodMenu({ method, onChange, disabled }: { method: string; onChange: (m: string) => void; disabled: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="relative">
      <button
        type="button"
        disabled={disabled}
        title={disabled ? "Save or discard your memory edits before switching methods" : "Switch memory method"}
        onClick={() => setOpen((v) => !v)}
        aria-label="Switch memory method"
        aria-expanded={open}
        className="rounded-md p-1.5 text-mist transition-colors hover:bg-ink-800 hover:text-[#1F2023] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70 disabled:cursor-not-allowed disabled:opacity-40"
      >
        <svg viewBox="0 0 24 24" fill="currentColor" className="h-4 w-4" aria-hidden>
          <path d="M3 6h18v2H3V6Zm0 5h18v2H3v-2Zm0 5h18v2H3v-2Z" />
        </svg>
      </button>

      {open && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} aria-hidden />
          {/* On wide screens the rail scrolls and clips anything wider than itself, so the menu takes the rail's width less a margin. */}
          <div className="absolute left-0 top-full z-50 mt-2 w-[min(20rem,calc(100vw-2rem))] max-h-[70dvh] overflow-y-auto rounded-lg border border-ink-line bg-white p-1.5 shadow-lg lg:-left-2 lg:w-[calc(clamp(14rem,20vw,19rem)_-_1.125rem)]">
            <div className="px-2.5 pb-1 pt-1.5 font-mono text-[10px] uppercase tracking-wider text-mist/60">
              Memory method
            </div>
            {METHODS.map((m, index) => (
              <Fragment key={m}>
                <button
                  type="button"
                  onClick={() => {
                    onChange(m);
                    setOpen(false);
                  }}
                  className="flex w-full items-center justify-between rounded-md px-2.5 py-1.5 text-[13px] text-[#2C2E32] transition-colors hover:bg-[#F0F0F0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70"
                >
                  {m}
                  {m === method && <span className="text-signal">✓</span>}
                </button>
                {index === 0 && <div role="separator" className="mx-2.5 my-1.5 border-t border-ink-line" />}
              </Fragment>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function ChatSessions({ sessions, activeSessionId, onSelect, onNew, loading, disabled, compact = false }: {
  sessions: ChatSession[]; activeSessionId: string | null;
  onSelect: (id: string) => void; onNew: () => void;
  loading: boolean; disabled: boolean; compact?: boolean;
}) {
  const button = (session: ChatSession) => <button
    key={session.id}
    type="button"
    disabled={disabled}
    onClick={() => onSelect(session.id)}
    title={session.title}
    aria-current={session.id === activeSessionId ? "true" : undefined}
    className={`${compact ? "max-w-[240px] shrink-0" : "w-full"} truncate rounded-md px-2 py-1.5 text-left text-[11px] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70 disabled:cursor-not-allowed disabled:opacity-40 ${
      session.id === activeSessionId ? "bg-[#E4E4E7] font-medium text-[#27272A]" : "text-[#71717A] hover:bg-[#F4F4F5] hover:text-[#27272A]"}`}>
    {session.title || "New chat"}
  </button>;
  return <div className={compact ? "flex gap-1 overflow-x-auto px-2 pb-2 lg:hidden" : "ml-4 mt-1 hidden border-l border-[#E4E4E7] pl-1.5 lg:block"}>
    <button type="button" disabled={disabled} onClick={onNew}
      className={`${compact ? "shrink-0" : "w-full"} truncate rounded-md px-2 py-1.5 text-left text-[11px] text-[#52525B] transition-colors hover:bg-[#F4F4F5] hover:text-[#27272A] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70 disabled:cursor-not-allowed disabled:opacity-40`}>
      + New chat
    </button>
    {loading ? <p className="px-2 py-1 text-[10px] text-[#A1A1AA]">Loading chats…</p>
      : sessions.length ? <div className={compact ? "flex gap-1" : "max-h-64 space-y-0.5 overflow-y-auto scroll-dark"}>{sessions.map(button)}</div>
      : <p className="px-2 py-1 text-[10px] text-[#A1A1AA]">No chats yet</p>}
  </div>;
}

/** The left navigation: the method switch, then the console's pages. */
export function NavRail({ method, onMethodChange, page, onPage, locked,
  sessions = [], activeSessionId = null, onSelectSession = () => {}, onNewSession = () => {},
  sessionsLoading = false, sessionsDisabled = false }: {
  method: string; onMethodChange: (method: string) => void; page: Page; onPage: (page: Page) => void;
  /** Unsaved memory edits keep the console on its current page and method */
  locked: boolean;
  sessions?: ChatSession[]; activeSessionId?: string | null;
  onSelectSession?: (id: string) => void; onNewSession?: () => void;
  sessionsLoading?: boolean; sessionsDisabled?: boolean;
}) {
  const sessionMenu = <ChatSessions sessions={sessions} activeSessionId={activeSessionId}
    onSelect={onSelectSession} onNew={onNewSession} loading={sessionsLoading} disabled={sessionsDisabled} />;
  return (
    <nav aria-label="Console" className="flex min-h-0 min-w-0 shrink-0 flex-col border-ink-line bg-ink-950 lg:h-full lg:w-[clamp(14rem,20vw,19rem)] lg:overflow-y-auto lg:border-r">
      <div className="flex items-center gap-2 border-b border-ink-line px-4 py-3">
        <MethodMenu method={method} onChange={onMethodChange} disabled={locked} />

        <h1 className="min-w-0 break-words text-[15px] font-semibold tracking-tight text-[#1F2023]">{method}</h1>
      </div>
      <div className="flex gap-1 p-2 lg:flex-col">
        {PAGES.map((item, index) => {
          const active = item.id === page;
          // Memory management and TODO belong to IMAGO; the baselines show their retrieval in Chat only.
          const offered = item.id === "chat" || method === "IMAGO";
          return <Fragment key={item.id}>
            <button type="button" aria-current={active ? "page" : undefined} disabled={(locked && !active) || !offered} onClick={() => onPage(item.id)}
              title={!offered ? `${item.label} is available for IMAGO` : locked && !active ? "Save or discard your memory edits first" : item.label}
              className={`flex min-w-0 flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-2 text-left text-[13px] sm:gap-2.5 sm:px-3 lg:justify-start transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70 disabled:cursor-not-allowed disabled:opacity-40 lg:flex-none ${
                active ? "bg-[#E4E4E7] text-[#3F3F46]" : "text-[#4D5157] hover:bg-ink-800 hover:text-[#1F2023]"}`}>
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" className="h-4 w-4 shrink-0" aria-hidden>{item.icon}</svg>
              <span className="truncate">{item.label}</span>
            </button>
            {index === 0 && method === "IMAGO" && sessionMenu}
          </Fragment>;
        })}
      </div>
      {method === "IMAGO" && <ChatSessions sessions={sessions} activeSessionId={activeSessionId}
        onSelect={onSelectSession} onNew={onNewSession} loading={sessionsLoading} disabled={sessionsDisabled} compact />}
    </nav>
  );
}

/** IMAGO beside the conversation: the retrieval pipeline above the evidence of the latest question. */
export function ChatPanel({ pipeline, evidence, memoryId, hoveredEvidence, onHoverEvidence, inspection, onLatestEvidence, answering = false, evidenceKind, onEvidenceKind }: {
  evidenceKind: EvidenceKind; onEvidenceKind: (kind: EvidenceKind) => void;
  inspection?: boolean; onLatestEvidence?: () => void;
  pipeline: PipelineState; evidence: RetrievalEvidence | null; memoryId: string | null;
  hoveredEvidence: string | null; onHoverEvidence: (id: string | null) => void;
  /** The latest question is still being answered; its evidence appears with the answer */
  answering?: boolean;
}) {
  useEffect(() => {
    if (hoveredEvidence?.startsWith("F")) onEvidenceKind("factual");
    else if (hoveredEvidence?.startsWith("B")) onEvidenceKind("background");
  }, [hoveredEvidence, onEvidenceKind]);
  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col overflow-y-auto bg-white">
      {inspection ? <div className="flex flex-wrap items-center justify-between gap-3 border-b border-ink-line px-4 py-4 text-[11px] text-[#71717A]"><span>Evidence for selected answer</span><button type="button" onClick={onLatestEvidence} className="rounded-md border border-ink-line px-2 py-1 hover:bg-[#F4F4F5]">Latest question</button></div>
        : <PipelineSection steps={{ ...pipeline }} idle={!evidence}><PipelinePanel state={pipeline} /></PipelineSection>}
      <div className="min-h-[min(18rem,40dvh)] flex-1 overflow-y-auto bg-white scroll-dark px-3 pb-4 pt-3 sm:px-4">
        <EvidencePanel evidence={evidence} memoryId={memoryId} activeKind={evidenceKind} onSelectKind={onEvidenceKind}
          hoveredEvidence={hoveredEvidence} onHoverEvidence={onHoverEvidence} answering={answering} />
      </div>
    </div>
  );
}

type MemoryTab = "import" | "architecture";

/** Memory management: importing, and for IMAGO its memory architecture, one tab at a time. */
export function MemoryPage({ importer, architecture }: { importer: React.ReactNode; architecture: React.ReactNode | null }) {
  const [tab, setTab] = useState<MemoryTab>("import");
  const shown = architecture ? tab : "import";
  const tabs: { id: MemoryTab; label: string }[] = [{ id: "import", label: "Import memory" }, { id: "architecture", label: "Memory architecture" }];
  return (
    <div className="flex h-full min-w-0 flex-1 flex-col bg-paper">
      {architecture && <div role="tablist" aria-label="Memory management" className="flex flex-wrap gap-1 border-b border-paper-line bg-paper-card px-3 pt-3 sm:px-6">
        {tabs.map((t) => <button key={t.id} type="button" role="tab" aria-selected={shown === t.id} onClick={() => setTab(t.id)}
          className={`-mb-px border-b-2 px-3 pb-2.5 pt-1 text-[13px] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#A3A3A3] ${
            shown === t.id ? "border-[#0D0D0D] font-medium text-[#0D0D0D]" : "border-transparent text-[#6E6E6E] hover:text-[#0D0D0D]"}`}>{t.label}</button>)}
      </div>}
      <div className={shown === "import" ? "min-h-0 flex-1 overflow-y-auto scroll-paper" : "hidden"}>{importer}</div>
      {architecture && <div className={shown === "architecture" ? "min-h-0 flex-1 overflow-y-auto scroll-paper px-3 py-5 sm:px-6 2xl:overflow-hidden" : "hidden"}>{architecture}</div>}
    </div>
  );
}

export function MiraArchitecture({ snapshot, onRefresh, dirty, onDirty }: {
  snapshot: MemorySnapshot | null; onRefresh: () => Promise<void>; dirty: boolean; onDirty: (value: boolean) => void;
}) {
  const [view, setView] = useState<ArchitectureView>("overview");
  const [selection, setSelection] = useState<RecordSelection | null>(null);
  useEffect(() => { setView("overview"); setSelection(null); }, [snapshot?.memory.id]);
  const focusSearch = useCallback((result: MemorySearchResult) => {
    if (!snapshot || dirty) return;
    if (result.kind === "episode") { setView("episodic"); setSelection({ kind: "episode", id: result.id }); return; }
    if (result.kind === "entity") { setView("tkg"); setSelection({ kind: "entity", id: result.id }); return; }
    if (result.kind === "fact") { setView("tkg"); setSelection({ kind: "fact", id: result.id }); return; }
    const imageId = result.image_id ?? result.id.slice(0, result.id.lastIndexOf(":"));
    setView("image");
    setSelection(result.kind === "region" && result.crop_id
      ? { kind: "crop", id: imageId, cropId: result.crop_id }
      : { kind: "image", id: imageId });
  }, [dirty, snapshot]);
  return snapshot ? <div className="flex min-h-0 flex-col gap-5 2xl:h-full 2xl:flex-row 2xl:items-stretch">
    <div className="min-w-0 flex-1 2xl:h-full 2xl:overflow-y-auto 2xl:pr-1 scroll-paper">
      <StoredMemoryPanel key={snapshot.memory.id} snapshot={snapshot} onRefresh={onRefresh} dirty={dirty} onDirty={onDirty}
        view={view} onView={setView} selection={selection} onSelection={setSelection} />
    </div>
    <MemorySearchPanel memoryId={snapshot.memory.id} onFocus={focusSearch} disabled={dirty} />
  </div>
    : <EmptyArchitecture tabs={["Overview", "Hypergraph", "MMKG", "MGIDT"]} />;
}

/** A method of the console whose pages are not built yet. */
export function MethodPlaceholder({ method }: { method: string }) {
  return <div className="flex h-full min-w-0 flex-1 bg-white px-6 py-5"><h2 className="text-[16px] font-medium text-[#0D0D0D]">{method}</h2></div>;
}
