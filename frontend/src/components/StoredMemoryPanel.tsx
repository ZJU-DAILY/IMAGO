"use client";

import { useState } from "react";
import type { ArchitectureView } from "@/lib/architecture";
import { jobRunning, type MemorySnapshot, type RecordSelection } from "@/lib/memory-api";
import { StoredMemoryGraph } from "./StoredMemoryGraph";
import { MemoryRecordEditor } from "./MemoryRecordEditor";

const keyOf = (s: RecordSelection) => `${s.kind}:${s.id}:${s.cropId ?? ""}`;
const views: { id: ArchitectureView; label: string }[] = [{ id: "overview", label: "Overview" }, { id: "episodic", label: "Hypergraph" }, { id: "tkg", label: "MMKG" }, { id: "image", label: "MGIDT" }];

export function StoredMemoryPanel({ snapshot, onRefresh, dirty, onDirty, view, onView, selection, onSelection }: {
  snapshot: MemorySnapshot; onRefresh: () => Promise<void>; dirty: boolean; onDirty: (dirty: boolean) => void;
  view: ArchitectureView; onView: (view: ArchitectureView) => void;
  selection: RecordSelection | null; onSelection: (selection: RecordSelection | null) => void;
}) {
  const [notice, setNotice] = useState("");
  const running = jobRunning(snapshot.memory.job);
  function choose(next: RecordSelection | null) {
    if (dirty) { setNotice("Save or discard your changes before selecting another record."); return; }
    onSelection(next); setNotice("");
  }
  return <div data-memory-panel className="space-y-4">
    <section className="overflow-hidden rounded-2xl border border-paper-line bg-paper-card shadow-[0_2px_14px_rgba(60,42,24,0.025)]">
      <header className="flex flex-wrap items-center justify-between gap-4 px-4 py-3.5">
        <div className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#F4F4F5] text-[#71717A]" aria-hidden>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className="h-4 w-4"><ellipse cx="12" cy="6" rx="7" ry="2.5" /><path d="M5 6v6c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5V6M5 12v6c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5v-6" /></svg>
          </span>
          <h2 className="text-[13px] font-medium tracking-[-0.01em] text-[#3F3F46]">Current memory</h2>
        </div>
        <div aria-label="Memory layers" className="grid w-full min-w-0 grid-cols-2 gap-1 sm:min-w-[420px] sm:max-w-[720px] sm:flex-1 sm:grid-cols-4 rounded-lg bg-[#F4F4F5] p-1">{views.map((v) =>
          <button type="button" key={v.id} disabled={dirty} aria-pressed={view === v.id} onClick={() => onView(v.id)} className={`min-w-0 rounded-md px-2 py-2 text-[12px] transition-colors disabled:opacity-50 ${v.id === view ? "bg-white font-medium text-[#3F3F46] shadow-sm" : "text-[#71717A] hover:bg-[#E4E4E7]"}`}>{v.label}</button>
        )}</div>
      </header>
      <div className="px-2 pb-3 sm:px-3"><StoredMemoryGraph snapshot={snapshot} view={view} selection={selection} onSelect={choose} onView={dirty ? undefined : onView} /></div>
    </section>
    {notice && <p role="status" className="rounded-lg bg-[#F4F4F5] px-3 py-2 text-[12px] text-[#52525B]">{notice}</p>}
    <section aria-label="Memory details" className="rounded-xl border border-paper-line bg-paper-card">
      {selection ? <MemoryRecordEditor key={`${keyOf(selection)}:${snapshot.revision}`} snapshot={snapshot} selection={selection} disabled={running || snapshot.memory.status !== "ready"} onDirty={onDirty} onSaved={async () => { await onRefresh(); setNotice("Revision saved."); }} />
        : <div className="px-5 py-4"><h3 className="text-[12px] font-medium text-[#3F3F46]">Memory details</h3><p className="mt-1 text-[12px] text-[#71717A]">Select a node or connection to view its details.</p></div>}
    </section>
  </div>;
}
