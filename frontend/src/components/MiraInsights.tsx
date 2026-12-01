"use client";

import { useState } from "react";
import { ScheduleList } from "./ScheduleList";
import { ScheduleConflictCard } from "./ScheduleConflictCard";
import type { KnowledgeOption, KnowledgeUpdate, MiraInsightsState, MiraTodo } from "@/lib/use-mira-insights";
import { DISABLED_RECAP, RECAP_ENABLED } from "@/lib/use-mira-insights";

const quietButton = "rounded-md px-2 py-1 text-[11px] text-[#71717A] transition-colors hover:bg-[#F4F4F5] hover:text-[#27272A] disabled:opacity-40";
const sectionTitle = "text-[17px] font-semibold tracking-[-0.02em] text-[#27272A]";
// TODO, Schedule and Knowledge Update share the insights API.
const TODO_LIVE = true;

function tripleText(value: { subject: string; predicate: string; object: string }) {
  return `${value.subject} · ${value.predicate} · ${value.object}`;
}

export function MiraRecap({ insights, hasMemory, hidden = false }: { insights: MiraInsightsState; hasMemory: boolean; hidden?: boolean }) {
  const [expanded, setExpanded] = useState(true);
  if (!hasMemory || hidden) return null;
  const text = RECAP_ENABLED
    ? insights.data?.recap?.text || (insights.busy ? "Looking back through your recent conversations…" : "Your recent conversation recap will appear here.")
    : DISABLED_RECAP;
  return <section aria-label="Conversation recap" className="mx-auto w-full max-w-[960px] rounded-xl border border-[#E5E7EB] bg-[#F4F4F5] px-4 py-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)} className="flex items-center gap-2 text-[12px] font-medium text-[#3F3F46]">
        <span aria-hidden className="text-[#71717A]">{expanded ? "⌄" : "›"}</span>Recap
        {insights.busy && <span className="h-1 w-1 rounded-full bg-signal-deep step-live-dot" aria-hidden />}
      </button>
      <button type="button" disabled={insights.busy || !!insights.updatingTodo || !!insights.updatingKnowledge || !!insights.updatingSchedule || !!insights.updatingScheduleConflict || insights.data?.status === "disabled"} onClick={() => void insights.refresh()} className={`${quietButton} ${RECAP_ENABLED ? "" : "hidden"}`}>{insights.busy ? "Updating…" : "Refresh"}</button>
    </div>
    {expanded && <div className="mt-2 pl-4">
      <p className="text-[13px] leading-[1.85] text-[#71717A]">{text}</p>
      {insights.error && <p role="alert" className="mt-2 text-[11px] text-[#B91C1C]">{insights.error}</p>}
    </div>}
  </section>;
}

export function KnowledgeNotice({ updates, onOpen, hidden = false }: {
  updates: { issue: string }[]; onOpen: () => void; hidden?: boolean;
}) {
  if (hidden || !updates.length) return null;
  const first = updates[0];
  return <aside role="status" aria-label="Knowledge update available" className="mx-auto flex w-full max-w-[960px] flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-[#E4E4E7] bg-[#FAFAFA] px-4 py-3">
    <div className="min-w-0 flex-1">
      <p className="line-clamp-2 text-[11px] leading-5 text-[#71717A]">{first.issue}</p>
    </div>
    <button type="button" onClick={onOpen} className="rounded-lg border border-[#D4D4D8] bg-white px-3 py-1.5 text-[11px] font-medium text-[#3F3F46] hover:bg-[#F4F4F5]">Review in TODO</button>
  </aside>;
}

function TodoPreview() {
  const bone = "rounded bg-[#EDEDEE]";
  return <div aria-label="TODO preview">
    <section className="mt-8">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h3 className={sectionTitle}>Select what you want to do next</h3>
        <span className="font-mono text-[10px] text-[#A1A1AA]">Preview</span>
      </div>
      <div className="mt-4 space-y-2" aria-hidden>
        {[0, 1].map((item) => <div key={item} className="flex items-start gap-3 rounded-xl border border-paper-line bg-paper-card px-4 py-3.5">
          <span className="mt-0.5 h-4 w-4 shrink-0 rounded-full border border-[#E4E4E7]" />
          <div className="min-w-0 flex-1">
            <div className={`${bone} h-3 w-1/3`} />
            <div className={`${bone} mt-2 h-2 w-2/3`} />
            <div className={`${bone} mt-2 h-2 w-1/2`} />
          </div>
          <span className="h-7 w-20 rounded-lg border border-[#E4E4E7]" />
        </div>)}
      </div>
    </section>
    <section className="mt-10">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h3 className={sectionTitle}>Knowledge update</h3>
        <span className="font-mono text-[10px] text-[#A1A1AA]">Preview</span>
      </div>
      <div className="mt-4 rounded-2xl border border-dashed border-[#E4E4E7] px-5 py-6" aria-hidden>
        <div className={`${bone} h-3 w-2/3`} />
        <div className={`${bone} mt-2 h-2 w-1/2`} />
        <div className="mt-4 rounded-xl border border-[#E4E4E7] px-3 py-3">
          <div className={`${bone} h-2 w-1/4`} />
          <div className={`${bone} mt-2 h-2 w-1/3`} />
        </div>
      </div>
    </section>
    <section className="mt-10">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h3 className={sectionTitle}>Schedule</h3>
        <span className="font-mono text-[10px] text-[#A1A1AA]">Preview</span>
      </div>
      <div className="mt-4 flex items-center gap-3 rounded-xl border border-paper-line bg-paper-card px-4 py-4" aria-hidden>
        <span className="h-4 w-4 shrink-0 rounded border border-[#D4D4D8]" />
        <div className={`${bone} h-3 w-1/2`} />
        <div className={`${bone} ml-auto h-2 w-20`} />
      </div>
    </section>
  </div>;
}

export function TodoPage({ insights, hasMemory, onStart, onImport, disabled, onKnowledgeApplied }: {
  insights: MiraInsightsState; hasMemory: boolean; onStart: (todo: MiraTodo) => void;
  onImport: () => void; disabled: boolean; onKnowledgeApplied?: () => void | Promise<void>;
}) {
  const todos = insights.data?.todos ?? [];
  const open = todos.filter((todo) => todo.status === "open").sort((a, b) => a.rank - b.rank).slice(0, 5);
  const knowledge = (insights.data?.knowledgeUpdates ?? []).filter((item) => item.status === "pending");
  const scheduleUpdates = insights.data?.scheduleUpdates ?? [];
  const locked = disabled || insights.busy || !!insights.updatingTodo || !!insights.updatingKnowledge || !!insights.updatingSchedule || !!insights.updatingScheduleConflict || insights.data?.status === "disabled";
  return <div className="h-full min-w-0 flex-1 overflow-y-auto bg-paper px-3 py-8 scroll-paper sm:px-6 md:py-12">
    <div className="mx-auto max-w-[1040px]">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-[28px] font-semibold tracking-[-0.035em] text-[#27272A]">TODO</h2>
        </div>
        {hasMemory && TODO_LIVE && <button type="button" disabled={locked} onClick={() => void insights.refresh()} className="rounded-lg border border-paper-line bg-[#FFFFFF] px-3 py-2 text-[12px] text-[#52525B] disabled:opacity-40">{insights.busy ? "Updating…" : "Refresh"}</button>}
      </div>
      {TODO_LIVE && insights.error && <p role="alert" className="mt-5 rounded-xl border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-[12px] text-[#B91C1C]">{insights.error}</p>}
      {!hasMemory ? <div className="mt-8 rounded-2xl border border-paper-line bg-paper-card p-8 text-center"><p className="text-[13px] text-[#71717A]">Open a memory to discover useful next steps.</p><button type="button" onClick={onImport} className="mt-4 rounded-lg bg-[#18181B] px-4 py-2 text-[12px] text-white">Import chat history</button></div>
        : !TODO_LIVE ? <TodoPreview />
        : insights.data?.status === "disabled" ? <div role="status" className="mt-7 rounded-2xl border border-dashed border-[#E4E4E7] px-6 py-10 text-center text-[13px] text-[#71717A]">TODO generation is temporarily disabled while testing.</div>
        : <>
          <section aria-labelledby="next-actions-title" className="mt-8">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div><h3 id="next-actions-title" className={sectionTitle}>Select what you want to do next</h3></div>
            </div>
            <div className="mt-4 space-y-2">
              {!open.length && <div role="status" className="rounded-2xl border border-dashed border-[#E4E4E7] px-6 py-8 text-center text-[13px] text-[#71717A]">{insights.busy ? "Finding a few worthwhile next steps…" : "No suggestions right now. New conversations will bring fresh options."}</div>}
              {open.map((todo, index) => <article key={todo.id} className="group flex flex-wrap items-start gap-3 rounded-xl border border-paper-line bg-paper-card px-4 py-3.5">
                <span aria-hidden className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${index === 0 ? "border-[#18181B]" : "border-[#D4D4D8]"}`}>
                  {index === 0 && <span className="h-1.5 w-1.5 rounded-full bg-[#18181B]" />}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h4 className="text-[13px] font-medium leading-5 text-[#3F3F46]">{todo.title}</h4>
                    {index === 0 && <span className="rounded-full bg-[#F4F4F5] px-2 py-0.5 text-[9px] font-medium text-[#52525B]">Top suggestion</span>}
                    {todo.kind === "revisit" && <span className="text-[10px] text-[#A1A1AA]">from an earlier conversation</span>}
                  </div>
                  <p className="mt-1 line-clamp-2 text-[12px] leading-5 text-[#71717A]">{todo.reason}</p>
                  <p className="mt-1.5 line-clamp-1 font-mono text-[10px] text-[#A1A1AA]">{todo.prompt}</p>
                </div>
                <div className="ml-7 flex w-full flex-wrap items-center gap-1 sm:ml-0 sm:w-auto sm:shrink-0">
                  <button type="button" disabled={locked} onClick={() => onStart(todo)} className="rounded-lg border border-[#D4D4D8] bg-white px-2.5 py-1.5 text-[11px] font-medium text-[#3F3F46] hover:bg-[#F4F4F5] disabled:opacity-40">Use in new chat</button>
                  <button type="button" aria-label={`Mark ${todo.title} done`} title="Mark done" disabled={locked} onClick={() => void insights.updateTodo(todo, "done")} className={quietButton}>{insights.updatingTodo === todo.id ? "…" : "Done"}</button>
                  <button type="button" aria-label={`Dismiss ${todo.title}`} title="Dismiss" disabled={locked} onClick={() => void insights.updateTodo(todo, "dismissed")} className={quietButton}>×</button>
                </div>
              </article>)}
            </div>
          </section>

          <section aria-labelledby="knowledge-update-title" className="mt-10">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div><h3 id="knowledge-update-title" className={sectionTitle}>Knowledge update</h3></div>
            </div>
            <div className="mt-4 space-y-3">
              {!knowledge.length && !scheduleUpdates.length && <div role="status" className="rounded-2xl border border-dashed border-[#E4E4E7] px-6 py-8 text-center text-[13px] text-[#71717A]">{insights.busy ? "Checking the latest answer against memory…" : "No conflicts found in recent conversations."}</div>}
              {knowledge.map((item) => <KnowledgeUpdateCard key={item.id} update={item} insights={insights} locked={locked} onApplied={onKnowledgeApplied} />)}
              {scheduleUpdates.map((item) => <ScheduleConflictCard key={item.id} update={item} insights={insights} locked={locked} />)}
            </div>
          </section>

          <section aria-labelledby="schedule-title" className="mt-10">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <h3 id="schedule-title" className={sectionTitle}>Schedule</h3>
            </div>
            <ScheduleList items={insights.data?.schedules ?? []} disabled={locked} busy={insights.busy}
              updatingId={insights.updatingSchedule} onChange={insights.updateSchedule} />
          </section>
        </>}
    </div>
  </div>;
}

function KnowledgeUpdateCard({ update, insights, locked, onApplied }: {
  update: KnowledgeUpdate; insights: MiraInsightsState; locked: boolean; onApplied?: () => void | Promise<void>;
}) {
  const [choice, setChoice] = useState("");
  const [customMode, setCustomMode] = useState(false);
  const [custom, setCustom] = useState({ subject: update.current.subject, predicate: update.current.predicate, object: update.current.object });
  const updating = insights.updatingKnowledge === update.id;
  const busy = locked || updating;
  const customValid = custom.subject.trim() && custom.predicate.trim() && custom.object.trim();
  const canApply = customMode ? !!customValid : !!choice;

  async function apply() {
    if (!canApply) return;
    if (customMode) await insights.resolveKnowledge(update, "applied", undefined, {
      subject: custom.subject.trim(), predicate: custom.predicate.trim(), object: custom.object.trim(),
    });
    else await insights.resolveKnowledge(update, "applied", choice);
    await onApplied?.();
  }

  function choose(option: KnowledgeOption) {
    setChoice(option.id); setCustomMode(false);
  }

  function editCustom(field: "subject" | "predicate" | "object", value: string) {
    setCustom({ ...custom, [field]: value }); setCustomMode(true); setChoice("");
  }

  return <article className="rounded-2xl border border-paper-line bg-paper-card px-5 py-5">
    {update.title && <h4 className="mb-2 text-[13px] font-semibold text-[#3F3F46]">{update.title}</h4>}
    <p className="text-[13px] font-medium leading-6 text-[#3F3F46]">{update.issue}</p>
    <p className="mt-1.5 text-[12px] leading-5 text-[#71717A]">You said: “{update.claim}”</p>
    {update.source?.text && <p className="mt-2 max-h-40 overflow-y-auto rounded-lg bg-[#F4F4F5] px-3 py-2 text-[11px] leading-5 text-[#71717A]">{update.source.text}</p>}
    <div className="mt-3 rounded-lg border border-[#E4E4E7] px-3 py-2">
      <p className="text-[9px] font-medium tracking-[0.08em] text-[#A1A1AA]">CURRENT MEMORY</p>
      <p className="mt-1 break-words font-mono text-[11px] text-[#52525B]">{tripleText(update.current)}</p>
    </div>
    <div className="mt-4 space-y-2">
      {update.options.map((option) => <button key={option.id} type="button" disabled={busy} onClick={() => choose(option)} aria-pressed={choice === option.id}
        className={`flex w-full items-start gap-3 rounded-xl border px-3 py-2.5 text-left transition-colors ${choice === option.id ? "border-[#18181B] bg-[#FAFAFA]" : "border-[#E4E4E7] hover:bg-[#FAFAFA]"} disabled:opacity-50`}>
        <span aria-hidden className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${choice === option.id ? "border-[#18181B]" : "border-[#D4D4D8]"}`}>
          {choice === option.id && <span className="h-1.5 w-1.5 rounded-full bg-[#18181B]" />}
        </span>
        <span className="min-w-0"><span className="block text-[12px] font-medium text-[#3F3F46]">{option.label}</span><span className="mt-1 block break-words font-mono text-[10px] text-[#71717A]">{tripleText(option)}</span></span>
      </button>)}
      <div className={`rounded-xl border px-3 py-2.5 ${customMode ? "border-[#18181B] bg-[#FAFAFA]" : "border-[#E4E4E7]"}`}>
        <div className="flex items-center gap-2">
          <span aria-hidden className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${customMode ? "border-[#18181B]" : "border-[#D4D4D8]"}`}>
            {customMode && <span className="h-1.5 w-1.5 rounded-full bg-[#18181B]" />}
          </span>
          <span className="text-[12px] font-medium text-[#3F3F46]">Write my own correction</span>
        </div>
        <div className="mt-2 grid grid-cols-1 gap-2 pl-0 sm:pl-6 xl:grid-cols-3">
          {(["subject", "predicate", "object"] as const).map((field) => <label key={field} className="block">
            <span className="mb-1 block text-[9px] text-[#A1A1AA]">{field}</span>
            <input value={custom[field]} disabled={busy} onChange={(event) => editCustom(field, event.target.value)}
              className="h-11 min-w-0 w-full rounded-lg border border-[#E4E4E7] bg-white px-2.5 text-[12px] text-[#27272A] focus:outline-none focus:ring-2 focus:ring-signal/50 disabled:opacity-50" />
          </label>)}
        </div>
      </div>
    </div>
    <div className="mt-4 flex flex-wrap items-center gap-2">
      <button type="button" disabled={busy || !canApply} onClick={() => void apply()} className="rounded-lg bg-[#18181B] px-3 py-2 text-[11px] font-medium text-white hover:bg-[#3F3F46] disabled:opacity-40">{updating ? "Applying…" : "Apply to memory"}</button>
      <button type="button" disabled={busy} onClick={() => void insights.resolveKnowledge(update, "dismissed")} className={quietButton}>Keep current memory</button>
      <span className="ml-auto text-[10px] text-[#A1A1AA]">{update.source?.date}</span>
    </div>
  </article>;
}
