"use client";

import { useState } from "react";
import { DatePicker, isIsoDate } from "@/components/DatePicker";
import type { MiraInsightsState, ScheduleConflict } from "@/lib/use-mira-insights";

export function ScheduleConflictCard({ update, insights, locked }: {
  update: ScheduleConflict; insights: MiraInsightsState; locked: boolean;
}) {
  const [choice, setChoice] = useState("");
  const [date, setDate] = useState("");
  const tasks = (insights.data?.schedules ?? []).filter((item) => update.affectedIds.includes(item.id) && item.status === "open");
  const saving = insights.updatingScheduleConflict === update.id;
  const selected = update.options.find((option) => option.id === choice);
  const validDate = isIsoDate(date);
  const valid = !!selected && (!selected.requiresDate || validDate);
  return <article className="min-w-0 rounded-2xl border border-paper-line bg-paper-card px-4 py-5 sm:px-5">
    <h4 className="text-[13px] font-medium text-[#3F3F46]">{update.title}</h4>
    <p className="mt-2 text-[12px] leading-5 text-[#71717A]">{update.message}</p>
    <ul className="mt-3 space-y-1 rounded-lg bg-[#F4F4F5] px-3 py-2 text-[11px] leading-5 text-[#52525B]">
      {tasks.map((task) => <li key={task.id}>{task.title}{task.date ? <span className="ml-2 font-mono text-[10px] text-[#92929C]">{task.date}</span> : null}</li>)}
    </ul>
    <div className="mt-4 space-y-2">{update.options.map((option) => <button type="button" key={option.id}
      disabled={locked} aria-pressed={choice === option.id} onClick={() => setChoice(option.id)}
      className={`flex w-full items-start gap-3 rounded-xl border px-3 py-2.5 text-left text-[12px] transition-colors ${choice === option.id ? "border-[#18181B] bg-[#FAFAFA]" : "border-[#E4E4E7] hover:bg-[#FAFAFA]"} disabled:opacity-50`}>
      <span aria-hidden className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${choice === option.id ? "border-[#18181B]" : "border-[#D4D4D8]"}`}>{choice === option.id && <span className="h-1.5 w-1.5 rounded-full bg-[#18181B]" />}</span>
      <span className="min-w-0 break-words">{option.label}</span>
    </button>)}</div>
    {selected?.requiresDate && <div className="mt-3 block text-[11px] text-[#71717A]">New date{update.anchorTitle ? ` for ${update.anchorTitle}` : ""}
      <DatePicker value={date} disabled={locked} onChange={setDate} initialMonth={update.anchorDate} />
    </div>}
    <button type="button" disabled={locked || !valid} onClick={() => void insights.resolveScheduleConflict(update, choice, selected?.requiresDate ? date : undefined)}
      className="mt-4 rounded-lg bg-[#18181B] px-3 py-2 text-[11px] font-medium text-white hover:bg-[#3F3F46] disabled:opacity-40">
      {saving ? "Applying…" : "Apply to schedule"}
    </button>
    <button type="button" disabled={locked} onClick={() => void insights.resolveScheduleConflict(update, "dismiss")}
      className="mt-2 block rounded-lg sm:ml-3 sm:mt-0 sm:inline-block px-3 py-2 text-[11px] text-[#71717A] hover:bg-[#F4F4F5] disabled:opacity-40">Keep unchanged</button>
  </article>;
}
