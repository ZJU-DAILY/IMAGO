"use client";

import type { MiraSchedule } from "@/lib/use-mira-insights";
import { orderedSchedules } from "@/lib/schedule";

export function ScheduleList({ items, disabled, busy = false, updatingId, onChange }: {
  items: MiraSchedule[]; disabled: boolean; busy?: boolean; updatingId: string | null;
  onChange: (item: MiraSchedule, status: MiraSchedule["status"]) => void | Promise<void>;
}) {
  const ordered = orderedSchedules(items);
  return <div className="mt-4 space-y-2">
    {!ordered.length && <div role="status" className="rounded-2xl border border-dashed border-[#E4E4E7] px-6 py-8 text-center text-[13px] text-[#71717A]">
      {busy ? "Checking what you have planned…" : "Things you’ve decided to do will appear here."}
    </div>}
    {ordered.map((item) => {
      const done = item.status === "done";
      const updating = updatingId === item.id;
      return <label key={item.id} aria-busy={updating || undefined}
        className={`flex items-start gap-3 rounded-xl border px-4 py-4 transition-colors ${done ? "border-[#E4E4E7] bg-[#F4F4F5]" : "border-paper-line bg-paper-card"} ${disabled ? "cursor-default" : "cursor-pointer hover:border-[#D4D4D8]"}`}>
        <input type="checkbox" checked={done} disabled={disabled || updating}
          aria-label={`Mark ${item.title} ${done ? "not done" : "done"}`}
          onChange={() => void onChange(item, done ? "open" : "done")}
          className={`mt-0.5 h-4 w-4 shrink-0 rounded border-[#D4D4D8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#71717A] disabled:cursor-wait ${done ? "accent-[#A1A1AA]" : "accent-[#3F3F46]"}`} />
        <span className={`flex min-w-0 flex-1 flex-col items-start justify-between gap-x-5 gap-y-1 sm:flex-row sm:flex-wrap sm:items-baseline text-[13px] leading-5 ${done ? "text-[#A1A1AA] line-through decoration-[#A1A1AA]" : "text-[#3F3F46]"}`}>
          <span className="min-w-0">
            <span className={`block [overflow-wrap:anywhere] font-medium ${done ? "line-through" : ""}`}>
              {item.title}
              {item.responsibility && <span className={`font-normal ${done ? "line-through" : "text-[#71717A]"}`}> ({item.responsibility})</span>}
            </span>
            {item.needsReplan && !done && <span className="mt-1 inline-block rounded bg-[#F1EDE4] px-1.5 py-0.5 text-[9px] text-[#7C6D50]">Needs replanning</span>}
          </span>
          {item.date && <time dateTime={item.date} className={`shrink-0 font-mono text-[11px] tabular-nums ${done ? "text-[#A1A1AA] line-through" : "text-[#71717A]"}`}>{item.date}</time>}
        </span>
        {updating && <span role="status" aria-label="Saving schedule" className="text-[12px] text-[#A1A1AA]">…</span>}
      </label>;
    })}
  </div>;
}
