"use client";

import { useId, useState, type ReactNode } from "react";
import type { StepState } from "@/lib/mock";

/** The collapsible retrieval pipeline at the top of a method's panels. */
export function PipelineSection({ steps, idle, children }: { steps: Record<string, StepState>; idle: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(true);
  const id = useId();
  const anyLive = Object.values(steps).some((s) => s.status === "active");
  return (
    <div className="shrink-0 border-b border-ink-line bg-white px-3 py-3 sm:px-4">
      <button type="button" onClick={() => setOpen((value) => !value)} aria-expanded={open} aria-controls={id}
        className="flex w-full flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
        <span className="flex items-center gap-2 text-[13px] font-medium text-[#1F2023]"><span className="text-[10px] text-mist">{open ? "▾" : "▸"}</span>Retrieval Pipeline</span>
        <span className="flex items-center gap-1.5 font-mono text-[10px] text-mist/80">
          <span className={`inline-block h-1.5 w-1.5 rounded-full ${anyLive ? "bg-signal step-live-dot" : "bg-ok"}`} aria-hidden />
          {anyLive ? "running" : idle ? "idle" : "last question"}
        </span>
      </button>
      {open ? <div id={id} className="mt-3">{children}</div> : <div className="mt-2 flex items-center gap-1.5 pl-4" aria-label="Pipeline step status">
        {Object.entries(steps).map(([key, step]) => <span key={key} title={`${key}: ${step.status}`} className={`h-1 flex-1 rounded-full ${step.status === "active" ? "bg-signal step-live-dot" : step.status === "done" ? "bg-ok/60" : "bg-ink-600"}`} />)}
      </div>}
    </div>
  );
}

/** The architecture view while no memory is open: its tabs and an empty canvas. */
export function EmptyArchitecture({ tabs }: { tabs: string[] }) {
  return <div className="space-y-3" aria-label="No memory open">
    <div className="grid grid-cols-2 gap-1 rounded-lg sm:grid-cols-4 bg-[#F5F6F7] p-1">{tabs.map((tab, i) =>
      <span key={tab} className={`flex-1 rounded-md px-2 py-2 text-center text-[11px] ${i ? "text-[#5F7391]" : "bg-[#E9EAEC] text-[#5F646B]"}`}>{tab}</span>)}</div>
    <div className="h-[340px] rounded-lg border border-[#DADBDD] bg-[#F2F2F3]" />
  </div>;
}
