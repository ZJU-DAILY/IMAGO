"use client";

import { useEffect, useId, useRef, useState } from "react";
import type { ChatModelsState } from "@/lib/models";

/** Chat-model choice: a small button with a menu, beside the chat box (opening upward) and on the import card. */
export function ModelPicker({ state, disabled = false, placement = "up" }: {
  state: ChatModelsState; disabled?: boolean;
  /** Side the menu opens on. "down" still opens upward when the window has too little room below the button. */
  placement?: "up" | "down";
}) {
  const [open, setOpen] = useState(false);
  // Decided when the menu opens: its side and the height the window leaves on that side.
  const [side, setSide] = useState({ up: placement === "up", room: 0 });
  const root = useRef<HTMLDivElement>(null);
  const id = useId();
  const { models, current, selected, loading, saving, error, refresh, select } = state;
  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent | KeyboardEvent) => {
      if (event instanceof KeyboardEvent ? event.key === "Escape" : !root.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", close); };
  }, [open]);
  useEffect(() => { if (open) void refresh(); }, [open, refresh]);
  useEffect(() => { if (disabled) setOpen(false); }, [disabled]);

  function toggle() {
    if (!open && root.current) {
      const box = root.current.getBoundingClientRect(), below = window.innerHeight - box.bottom;
      const up = placement === "up" || (below < 280 && box.top > below);
      setSide({ up, room: up ? box.top : below });
    }
    setOpen((value) => !value);
  }
  const name = current?.name ?? (loading ? "Loading models…" : selected);
  const pointsUp = open ? !side.up : placement === "up";
  return <div ref={root} className="relative min-w-0">
    <button type="button" disabled={disabled || saving} aria-haspopup="menu" aria-expanded={open} aria-controls={open ? id : undefined}
      aria-label={`Chat model: ${name}`} title={`Chat model: ${name}`} onClick={toggle}
      className="flex h-12 w-[13rem] min-w-0 max-w-full items-center gap-1.5 rounded-xl border border-paper-line bg-paper-card px-3 text-[12px] text-[#3F3F46] transition-colors hover:bg-[#F4F4F5] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal disabled:cursor-not-allowed disabled:opacity-40">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" className="h-4 w-4 shrink-0 text-[#71717A] max-[479px]:hidden" aria-hidden><rect x="5" y="5" width="14" height="14" rx="3" /><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3" /></svg>
      <span className="min-w-0 flex-1 truncate text-left">{saving ? "Switching…" : name}</span>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className={`h-3.5 w-3.5 shrink-0 text-[#A1A1AA] transition-transform ${pointsUp ? "rotate-180" : ""}`} aria-hidden><path d="m6 9 6 6 6-6" /></svg>
    </button>
    {open && <div id={id} role="menu" aria-label="Chat models"
      className={`absolute left-0 z-50 w-[min(19rem,calc(100vw-2rem))] rounded-lg border border-ink-line bg-white p-1.5 shadow-lg ${side.up ? "bottom-full mb-2" : "top-full mt-2"}`}>
      <div className="flex items-center justify-between px-2.5 pb-1 pt-1">
        <span className="font-mono text-[10px] uppercase tracking-wider text-[#A1A1AA]">Chat model</span>
        <button type="button" onClick={() => void refresh()} disabled={loading} aria-label="Refresh the model list" title="Refresh the model list"
          className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[#71717A] hover:bg-[#F4F4F5] hover:text-[#27272A] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70 disabled:opacity-50">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} aria-hidden>
            <path d="M20 11a8 8 0 0 0-14.6-4.5M4 4v4h4M4 13a8 8 0 0 0 14.6 4.5M20 20v-4h-4" />
          </svg>Refresh
        </button>
      </div>
      <div className="scroll-paper overflow-y-auto" style={{ maxHeight: `min(21.5rem, 50dvh, ${Math.max(144, side.room - 72)}px)` }}>
        {models.map((model) => {
          const usable = model.status === "ok", active = model.id === selected;
          // Below the name: the provider and model id, or why the model cannot be chosen.
          const detail = usable ? [model.provider_label, model.model !== model.name ? model.model : ""].filter(Boolean).join(" · ") : model.error;
          return <button key={model.id} type="button" role="menuitemradio" aria-checked={active} disabled={!usable} title={usable ? model.model : model.error ?? undefined}
            onClick={() => { setOpen(false); if (!active) void select(model.id); }}
            className={`flex w-full items-start gap-2.5 rounded-md px-2.5 py-2 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70 ${usable ? "hover:bg-[#F4F4F5]" : "cursor-not-allowed"} ${active ? "bg-[#F4F4F5]" : ""}`}>
            <span className="mt-0.5 w-3 shrink-0 text-[12px] text-[#3F3F46]">{active ? "✓" : ""}</span>
            <span className="min-w-0 flex-1">
              <span className={`flex items-center gap-1.5 text-[13px] ${usable ? "text-[#27272A]" : "text-[#A1A1AA]"}`}>
                <span className="truncate">{model.name}</span>
                {model.default && <span className="shrink-0 rounded bg-[#E4E4E7] px-1 py-px font-mono text-[9px] text-[#52525B]">default</span>}
              </span>
              {detail && <span className={`mt-0.5 block font-mono text-[10px] text-[#A1A1AA] ${usable ? "truncate" : ""}`}>{detail}</span>}
            </span>
          </button>;
        })}
        {!models.length && !loading && <p className="px-2.5 py-2 text-[12px] text-[#71717A]">No models are configured.</p>}
      </div>
    </div>}
    {error && !open && <p role="alert" className="absolute bottom-full left-0 mb-1 w-max max-w-[18rem] rounded bg-red-50 px-2 py-1 text-[11px] text-red-700 shadow-sm">{error}</p>}
  </div>;
}
