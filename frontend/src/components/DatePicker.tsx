"use client";

import { useState } from "react";

// A locale-independent date field. The native <input type="date"> is drawn by the browser in its own
// UI language (for example "年/月/日" placeholders and a Chinese calendar), ignoring <html lang="en">.
// This field always shows English labels and emits the same YYYY-MM-DD value.
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
  "October", "November", "December"];
const WEEKDAYS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"];

const pad = (n: number) => String(n).padStart(2, "0");
const iso = (y: number, m: number, d: number) => `${y}-${pad(m + 1)}-${pad(d)}`;

export function isIsoDate(value: string) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const parsed = new Date(value + "T00:00:00Z");
  return !Number.isNaN(parsed.getTime()) && parsed.toISOString().slice(0, 10) === value;
}

function label(value: string) {
  const d = new Date(value + "T00:00:00Z");
  return `${MONTHS[d.getUTCMonth()].slice(0, 3)} ${d.getUTCDate()}, ${d.getUTCFullYear()}`;
}

export function DatePicker({ value, onChange, disabled, initialMonth }: {
  value: string; onChange: (value: string) => void; disabled?: boolean; initialMonth?: string;
}) {
  const start = isIsoDate(value) ? value : initialMonth && isIsoDate(initialMonth) ? initialMonth
    : new Date().toISOString().slice(0, 10);
  const [open, setOpen] = useState(false);
  const [view, setView] = useState({ y: Number(start.slice(0, 4)), m: Number(start.slice(5, 7)) - 1 });
  const [typed, setTyped] = useState(value);
  const first = new Date(Date.UTC(view.y, view.m, 1));
  const lead = (first.getUTCDay() + 6) % 7;                      // weeks start on Monday
  const days = new Date(Date.UTC(view.y, view.m + 1, 0)).getUTCDate();
  const cells: (number | null)[] = [...Array(lead).fill(null), ...Array.from({ length: days }, (_, i) => i + 1)];
  const step = (delta: number) => setView(({ y, m }) => {
    const next = new Date(Date.UTC(y, m + delta, 1));
    return { y: next.getUTCFullYear(), m: next.getUTCMonth() };
  });
  const pick = (day: number) => {
    const next = iso(view.y, view.m, day);
    setTyped(next); onChange(next); setOpen(false);
  };
  return <div className="mt-1.5 w-full max-w-xs">
    <div className="flex gap-2">
      <input type="text" inputMode="numeric" placeholder="YYYY-MM-DD" value={typed} disabled={disabled} lang="en"
        aria-label="Date (YYYY-MM-DD)"
        onChange={(event) => {
          const next = event.target.value.trim();
          setTyped(next);
          onChange(next);
          if (isIsoDate(next)) setView({ y: Number(next.slice(0, 4)), m: Number(next.slice(5, 7)) - 1 });
        }}
        className="min-w-0 flex-1 rounded-lg border border-[#D4D4D8] bg-white px-3 py-2 font-mono text-[12px] text-[#3F3F46]" />
      <button type="button" disabled={disabled} onClick={() => setOpen((v) => !v)} aria-expanded={open}
        className="shrink-0 rounded-lg border border-[#D4D4D8] bg-white px-3 py-2 text-[11px] text-[#52525B] hover:bg-[#FAFAFA] disabled:opacity-50">
        Calendar
      </button>
    </div>
    {isIsoDate(value) && <p className="mt-1 text-[11px] text-[#92929C]">{label(value)}</p>}
    {open && !disabled && <div className="mt-2 rounded-xl border border-[#E4E4E7] bg-white p-3 shadow-sm" role="dialog" aria-label="Choose a date">
      <div className="mb-2 flex items-center justify-between text-[12px] text-[#3F3F46]">
        <button type="button" onClick={() => step(-1)} aria-label="Previous month" className="rounded px-2 py-1 hover:bg-[#F4F4F5]">‹</button>
        <span className="font-medium">{MONTHS[view.m]} {view.y}</span>
        <button type="button" onClick={() => step(1)} aria-label="Next month" className="rounded px-2 py-1 hover:bg-[#F4F4F5]">›</button>
      </div>
      <div className="grid grid-cols-7 gap-1 text-center text-[10px] text-[#92929C]">
        {WEEKDAYS.map((d) => <span key={d}>{d}</span>)}
      </div>
      <div className="mt-1 grid grid-cols-7 gap-1 text-center text-[12px]">
        {cells.map((day, i) => day === null ? <span key={`e${i}`} /> :
          <button type="button" key={day} onClick={() => pick(day)}
            className={`rounded-md py-1 ${iso(view.y, view.m, day) === value ? "bg-[#18181B] text-white" : "text-[#3F3F46] hover:bg-[#F4F4F5]"}`}>
            {day}
          </button>)}
      </div>
    </div>}
  </div>;
}
