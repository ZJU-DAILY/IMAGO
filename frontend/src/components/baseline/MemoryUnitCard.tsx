"use client";

import { noteDate } from "@/lib/evidence-notes";
import { turnMessages, unitLabel, type BaselineUnit } from "@/lib/baseline";
import type { PreviewImage } from "../ImageLightbox";
import { evidenceTitle } from "@/lib/baseline-evidence-display";
import { AgentAvatar, UserAvatar } from "../MessageBubble";

/** One dialogue turn as stored in a text unit. */
export function TurnText({ text, dark = false }: { text: string; dark?: boolean }) {
  return <div className="space-y-2 text-[12px] leading-[1.65]">{turnMessages(text).map((message, i) => {
    const user = message.speaker !== "Assistant";
    return <div key={i} className="flex items-start gap-2.5">
      {user ? <UserAvatar size="sm" title={message.speaker} /> : <AgentAvatar size="sm" title={message.speaker} />}
      <p className={`min-w-0 whitespace-pre-line break-words ${dark ? (user ? "text-[#34373B]" : "text-[#62676E]") : (user ? "text-[#344352]" : "text-[#747D80]")}`}>{message.text}</p>
    </div>;
  })}</div>;
}

export function MemoryUnitCard({ unit, rank, highlighted, onHover, onImage }: {
  unit: BaselineUnit; rank: number; highlighted: boolean; onHover: (id: string | null) => void; onImage: (image: PreviewImage) => void;
}) {
  const label = unitLabel(unit), visual = unit.modality === "visual";
  const title = evidenceTitle(unit.summary);
  return <article id={`ev-${label}`} data-evidence-note={label} onMouseEnter={() => onHover(label)} onMouseLeave={() => onHover(null)}
    className={`overflow-hidden rounded-xl border bg-white text-[#293444] shadow-lg ${highlighted ? "border-[#71717A] ring-2 ring-[#71717A]/30" : "border-[#E4E4E7]"}`}>
    <header className="border-b border-[#E5E7EB] px-4 pb-3 pt-4">
      <div className="mb-2 flex flex-wrap items-center gap-1.5 text-[10px]">
        <span className={`rounded px-2 py-0.5 font-mono font-semibold ${visual ? "bg-[#E4E4E7] text-[#52525B]" : "bg-[#DCE8ED] text-[#476477]"}`}>{label} · {visual ? "Image unit" : "Text unit"}</span>
        <span className="ml-auto text-[#7A817F]">#{rank}</span>
      </div>
      <h3 className="text-[13px] font-medium leading-snug text-[#263447]">{title}</h3>
      <p className="mt-2 text-[10px] text-[#747D83]">{unit.tags.date ? noteDate(unit.tags.date) : "undated"}{unit.tags.session ? ` · session ${unit.tags.session}` : ""}{unit.tags.turn ? ` · turn ${unit.tags.turn}` : ""}</p>
    </header>
    <div className="px-4 py-3">
      {visual && unit.image ? <button type="button" aria-label={`Open image ${label}`} onClick={() => onImage({ src: unit.image!, caption: title })}
        className="block w-full overflow-hidden rounded-lg border border-[#E4E4E7] bg-[#F4F4F5] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#A1A1AA]">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={unit.image} alt={title} loading="lazy" className="h-40 w-full object-contain" />
      </button> : <TurnText text={unit.text} />}
    </div>
  </article>;
}
