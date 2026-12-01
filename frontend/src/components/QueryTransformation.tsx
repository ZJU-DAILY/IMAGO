"use client";

import type { QueryTransformationData } from "@/lib/evidence-notes";

const sectionClass = "rounded-lg border border-[#E5E5E5] bg-[#F5F5F5] p-3";
const headingClass = "mb-2.5 flex items-center gap-2 text-[11px] font-semibold text-[#525252]";
const cardClass = "flex items-start gap-2.5 rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] px-3 py-2.5 shadow-[0_1px_2px_rgba(0,0,0,0.025)]";
const badgeClass = "mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-[#D4D4D4] bg-[#EDEDED] text-[#525252]";

/** Planner query descriptions, separate from the memories returned by retrieval. */
export function QueryTransformation({ transformation }: { transformation?: QueryTransformationData | null }) {
  const episodes = transformation?.episodes.filter((episode) => episode.text.trim()) ?? [];
  const backgroundQuery = transformation?.background_query?.trim();
  if (!episodes.length && !backgroundQuery) return null;

  return <details open className="group mb-3 overflow-hidden rounded-xl border border-[#D4D4D4] bg-[#FAFAFA] shadow-[0_2px_8px_rgba(0,0,0,0.04)]">
    <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-[12px] font-semibold text-[#404040] outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#A3A3A3] [&::-webkit-details-marker]:hidden">
      <span className="flex min-w-0 items-center gap-2.5">
        <span aria-hidden className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-[#D4D4D4] bg-white text-[#737373]">
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.3" className="h-3.5 w-3.5"><path d="M5 5v10m0-10h10M5 10h10M5 15h10" /><circle cx="5" cy="5" r="1.5" fill="white" /><circle cx="5" cy="10" r="1.5" fill="white" /><circle cx="5" cy="15" r="1.5" fill="white" /></svg>
        </span>
        Query transformation
      </span>
      <svg aria-hidden viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" className="h-3.5 w-3.5 shrink-0 text-[#737373] transition-transform group-open:rotate-180"><path d="m4 6 4 4 4-4" /></svg>
    </summary>
    <div className="space-y-3 border-t border-[#E5E5E5] p-3">
      {!!episodes.length && <section aria-label="Query episodes" className={sectionClass}>
        <h3 className={headingClass}>
          <span aria-hidden className="h-3 w-0.5 rounded-full bg-[#A3A3A3]" />Query episodes
        </h3>
        <ol className="space-y-2">
          {episodes.map((episode, index) => <li key={episode.id} className={cardClass}>
            <span aria-label={`Episode ${index + 1}`} className={`${badgeClass} font-mono text-[10px] font-medium tabular-nums`}>{index + 1}</span>
            <div className="min-w-0 flex-1">
              <p className="whitespace-pre-line [overflow-wrap:anywhere] text-[12px] leading-[1.65] text-[#404040]">{episode.text}</p>
              {!!episode.entities.length && <p className="mt-1.5 border-t border-[#E5E5E5] pt-1.5 text-[10px] leading-4 text-[#737373] [overflow-wrap:anywhere]">{episode.entities.join(" · ")}</p>}
            </div>
          </li>)}
        </ol>
      </section>}
      {backgroundQuery && <section aria-label="Background query" className={sectionClass}>
        <h3 className={headingClass}>
          <span aria-hidden className="h-3 w-0.5 rounded-full bg-[#A3A3A3]" />Background query
        </h3>
        <div className={cardClass}>
          <span aria-hidden className={badgeClass}>
            <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.2" className="h-3 w-3"><path d="m4 4 8 1-4 7-4-8Z" /><circle cx="4" cy="4" r="2" fill="#EDEDED" /><circle cx="12" cy="5" r="2" fill="#EDEDED" /><circle cx="8" cy="12" r="2" fill="#EDEDED" /></svg>
          </span>
          <p className="min-w-0 flex-1 whitespace-pre-line [overflow-wrap:anywhere] text-[12px] leading-[1.65] text-[#404040]">{backgroundQuery}</p>
        </div>
      </section>}
    </div>
  </details>;
}
