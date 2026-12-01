"use client";

import { useState } from 'react';
import type { EvidenceKind } from '@/lib/mock';
import { memoryAsset } from '@/lib/memory-api';
import { buildNotes, noteDate, type CommunityNote, type EvidenceTurn, type FactualNote, type RetrievalEvidence } from '@/lib/evidence-notes';
import { evidenceDisplayText, evidenceImageCaption } from '@/lib/evidence-display';
import { CommunityGraph } from './CommunityGraph';
import { ImageLightbox, type PreviewImage } from './ImageLightbox';
import { QueryTransformation } from './QueryTransformation';
import { AgentAvatar, UserAvatar } from './MessageBubble';

type NoteEvents = { highlighted: boolean; onHover: (id: string | null) => void; onImage: (image: PreviewImage) => void };

function TurnBody({ turn, memoryId, shown, onImage }: { turn: EvidenceTurn; memoryId: string | null; shown: Set<string>; onImage: (image: PreviewImage) => void }) {
  const imageIds = turn.images.map((image) => image.id);
  const figures = turn.images.map((image) => {
    const showImage = (!!image.src || !!memoryId) && image.stored && shown.has(image.id);
    return { image, caption: evidenceImageCaption(image.caption, image.id),
      src: showImage ? image.src ?? memoryAsset(memoryId!, image.id) : '' };
  }).filter(({ src }) => !!src);
  return <>
    <div className="space-y-2 text-[12px] leading-[1.65]">{turn.messages.map((message) => {
      const user = message.role === 'user';
      const text = evidenceDisplayText(message.text, imageIds);
      if (!text) return null;
      return <div key={message.role} className="flex items-start gap-2.5">
        {user ? <UserAvatar size="sm" title={message.speaker} /> : <AgentAvatar size="sm" title={message.speaker} />}
        <p className={`min-w-0 whitespace-pre-line break-words ${user ? 'text-[#344352]' : 'text-[#747D80]'}`}>{text}</p>
      </div>;
    })}</div>
    {!!figures.length && <div className="ml-[34px] mt-3 space-y-2">{figures.map(({ image, caption, src }) => {
      return <figure key={image.id} data-evidence-image={image.id} className="space-y-1.5">
        {src && <button type="button" aria-label="Open conversation image" onClick={() => onImage({ src, caption: caption || "Conversation image" })} className="block w-full overflow-hidden rounded-lg border border-[#E4E4E7] bg-[#F4F4F5] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#A1A1AA]">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={src} alt={caption || "Conversation image"} loading="lazy" className="h-44 w-full object-contain" />
        </button>}
      </figure>;
    })}</div>}
  </>;
}

function ConversationNote({ note, evidence, memoryId, highlighted, onHover, onImage }: { note: FactualNote; evidence: RetrievalEvidence; memoryId: string | null } & NoteEvents) {
  const first = note.turns[0], last = note.turns[note.turns.length - 1];
  const shown = new Set([...evidence.factual.retrieved_images, ...evidence.factual.images.map((hit) => hit.image_id)]);
  const sources = new Set(note.turns.map((turn) => turn.id));
  const revised = evidence.factual.facts.filter((fact) => fact.revised === true && fact.turn_ids.some((id) => sources.has(id)));
  return <article id={`ev-${note.id}`} data-evidence-note={note.id} data-used-in-answer={note.used} onMouseEnter={() => onHover(note.id)} onMouseLeave={() => onHover(null)} className={`overflow-hidden rounded-xl border bg-white text-[#293444] shadow-sm ${highlighted ? 'border-[#71717A] ring-2 ring-[#71717A]/20' : 'border-[#E4E4E7]'}`}>
    <header className="border-b border-[#E5E7EB] px-4 pb-3 pt-4">
      <div className="mb-2 flex items-center justify-between gap-2 text-[10px]"><span className="rounded bg-[#DCE8ED] px-2 py-0.5 font-mono font-semibold text-[#476477]">{note.id} · Conversation</span></div>
      <p className="mt-2 text-[10px] text-[#747D83]"><time dateTime={first.date}>{noteDate(first.date)}</time>{last.date !== first.date ? ` – ${noteDate(last.date)}` : ''}</p>
    </header>
    {!!revised.length && <section aria-label="Revised fact" className="border-b border-[#E5E7EB] bg-[#F4F4F5] px-4 py-3">
      <h4 className="mb-1 text-[11px] font-semibold text-[#52525B]">Revised fact</h4>
      {revised.map((fact) => <p key={fact.id} className="text-[13px] leading-6 text-[#293444]">{evidenceDisplayText(fact.text)}</p>)}
    </section>}
    <div className="px-4 py-1">{note.turns.map((turn) => {
      const direct = !!(turn.factRanks.length || turn.imageRanks.length || turn.reasons?.some((r) => r.kind !== 'neighbor'));
      return <section key={turn.id} data-provenance-turn={turn.id} className="border-b border-[#E5E7EB] py-3 last:border-0">
        <div className="mb-2 flex flex-wrap items-center gap-1.5 text-[9px]"><span className={`mr-auto font-mono ${direct ? 'text-[#4C6576]' : 'text-[#797F78]'}`}>{turn.date.slice(0, 10)}</span>
          {turn.factRanks.map((rank) => <span key={`f${rank}`} title={evidenceDisplayText(evidence.factual.facts[rank - 1]?.text ?? '')} className="rounded bg-[#DEE9EF] px-1.5 py-0.5 text-[#49697E]">Fact #{rank}</span>)}
          {!!turn.imageRanks.length && <span className="rounded bg-[#E4E4E7] px-1.5 py-0.5 text-[#52525B]">Image match</span>}
          {!turn.factRanks.length && !turn.imageRanks.length && turn.reasons?.some((r) => r.kind === 'image_alignment' || r.kind === 'image') && <span className="rounded bg-[#E4E4E7] px-1.5 py-0.5 text-[#52525B]">Linked image</span>}
          {!direct && <span className="text-[#7E837A]">Context</span>}
        </div>
        <TurnBody turn={turn} memoryId={memoryId} shown={shown} onImage={onImage} />
      </section>;
    })}</div>
  </article>;
}

function InteractionCache({ cache, memoryId, onImage }: { cache: NonNullable<RetrievalEvidence['interaction_cache']>; memoryId: string | null; onImage: (image: PreviewImage) => void }) {
  if (!cache.turns.length) return null;
  const shown = new Set(cache.images);
  return <section aria-label="Interaction cache" data-cache-session={cache.session_id} className="overflow-hidden rounded-xl border border-[#E4E4E7] bg-[#FAFAFA]">
    <header className="border-b border-[#E4E4E7] px-4 py-3 text-[11px] font-medium text-[#52525B]">Interaction cache · Current chat</header>
    <div className="px-4">{cache.turns.map((turn) => <section key={turn.id} data-cache-turn={turn.id} className="border-b border-[#E5E7EB] py-3 last:border-0">
      <TurnBody turn={turn} memoryId={memoryId} shown={shown} onImage={onImage} />
    </section>)}</div>
  </section>;
}

function BackgroundNote({ note, evidence, memoryId, onImage }: { note: CommunityNote; evidence: RetrievalEvidence; memoryId: string | null } & NoteEvents) {
  const bg = evidence.background!;
  return <article id={`ev-${note.id}`} data-community-note={note.id} className="rounded-xl">
    <CommunityGraph key={note.entities.map((e) => e.id).join('|')} note={note} edges={bg.edges ?? []} crops={bg.crops ?? {}} memoryId={memoryId} onImage={onImage} />
  </article>;
}

function Empty({ children }: { children: React.ReactNode }) {
  return <p className="rounded-xl border border-ink-line bg-white p-4 text-[12px] leading-relaxed text-mist">{children}</p>;
}

export function EvidencePanel({ evidence, memoryId, activeKind, onSelectKind, hoveredEvidence, onHoverEvidence, answering = false }: {
  evidence: RetrievalEvidence | null; memoryId: string | null;
  activeKind: EvidenceKind; onSelectKind: (kind: EvidenceKind) => void;
  hoveredEvidence: string | null; onHoverEvidence: (id: string | null) => void;
  answering?: boolean;
}) {
  const [preview, setPreview] = useState<PreviewImage | null>(null);
  const notes = buildNotes(evidence);
  const tabs = <div className="flex gap-1 rounded-lg bg-white p-1">{(['factual', 'background'] as EvidenceKind[]).map((kind) => <button type="button" key={kind} aria-pressed={activeKind === kind} onClick={() => onSelectKind(kind)} className={`flex-1 rounded-md px-3 py-2 text-[12px] ${activeKind === kind ? 'bg-[#F4F4F5] text-[#1F2023]' : 'text-[#60656C] hover:text-[#0D0D0D]'}`}>{kind === 'factual' ? 'Factual' : 'Background'}<span className="ml-2 text-[10px] opacity-60">{kind === 'factual' ? notes.factual.length : notes.background.length}</span></button>)}</div>;
  let body: React.ReactNode;
  if (!evidence) body = <Empty>{answering ? "The evidence appears with the answer." : "Ask a question to see its evidence."}</Empty>;
  else if (activeKind === 'factual') {
    body = !notes.factual.length ? <Empty>No factual evidence for this question.</Empty>
      : notes.factual.map((note) => <ConversationNote key={note.id} note={note} evidence={evidence} memoryId={memoryId} highlighted={hoveredEvidence === note.id} onHover={onHoverEvidence} onImage={setPreview} />);
  } else {
    body = !notes.background.length ? <Empty>No background community for this question.</Empty>
      : notes.background.map((note) => <BackgroundNote key={note.id} note={note} evidence={evidence} memoryId={memoryId} highlighted={hoveredEvidence === note.id} onHover={onHoverEvidence} onImage={setPreview} />);
  }
  return <div>
    <QueryTransformation transformation={evidence?.query_transformation} />
    {tabs}
    <div className="mt-3 space-y-4">{body}
      {activeKind === 'factual' && !!evidence?.interaction_cache?.turns.length && <InteractionCache cache={evidence.interaction_cache} memoryId={memoryId} onImage={setPreview} />}
    </div>
    {preview && <ImageLightbox image={preview} onClose={() => setPreview(null)} />}
  </div>;
}
