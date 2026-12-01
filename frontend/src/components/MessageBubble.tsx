"use client";

import { Fragment, useState } from "react";
import { ChatMessage, type ChatImage } from "@/lib/mock";
import { chatTime } from "@/lib/chat-time";
import { ImageLightbox, type PreviewImage } from "./ImageLightbox";

type ImageLinks = {
  pattern: RegExp;
  byForm: Map<string, ChatImage>;
  numbers: Map<string, number>;
  matched: Set<string>;
};

function escapeRegExp(value: string) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Resolve only attached images; explicit Image #N references use attachment order. */
function imageLinks(text: string, images: ChatImage[], includeIds: boolean, streaming: boolean): ImageLinks | null {
  if (!images.length) return null;
  const tails = new Map<string, number>();
  for (const image of images) {
    const tail = image.id.includes(":") ? image.id.slice(image.id.lastIndexOf(":") + 1) : null;
    if (tail) tails.set(tail.toLowerCase(), (tails.get(tail.toLowerCase()) ?? 0) + 1);
  }
  const byForm = new Map<string, ChatImage>();
  for (const image of images) {
    if (!includeIds) continue;
    byForm.set(image.id.toLowerCase(), image);
    const tail = image.id.includes(":") ? image.id.slice(image.id.lastIndexOf(":") + 1) : null;
    if (tail && tails.get(tail.toLowerCase()) === 1) byForm.set(tail.toLowerCase(), image);
  }
  const numberedForms = images.map((image, index) => {
    byForm.set(`image#${index + 1}`, image);
    return `image\\s*#\\s*${index + 1}`;
  });
  const idForms = [...byForm.keys()].filter((key) => !/^image#\d+$/.test(key)).sort((a, b) => b.length - a.length).map(escapeRegExp);
  // While streaming, wait for a delimiter so Image #1 cannot briefly stand in for Image #12.
  const boundary = streaming ? "(?=\\W)" : "(?!\\w)";
  const pattern = new RegExp(`(?<![\\w:])(${[...idForms, ...numberedForms].join("|")})${boundary}`, "gi");
  const numbers = new Map<string, number>();
  // Keep explicitly numbered references stable even if raw IDs also occur in the answer.
  for (const match of text.matchAll(/\bimage\s*#\s*(\d+)\b/gi)) {
    if (streaming && (match.index ?? 0) + match[0].length === text.length) continue;
    const number = Number(match[1]), image = images[number - 1];
    if (image) numbers.set(image.id, number);
  }
  const matched = new Set<string>();
  let next = 1;
  const assign = (image: ChatImage) => {
    if (numbers.has(image.id)) return;
    while ([...numbers.values()].includes(next)) ++next;
    numbers.set(image.id, next++);
  };
  for (const match of text.matchAll(pattern)) {
    const image = byForm.get(referenceForm(match[1]));
    if (!image) continue;
    matched.add(image.id); assign(image);
  }
  for (const image of images) assign(image);
  return { pattern, byForm, numbers, matched };
}

function referenceForm(value: string) {
  return value.toLowerCase().replace(/^image\s*#\s*/, "image#");
}

function ImageMention({ image, number, onOpen }: { image: ChatImage; number: number; onOpen: (image: PreviewImage) => void }) {
  return <button type="button" onClick={() => onOpen({ src: image.src, caption: `Image #${number}` })}
    aria-label={`View Image #${number}`}
    className="rounded px-0.5 font-medium text-[#52525B] underline decoration-[#C4C4C8] underline-offset-2 hover:bg-[#F4F4F5] hover:text-[#27272A] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#A1A1AA]">
    Image #{number}
  </button>;
}

/** A crop-free preview beside its cited passage; the same button opens the full image. */
function InlineImagePreview({ image, number, onOpen }: { image: ChatImage; number: number; onOpen: (image: PreviewImage) => void }) {
  const [failed, setFailed] = useState(false);
  const [previewWidth, setPreviewWidth] = useState(160);
  if (failed) return null;
  return <figure data-answer-image={image.id} className="m-0 w-fit min-w-0 max-w-full">
    <button type="button" aria-label={`Enlarge Image #${number}`} onClick={() => onOpen({ src: image.src, caption: `Image #${number}` })}
      style={{ width: previewWidth + 10 }}
      className="block max-w-full overflow-hidden rounded-lg border border-[#E4E4E7] bg-white p-1 text-left transition-colors hover:border-[#A1A1AA] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#A1A1AA]">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={image.src} alt={`Image #${number}`} loading="lazy" onError={() => setFailed(true)}
        onLoad={(event) => {
          const { naturalWidth, naturalHeight } = event.currentTarget;
          if (naturalWidth && naturalHeight) setPreviewWidth(Math.min(160, naturalWidth, 148 * naturalWidth / naturalHeight));
        }}
        className="block h-auto max-h-[148px] w-full rounded-md object-contain" />
      <span className="block px-1 pb-0.5 pt-1 text-[10px] leading-4 text-[#71717A]">Image #{number}</span>
    </button>
  </figure>;
}

function renderInline(text: string, links: ImageLinks | null, onOpen: (image: PreviewImage) => void): React.ReactNode {
  if (!links) return text;
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(links.pattern)) {
    const image = links.byForm.get(referenceForm(match[1]));
    const number = image ? links.numbers.get(image.id) : undefined;
    if (!image || !number || match.index == null) continue;
    if (match.index > last) parts.push(text.slice(last, match.index));
    parts.push(<ImageMention key={`${image.id}-${match.index}`} image={image} number={number} onOpen={onOpen} />);
    last = match.index + match[0].length;
  }
  if (!parts.length) return text;
  parts.push(text.slice(last));
  return parts;
}

/** Basic Markdown of a reply: paragraphs, bullet/numbered lists, headings and **bold**. React elements only; no HTML is interpreted. */
function inline(text: string, links: ImageLinks | null, onOpen: (image: PreviewImage) => void) {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) => part.length > 4 && part.startsWith("**") && part.endsWith("**")
    ? <strong key={i} className="font-semibold">{renderInline(part.slice(2, -2), links, onOpen)}</strong>
    : <Fragment key={i}>{renderInline(part, links, onOpen)}</Fragment>);
}

function Rich({ text, links, onOpen }: { text: string; links: ImageLinks | null; onOpen: (image: PreviewImage) => void }) {
  const blocks: React.ReactNode[] = [];
  const previewed = new Set<string>();
  const previews = (passage: string) => {
    if (!links) return null;
    const images: ChatImage[] = [];
    for (const match of passage.matchAll(links.pattern)) {
      const image = links.byForm.get(referenceForm(match[1]));
      if (image && !previewed.has(image.id)) { previewed.add(image.id); images.push(image); }
    }
    return images.length > 0 ? <div className="mt-2 flex min-w-0 flex-wrap items-start gap-2.5">
      {images.map((image) => <InlineImagePreview key={`${image.id}:${image.src}`} image={image} number={links.numbers.get(image.id)!} onOpen={onOpen} />)}
    </div> : null;
  };
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((item, i) => <li key={i} className="min-w-0">
      <p>{inline(item, links, onOpen)}</p>{previews(item)}
    </li>);
    blocks.push(list.ordered ? <ol key={blocks.length} className="list-decimal space-y-2 pl-5">{items}</ol> : <ul key={blocks.length} className="list-disc space-y-2 pl-5">{items}</ul>);
    list = null;
  };
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*([-*•]|\d+[.)])\s+(.*)$/);
    if (item) {
      const ordered = /\d/.test(item[1]);
      if (list && list.ordered !== ordered) flush();
      list = list ?? { ordered, items: [] };
      list.items.push(item[2]);
      continue;
    }
    flush();
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
    const passage = heading ? heading[1] : line;
    if (passage.trim()) blocks.push(<div key={blocks.length} className="min-w-0">
      <p className={heading ? "font-semibold" : undefined}>{inline(passage, links, onOpen)}</p>{previews(passage)}
    </div>);
  }
  flush();
  return <div className="min-w-0 space-y-2">{blocks}</div>;
}

export function AgentAvatar({ size = "md", title }: { size?: "md" | "sm"; title?: string }) {
  const sm = size === "sm";
  return (
    <span
      className={`flex shrink-0 select-none items-center justify-center bg-[#18181B] text-white ${sm ? "mt-0.5 h-6 w-6 rounded-[7px] shadow-[0_1px_2px_rgba(24,24,27,0.14)]" : "h-9 w-9 rounded-[10px] shadow-[0_1px_3px_rgba(24,24,27,0.18)]"}`}
      title={title}
      aria-hidden={!title}
    >
      <svg viewBox="0 0 24 24" fill="none" className={sm ? "h-3.5 w-3.5" : "h-5 w-5"} aria-hidden>
        <circle cx="12" cy="4.2" r="1.2" fill="currentColor" />
        <path d="M12 5.4V8" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        <rect x="4" y="8" width="16" height="11.2" rx="3.6" stroke="currentColor" strokeWidth="1.9" />
        <rect x="8.4" y="11.7" width="2.1" height="3.8" rx="1.05" fill="currentColor" />
        <rect x="13.5" y="11.7" width="2.1" height="3.8" rx="1.05" fill="currentColor" />
      </svg>
    </span>
  );
}

export function UserAvatar({ size = "md", title }: { size?: "md" | "sm"; title?: string }) {
  const sm = size === "sm";
  return (
    <span
      className={`flex shrink-0 select-none items-center justify-center border border-[#E4E4E7] bg-[#F4F4F5] text-[#18181B] ${sm ? "mt-0.5 h-6 w-6 rounded-[7px]" : "h-9 w-9 rounded-[10px]"}`}
      title={title}
      aria-hidden={!title}
    >
      <svg viewBox="0 0 24 24" fill="none" className={sm ? "h-3.5 w-3.5" : "h-5 w-5"} aria-hidden>
        <circle cx="12" cy="8.2" r="3.4" stroke="currentColor" strokeWidth="1.9" />
        <path d="M5.4 19.4c0-3.1 2.95-5.1 6.6-5.1s6.6 2 6.6 5.1" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
      </svg>
    </span>
  );
}

/** Attachments without an explicit textual citation remain available below the answer. */
function AnswerImages({ images, links, onOpen }: { images: ChatImage[]; links: ImageLinks; onOpen: (image: PreviewImage) => void }) {
  if (!images.length) return null;
  return <div className="mt-3 flex min-w-0 flex-wrap items-start gap-2.5">{images.map((image) =>
    <InlineImagePreview key={`${image.id}:${image.src}`} image={image} number={links.numbers.get(image.id)!} onOpen={onOpen} />
  )}</div>;
}

function EvidenceChips({
  ids,
  onHover, onInspect,
}: {
  onInspect?: (id: string) => void;
  ids: string[];
  onHover: (id: string | null) => void;
}) {
  return (
    <span className="mt-2 inline-flex flex-wrap gap-1.5">
      {ids.map((id) => (
        <button
          key={id}
          type="button"
          className="rounded-full border border-signal-deep/50 bg-signal/10 px-2 py-0.5 font-mono text-[10px] text-signal-deep transition-colors hover:bg-signal/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70"
          onMouseEnter={() => onHover(id)}
          onMouseLeave={() => onHover(null)}
          onFocus={() => onHover(id)}
          onBlur={() => onHover(null)}
          onClick={() => {
            onInspect?.(id);
            onHover(id);
            requestAnimationFrame(() => requestAnimationFrame(() => {
              const card = Array.from(document.querySelectorAll(`#${CSS.escape(`ev-${id}`)}`)).find((element) => element.getClientRects().length > 0);
              card?.scrollIntoView({ block: "nearest", behavior: "smooth" });
            }));
          }}
          title="Inspect evidence"
        >
          {id}
        </button>
      ))}
    </span>
  );
}

export function MessageBubble({
  message,
  streamedText, streamActive = true,
  onHoverEvidence, onInspectEvidence,
  agentName = "Assistant", inlineImageIds = false,
}: {
  message: ChatMessage;
  streamedText?: string;
  streamActive?: boolean;
  onHoverEvidence: (id: string | null) => void;
  onInspectEvidence?: (id: string) => void;
  agentName?: string;
  /** Resolve raw memory IDs as well as numbered image references (IMAGO). */
  inlineImageIds?: boolean;
}) {
  const [preview, setPreview] = useState<PreviewImage | null>(null);
  const time = chatTime(message.time);
  if (message.role === "user") {
    return (
      <div className="msg-enter flex flex-col items-end">
        <div className="flex w-full min-w-0 items-end justify-end gap-3">
          <div className="min-w-0 max-w-[calc(100%_-_48px)] sm:max-w-[86%] xl:max-w-[80%]">
            <div className="[overflow-wrap:anywhere] rounded-2xl rounded-br-md bg-white px-4 py-2.5 text-[14px] leading-relaxed text-[#1F2023] shadow-sm">
              {!!message.images?.length && <div className={`grid justify-items-start gap-2 ${message.images.length > 1 ? "grid-cols-2" : "grid-cols-1"} ${message.text ? "mb-3" : ""}`}>
                {message.images.map((image) => <button key={image.id} type="button" aria-label={`View uploaded image ${image.name}`} onClick={() => setPreview({ src: image.src, caption: image.name })} className="block w-fit max-w-full overflow-hidden rounded-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={image.src} alt={image.name} className="block h-auto max-h-64 w-auto max-w-full object-contain" />
                </button>)}
              </div>}
              {message.text}
            </div>
          </div>
          <UserAvatar />
        </div>
        {time && <div className="mt-1 pr-12 font-mono text-[10px] text-[#71717A]">{time}</div>}
        {preview && <ImageLightbox image={preview} onClose={() => setPreview(null)} />}
      </div>
    );
  }

  const text = message.streaming ? streamedText ?? "" : message.text;
  const links = imageLinks(text, message.images ?? [], inlineImageIds, !!message.streaming);
  const unmatched = links ? (message.images ?? []).filter((image) => !links.matched.has(image.id)) : [];
  return (
    <div className="msg-enter flex flex-col items-start">
      <div className="flex w-full min-w-0 items-start gap-3">
        <AgentAvatar />
        <div className="min-w-0 max-w-[calc(100%_-_48px)] sm:max-w-[86%] xl:max-w-[80%]">
          <div className="[overflow-wrap:anywhere] rounded-2xl rounded-bl-md border border-paper-line bg-paper-card px-4 py-2.5 text-[14px] leading-relaxed text-[#23262E] shadow-[0_1px_2px_rgba(20,24,38,0.06)]">
            <Rich text={text} links={links} onOpen={setPreview} />
            {message.streaming && streamActive && <span className="stream-caret" aria-hidden />}
            {!message.streaming && links && unmatched.length > 0 && <AnswerImages images={unmatched} links={links} onOpen={setPreview} />}
            {!message.streaming && message.detail && <p className="mt-2 whitespace-pre-line border-t border-paper-line pt-2 text-[12px] leading-relaxed text-[#6B6F7A]">{message.detail}</p>}
            {!message.streaming && message.evidenceIds && message.evidenceIds.length > 0 && (
              <EvidenceChips ids={message.evidenceIds} onHover={onHoverEvidence} onInspect={onInspectEvidence} />
            )}
          </div>
        </div>
      </div>
      <div className="mt-1 pl-12 font-mono text-[10px] text-[#71717A]">{agentName}{time ? ` · ${time}` : ""}</div>
      {preview && <ImageLightbox image={preview} onClose={() => setPreview(null)} />}
    </div>
  );
}
