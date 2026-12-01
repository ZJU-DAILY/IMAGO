"use client";

import { useEffect, useId, useRef, useState } from "react";
import { ChatMessage, type ChatImage } from "@/lib/mock";
import { AgentAvatar, MessageBubble } from "./MessageBubble";

export function ChatArea({
  messages,
  streamedText, streamedImages, streamActive,
  busy,
  onHoverEvidence, onInspectEvidence,
  onSend,
  onClear,
  onToggleSidebar,
  memoryName, statusText, error, updating,
  agentName = "Assistant", allowImages = true, inlineImageIds = false, headerNote, context, suggestion, draftRequest,
  clearLabel = "Clear", modelPicker,
}: {
  /** Chat-model menu shown left of the message box */
  modelPicker?: React.ReactNode;
  context?: React.ReactNode;
  suggestion?: string;
  draftRequest?: { id: number; text: string } | null;
  updating?: boolean;
  agentName?: string;
  allowImages?: boolean;
  /** IMAGO replies turn remembered image IDs into inline Image #N links */
  inlineImageIds?: boolean;
  headerNote?: string;
  messages: ChatMessage[];
  streamedText: string;
  streamedImages?: ChatImage[];
  streamActive?: boolean;
  busy: boolean;
  onHoverEvidence: (id: string | null, message?: ChatMessage) => void;
  onInspectEvidence?: (message: ChatMessage, id: string) => void;
  onSend: (text: string, images: ChatImage[]) => void;
  onClear: () => void;
  /** Label for the clear button (IMAGO uses New chat) */
  clearLabel?: string;
  onToggleSidebar: () => void;
  memoryName?: string;
  statusText?: string;
  error?: string;
}) {
  const [draft, setDraft] = useState("");
  const inputId = useId();
  const composer = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (!draftRequest) return;
    setDraft(draftRequest.text);
    composer.current?.focus();
  }, [draftRequest]);
  const [images, setImages] = useState<ChatImage[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const pendingUrls = useRef(new Set<string>());
  const mounted = useRef(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);
  // Workers may report initialization phases, including jobs from older versions.
  // Keep those internal steps out of every method's conversation UI.
  const replyStatus = /^\s*(?:opening|loading)\s+(?:the\s+)?memory\b/i.test(statusText ?? "") ? "Thinking…" : statusText;
  const suggestionText = suggestion?.trim() ?? "";
  const ghostSuggestion = !busy && !draft && suggestionText ? suggestionText : "";
  function completeSuggestion(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key !== "Tab" || busy || !suggestionText) return;
    if (draft && !suggestionText.toLowerCase().startsWith(draft.toLowerCase())) return;
    e.preventDefault();
    setDraft(suggestionText);
  }
  useEffect(() => { mounted.current = true; const urls = pendingUrls.current; return () => { mounted.current = false; urls.forEach((url) => URL.revokeObjectURL(url)); urls.clear(); }; }, []);

  async function addImages(files: File[]) {
    if (!files.length || busy || uploading) return;
    setUploading(true); setUploadError("");
    const accepted: ChatImage[] = [], errors: string[] = [];
    const remaining = 8 - images.length;
    for (const file of files.slice(0, remaining)) {
      if (!mounted.current) break;
      if (!["image/jpeg", "image/png", "image/webp", "image/gif", "image/avif"].includes(file.type)) { errors.push(`${file.name}: choose a JPG, PNG, WebP, GIF or AVIF image.`); continue; }
      if (file.size > 10 * 1024 * 1024) { errors.push(`${file.name}: the image must be under 10 MB.`); continue; }
      const src = URL.createObjectURL(file);
      pendingUrls.current.add(src);
      try {
        const image = new Image(); image.src = src; await image.decode();
        if (pendingUrls.current.has(src)) accepted.push({ id: src, name: file.name, src, file });
      } catch { URL.revokeObjectURL(src); pendingUrls.current.delete(src); errors.push(`${file.name}: this image could not be opened.`); }
    }
    if (!mounted.current) return;
    if (files.length > remaining) errors.push("You can attach up to 8 images per message.");
    setImages((old) => [...old, ...accepted]); setUploadError(errors.join(" ")); setUploading(false);
    if (fileInput.current) fileInput.current.value = "";
  }

  /** Images pasted into the message box are attached like uploaded ones; pasted text is left alone. */
  function paste(e: React.ClipboardEvent<HTMLInputElement>) {
    if (!allowImages) return;
    const pasted = Array.from(e.clipboardData.items)
      .filter((item) => item.kind === "file" && item.type.startsWith("image/"))
      .flatMap((item) => item.getAsFile() ?? []);
    if (!pasted.length) return;
    e.preventDefault();
    // Screenshots arrive unnamed or as "image.png"; name them with their real extension.
    void addImages(pasted.map((file, i) => /\.[a-z0-9]+$/i.test(file.name) && file.name !== "image.png" ? file
      : new File([file], `pasted-${i + 1}.${file.type === "image/jpeg" ? "jpg" : file.type.slice("image/".length)}`, { type: file.type })));
  }

  function removeImage(image: ChatImage) {
    URL.revokeObjectURL(image.src); pendingUrls.current.delete(image.src);
    setImages((old) => old.filter((item) => item.id !== image.id));
  }

  useEffect(() => {
    const el = scrollRef.current;
    followLatest.current = true;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, streamedText]);

  useEffect(() => {
    const content = contentRef.current;
    if (!content) return;
    // Recap updates and late-loading images can change the end of the conversation.
    // Follow them while at the bottom, without pulling someone away from older text.
    const observer = new ResizeObserver(() => {
      const el = scrollRef.current;
      if (el && followLatest.current) el.scrollTop = el.scrollHeight;
    });
    observer.observe(content);
    return () => observer.disconnect();
  }, []);

  function submit(e: React.FormEvent) {
    e.preventDefault();
    const text = draft.trim();
    if ((!text && !images.length) || busy || uploading) return;
    setDraft("");
    images.forEach((image) => pendingUrls.current.delete(image.src));
    setImages([]); setUploadError("");
    onSend(text, images);
  }

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-1 flex-col bg-paper">
      {/* Top bar */}
      <header className="flex min-w-0 flex-wrap items-center gap-2 border-b border-paper-line bg-paper-card/80 px-3 py-3 sm:gap-3 sm:px-5 backdrop-blur">
        <button
          type="button"
          onClick={onToggleSidebar}
          className="rounded-md border border-paper-line px-2 py-1 text-[12px] text-[#5A5F6E] transition-colors hover:bg-[#F4F4F5] shrink-0 xl:hidden focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70"
          aria-label="Open memory panels"
        >
          Panels
        </button>
        <div className="flex min-w-0 items-center gap-3">
          <AgentAvatar />
          <div className="min-w-0 break-words leading-tight">
            <div className="text-[14px] font-medium text-[#3F3F46]">{agentName}</div>
          </div>
        </div>
        {headerNote && !updating && <span className="ml-auto max-w-full break-words rounded-full bg-[#F4F4F5] px-2.5 py-0.5 font-mono text-[10px] text-[#71717A]">{headerNote}</span>}
        {updating && <span role="status" className="ml-auto flex max-w-full flex-wrap items-center gap-1.5 rounded-full bg-[#F4F4F5] px-2.5 py-0.5 font-mono text-[10px] text-[#71717A]"><span className="h-1.5 w-1.5 rounded-full bg-signal step-live-dot" aria-hidden />updating memory</span>}
      </header>

      {/* Message stream */}
      <div ref={scrollRef} onScroll={() => {
        const el = scrollRef.current;
        if (el) followLatest.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
      }} className="min-h-0 flex-1 overflow-y-auto scroll-paper px-3 py-5 sm:px-5 lg:px-6">
        <div ref={contentRef} className="space-y-4">
        {messages.length === 0 ? (
          <div className="flex min-h-[180px] flex-col items-center justify-center gap-3 px-4 py-8 text-center">
            <span className="text-[20px] font-medium tracking-tight text-[#3F3F46]">{memoryName ? "Where shall we pick up?" : "Your next conversation starts here."}</span>
            {!memoryName && <span className="text-[12px] text-[#71717A]">Open a memory to get started.</span>}
          </div>
        ) : (
          <>
            {messages.map((m) => (
              <MessageBubble
                key={m.id}
                message={m}
                streamedText={streamedText}
                onHoverEvidence={(id) => onHoverEvidence(id, m)}
                onInspectEvidence={onInspectEvidence ? (id) => onInspectEvidence(m, id) : undefined}
                agentName={agentName}
                inlineImageIds={inlineImageIds}
              />
            ))}
            {streamedText ? (
              <MessageBubble
                key="streaming"
                streamActive={streamActive}
                message={{ id: "streaming", role: "agent", text: "", time: new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }), streaming: true, images: streamedImages }}
                streamedText={streamedText}
                onHoverEvidence={() => {}}
                agentName={agentName}
                inlineImageIds={inlineImageIds}
              />
            ) : busy && messages[messages.length - 1]?.role === "user" && (
              <div className="flex items-start gap-3">
                <AgentAvatar />
                <div className="rounded-2xl rounded-bl-md border border-paper-line bg-paper-card px-4 py-2.5 font-mono text-[12px] text-[#71717A]">
                  {replyStatus || "retrieving memories…"}
                </div>
              </div>
            )}
          </>
        )}
        {context}
        </div>
      </div>

      {/* Composer */}
      <div className="border-t border-paper-line bg-paper-card/80 px-3 py-3 [container-type:inline-size] sm:px-5 sm:py-4 lg:px-6">
        {error && <p role="alert" className="mb-3 rounded-lg border border-red-300 bg-red-50 px-3 py-2 text-[12px] text-red-800">{error}</p>}
        {uploadError && <p role="alert" className="mb-3 text-[12px] text-red-800">{uploadError}</p>}
        {!!images.length && <div aria-label="Attached images" className="mb-3 flex flex-wrap gap-3">{images.map((image) => <div key={image.id} className="relative w-24 rounded-lg border border-paper-line bg-white p-1.5">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={image.src} alt={`Attached: ${image.name}`} className="h-16 w-full rounded object-contain" />
          <span className="mt-1 block truncate text-[9px] text-[#71717A]" title={image.name}>{image.name}</span>
          <button type="button" disabled={busy || uploading} aria-label={`Remove image ${image.name}`} onClick={() => removeImage(image)} className="absolute -right-2 -top-2 flex h-5 w-5 items-center justify-center rounded-full bg-[#0D0D0D] text-[12px] text-white">×</button>
        </div>)}</div>}
        {/* With a model picker the controls fit one row only in a roomy composer; otherwise the message box and
            Send sit above the image button, the picker and the clear button. */}
        <form onSubmit={submit} className={`grid items-end gap-2 ${modelPicker ? "grid-cols-[auto_minmax(0,1fr)_auto] roomy:flex" : "grid-cols-[auto_1fr_auto] sm:flex sm:flex-wrap"}`}>
          <input ref={fileInput} type="file" accept="image/jpeg,image/png,image/webp,image/gif,image/avif" multiple aria-label="Choose images" disabled={busy || uploading} onChange={(e) => void addImages(Array.from(e.target.files ?? []))} className="hidden" />
          {allowImages && <button type="button" aria-label="Upload images" title="Upload images" disabled={busy || uploading || images.length >= 8} onClick={() => fileInput.current?.click()} className={`${modelPicker ? "order-3 roomy:order-none" : "order-2 sm:order-none"} flex min-h-12 shrink-0 items-center justify-center gap-2 rounded-xl border border-paper-line px-3 py-2 text-[12px] text-[#5A5F6E] hover:bg-[#F4F4F5] focus-visible:ring-2 focus-visible:ring-signal disabled:opacity-40`}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" className="h-5 w-5" aria-hidden><rect x="3" y="3" width="18" height="18" rx="3" /><circle cx="8" cy="8" r="1.5" /><path d="m3 17 5-5 4 4 4-6 5 7" /></svg><span className={modelPicker ? "max-[479px]:sr-only" : ""}>{uploading ? "Adding…" : "Image"}</span>
          </button>}
          {modelPicker && <div className={`order-4 min-w-0 roomy:order-none roomy:shrink-0 ${allowImages ? "" : "col-span-2"}`}>{modelPicker}</div>}
          <label htmlFor={inputId} className="sr-only">
            Message
          </label>
          <div className={`relative order-first ${modelPicker ? "col-span-2 roomy:order-none" : "col-span-3 sm:order-none sm:basis-[260px]"} flex h-12 min-w-0 flex-1 items-center rounded-xl border border-paper-line bg-paper-card focus-within:ring-2 focus-within:ring-signal/60`}>
            {ghostSuggestion && <span aria-hidden className="pointer-events-none absolute inset-y-0 left-4 right-16 z-0 flex items-center truncate text-[14px] text-[#A1A1AA]">{ghostSuggestion}</span>}
            {ghostSuggestion && <span aria-hidden className="pointer-events-none absolute right-3 top-1/2 z-20 -translate-y-1/2 rounded border border-[#E4E4E7] bg-white px-1.5 py-0.5 font-mono text-[9px] text-[#A1A1AA]">Tab</span>}
            <input
              id={inputId}
              ref={composer}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onPaste={paste}
              onKeyDown={completeSuggestion}
              disabled={busy}
              placeholder={busy ? statusText || `${agentName} is thinking…` : memoryName ? (ghostSuggestion ? "" : "Ask about this memory…") : "Open a memory under Import first"}
              className="relative z-10 h-full w-full rounded-xl bg-transparent px-4 pr-16 text-[14px] text-[#23262E] placeholder:text-[#71717A] focus:outline-none disabled:opacity-60"
              autoComplete="off"
            />
          </div>
          <button
            type="button"
            onClick={() => { images.forEach(removeImage); setDraft(""); setUploadError(""); onClear(); }}
            disabled={busy || uploading || (!messages.length && !images.length && !draft)}
            className={`${modelPicker ? "order-5 roomy:order-none roomy:shrink-0" : "order-3 sm:order-none sm:shrink-0"} min-h-12 min-w-0 rounded-xl border border-paper-line bg-[#FFFFFF] px-3 py-1.5 sm:px-4 text-[14px] text-[#5A5F6E] transition-colors hover:bg-[#F4F4F5] hover:text-[#23262E] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal disabled:cursor-not-allowed disabled:opacity-40`}
          >
            {clearLabel}
          </button>
          <button
            type="submit"
            disabled={busy || uploading || (!draft.trim() && !images.length)}
            className={`${modelPicker ? "order-2 roomy:order-none roomy:shrink-0" : "order-4 sm:order-none sm:shrink-0"} min-h-12 rounded-xl bg-[#0D0D0D] px-4 py-2 sm:px-5 text-[14px] font-medium text-white transition-colors hover:bg-[#2F2F2F] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-40`}
          >
            Send
          </button>
        </form>
      </div>
    </div>
  );
}
