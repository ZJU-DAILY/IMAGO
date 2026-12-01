"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { memoryAsset, memoryGet, memoryPost, type ImageSearchScope, type MemorySearchResponse, type MemorySearchResult, type SearchMode } from "@/lib/memory-api";

const PAGE_SIZE = 5;
const modeLabel: Record<SearchMode, string> = { episodes: "Episode", entities: "Entity", facts: "Fact", images: "Image" };
const kindLabel: Record<MemorySearchResult["kind"], string> = { episode: "Episode", entity: "Entity", fact: "Fact", image: "Image", region: "Region" };

type SearchText = Record<SearchMode, string>;

export function MemorySearchPanel({ memoryId, onFocus, disabled = false }: {
  memoryId: string; onFocus: (result: MemorySearchResult) => void; disabled?: boolean;
}) {
  const [text, setText] = useState<SearchText>({ episodes: "", entities: "", facts: "", images: "" });
  const [active, setActive] = useState<SearchMode | null>(null);
  const [scope, setScope] = useState<ImageSearchScope>("both");
  const [image, setImage] = useState<{ file: File; url: string; name: string } | null>(null);
  const [data, setData] = useState<MemorySearchResponse | null>(null);
  const [page, setPage] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const request = useRef(0);

  useEffect(() => () => { if (image) URL.revokeObjectURL(image.url); }, [image]);

  const perform = useCallback(async (mode: SearchMode, imageFile: File | null, query: string, imageScope: ImageSearchScope) => {
    const version = ++request.current;
    setBusy(true); setError(""); setData(null); setPage(1);
    try {
      let next: MemorySearchResponse;
      if (mode === "images" && imageFile) {
        const form = new FormData();
        form.set("op", "search");
        form.set("memory_id", memoryId);
        form.set("query", query);
        form.set("scope", imageScope);
        form.append("image", imageFile, imageFile.name || "search-image.png");
        next = await memoryPost<MemorySearchResponse>(form);
      } else {
        next = await memoryGet<MemorySearchResponse>("search", {
          memory_id: memoryId, mode, q: query, ...(mode === "images" ? { scope: imageScope } : {}),
        });
      }
      if (version !== request.current) return;
      setData(next);
    } catch (e) {
      if (version === request.current) setError(e instanceof Error ? e.message : "Search failed.");
    } finally {
      if (version === request.current) setBusy(false);
    }
  }, [memoryId]);

  const runMode = useCallback((mode: SearchMode) => {
    const query = text[mode].trim();
    if (mode !== "images" && !query) return;
    if (mode === "images" && !query && !image) return;
    void perform(mode, mode === "images" ? image?.file ?? null : null, query, scope);
  }, [perform, text, image, scope]);

  function changeText(mode: SearchMode, value: string) {
    if (image) URL.revokeObjectURL(image.url);
    setImage(null);
    setText({ episodes: "", entities: "", facts: "", images: "", [mode]: value });
    setActive(value.trim() ? mode : null);
    setData(null); setError(""); setPage(1);
  }

  function keyDown(event: React.KeyboardEvent<HTMLInputElement>, mode: SearchMode) {
    if (event.key !== "Enter") return;
    event.preventDefault();
    setActive(mode);
    runMode(mode);
  }

  function attach(file: File) {
    if (!file.type.startsWith("image/")) return;
    if (file.size > 10 * 1024 * 1024) { setError("Choose an image under 10 MB."); return; }
    if (image) URL.revokeObjectURL(image.url);
    const next = { file, url: URL.createObjectURL(file), name: file.name || "pasted image" };
    setText({ episodes: "", entities: "", facts: "", images: "" });
    setImage(next); setActive("images"); setError(""); setData(null); setPage(1);
  }

  function paste(event: React.ClipboardEvent) {
    const item = Array.from(event.clipboardData.items).find((entry) => entry.kind === "file" && entry.type.startsWith("image/"));
    if (!item) return;
    const file = item.getAsFile();
    if (!file) return;
    event.preventDefault();
    attach(file);
  }

  function removeImage() {
    if (image) URL.revokeObjectURL(image.url);
    setImage(null);
    setData(null);
    setActive(text.images.trim() ? "images" : null);
  }

  function changeScope(next: ImageSearchScope) {
    setScope(next);
    setData(null); setError("");
  }

  const results = data?.results ?? [];
  const pages = Math.max(1, Math.ceil(results.length / PAGE_SIZE));
  const visible = results.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  const activeLabel = active ? (active === "images" ? "Image" : modeLabel[active]) : "";
  const total = data?.total ?? results.length;
  const canSearch = !!active && (active === "images" ? !!image || !!text.images.trim() : !!text[active].trim());

  return <aside aria-label="Memory search" className="w-full min-w-0 shrink-0 2xl:h-full 2xl:w-[clamp(18rem,28%,28rem)] 2xl:overflow-y-auto 2xl:pl-1 scroll-paper">
    <section className="overflow-hidden rounded-2xl border border-paper-line bg-paper-card">
      <header className="border-b border-paper-line px-4 py-3.5">
        <h2 className="text-[13px] font-medium tracking-[-0.01em] text-[#3F3F46]">Search memory</h2>
      </header>
      <div className="space-y-4 px-4 py-4">
        <SearchField label="Episode Search" value={text.episodes} placeholder="Describe an episode…"
          onChange={(value) => changeText("episodes", value)} onKeyDown={(event) => keyDown(event, "episodes")} />
        <SearchField label="Entity Search" value={text.entities} placeholder="Find a person, place, or thing…"
          onChange={(value) => changeText("entities", value)} onKeyDown={(event) => keyDown(event, "entities")} />
        <SearchField label="Fact Search" value={text.facts} placeholder="Search facts and details…"
          onChange={(value) => changeText("facts", value)} onKeyDown={(event) => keyDown(event, "facts")} />

        <div onPaste={paste}>
          <SearchField label="Image Search" value={text.images} placeholder="Search images with text, or paste an image…"
            onChange={(value) => changeText("images", value)} onKeyDown={(event) => keyDown(event, "images")} />
          <div className="mt-2 flex items-center gap-2">
            <div role="group" aria-label="Image search scope" className="flex min-w-0 flex-1 gap-1 rounded-lg bg-[#F4F4F5] p-1">
              {([["regions", "Regions"], ["images", "Images"], ["both", "Both"]] as const).map(([value, label]) =>
                <button key={value} type="button" aria-pressed={scope === value} onClick={() => changeScope(value)}
                  className={`flex-1 rounded-md px-1.5 py-1.5 text-[10px] transition-colors ${scope === value ? "bg-white font-medium text-[#3F3F46] shadow-sm" : "text-[#71717A] hover:bg-[#E4E4E7]"}`}>{label}</button>)}
            </div>
          </div>
          {image ? <div className="relative mt-2 overflow-hidden rounded-lg border border-[#E4E4E7] bg-[#FAFAFA]">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={image.url} alt={`Search image: ${image.name}`} className="h-24 w-full object-contain" />
            <button type="button" aria-label="Remove search image" onClick={removeImage}
              className="absolute right-1.5 top-1.5 rounded-md bg-[#18181B] px-2 py-1 text-[10px] text-white">Remove</button>
          </div> : null}
        </div>
        <button type="button" disabled={!canSearch || busy || disabled} onClick={() => { if (active) runMode(active); }}
          className="w-full rounded-lg bg-[#18181B] px-4 py-2.5 text-[12px] font-medium text-white transition-colors hover:bg-[#3F3F46] disabled:cursor-not-allowed disabled:opacity-35">
          {busy ? "Searching…" : "Search"}
        </button>
      </div>
    </section>

    <section aria-label="Search results" className="mt-4 overflow-hidden rounded-2xl border border-paper-line bg-paper-card">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-paper-line px-4 py-3">
        <div><h3 className="text-[12px] font-medium text-[#3F3F46]">Results</h3>{active && <p className="mt-0.5 text-[10px] text-[#A1A1AA]">{activeLabel} search{data?.scope ? ` · ${data.scope}` : ""}</p>}</div>
        {!!data && <span className="font-mono text-[10px] text-[#A1A1AA]">{total} match{total === 1 ? "" : "es"}</span>}
      </header>
      <div className="divide-y divide-[#F0F0F1]">
        {busy ? <ResultPlaceholder text={active === "images" ? "Searching image regions…" : `Searching ${activeLabel.toLowerCase()}s…`} />
          : error ? <p role="alert" className="px-4 py-5 text-[11px] leading-5 text-[#B91C1C]">{error}</p>
          : !active ? <ResultPlaceholder text="Search episodes, entities, facts, or images." />
          : !data ? <ResultPlaceholder text="Press Search to run this query." />
          : !visible.length ? <ResultPlaceholder text="No matches in this memory." />
          : visible.map((result) => <SearchResultRow key={`${result.kind}:${result.id}`} result={result} memoryId={memoryId} onFocus={onFocus} disabled={disabled} />)}
      </div>
      {pages > 1 && <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-paper-line px-4 py-2.5">
        <span className="font-mono text-[10px] text-[#A1A1AA]">{page} / {pages}</span>
        <div className="flex gap-1">
          <button type="button" disabled={page <= 1} onClick={() => setPage((value) => Math.max(1, value - 1))} className="rounded-md border border-[#E4E4E7] bg-white px-2 py-1 text-[10px] text-[#52525B] disabled:opacity-35">Previous</button>
          <button type="button" disabled={page >= pages} onClick={() => setPage((value) => Math.min(pages, value + 1))} className="rounded-md border border-[#E4E4E7] bg-white px-2 py-1 text-[10px] text-[#52525B] disabled:opacity-35">Next</button>
        </div>
      </footer>}
    </section>
  </aside>;
}

function SearchField({ label, value, placeholder, onChange, onKeyDown }: {
  label: string; value: string; placeholder: string;
  onChange: (value: string) => void; onKeyDown: (event: React.KeyboardEvent<HTMLInputElement>) => void;
}) {
  return <label className="block">
    <span className="mb-1.5 block text-[10px] font-medium tracking-[0.02em] text-[#71717A]">{label}</span>
    <input value={value} onChange={(event) => onChange(event.target.value)} onKeyDown={onKeyDown} placeholder={placeholder}
      className="h-9 w-full rounded-lg border border-[#E4E4E7] bg-white px-3 text-[12px] text-[#27272A] placeholder:text-[#A1A1AA] focus:outline-none focus:ring-2 focus:ring-[#A3A3A3]/60" />
  </label>;
}

function ResultPlaceholder({ text }: { text: string }) {
  return <p className="px-4 py-7 text-center text-[11px] leading-5 text-[#A1A1AA]">{text}</p>;
}

function SearchResultRow({ result, memoryId, onFocus, disabled }: {
  result: MemorySearchResult; memoryId: string; onFocus: (result: MemorySearchResult) => void; disabled: boolean;
}) {
  const asset = result.image_id ? memoryAsset(memoryId, result.image_id, result.crop_id ?? undefined) : null;
  return <button type="button" disabled={disabled} onClick={() => onFocus(result)} className="flex w-full items-center gap-3 px-4 py-3 text-left transition-colors hover:bg-[#FAFAFA] disabled:cursor-default disabled:opacity-60">
    {asset ? <span className="flex h-14 w-14 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-[#E4E4E7] bg-[#FAFAFA]">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={asset} alt={result.title} className="h-full w-full object-cover" />
    </span> : <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#F4F4F5] font-mono text-[9px] text-[#71717A]">{kindLabel[result.kind].slice(0, 2)}</span>}
    <div className="min-w-0 flex-1">
      <p className="text-[9px] font-medium tracking-[0.06em] text-[#A1A1AA]">{kindLabel[result.kind]}</p>
      <p className="mt-0.5 line-clamp-2 text-[12px] leading-5 text-[#3F3F46]">{result.title}</p>
    </div>
  </button>;
}
