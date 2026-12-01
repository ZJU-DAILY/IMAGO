"use client";

import { useEffect, useRef, useState } from "react";
import { jobRunning, memoryGet, memoryPost, type SavedMemory } from "@/lib/memory-api";
import { baselineGet, type BaselineMemory } from "@/lib/baseline";
import type { BaselineState } from "@/lib/use-baseline";
import { advanceImportClock, createImportTimeline, importProgress, IMPORT_STAGES, type ImportStageTiming } from "@/lib/import-progress";
import { useChatModels } from "@/lib/models";
import { ModelPicker } from "./ModelPicker";

const ARCHIVE_NAME = "Baking_Dessert_Daily_Life_Skill.zip";
type DemoMemory = { mira: SavedMemory; baselines: Record<string, BaselineMemory> };

export function ImportPage({ miraMemory, opening, onSelectMira, baselines }: {
  miraMemory: SavedMemory | null;
  opening: string | null;
  onSelectMira: (memory: SavedMemory | null) => Promise<void>;
  baselines: Record<string, BaselineState>;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const inFlight = useRef(false);
  const [elapsed, setElapsed] = useState(0);
  const timeline = useRef<ImportStageTiming[]>([]);
  const [preparationComplete, setPreparationComplete] = useState(false);
  const [error, setError] = useState("");
  // The imported memory keeps this model for its answers, insights and background updates.
  const models = useChatModels(null, miraMemory?.model ?? null);
  const run = useRef(0);
  const frame = useRef<number | null>(null);
  const cancelDelay = useRef<(() => void) | null>(null);
  useEffect(() => () => {
    ++run.current;
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    cancelDelay.current?.();
  }, []);
  const methods = Object.entries(baselines);
  const locked = busy || !!opening || jobRunning(miraMemory?.job)
    || methods.some(([, baseline]) => baseline.busy || baseline.updating || !!baseline.opening);
  const { phase, percent: progress, visualPercent, completedStages, ready, statusText } = importProgress(elapsed, timeline.current, preparationComplete);

  function choose(next: File | null) {
    if (!next || inFlight.current) return;
    setError(""); setPreparationComplete(false); setElapsed(0); setFile(next);
  }

  async function importFile() {
    if (!file || locked || inFlight.current) return;
    inFlight.current = true;
    const version = ++run.current;
    setBusy(true); setError(""); setPreparationComplete(false); setElapsed(0);
    try {
      if (version !== run.current) return;
      timeline.current = createImportTimeline();
      const duration = timeline.current[timeline.current.length - 1].end;
      // The first two stages are presentation only. The third lasts until the server has imported the history,
      // the fourth until the memory is ready for chat.
      const finished = IMPORT_STAGES.map((_, index) => index < 2);
      const started = performance.now();
      let clock = 0, last = started;
      const animation = new Promise<void>((resolve) => {
        cancelDelay.current = resolve;
        const tick = (now: number) => {
          if (version !== run.current) return;
          clock = advanceImportClock(clock, now - last, now - started, timeline.current, finished); last = now;
          setElapsed(clock);
          if (clock < duration) frame.current = requestAnimationFrame(tick);
          else { frame.current = null; resolve(); }
        };
        frame.current = requestAnimationFrame(tick);
      });
      // Start opening on the server immediately, in parallel with the presentation.
      const openMemory = async () => {
        // The model services load while the server copies the history, not after it.
        void memoryGet("service").catch(() => {});
        methods.forEach(([, baseline]) => void baselineGet(baseline.method, "service").catch(() => {}));
        const demo = await memoryPost<DemoMemory>({ op: "demo-open", archive_name: ARCHIVE_NAME, model: models.selected });
        if (version !== run.current) return;
        if (!demo.mira || !demo.baselines || methods.some(([, baseline]) => !demo.baselines[baseline.method])) {
          throw new Error("The current memory is not ready for every method. Please try again.");
        }
        finished[2] = true;
        // Start worker preparation and page-data loading together; neither waits
        // for the other or for a later animation stage.
        const waitForService = async (read: () => Promise<{ status: string; error?: string }>) => {
          const deadline = performance.now() + 150_000;
          while (version === run.current) {
            const service = await read();
            if (service.status === "ready") {
              return;
            }
            if (service.status === "failed") throw new Error("The chat service could not start. Please retry.");
            if (performance.now() >= deadline) throw new Error("The chat service is still preparing. Please retry in a moment.");
            await new Promise((resolve) => setTimeout(resolve, 1000));
          }
        };
        const results = await Promise.allSettled([
          waitForService(() => memoryGet("service", { memory_id: demo.mira.id })),
          ...methods.map(([, baseline]) => waitForService(() => baselineGet(baseline.method, "service", { memory_id: demo.baselines[baseline.method].id }))),
          onSelectMira(demo.mira),
          ...methods.map(([, baseline]) => baseline.open(demo.baselines[baseline.method])),
        ]);
        const failure = results.find((result): result is PromiseRejectedResult => result.status === "rejected");
        if (failure) throw failure.reason;
        if (version === run.current) { finished[3] = true; setPreparationComplete(true); }
      };
      await Promise.all([openMemory(), animation]);
      if (version === run.current) setElapsed(duration);
    } catch (e) {
      if (version === run.current) setError(e instanceof Error ? e.message : "The current memory could not be opened. Please try again.");
    } finally {
      if (version === run.current) {
        if (frame.current !== null) cancelAnimationFrame(frame.current);
        frame.current = null;
        cancelDelay.current?.(); cancelDelay.current = null;
        inFlight.current = false; setBusy(false); ++run.current;
      }
    }
  }

  return <div className="mx-auto w-full max-w-[760px] px-6 py-10 md:py-14">
    <h2 className="text-[28px] font-semibold tracking-[-0.035em] text-[#27272A]">Import your chat history</h2>

    <section aria-label="Import chat history" className="mt-8 rounded-2xl border border-paper-line bg-paper-card shadow-[0_3px_20px_rgba(45,35,20,0.025)]">
      <div className="border-b border-paper-line px-6 py-4">
        <h3 className="text-[14px] font-semibold text-[#27272A]">Import chat history</h3>
      </div>
      <div className="p-6">
        <label onDragOver={(e) => { e.preventDefault(); if (!locked) setDragging(true); }} onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); if (!locked) choose(e.dataTransfer.files[0] ?? null); }}
          className={`flex flex-col items-center rounded-xl border border-dashed px-5 py-9 text-center transition-colors ${locked ? "cursor-default opacity-65" : "cursor-pointer"} ${dragging ? "border-signal-deep bg-[#E4E4E7]" : "border-[#E4E4E7] bg-[#F4F4F5] hover:border-[#A1A1AA]"}`}>
          <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-paper-line bg-white text-[#71717A]">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className="h-5 w-5" aria-hidden><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5Z" /><path d="M14 3v5h5M12 11v6m-3-3 3-3 3 3" /></svg>
          </span>
          <span className="mt-4 text-[13px] font-medium text-[#3F3F46]">{file ? "File selected" : "Choose a file"}</span>
          <span className="mt-1.5 max-w-full text-[12px] text-[#71717A] [overflow-wrap:anywhere]">{file ? file.name : "Drop a file here, or browse your files"}</span>
          <input type="file" className="sr-only" aria-label="Chat history file" disabled={locked} onChange={(e) => { choose(e.target.files?.[0] ?? null); e.target.value = ""; }} />
        </label>
        {!ready && <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <ModelPicker state={models} disabled={locked} placement="down" />
          <button type="button" disabled={!file || locked || models.current?.status !== "ok"} onClick={() => void importFile()}
            className="ml-auto rounded-lg bg-[#18181B] px-4 py-2.5 text-[12px] font-medium text-white transition-colors hover:bg-[#3F3F46] disabled:opacity-35">
            {busy ? "Preparing memory…" : "Import chat history"}
          </button>
        </div>}
      </div>
      {(busy || ready) && <div className="rounded-b-[15px] border-t border-paper-line bg-[#F4F4F5] px-6 py-5" aria-label="Demo extraction progress">
        <div className="mb-3 flex items-center justify-between text-[12px]">
          <span role="status" aria-live="polite" className="font-medium text-[#3F3F46]">{statusText}</span>
          <span className="font-mono text-[10px] text-[#A1A1AA]">{progress}%</span>
        </div>
        <div role="progressbar" aria-label="Demo extraction progress" aria-busy={busy} aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress} aria-valuetext={statusText} className="h-1.5 overflow-hidden rounded-full bg-[#E4E4E7]">
          <div className="h-full w-full origin-left rounded-full bg-[#52525B] will-change-transform" style={{ transform: `scaleX(${visualPercent / 100})` }} />
        </div>
        <ol className="mt-5 grid grid-cols-2 gap-x-4 gap-y-5 sm:grid-cols-4">{IMPORT_STAGES.map((stage, index) => <li key={stage} className={`flex flex-col items-center gap-2 text-center text-[11px] ${ready || index <= phase ? "text-[#3F3F46]" : "text-[#A1A1AA]"}`}>
          <span className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] ${index < completedStages ? "bg-[#E5ECE3] text-[#586B51]" : index === phase ? "bg-[#F4F4F5] text-[#52525B]" : "border border-[#E4E4E7]"}`}>{index < completedStages ? "✓" : index + 1}</span><span className="max-w-[128px] leading-4">{stage}</span>
        </li>)}</ol>
      </div>}
    </section>

    {error && <p role="alert" className="mt-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-[13px] text-red-700">{error}</p>}

  </div>;
}
