"use client";

import { useMemo, useState } from "react";
import { baselineAsset, baselineCapabilities, entityGraph, unitLabel, type BaselineFlow, type BaselineItem } from "@/lib/baseline";
import type { BaselineState } from "@/lib/use-baseline";
import { ImageLightbox, type PreviewImage } from "../ImageLightbox";
import { StepRow } from "../PipelinePanel";
import { PipelineSection } from "../SidebarParts";
import { KnowledgeGraph } from "./KnowledgeGraph";
import { MemoryUnitCard } from "./MemoryUnitCard";
import { evidenceTitle, visibleBaselineItems } from "@/lib/baseline-evidence-display";


/** A baseline's query path: its steps in order, side-by-side steps in boxes, then the
 *  reader and the ingestion of the exchange. */
function FlowPanel({ flow }: { flow: BaselineFlow }) {
  return <div className="relative">
    <span className="absolute left-[3.5px] top-2 bottom-2 w-px bg-ink-line" aria-hidden />
    {flow.rows.map((row, i) => Array.isArray(row)
      ? <div key={i} className="relative pb-3 pl-5">
        <span className="absolute left-[3.5px] top-0 h-full w-px bg-ink-line" aria-hidden />
        <div className="grid grid-cols-2 gap-2">{row.map((step) => <div key={step.label} className="rounded-md border border-ink-line bg-white p-2">
          <StepRow label={step.label} state={step.state} note={step.note} /></div>)}</div>
      </div>
      : <div key={i} className="pb-3"><StepRow label={row.label} state={row.state} note={row.note} /></div>)}
    <div className="space-y-3">
      <StepRow label="Question Answering" state={flow.generate} />
      <StepRow label="Memory Ingestion" state={flow.ingest} />
    </div>
  </div>;
}

/** A baseline beside the conversation, laid out like IMAGO's: the pipeline above the evidence. */
export function BaselineChatPanel({ name, baseline }: { name: string; baseline: BaselineState }) {
  return <div className="flex h-full min-h-0 min-w-0 flex-col overflow-y-auto bg-white">
    <PipelineSection steps={baseline.flow.steps} idle={!baseline.job}><FlowPanel flow={baseline.flow} /></PipelineSection>
    <div className="min-h-[min(18rem,40dvh)] flex-1 overflow-y-auto bg-white scroll-dark px-3 pb-4 pt-3 sm:px-4">
      <BaselineEvidence name={name} baseline={baseline} />
    </div>
  </div>;
}

function Empty({ children }: { children: React.ReactNode }) {
  return <p className="rounded-xl border border-ink-line bg-white p-4 text-[12px] leading-relaxed text-mist">{children}</p>;
}

function BaselineEvidence({ name, baseline }: { name: string; baseline: BaselineState }) {
  const [preview, setPreview] = useState<PreviewImage | null>(null);
  const [kind, setKind] = useState<"memories" | "graph">("memories");
  const run = baseline.evidence, memoryId = baseline.memory?.id, structure = baseline.structure, index = baseline.index;
  const stages = run?.stages ?? [], items = visibleBaselineItems(run?.items ?? []);
  const graph = useMemo(() => {
    if (!run?.graph || !structure || !index) return null;
    const relations = new Map(structure.relations.map((relation) => [relation.id, relation]));
    return { ...entityGraph(index, [...run.graph.matched, ...run.graph.related.map((node) => node.id)],
      run.graph.relations.flatMap((id) => relations.get(id) ?? [])), seeds: new Set(run.graph.matched) };
  }, [run, structure, index]);
  const image = (path?: string | null) => (path && memoryId ? baselineAsset(baseline.method, memoryId, path) : null);
  let body: React.ReactNode;
  if (!baseline.memory) body = <Empty>Open a memory under Memory Management (IMAGO).</Empty>;
  else if (!run) body = <Empty>Ask a question to see what {name} retrieves.</Empty>;
  else if (kind === "graph") body = !graph?.nodes.length ? <Empty>No knowledge-graph entity matched this question.</Empty>
    : <article id="ev-KG" onMouseEnter={() => baseline.setHovered("KG")} onMouseLeave={() => baseline.setHovered(null)}
      className={`rounded-xl ${baseline.hovered === "KG" ? "ring-2 ring-[#E8A33D]/50" : ""}`}>
      <KnowledgeGraph key={graph.nodes.map((node) => node.id).join("|")} nodes={graph.nodes} edges={graph.edges} seeds={graph.seeds}
        label="Knowledge-graph entities matched by the question and their neighbours" />
    </article>;
  else body = <>
    {items.length === 0 ? <Empty>{name} retrieved no memories for this question.</Empty>
      : items.map((item, i) => {
        const unit = index?.units.get(item.id);
        return unit ? <MemoryUnitCard key={item.id} unit={unit} rank={i + 1} highlighted={baseline.hovered === unitLabel(unit)}
          onHover={baseline.setHovered} onImage={setPreview} />
          : <Evidence key={item.id} item={item} rank={i + 1} stage={stages.find((stage) => stage.key === item.stage)?.label}
            src={image(item.image)} hovered={baseline.hovered === item.id} onHover={baseline.setHovered} onImage={setPreview} />;
      })}
  </>;
  return <div>
    {baselineCapabilities(baseline.method).structure ? <div className="flex gap-1 rounded-lg bg-white p-1">
      {(["memories", "graph"] as const).map((tab) => <button type="button" key={tab} aria-pressed={kind === tab} onClick={() => setKind(tab)}
        className={`flex-1 rounded-md px-3 py-2 text-[12px] ${kind === tab ? "bg-[#F4F4F5] text-[#1F2023]" : "text-[#60656C] hover:text-[#0D0D0D]"}`}>
        {tab === "memories" ? "Memories" : "Graph"}<span className="ml-2 text-[10px] opacity-60">{tab === "memories" ? items.length : graph?.nodes.length ?? 0}</span>
      </button>)}
    </div> : <h3 className="text-[13px] font-medium text-[#1F2023]">Retrieved memories<span className="ml-2 text-[10px] text-mist">{items.length}</span></h3>}
    <div className="mt-3 space-y-3">{body}</div>
    {preview && <ImageLightbox image={preview} onClose={() => setPreview(null)} />}
  </div>;
}

function Evidence({ item, rank, stage, src, hovered, onHover, onImage }: {
  item: BaselineItem; rank: number; stage?: string; src: string | null; hovered: boolean;
  onHover: (id: string | null) => void; onImage: (image: PreviewImage) => void;
}) {
  const title = evidenceTitle(item.title, item.kind === "raw" ? "Conversation" : "Image memory");
  return <article id={`ev-${item.id}`} data-evidence-note={item.id} onMouseEnter={() => onHover(item.id)} onMouseLeave={() => onHover(null)}
    className={`overflow-hidden rounded-xl border bg-white text-[#293444] ${hovered ? "border-[#71717A] ring-2 ring-[#71717A]/30" : "border-[#E4E4E7]"}`}>
    <header className="border-b border-[#E5E7EB] px-4 pb-2.5 pt-3">
      <div className="mb-1.5 flex flex-wrap items-center gap-1.5 text-[10px]">
        <span className="rounded bg-[#DCE8ED] px-2 py-0.5 font-mono font-semibold text-[#476477]">{item.kind}</span>
        <span className="ml-auto text-[#7A817F]">#{rank}</span>
      </div>
      <h4 className="text-[13px] font-medium leading-snug text-[#263447]">{title}</h4>
      {stage && <p className="mt-1 text-[10px] text-[#747D83]">{stage}</p>}
    </header>
    <div className="space-y-2 px-4 py-3">
      {src && <button type="button" aria-label={`Open image of ${title}`} onClick={() => onImage({ src, caption: title })}
        className="block w-full overflow-hidden rounded-lg border border-[#E4E4E7] bg-[#F4F4F5]">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={src} alt={title} loading="lazy" className="h-40 w-full object-contain" />
      </button>}
      {item.text && <p className="whitespace-pre-wrap break-words text-[12px] leading-[1.65] text-[#344352]">{item.text.length > 900 ? `${item.text.slice(0, 900)}…` : item.text}</p>}
    </div>
  </article>;
}
