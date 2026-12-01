"use client";

import { useId, useMemo, useRef, useState } from "react";
import { EDGE_FONT, EDGE_LINE, LABEL_FONT, LABEL_LINE, layoutCommunity, type PlacedNode } from "@/lib/community-layout";
import type { CommunityEdge } from "@/lib/evidence-notes";
import { GraphViewport } from "../GraphViewport";

type Point = { x: number; y: number };
export type GraphNode = { id: string; name: string; score: number };
export type GraphEdge = { id: string; subject: string; object: string; relation: string };

/** Knowledge-graph entities with their relations, every name and relation label in full. Nodes can be dragged;
 *  a click without dragging selects a node. One line per entity pair, labelled with up to three predicates. */
export function KnowledgeGraph({ nodes, edges, seeds, onSelect, label, viewHeight }: {
  nodes: GraphNode[]; edges: GraphEdge[]; seeds: Set<string>; onSelect?: (id: string) => void; label: string; viewHeight?: number;
}) {
  const markerId = useId().replace(/:/g, "");
  const layout = useMemo(() => {
    const names = new Map(nodes.map((node) => [node.id, node.name]));
    const shown: CommunityEdge[] = [], perPair = new Map<string, Set<string>>();
    for (const edge of edges) {
      if (!names.has(edge.subject) || !names.has(edge.object) || edge.subject === edge.object) continue;
      const key = [edge.subject, edge.object].sort().join("|");
      const predicates = perPair.get(key) ?? new Set<string>();
      perPair.set(key, predicates);
      if (predicates.has(edge.relation) || predicates.size >= 3) continue;
      predicates.add(edge.relation);
      shown.push({ id: edge.id, subject: edge.subject, object: edge.object, relation: edge.relation,
        text: `${names.get(edge.subject)} ${edge.relation} ${names.get(edge.object)}`, observed: "", valid_time: null });
    }
    return layoutCommunity(nodes.map((node) => ({ kind: "entity" as const, ...node })), seeds, shown, {});
  }, [nodes, edges, seeds]);
  const svg = useRef<SVGSVGElement>(null);
  const [moved, setMoved] = useState<Record<string, Point>>({});
  const drag = useRef<{ id: string; pointer: number; offset: Point; start: Point; travelled: boolean } | null>(null);
  const at = (node: PlacedNode): Point => moved[node.id] ?? node;
  const toSvg = (event: React.PointerEvent): Point | null => {
    const matrix = svg.current?.getScreenCTM();
    if (!matrix) return null;
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    return { x: p.x, y: p.y };
  };
  function grab(event: React.PointerEvent<SVGGElement>, node: PlacedNode) {
    const p = toSvg(event);
    if (event.button !== 0 || !p) return;
    event.stopPropagation();                         // the canvas pans only from empty space
    event.currentTarget.setPointerCapture(event.pointerId);
    const pos = at(node);
    drag.current = { id: node.id, pointer: event.pointerId, offset: { x: pos.x - p.x, y: pos.y - p.y }, start: { x: event.clientX, y: event.clientY }, travelled: false };
  }
  function follow(event: React.PointerEvent<SVGGElement>) {
    const d = drag.current, p = toSvg(event);
    if (!d || d.pointer !== event.pointerId || !p) return;
    if (Math.hypot(event.clientX - d.start.x, event.clientY - d.start.y) > 3) d.travelled = true;
    if (d.travelled) setMoved((old) => ({ ...old, [d.id]: { x: p.x + d.offset.x, y: p.y + d.offset.y } }));
  }
  function release(event: React.PointerEvent<SVGGElement>) {
    const d = drag.current;
    if (!d || d.pointer !== event.pointerId) return;
    drag.current = null;
    if (!d.travelled) onSelect?.(d.id);
  }
  return <GraphViewport width={layout.width} height={layout.height} fit resetKey={nodes.map((n) => n.id).join("|")} viewHeight={viewHeight ?? Math.min(460, Math.max(260, layout.height + 40))}>
    <svg ref={svg} width={layout.width} height={layout.height} overflow="visible" role="img" aria-label={label}>
      <defs><marker id={markerId} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10" fill="none" stroke="#9AA4AD" strokeWidth="1.6" /></marker></defs>
      {layout.edges.map((edge) => {
        const a = at(edge.a), b = at(edge.b);
        const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, gap = 8;
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        return <g key={edge.key}><title>{edge.title}</title>
          <line x1={a.x + dx / d * gap} y1={a.y + dy / d * gap} x2={b.x - dx / d * gap} y2={b.y - dy / d * gap} stroke="#9AA4AD" strokeWidth="1.2"
            markerEnd={edge.arrow === "ab" ? `url(#${markerId})` : undefined} markerStart={edge.arrow === "ba" ? `url(#${markerId})` : undefined} />
          <text x={mx} y={my - (edge.lines.length - 1) * EDGE_LINE / 2} textAnchor="middle" dominantBaseline="middle" fontSize={EDGE_FONT} fill="#4B5560" stroke="#FFFFFF" strokeWidth="4" strokeLinejoin="round" paintOrder="stroke">
            {edge.lines.map((line, i) => <tspan key={i} x={mx} dy={i ? EDGE_LINE : 0}>{line}</tspan>)}
          </text></g>;
      })}
      {layout.nodes.map((node) => {
        const { x, y } = at(node);
        return <g key={node.id} className="cursor-grab active:cursor-grabbing" onPointerDown={(event) => grab(event, node)} onPointerMove={follow} onPointerUp={release} onPointerCancel={() => { drag.current = null; }}>
          <title>{`${node.name} · ${node.score} relations${node.seed ? " · matched" : ""}`}</title>
          <circle cx={x} cy={y} r={node.seed ? 5 : 4} fill={node.seed ? "#E8A33D" : "#3E9C86"} />
          <circle cx={x} cy={y} r="11" fill="transparent" />
          <text x={x} y={y + 10} textAnchor="middle" dominantBaseline="hanging" fontSize={LABEL_FONT} fontWeight={node.seed ? 600 : 400} fill={node.seed ? "#9A5B0A" : "#1F2328"}>
            {node.lines.map((line, i) => <tspan key={i} x={x} dy={i ? LABEL_LINE : 0}>{line}</tspan>)}
          </text></g>;
      })}
    </svg>
  </GraphViewport>;
}
