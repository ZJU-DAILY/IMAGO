/** Readable layout of one ECHO community: every entity with its full name, every relation labelled.
 *  A deterministic force layout (edges as springs, nodes repel) followed by label-overlap removal. */
import type { CommunityEdge, CommunityNode } from "./evidence-notes";
import { MMKG_STYLE, UI_FONT_SCALE } from "./graph-style";

export const LABEL_FONT = MMKG_STYLE.labelSize, LABEL_LINE = 29 * UI_FONT_SCALE, EDGE_FONT = 14 * UI_FONT_SCALE, EDGE_LINE = 18 * UI_FONT_SCALE;
const CHAR = 0.56;                 // average glyph width relative to the font size
const DOT = 7, CROP_W = 30, CROP_H = 24, GAP = 4;

export type PlacedNode = CommunityNode & {
  x: number; y: number; seed: boolean; lines: string[]; crop?: { image_id: string; crop_id: string };
  box: { x: number; y: number; w: number; h: number };
};
export type PlacedEdge = { key: string; a: PlacedNode; b: PlacedNode; lines: string[]; arrow: "ab" | "ba" | null; title: string; bend: number; relation: string; kind?: string };
export type CommunityLayout = { nodes: PlacedNode[]; edges: PlacedEdge[]; width: number; height: number };

/** Greedy word wrap at an approximate pixel width; words longer than a line are split. */
export function wrap(text: string, maxWidth: number, font: number) {
  const perLine = Math.max(6, Math.floor(maxWidth / (font * CHAR)));
  const lines: string[] = [];
  let line = "";
  for (const raw of text.split(/\s+/).filter(Boolean)) {
    for (let word = raw; word; ) {
      const piece = word.length > perLine ? word.slice(0, perLine) : word;
      word = word.slice(piece.length);
      if (!line) line = piece;
      else if ((line + " " + piece).length <= perLine) line += " " + piece;
      else { lines.push(line); line = piece; }
    }
  }
  if (line) lines.push(line);
  return lines.length ? lines : [""];
}

const textWidth = (lines: string[], font: number) => Math.max(...lines.map((l) => l.length)) * font * CHAR;

export function layoutCommunity(entities: CommunityNode[], seeds: Set<string>, edges: CommunityEdge[],
  crops: Record<string, { image_id: string; crop_id: string }[]>): CommunityLayout {
  const n = entities.length;
  if (!n) return { nodes: [], edges: [], width: 400, height: 300 };
  const nodes: PlacedNode[] = entities.map((node, i) => {
    const lines = [node.name.length > 24 ? node.name.slice(0, 23) + "…" : node.name];
    const crop = crops[node.id]?.[0];
    const w = Math.max(textWidth(lines, LABEL_FONT), crop ? CROP_W : 0, DOT * 2) + 8;
    const h = (crop ? CROP_H + GAP : 0) + DOT * 2 + GAP + lines.length * LABEL_LINE + 4;
    // Seeds start near the centre, the others on rings in score order: the layout is deterministic.
    const ring = seeds.has(node.id) ? 0.2 : 1 + Math.floor(i / 8);
    const angle = (i * 2.399963) % (2 * Math.PI);
    return { ...node, seed: seeds.has(node.id), lines, crop, x: Math.cos(angle) * 120 * ring, y: Math.sin(angle) * 90 * ring, box: { x: 0, y: 0, w, h } };
  });
  const index = new Map(nodes.map((node) => [node.id, node]));
  // One line per entity pair; its label lists every distinct relation between them.
  const pairs = new Map<string, { a: PlacedNode; b: PlacedNode; relations: string[]; directions: Set<string>; texts: string[] }>();
  for (const edge of edges) {
    const s = index.get(edge.subject), o = index.get(edge.object);
    if (!s || !o) continue;
    const [a, b] = s.id < o.id ? [s, o] : [o, s];
    const key = `${a.id}|${b.id}`;
    const pair = pairs.get(key) ?? { a, b, relations: [], directions: new Set<string>(), texts: [] };
    if (edge.relation && !pair.relations.includes(edge.relation)) pair.relations.push(edge.relation);
    if (edge.directed === false) { pair.directions.add("ab"); pair.directions.add("ba"); }
    else pair.directions.add(s === a ? "ab" : "ba");
    pair.texts.push(edge.text);
    pairs.set(key, pair);
  }
  const springs = [...pairs.values()];
  for (let step = 0; step < 450; step++) {
    const cool = 1 - step / 450;
    const force = nodes.map(() => ({ x: 0, y: 0 }));
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const a = nodes[i], b = nodes[j];
      let dx = b.x - a.x, dy = b.y - a.y;
      if (!dx && !dy) { dx = 0.5 + i * 0.01; dy = 0.3; }
      const d = Math.max(20, Math.hypot(dx, dy)), push = 26000 / (d * d);
      force[i].x -= dx / d * push; force[i].y -= dy / d * push;
      force[j].x += dx / d * push; force[j].y += dy / d * push;
    }
    for (const { a, b, relations } of springs) {
      const i = nodes.indexOf(a), j = nodes.indexOf(b);
      const dx = b.x - a.x, dy = b.y - a.y, d = Math.max(1, Math.hypot(dx, dy));
      const rest = 120 + Math.min(80, relations.join(" / ").length * 2);
      const pull = (d - rest) * 0.06;
      force[i].x += dx / d * pull; force[i].y += dy / d * pull;
      force[j].x -= dx / d * pull; force[j].y -= dy / d * pull;
    }
    nodes.forEach((node, i) => {
      force[i].x -= node.x * 0.012; force[i].y -= node.y * 0.016;          // keep the community compact
      const limit = 18 * cool + 0.5;
      node.x += Math.max(-limit, Math.min(limit, force[i].x));
      node.y += Math.max(-limit, Math.min(limit, force[i].y));
    });
  }
  const place = (node: PlacedNode) => { node.box.x = node.x - node.box.w / 2; node.box.y = node.y - (node.crop ? CROP_H + GAP + DOT : DOT); };
  nodes.forEach(place);
  // Remove remaining overlaps between labelled nodes by separating along the shorter overlap axis.
  for (let round = 0; round < 300; round++) {
    let moved = false;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const a = nodes[i].box, b = nodes[j].box;
      const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) + 10;
      const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) + 8;
      if (ox <= 0 || oy <= 0) continue;
      moved = true;
      const [p, q] = [nodes[i], nodes[j]];
      if (ox < oy) { const s = (p.x <= q.x ? -1 : 1) * ox / 2; p.x += s; q.x -= s; }
      else { const s = (p.y <= q.y ? -1 : 1) * oy / 2; p.y += s; q.y -= s; }
      place(p); place(q);
    }
    if (!moved) break;
  }
  // Preserve each original relationship and its direction; parallel edges fan out like the MMKG.
  const placedEdges: PlacedEdge[] = edges.flatMap((edge, position) => {
    const a = index.get(edge.subject), b = index.get(edge.object);
    return a && b ? [{ key: `${edge.id}:${position}`, a, b, lines: wrap(edge.relation, 200, EDGE_FONT),
      arrow: edge.directed === false ? null : "ab" as const, title: edge.text || edge.relation,
      relation: edge.relation, kind: edge.kind, bend: 0 }] : [];
  });
  const parallel = new Map<string, PlacedEdge[]>();
  for (const edge of placedEdges) {
    const key = [edge.a.id, edge.b.id].sort().join("|");
    parallel.set(key, [...(parallel.get(key) ?? []), edge]);
  }
  for (const group of parallel.values()) group.forEach((edge, i) => {
    edge.bend = (i - (group.length - 1) / 2) * 34 * (edge.a.id <= edge.b.id ? 1 : -1);
  });
  // Normalise to a padded positive frame that also holds the edge labels.
  const xs: number[] = [], ys: number[] = [];
  for (const node of nodes) { xs.push(node.box.x, node.box.x + node.box.w); ys.push(node.box.y, node.box.y + node.box.h); }
  for (const edge of placedEdges) {
    const mx = (edge.a.x + edge.b.x) / 2, my = (edge.a.y + edge.b.y) / 2, half = textWidth(edge.lines, EDGE_FONT) / 2;
    xs.push(mx - half, mx + half); ys.push(my - EDGE_LINE, my + edge.lines.length * EDGE_LINE);
  }
  const pad = 24, minX = Math.min(...xs) - pad, minY = Math.min(...ys) - pad;
  for (const node of nodes) { node.x -= minX; node.y -= minY; place(node); }
  return { nodes, edges: placedEdges, width: Math.max(...xs) - minX + pad, height: Math.max(...ys) - minY + pad };
}
