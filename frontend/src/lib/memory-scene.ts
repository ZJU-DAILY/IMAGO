import type { ArchitectureView } from "./architecture";
import type { EpisodeRecord, FactRecord, MemorySnapshot, RecordSelection } from "./memory-api";
import { hyperedgeHull } from "./hull";
import { forceLayout, seedPosition, type ForceLink } from "./force-layout";
import type { CommunityNode, CommunityEdge, CommunityCrop } from "./evidence-notes";
import { MMKG_STYLE } from "./graph-style";

export type Point = { x: number; y: number };
export type Bounds = { x: number; y: number; width: number; height: number };
export type SceneNode = Point & {
  key: string; label: string; color: string; selection?: RecordSelection;
  /** Drawn radius; an entity dot when absent */
  radius?: number; shape?: "dot" | "square";
  /** Labelled only while highlighted */
  quiet?: boolean;
  /** Shown, with its name on hover, but not selectable */
  inert?: boolean;
  /** MGIDT/MG image thumbnail source; drawn only when zoomed in. */
  visual?: { imageId: string; cropId?: string; src?: string };
};
export type SceneEdge = {
  a: Point; b: Point; color: string; key: string; dashed?: boolean; arrow?: boolean; fact?: FactRecord; bend?: number; label?: string; inspectable?: boolean;
  /** Records the edge connects (recordKey); it lights up when one of them is selected */
  ends?: string[];
  /** Opacity and width while nothing is selected (.38 and 1 by default) */
  alpha?: number; width?: number;
};
export type SceneHull = {
  id: string; path: string; label: string; color: string; x: number; y: number; bounds: Bounds;
  /** Entity IDs bound by this hyperedge, used when focusing from a member node. */
  members?: string[];
  /** Outline and fill opacity while nothing is selected */
  alpha?: number; fill?: number;
};
/** One layer of the overview, drawn as a tilted plane */
export type ScenePlane = { view: ArchitectureView; title: string; color: string; corners: Point[] };
export type MemoryScene = {
  nodes: SceneNode[]; edges: SceneEdge[]; hulls: SceneHull[]; planes: ScenePlane[];
  /** Extent of everything drawn */
  bounds: Bounds;
  /** Zoom from which labels of unselected records are drawn */
  labelScale: number;
  /** Label size on screen, in px (11 by default) */
  labelSize?: number;
};

export const recordKey = (s: RecordSelection | undefined) => s ? `${s.kind}:${s.id}:${s.cropId ?? ""}` : "";
type Graph = MemorySnapshot["graph"];
const EPISODE_COLORS = ["#519633", "#156CE3", "#7E34C1"];
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const byId = (a: { id: string }, b: { id: string }) => a.id.localeCompare(b.id);

function extent(points: Point[], pad = 0): Bounds {
  if (!points.length) return { x: 0, y: 0, width: 400, height: 400 };
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of points) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
  return { x: x0 - pad, y: y0 - pad, width: x1 - x0 + 2 * pad, height: y1 - y0 + 2 * pad };
}

/** Breadth-first order, largest component first, each from its best-connected node: seeding a layout in this
 *  order starts neighbours next to each other. Also reports whether each node is in the largest component. */
function connectedOrder(neighbours: number[][]) {
  const seen = new Uint8Array(neighbours.length), components: number[][] = [];
  const starts = neighbours.map((_, i) => i).sort((a, b) => neighbours[b].length - neighbours[a].length || a - b);
  for (const start of starts) {
    if (seen[start]) continue;
    const component = [start];
    seen[start] = 1;
    for (let k = 0; k < component.length; k++) for (const next of neighbours[component[k]]) if (!seen[next]) { seen[next] = 1; component.push(next); }
    components.push(component);
  }
  const rank = new Array<number>(neighbours.length), main = new Uint8Array(neighbours.length);
  components.sort((a, b) => b.length - a.length).flat().forEach((node, k) => { rank[node] = k; });
  for (const node of components[0] ?? []) main[node] = 1;
  return { rank, main };
}

// Small components are pulled in harder than the main one, so they gather around it instead of on a distant ring;
// in the MMKG the best-connected node is held at the centre, so the rest arranges itself around it.
const MAIN_GRAVITY = 0.035, SIDE_GRAVITY = 0.12, HUB_GRAVITY = 0.5;
const pull = (main: Uint8Array, i: number, hub: number) => i === hub ? HUB_GRAVITY : main[i] ? MAIN_GRAVITY : SIDE_GRAVITY;
const busiest = (neighbours: number[][]) => neighbours.reduce((best, list, i) => list.length > neighbours[best].length ? i : best, 0);

const factEdge = (fact: FactRecord, a: Point, b: Point): SceneEdge => ({
  key: "fact-" + fact.id, a, b, color: MMKG_STYLE.edgeStroke, arrow: true, fact,
  width: MMKG_STYLE.edgeWidth, alpha: MMKG_STYLE.edgeOpacity,
  ends: [recordKey({ kind: "fact", id: fact.id }), recordKey({ kind: "entity", id: fact.subject_id }), recordKey({ kind: "entity", id: fact.object_id })],
});

/** Facts between the same two entities fan out as curves. */
function bendParallel(edges: SceneEdge[]) {
  const parallel = new Map<string, SceneEdge[]>();
  for (const edge of edges) if (edge.fact) {
    const key = [edge.fact.subject_id, edge.fact.object_id].sort().join(":");
    parallel.set(key, [...(parallel.get(key) ?? []), edge]);
  }
  for (const group of parallel.values()) group.forEach((edge, i) => {
    const canonical = edge.fact!.subject_id <= edge.fact!.object_id ? 1 : -1;
    edge.bend = (i - (group.length - 1) / 2) * 34 * canonical;
  });
}

const MEMBER_SPACING = 30;   // Vogel-spiral constant: members of an episode end up about 50 px apart
const spread = (k: number) => MEMBER_SPACING * Math.sqrt(k + 0.5);
// A vertex bound by this many episodes or more (the user, the assistant, recurring pets or pronouns) is drawn inside
// each of them; one point shared by so many would stretch all their outlines across the canvas.
const COPY_FROM = 6;
const ENTITY_COLOR = "#4C8AE1", SHARED_COLOR = "#68A4F4", COPY_COLOR = "#753FE9";
type Group = { episode: EpisodeRecord; color: string; points: Point[] };

/** Lays out episodes as hyperedges over their entities. Each episode gathers its vertices; a vertex bound by a few
 *  episodes is placed once, where their groups meet, so that their outlines overlap on it. */
function layoutHypergraph(episodes: EpisodeRecord[], names: Map<string, string>, prefix: string, loose: string[] = [], flatten = 1) {
  const members = episodes.map((e) => [...new Set(e.bindings.map((b) => b.entity_id))].filter((id) => names.has(id)).sort());
  const count = new Map<string, number>();
  for (const ids of members) for (const id of ids) count.set(id, (count.get(id) ?? 0) + 1);
  const copied = (id: string) => count.get(id)! >= COPY_FROM;
  const shared = [...count.keys()].filter((id) => count.get(id)! > 1 && !copied(id)).sort();
  // The vertices only this episode holds, and its copies of widely shared ones (first, so at the centre).
  const own = members.map((ids) => ids.filter((id) => count.get(id) === 1 || copied(id)).sort((a, b) => Number(copied(b)) - Number(copied(a)) || a.localeCompare(b)));
  const free = [...shared, ...loose], slot = new Map(free.map((id, k) => [id, episodes.length + k]));
  const radius = own.map((ids) => (ids.length > 1 ? spread(ids.length - 1) : 0) + 30);
  // A shared vertex is held just inside the rim of each of its episodes, so their outlines overlap a little on it.
  const links: ForceLink[] = members.flatMap((ids, i) => ids.flatMap((id) => slot.has(id) ? [{ a: i, b: slot.get(id)!, length: radius[i] - 12, strength: 1 }] : []));
  const neighbours = Array.from({ length: episodes.length + free.length }, () => [] as number[]);
  for (const { a, b } of links) { neighbours[a].push(b); neighbours[b].push(a); }
  const { rank, main } = connectedOrder(neighbours);
  const at = forceLayout(neighbours.map((_, i) => {
    const group = i < episodes.length, g = main[i] ? 0.06 : SIDE_GRAVITY;
    // Shared vertices take no room of their own: they sit where their episodes meet.
    return { ...seedPosition(rank[i], 60), r: group ? radius[i] - 12 : 0, charge: group ? -5 * radius[i] : -30, sx: g, sy: g * flatten };
  }), links, { iterations: 400 });
  const nodes: SceneNode[] = [], groups: Group[] = [], positions = new Map<string, Point[]>();
  const place = (id: string, p: Point) => positions.set(id, [...(positions.get(id) ?? []), p]);
  for (const id of free) {
    const p = at[slot.get(id)!];
    place(id, p);
    nodes.push({ ...p, key: prefix + id, label: names.get(id)!, color: count.has(id) ? SHARED_COLOR : ENTITY_COLOR, selection: { kind: "entity", id }, radius: count.has(id) ? 8 : undefined });
  }
  episodes.forEach((episode, i) => {
    const centre = at[i], points: Point[] = [];
    own[i].forEach((id, k) => {
      const d = own[i].length > 1 ? spread(k) : 0, angle = k * GOLDEN + i, p = { x: centre.x + d * Math.cos(angle), y: centre.y + d * Math.sin(angle) };
      points.push(p); place(id, p);
      nodes.push({ ...p, key: copied(id) ? `${prefix}${episode.id}:${id}` : prefix + id, label: names.get(id)!, color: copied(id) ? COPY_COLOR : ENTITY_COLOR, selection: { kind: "entity", id } });
    });
    for (const id of members[i]) if (slot.has(id)) points.push(at[slot.get(id)!]);
    groups.push({ episode, color: EPISODE_COLORS[i % EPISODE_COLORS.length], points: points.length ? points : [centre] });
  });
  return { nodes, groups, positions };
}

function outline(group: Group, padding: number, labelled = true): SceneHull {
  const box = extent(group.points, padding);
  return { id: group.episode.id, color: group.color, label: labelled ? group.episode.description : "", path: hyperedgeHull(group.points, padding),
    x: box.x + padding, y: box.y - 11, bounds: box,
    members: [...new Set(group.episode.bindings.map((binding) => binding.entity_id))] };
}

/** Episodic hypergraph: episodes as outlines around their entities, overlapping on the entities they share. */
function hypergraph(graph: Graph): MemoryScene {
  const names = new Map(graph.entity.map((e) => [e.id, e.name]));
  const bound = new Set(graph.episode.flatMap((e) => e.bindings.map((b) => b.entity_id)));
  const { nodes, groups } = layoutHypergraph([...graph.episode].sort(byId), names, "hg-", [...names.keys()].filter((id) => !bound.has(id)).sort());
  const hulls = groups.map((group) => outline(group, 30));
  const corners = hulls.flatMap((h) => [{ x: h.bounds.x, y: h.bounds.y - 24 }, { x: h.bounds.x + Math.max(h.bounds.width, 190), y: h.bounds.y + h.bounds.height }]);
  return { nodes, edges: [], hulls, planes: [], bounds: extent([...nodes, ...corners], 40), labelScale: 0.65, labelSize: MMKG_STYLE.labelSize };
}

/** The force layout shared by MMKG and retrieved communities. Inputs remain native identities. */
export function graphPositions(ids: string[], connections: { subject: string; object: string }[]): Point[] {
  const slot = new Map(ids.map((id, i) => [id, i]));
  const neighbours = Array.from({ length: ids.length }, () => [] as number[]);
  const pairs = new Set<string>(), links: ForceLink[] = [];
  function connect(a: number | undefined, b: number | undefined) {
    const key = a! < b! ? `${a}:${b}` : `${b}:${a}`;
    if (a == null || b == null || a === b || pairs.has(key)) return;
    pairs.add(key); neighbours[a].push(b); neighbours[b].push(a); links.push({ a, b, length: 0 });
  }
  for (const edge of connections) connect(slot.get(edge.subject), slot.get(edge.object));
  // Hubs get longer links, so their many leaves have room around them.
  for (const link of links) link.length = 70 + 9 * Math.sqrt(Math.max(neighbours[link.a].length, neighbours[link.b].length));
  const { rank, main } = connectedOrder(neighbours), hub = busiest(neighbours);
  return forceLayout(neighbours.map((_, i) => {
    const g = pull(main, i, hub);
    return { ...seedPosition(rank[i], 20), r: 24, charge: -90, sx: g, sy: g };
  }), links, { iterations: 180 });
}

/** MMKG facts and the exact episode/segment memberships used by ECHO. */
function knowledgeGraph(graph: Graph): MemoryScene {
  const entities = [...graph.entity].sort(byId), groups = [...(graph.groups ?? [])].sort(byId);
  const slot = new Map(entities.map((e, i) => [e.id, i]));
  const groupSlot = new Map(groups.map((g, i) => [g.id, entities.length + i]));
  const at = graphPositions([...entities.map((e) => e.id), ...groups.map((g) => g.id)], [
    ...graph.fact.map((fact) => ({ subject: fact.subject_id, object: fact.object_id })),
    ...(graph.associations ?? []),
  ]);
  const visual = new Map<string, { imageId: string; cropId?: string }>();
  for (const link of graph.alignment) visual.set(link.entity_id, { imageId: link.image_id, cropId: link.crop_id });
  const nodes: SceneNode[] = entities.map((e, i) => ({ ...at[i], key: "tkg-" + e.id, label: e.name, color: MMKG_STYLE.nodeStroke,
    selection: { kind: "entity", id: e.id }, visual: visual.get(e.id) }));
  nodes.push(...groups.map((g, i) => ({ ...at[entities.length + i], key: "tkg-group-" + g.id,
    label: g.name, color: MMKG_STYLE.nodeStroke, inert: true })));
  const edges = graph.fact.flatMap((fact) => {
    const a = slot.get(fact.subject_id), b = slot.get(fact.object_id);
    return a == null || b == null ? [] : [factEdge(fact, at[a], at[b])];
  });
  bendParallel(edges);
  for (const edge of graph.associations ?? []) {
    const a = groupSlot.get(edge.subject), b = slot.get(edge.object);
    if (a == null || b == null) continue;
    edges.push({ key: edge.id, a: at[a], b: at[b], color: MMKG_STYLE.edgeStroke,
      arrow: true, label: edge.relation, width: MMKG_STYLE.edgeWidth, alpha: MMKG_STYLE.edgeOpacity,
      ends: [recordKey({ kind: "entity", id: edge.object })] });
  }
  return { nodes, edges, hulls: [], planes: [], bounds: extent(nodes, 80), labelScale: 0.45, labelSize: MMKG_STYLE.labelSize };
}

/** A retrieved community uses the same graph layout and renderer without making store records. */
export function communityScene(community: CommunityNode[], inputEdges: CommunityEdge[],
  crops: Record<string, CommunityCrop[]> = {}): MemoryScene {
  const byId = new Map(community.map((node) => [node.id, node]));
  if (byId.size !== community.length) throw new Error("Duplicate community node ID");
  const edges = inputEdges.map((edge) => {
    const a = byId.get(edge.subject), b = byId.get(edge.object);
    if (!a || !b) throw new Error("Community edge has an absent endpoint");
    if (edge.kind === "association" || (edge.relation === "associate with" && (a.kind !== "entity" || b.kind !== "entity"))) {
      if ((a.kind === "entity") === (b.kind === "entity")) throw new Error("Community membership must join a group and an entity");
      return a.kind === "entity" ? { ...edge, subject: edge.object, object: edge.subject } : edge;
    }
    if (a.kind !== "entity" || b.kind !== "entity") throw new Error("Community fact must join entities");
    return edge;
  });
  const at = graphPositions(community.map((node) => node.id), edges);
  const positions = new Map(community.map((node, i) => [node.id, at[i]]));
  const nodes: SceneNode[] = community.map((node, i) => ({ ...at[i], key: node.id, label: node.name,
    color: MMKG_STYLE.nodeStroke, inert: node.kind !== "entity",
    ...(node.kind === "entity" ? { selection: { kind: "entity" as const, id: node.id } } : {}),
    ...(node.kind === "entity" && crops[node.id]?.[0] ? { visual: {
      imageId: crops[node.id][0].image_id, cropId: crops[node.id][0].crop_id,
      src: crops[node.id][0].src } } : {}),
  }));
  const scenes: SceneEdge[] = edges.map((edge) => ({ key: edge.id,
    a: positions.get(edge.subject)!, b: positions.get(edge.object)!, label: edge.relation, inspectable: true,
    arrow: edge.kind === "association" || edge.relation === "associate with" || edge.directed !== false,
    color: MMKG_STYLE.edgeStroke, width: MMKG_STYLE.edgeWidth, alpha: MMKG_STYLE.edgeOpacity,
    ends: [edge.subject, edge.object].filter((id) => byId.get(id)?.kind === "entity")
      .map((id) => recordKey({ kind: "entity", id })),
  }));
  const parallel = new Map<string, number[]>();
  edges.forEach((edge, i) => {
    const pair = [edge.subject, edge.object].sort().join("|");
    parallel.set(pair, [...(parallel.get(pair) ?? []), i]);
  });
  for (const group of parallel.values()) group.forEach((i, rank) => {
    scenes[i].bend = (rank - (group.length - 1) / 2) * 34 * (edges[i].subject <= edges[i].object ? 1 : -1);
  });
  return { nodes, edges: scenes, hulls: [], planes: [], bounds: extent(nodes, 80),
    labelScale: 0.45, labelSize: MMKG_STYLE.labelSize };
}

/** MGIDT: one decomposition tree per image (image → regions → objects), in rows. */
function imageForest(graph: Graph): MemoryScene {
  const nodes: SceneNode[] = [], edges: SceneEdge[] = [];
  let left = 60, top = 60, rowHeight = 0, width = 400, height = 200;
  for (const image of graph.image) {
    const children = new Map<string, string[]>();
    image.crops.forEach((crop) => children.set(crop.parent_id, [...(children.get(crop.parent_id) ?? []), crop.id]));
    const tree = new Map<string, Point>();
    let leaf = 0, depthMax = 0;
    const place = (id: string, depth: number): number => {
      depthMax = Math.max(depthMax, depth);
      const xs = (children.get(id) ?? []).map((key) => place(key, depth + 1));
      const x = xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 40 + leaf++ * 120;
      tree.set(id, { x, y: depth * 130 });
      return x;
    };
    place(image.root_id, 0);
    const treeWidth = Math.max(300, leaf * 120 + 80);
    if (left > 60 && left + treeWidth > 3600) { left = 60; top += rowHeight + 180; rowHeight = 0; }
    const at = (id: string) => { const p = tree.get(id)!; return { x: p.x + left, y: p.y + top }; };
    nodes.push({ ...at(image.root_id), key: "image-" + image.id, label: image.caption || image.id, color: "#D88B12",
                 selection: { kind: "image", id: image.id }, visual: { imageId: image.id } });
    for (const crop of image.crops) {
      nodes.push({ ...at(crop.id), key: "crop-" + image.id + crop.id, label: crop.labels.join(", "), color: "#96691D",
                   selection: { kind: "crop", id: image.id, cropId: crop.id },
                   visual: { imageId: image.id, cropId: crop.id } });
      edges.push({ key: "parent-" + image.id + crop.id, a: at(crop.parent_id), b: at(crop.id), color: "#7A6138", arrow: true });
    }
    rowHeight = Math.max(rowHeight, depthMax * 130 + 90);
    width = Math.max(width, left + treeWidth + 50);
    height = Math.max(height, top + rowHeight + 100);
    left += treeWidth + 80;
  }
  return { nodes, edges, hulls: [], planes: [], bounds: { x: 0, y: 0, width, height }, labelScale: 0.45, labelSize: MMKG_STYLE.labelSize };
}

const PLANE = { width: 1100, height: 560, skew: 0.5, squash: 0.46, gap: 160, left: 60, top: 70 };
const SAMPLE_EPISODES = 16, SAMPLE_NEIGHBOURS = 40, IMAGE_ROWS = 4, IMAGE_COLUMNS = 8;

/** A connected sample of episodes: grown from the one that shares vertices with the most others, through those
 *  shared vertices, and topped up with the episodes closest in time. */
function sampleEpisodes(graph: Graph, time: (episode: EpisodeRecord) => number) {
  const episodes = [...graph.episode].sort((a, b) => time(a) - time(b) || a.id.localeCompare(b.id));
  const members = new Map(episodes.map((e) => [e.id, [...new Set(e.bindings.map((b) => b.entity_id))]]));
  const holders = new Map<string, string[]>();
  for (const [id, ids] of members) for (const v of ids) holders.set(v, [...(holders.get(v) ?? []), id]);
  const linked = new Map(episodes.map((e) => [e.id, [...new Set(members.get(e.id)!.flatMap((v) => {
    const with_ = holders.get(v)!;
    return with_.length > 1 && with_.length < COPY_FROM ? with_ : [];
  }))].filter((other) => other !== e.id)]));
  const chosen = new Set<string>(), queue = episodes.length ? [[...episodes].sort((a, b) => linked.get(b.id)!.length - linked.get(a.id)!.length)[0].id] : [];
  while (queue.length && chosen.size < SAMPLE_EPISODES) {
    const id = queue.shift()!;
    if (chosen.has(id)) continue;
    chosen.add(id); queue.push(...linked.get(id)!);
  }
  const centre = episodes.findIndex((e) => chosen.has(e.id));
  for (let d = 1; chosen.size < Math.min(SAMPLE_EPISODES, episodes.length); d++) for (const k of [centre + d, centre - d]) {
    if (k >= 0 && k < episodes.length && chosen.size < SAMPLE_EPISODES) chosen.add(episodes[k].id);
  }
  return [...graph.episode].filter((e) => chosen.has(e.id)).sort(byId);
}

/** Overview: the three layers as stacked planes. The top plane holds a connected sample of episodes with all their
 *  entities; the middle one the same entities, in the same places, with their fact neighbours and the facts between
 *  them; the bottom one image trees, those aligned to these entities nearest to them. Dashed lines join one record
 *  across planes. Nothing here is selectable: the layers' own views are for inspecting and editing. */
function overview(snapshot: MemorySnapshot): MemoryScene {
  const graph = snapshot.graph, names = new Map(graph.entity.map((e) => [e.id, e.name]));
  const order = new Map(snapshot.turns.map((turn, i) => ({ turn, i })).sort((a, b) => (a.turn.date ?? "").localeCompare(b.turn.date ?? "") || a.i - b.i).map(({ turn }, k) => [turn.id, k]));
  const time = (episode: EpisodeRecord) => Math.min(Infinity, ...episode.source_turn_ids.map((id) => order.get(id) ?? Infinity));
  const sample = sampleEpisodes(graph, time);
  const layout = layoutHypergraph(sample, names, "ov-hg-", [], 2.2);
  const box = extent([...layout.nodes, ...layout.groups.flatMap((g) => g.points)], 40);
  const margin = 40, scaleY = Math.min(1.8, (PLANE.height - 2 * margin) / box.height), scaleX = Math.min((PLANE.width - 2 * margin) / box.width, scaleY * 1.6);
  const local = (p: Point): Point => ({ x: (p.x - box.x) * scaleX + (PLANE.width - box.width * scaleX) / 2, y: (p.y - box.y) * scaleY + (PLANE.height - box.height * scaleY) / 2 });
  const project = (layer: number, p: Point): Point => ({ x: PLANE.left + p.x + (PLANE.height - p.y) * PLANE.skew, y: PLANE.top + layer * (PLANE.height * PLANE.squash + PLANE.gap) + p.y * PLANE.squash });
  const inside = (p: Point): Point => ({ x: Math.max(24, Math.min(PLANE.width - 24, p.x)), y: Math.max(24, Math.min(PLANE.height - 24, p.y)) });
  const nodes: SceneNode[] = [], edges: SceneEdge[] = [];
  const dot = (p: Point, key: string, label: string, color: string, selection: RecordSelection, radius = 5, shape?: "square"): SceneNode =>
    ({ ...p, key, label, color, selection, radius, shape, quiet: true, inert: true });

  // Plane 1: the sample hypergraph.
  const hulls = layout.groups.map((group) => ({ ...outline({ ...group, points: group.points.map((p) => project(0, local(p))) }, Math.max(12, 24 * Math.min(scaleX, scaleY)), false), alpha: .9, fill: .09 }));
  for (const node of layout.nodes) nodes.push({ ...node, ...project(0, local(node)), radius: 5, quiet: true, inert: true });

  // Plane 2: the same entities in the same places (a widely shared one where its copies are on average), their
  // most connected fact neighbours around them, and one straight line per related pair.
  const entityAt = new Map([...layout.positions].map(([id, points]) => {
    const placed = points.map(local);
    return [id, { x: placed.reduce((s, p) => s + p.x, 0) / placed.length, y: placed.reduce((s, p) => s + p.y, 0) / placed.length }];
  }));
  const reach = new Map<string, number>(), anchorOf = new Map<string, string>();
  for (const fact of graph.fact) {
    const inS = entityAt.has(fact.subject_id), inO = entityAt.has(fact.object_id);
    if (inS === inO) continue;
    const other = inS ? fact.object_id : fact.subject_id;
    if (!names.has(other)) continue;
    reach.set(other, (reach.get(other) ?? 0) + 1);
    if (!anchorOf.has(other)) anchorOf.set(other, inS ? fact.subject_id : fact.object_id);
  }
  const extra = [...reach].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, SAMPLE_NEIGHBOURS).map(([id]) => id);
  const fixed = [...entityAt.keys()], slot = new Map([...fixed, ...extra].map((id, i) => [id, i]));
  const spreadOut = forceLayout([...fixed.map((id) => {
    const p = entityAt.get(id)!;
    return { ...p, r: 12, charge: -60, ax: p.x, ay: p.y, sx: 1, sy: 1 };
  }), ...extra.map((id, k) => {
    const near = entityAt.get(anchorOf.get(id)!)!;
    return { x: near.x + 40 * Math.cos(k * GOLDEN), y: near.y + 40 * Math.sin(k * GOLDEN), r: 12, charge: -60, ax: PLANE.width / 2, ay: PLANE.height / 2, sx: 0.01, sy: 0.02 };
  })], extra.map((id) => ({ a: slot.get(anchorOf.get(id)!)!, b: slot.get(id)!, length: 70 })), { iterations: 200 });
  extra.forEach((id) => entityAt.set(id, inside(spreadOut[slot.get(id)!])));
  for (const [id, p] of entityAt) nodes.push(dot(project(1, p), "ov-tkg-" + id, names.get(id)!, "#30AB86", { kind: "entity", id }));
  for (const [id, points] of layout.positions) points.forEach((p, k) => edges.push({ key: `ov-same-${id}-${k}`, a: project(0, local(p)), b: project(1, entityAt.get(id)!), color: "#3C7BD2", dashed: true, alpha: .7, width: 1.2 }));
  const pairs = new Set<string>();
  for (const fact of graph.fact) {
    const a = entityAt.get(fact.subject_id), b = entityAt.get(fact.object_id), pair = [fact.subject_id, fact.object_id].sort().join("|");
    if (!a || !b || fact.subject_id === fact.object_id || pairs.has(pair)) continue;
    pairs.add(pair);
    edges.push({ key: "ov-fact-" + pair, a: project(1, a), b: project(1, b), color: "#37A98E", alpha: .85, width: 1.3 });
  }

  // Plane 3: image trees (image, regions, objects) on a staggered grid; aligned images take the free spot nearest
  // the entity they are aligned to.
  const spots: Point[] = [];
  for (let row = 0; row < IMAGE_ROWS; row++) for (let column = 0; column < IMAGE_COLUMNS; column++) {
    const step = (PLANE.width - 160) / (IMAGE_COLUMNS - 0.5);
    spots.push({ x: 80 + (column + (row % 2) * 0.5) * step + ((column * 37 + row * 11) % 7 - 3) * 5, y: 50 + row * (PLANE.height - 150) / (IMAGE_ROWS - 1) + ((column * 13 + row * 29) % 5 - 2) * 6 });
  }
  const anchors = new Map<string, Point>();      // where, on screen, the line from the aligned entity comes down
  for (const link of graph.alignment) if (entityAt.has(link.entity_id) && !anchors.has(link.image_id)) anchors.set(link.image_id, project(1, entityAt.get(link.entity_id)!));
  const imageOrder = [...graph.image].sort((a, b) => Number(anchors.has(b.id)) - Number(anchors.has(a.id)) || (order.get(a.turn_id) ?? 0) - (order.get(b.turn_id) ?? 0));
  const free = new Set(spots.map((_, k) => k)), imageAt = new Map<string, Point>(), regionAt = new Map<string, Point>();
  for (const image of imageOrder.slice(0, spots.length)) {
    const want = anchors.get(image.id), score = (c: number) => want ? Math.abs(project(2, spots[c]).x - want.x) + 0.2 * spots[c].y : c;
    const k = [...free].reduce((best, c) => score(c) < score(best) ? c : best);
    free.delete(k);
    const spot = spots[k], root = project(2, spot);
    imageAt.set(image.id, root);
    nodes.push(dot(root, "ov-image-" + image.id, image.caption || image.id, "#D88B12", { kind: "image", id: image.id }, 5.5, "square"));
    const children = (parent: string) => image.crops.filter((crop) => crop.parent_id === parent);
    const regions = children(image.root_id).slice(0, 4);
    regions.forEach((crop, i) => {
      const at = { x: spot.x + (i - (regions.length - 1) / 2) * 24, y: spot.y + 32 }, p = project(2, at);
      regionAt.set(image.id + ":" + crop.id, p);
      nodes.push(dot(p, "ov-crop-" + image.id + crop.id, crop.labels.join(", "), "#96691D", { kind: "crop", id: image.id, cropId: crop.id }, 3.5));
      edges.push({ key: "ov-parent-" + image.id + crop.id, a: root, b: p, color: "#AC7824", alpha: .85, width: 1.1 });
      const objects = children(crop.id).slice(0, 2);
      objects.forEach((object, j) => {
        const q = project(2, { x: at.x + (j - (objects.length - 1) / 2) * 11, y: at.y + 30 });
        nodes.push(dot(q, "ov-crop-" + image.id + object.id, object.labels.join(", "), "#906422", { kind: "crop", id: image.id, cropId: object.id }, 2.5));
        edges.push({ key: "ov-parent-" + image.id + object.id, a: p, b: q, color: "#AC7824", alpha: .7 });
      });
    });
  }
  const joined = new Set<string>();   // one line per entity and image, to a shown region it is aligned to if any
  for (const link of [...graph.alignment].sort((a, b) => Number(regionAt.has(b.image_id + ":" + b.crop_id)) - Number(regionAt.has(a.image_id + ":" + a.crop_id)))) {
    const from = entityAt.get(link.entity_id), to = regionAt.get(link.image_id + ":" + link.crop_id) ?? imageAt.get(link.image_id), pair = link.entity_id + "|" + link.image_id;
    if (!from || !to || joined.has(pair)) continue;
    joined.add(pair);
    edges.push({ key: "ov-align-" + link.id, a: project(1, from), b: to, color: "#D38D13", dashed: true, alpha: .75, width: 1.2 });
  }

  const corners = (layer: number) => [project(layer, { x: 0, y: 0 }), project(layer, { x: PLANE.width, y: 0 }), project(layer, { x: PLANE.width, y: PLANE.height }), project(layer, { x: 0, y: PLANE.height })];
  const planes: ScenePlane[] = [
    { view: "episodic", title: "Episodic hypergraph", color: "#156CE3", corners: corners(0) },
    { view: "tkg", title: "Multimodal KG", color: "#2B9A7D", corners: corners(1) },
    { view: "image", title: "MGIDT", color: "#B67A13", corners: corners(2) },
  ];
  return { nodes, edges, hulls, planes, bounds: extent(planes.flatMap((plane) => plane.corners), 50), labelScale: 1 };
}

const cache = new WeakMap<Graph, Map<ArchitectureView, MemoryScene>>();
export function memoryScene(snapshot: MemorySnapshot, view: ArchitectureView) {
  let views = cache.get(snapshot.graph);
  if (!views) { views = new Map(); cache.set(snapshot.graph, views); }
  let scene = views.get(view);
  if (!scene) {
    scene = view === "overview" ? overview(snapshot) : view === "episodic" ? hypergraph(snapshot.graph) : view === "tkg" ? knowledgeGraph(snapshot.graph) : imageForest(snapshot.graph);
    views.set(view, scene);
  }
  return scene;
}
