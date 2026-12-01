/** Clip the displayed curve against the actual glyphs at its ends, in world units. */
export type EdgePoint = { x: number; y: number };
export type NodeBoundary = EdgePoint & ({ radius: number } | { halfWidth: number; halfHeight: number });

function inside(point: EdgePoint, node: NodeBoundary) {
  const x = point.x - node.x, y = point.y - node.y;
  return "radius" in node ? x * x + y * y <= node.radius * node.radius
    : Math.abs(x) <= node.halfWidth && Math.abs(y) <= node.halfHeight;
}

function exitPoint(a: EdgePoint, b: EdgePoint, node: NodeBoundary): EdgePoint {
  let low = 0, high = 1;
  for (let i = 0; i < 30; i++) {
    const mid = (low + high) / 2;
    const p = { x: a.x + (b.x - a.x) * mid, y: a.y + (b.y - a.y) * mid };
    if (inside(p, node)) low = mid; else high = mid;
  }
  return { x: a.x + (b.x - a.x) * high, y: a.y + (b.y - a.y) * high };
}

function trimStart(points: EdgePoint[], node?: NodeBoundary): EdgePoint[] {
  if (!node || !points.length || !inside(points[0], node)) return points;
  const firstOutside = points.findIndex((point) => !inside(point, node));
  if (firstOutside < 0) return [];
  return [exitPoint(points[firstOutside - 1], points[firstOutside], node), ...points.slice(firstOutside)];
}

export function clipEdge(points: EdgePoint[], source?: NodeBoundary, target?: NodeBoundary): EdgePoint[] {
  const start = trimStart(points, source);
  return trimStart([...start].reverse(), target).reverse();
}
