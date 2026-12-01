type Point = { x: number; y: number };

// Build a rounded convex enclosure around the actual hyperedge members.
// Sampling a padded circle at each vertex keeps every member inside the hull,
// including shared vertices, without self-intersecting curves.
export function hyperedgeHull(points: Point[], padding = 27) {
  if (!points.length) return "";
  const cloud = points.flatMap((p) => Array.from({ length: 16 }, (_, i) => ({
    x: p.x + padding * Math.cos(i * Math.PI / 8),
    y: p.y + padding * Math.sin(i * Math.PI / 8),
  }))).sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (a: Point, b: Point, c: Point) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  const half = (input: Point[]) => {
    const hull: Point[] = [];
    for (const p of input) {
      while (hull.length > 1 && cross(hull[hull.length - 2], hull[hull.length - 1], p) <= 0) hull.pop();
      hull.push(p);
    }
    return hull.slice(0, -1);
  };
  const hull = [...half(cloud), ...half([...cloud].reverse())];
  const mid = (a: Point, b: Point) => `${(a.x + b.x) / 2},${(a.y + b.y) / 2}`;
  return `M ${mid(hull[hull.length - 1], hull[0])} ` + hull.map((p, i) => `Q ${p.x},${p.y} ${mid(p, hull[(i + 1) % hull.length])}`).join(" ") + " Z";
}
