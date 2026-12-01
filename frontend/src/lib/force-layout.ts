/** Deterministic force-directed layout in the manner of d3-force: springs along links, Barnes–Hut repulsion,
 *  a pull towards each node's anchor (the origin by default) and collision of node discs. Starting positions
 *  come from the caller, so the same graph always gets the same layout. */
export type ForceNode = {
  x: number; y: number;
  /** Collision radius */
  r: number;
  /** Repulsion strength; negative pushes other nodes away */
  charge: number;
  /** Pull towards (ax, ay) with strengths sx, sy; defaults to the origin with the layout's gravity */
  ax?: number; ay?: number; sx?: number; sy?: number;
};
export type ForceLink = { a: number; b: number; length: number; strength?: number };

export function forceLayout(nodes: ForceNode[], links: ForceLink[], { iterations = 300, gravity = 0.04, theta = 1.2 } = {}) {
  const n = nodes.length;
  const x = Float64Array.from(nodes, (p) => p.x), y = Float64Array.from(nodes, (p) => p.y);
  const vx = new Float64Array(n), vy = new Float64Array(n), r = Float64Array.from(nodes, (p) => p.r);
  const degree = new Float64Array(n);
  for (const link of links) { degree[link.a]++; degree[link.b]++; }
  // As in d3: a link moves its less connected end more, and links of hubs are weaker.
  const bias = links.map((l) => degree[l.a] / (degree[l.a] + degree[l.b]));
  const strength = links.map((l) => l.strength ?? 1 / Math.min(degree[l.a], degree[l.b]));
  const order = Array.from({ length: n }, (_, i) => i), maxR = Math.max(0, ...r), theta2 = theta * theta;
  const decay = 1 - Math.pow(0.001, 1 / iterations);
  let alpha = 1;

  // Barnes–Hut quadtree, rebuilt every tick in flat arrays; cells are created after their parents.
  const charge = Float64Array.from(nodes, (p) => p.charge), next = new Int32Array(n), stack = new Int32Array(1024);
  let capacity = 0, cells = 0;
  let x0s = new Float64Array(0), y0s = x0s, sizes = x0s, qs = x0s, cxs = x0s, cys = x0s, kids = new Int32Array(0), heads = kids, split = new Uint8Array(0);
  const grow = () => {
    const keep = <T extends Float64Array | Int32Array | Uint8Array>(old: T, make: (size: number) => T, width = 1) => { const fresh = make(capacity * width); fresh.set(old); return fresh; };
    capacity = Math.max(64, capacity * 2);
    x0s = keep(x0s, (k) => new Float64Array(k)); y0s = keep(y0s, (k) => new Float64Array(k)); sizes = keep(sizes, (k) => new Float64Array(k));
    qs = keep(qs, (k) => new Float64Array(k)); cxs = keep(cxs, (k) => new Float64Array(k)); cys = keep(cys, (k) => new Float64Array(k));
    kids = keep(kids, (k) => new Int32Array(k), 4); heads = keep(heads, (k) => new Int32Array(k)); split = keep(split, (k) => new Uint8Array(k));
  };
  const cell = (cx0: number, cy0: number, size: number) => {
    if (cells === capacity) grow();
    const c = cells++;
    x0s[c] = cx0; y0s[c] = cy0; sizes[c] = size; heads[c] = -1; split[c] = 0; kids.fill(-1, 4 * c, 4 * c + 4);
    return c;
  };
  const child = (c: number, i: number) => {
    const h = sizes[c] / 2, east = x[i] >= x0s[c] + h ? 1 : 0, south = y[i] >= y0s[c] + h ? 1 : 0, slot = 4 * c + east + 2 * south;
    if (kids[slot] < 0) { const k = cell(x0s[c] + east * h, y0s[c] + south * h, h); kids[slot] = k; }
    return kids[slot];
  };
  function repel() {
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
    for (let i = 0; i < n; i++) { left = Math.min(left, x[i]); top = Math.min(top, y[i]); right = Math.max(right, x[i]); bottom = Math.max(bottom, y[i]); }
    cells = 0;
    cell(left, top, Math.max(right - left, bottom - top) + 1);
    for (let i = 0; i < n; i++) {
      for (let c = 0, depth = 0; ; depth++) {
        if (split[c]) { c = child(c, i); continue; }
        const head = heads[c];
        if (head < 0) { heads[c] = i; next[i] = -1; break; }
        if (depth > 24 || (x[head] === x[i] && y[head] === y[i])) { next[i] = head; heads[c] = i; break; }   // same spot: share the leaf
        split[c] = 1; heads[c] = -1;
        heads[child(c, head)] = head;     // the leaf's points all sit at one spot, so they move together
      }
    }
    for (let c = cells - 1; c >= 0; c--) {      // children before parents
      let q = 0, wx = 0, wy = 0, weight = 0;
      if (split[c]) for (let k = 4 * c; k < 4 * c + 4; k++) {
        const d = kids[k];
        if (d < 0) continue;
        const w = Math.abs(qs[d]); q += qs[d]; wx += cxs[d] * w; wy += cys[d] * w; weight += w;
      } else for (let i = heads[c]; i >= 0; i = next[i]) {
        const w = Math.abs(charge[i]); q += charge[i]; wx += x[i] * w; wy += y[i] * w; weight += w;
      }
      qs[c] = q; cxs[c] = weight ? wx / weight : x0s[c]; cys[c] = weight ? wy / weight : y0s[c];
    }
    for (let i = 0; i < n; i++) {
      let fx = 0, fy = 0, depth = 1;
      stack[0] = 0;
      while (depth) {
        const c = stack[--depth];
        if (!qs[c]) continue;
        if (split[c]) {
          const dx = cxs[c] - x[i], dy = cys[c] - y[i], d2 = dx * dx + dy * dy;
          if (sizes[c] * sizes[c] / theta2 < d2) {         // far away: the cell acts as one charge
            const w = qs[c] * alpha / (d2 < 1 ? Math.sqrt(d2) : d2);
            fx += dx * w; fy += dy * w;
          } else for (let k = 4 * c; k < 4 * c + 4; k++) if (kids[k] >= 0) stack[depth++] = kids[k];
          continue;
        }
        for (let j = heads[c]; j >= 0; j = next[j]) {
          if (j === i) continue;
          let dx = x[j] - x[i], dy = y[j] - y[i];
          if (!dx && !dy) { dx = ((i * 7919 + j) % 13 - 6) * 1e-3 || 1e-3; dy = ((i * 104729 + j) % 11 - 5) * 1e-3 || 1e-3; }
          const d2 = dx * dx + dy * dy, w = charge[j] * alpha / (d2 < 1 ? Math.sqrt(d2) : d2);
          fx += dx * w; fy += dy * w;
        }
      }
      vx[i] += fx; vy[i] += fy;
    }
  }

  function collide(stiffness: number) {
    order.sort((a, b) => x[a] - x[b]);
    for (let s = 0; s < n; s++) {
      const i = order[s];
      for (let t = s + 1; t < n; t++) {
        const j = order[t], dx = x[j] - x[i];
        if (dx > r[i] + maxR) break;
        const dy = y[j] - y[i], min = r[i] + r[j], d2 = dx * dx + dy * dy;
        if (d2 >= min * min) continue;
        const d = Math.sqrt(d2) || 1e-3, shift = (min - d) / d * stiffness, share = r[j] * r[j] / (r[i] * r[i] + r[j] * r[j]);
        const ux = (dx || 1e-3) * shift, uy = dy * shift;
        x[i] -= ux * share; y[i] -= uy * share; x[j] += ux * (1 - share); y[j] += uy * (1 - share);
      }
    }
  }

  for (let step = 0; step < iterations; step++) {
    alpha -= alpha * decay;
    links.forEach((link, k) => {
      const { a, b } = link;
      let dx = x[b] + vx[b] - x[a] - vx[a], dy = y[b] + vy[b] - y[a] - vy[a];
      const d = Math.hypot(dx, dy) || 1e-3, f = (d - link.length) / d * alpha * strength[k];
      dx *= f; dy *= f;
      vx[b] -= dx * bias[k]; vy[b] -= dy * bias[k];
      vx[a] += dx * (1 - bias[k]); vy[a] += dy * (1 - bias[k]);
    });
    repel();
    for (let i = 0; i < n; i++) {
      const p = nodes[i];
      vx[i] += ((p.ax ?? 0) - x[i]) * (p.sx ?? gravity) * alpha;
      vy[i] += ((p.ay ?? 0) - y[i]) * (p.sy ?? gravity) * alpha;
      x[i] += vx[i] *= 0.6; y[i] += vy[i] *= 0.6;
    }
    collide(0.7);
  }
  for (let pass = 0; pass < 8; pass++) collide(1);
  return nodes.map((_, i) => ({ x: x[i], y: y[i] }));
}

/** Phyllotaxis starting positions, as d3 uses: deterministic and evenly spread. */
export function seedPosition(i: number, spacing = 10) {
  const radius = spacing * Math.sqrt(0.5 + i), angle = i * Math.PI * (3 - Math.sqrt(5));
  return { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
}
