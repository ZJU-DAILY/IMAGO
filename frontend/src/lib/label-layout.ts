/** Screen-space text occupancy, shared by every view of the memory canvas. */
export type LabelBox = { x: number; y: number; width: number; height: number };
type Metrics = Pick<TextMetrics, "width"> & Partial<Pick<TextMetrics,
  "actualBoundingBoxLeft" | "actualBoundingBoxRight" | "actualBoundingBoxAscent" | "actualBoundingBoxDescent">>;

/** measureText must use centered, alphabetic text in screen-pixel font units. */
export function measuredLabelBox(metrics: Metrics, x: number, baseline: number, fontSize: number, padding = 4): LabelBox {
  const left = metrics.actualBoundingBoxLeft ?? metrics.width / 2;
  const right = metrics.actualBoundingBoxRight ?? metrics.width / 2;
  const ascent = metrics.actualBoundingBoxAscent ?? fontSize * .8;
  const descent = metrics.actualBoundingBoxDescent ?? fontSize * .2;
  return { x: x - left - padding, y: baseline - ascent - padding,
    width: left + right + 2 * padding, height: ascent + descent + 2 * padding };
}

export function labelsOverlap(a: LabelBox, b: LabelBox): boolean {
  return a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y;
}

/** Selected labels are pre-reserved. Ordinary labels can never cover them or one another. */
export function reserveLabel(candidate: LabelBox, occupied: LabelBox[]): boolean {
  if (occupied.some((box) => labelsOverlap(box, candidate))) return false;
  occupied.push(candidate);
  return true;
}
