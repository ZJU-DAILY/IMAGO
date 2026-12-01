export const IMPORT_STAGES = ["Resolve format", "Replay history", "Train community model", "Preparing for chat"] as const;
export type ImportStageTiming = { start: number; end: number; stops: number[] };

export function createImportTimeline(random: () => number = Math.random): ImportStageTiming[] {
  let start = 0;
  return IMPORT_STAGES.map(() => {
    const duration = 2000 + random() * 1000;
    const weights = Array.from({ length: 5 }, () => 0.35 + random() * 1.3);
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    const stops = [0];
    for (const weight of weights) stops.push(stops[stops.length - 1] + weight / total);
    const stage = { start, end: start + duration, stops };
    start = stage.end;
    return stage;
  });
}

/** How fast a stage that waits for the server slows down: every WAIT_MS it covers 63% of what is left of it. */
const WAIT_MS = 7000;

/** After a wait the clock runs this many times faster until it is level with real time again. */
const CATCH_UP = 3;

/** Advance the presentation clock by dt milliseconds; real is the time since the import began. Time runs
 * normally through a stage whose work is done (finished[i]). A stage still waiting for the server never runs to
 * its end and stops there: its clock nears the end ever more slowly. The wait has shown that stage for longer
 * than planned, so once the work is done the clock catches up instead of playing the rest at normal speed. */
export function advanceImportClock(clock: number, dt: number, real: number, timeline: ImportStageTiming[], finished: boolean[]): number {
  let left = Math.max(0, dt);
  for (const [index, stage] of timeline.entries()) {
    if (left <= 0) break;
    if (clock >= stage.end) continue;
    if (!finished[index]) return stage.end - (stage.end - clock) * Math.exp(-left / WAIT_MS);
    const speed = clock + 30 < real ? CATCH_UP : 1;
    const step = Math.min(left * speed, stage.end - clock);
    clock = step === left * speed ? clock + step : stage.end;
    left -= step / speed;
  }
  return clock;
}

/** Labels, checkmarks and bar use one phase, read from the presentation clock (elapsed). */
export function importProgress(elapsed: number, timeline: ImportStageTiming[], preparationComplete: boolean) {
  const finalPhase = IMPORT_STAGES.length - 1;
  if (!timeline.length) return { phase: 0, percent: 0, visualPercent: 0, completedStages: 0, ready: false, statusText: IMPORT_STAGES[0] };
  const ready = preparationComplete && elapsed >= timeline[finalPhase].end;
  if (ready) return { phase: finalPhase, percent: 100, visualPercent: 100, completedStages: IMPORT_STAGES.length, ready: true, statusText: "Ready" };

  const next = timeline.findIndex((stage) => elapsed < stage.end);
  const phase = next < 0 ? finalPhase : next;
  const stage = timeline[phase];
  const position = Math.min(1, Math.max(0, (elapsed - stage.start) / (stage.end - stage.start))) * 5;
  const step = Math.min(4, Math.floor(position));
  const fraction = stage.stops[step] + (stage.stops[step + 1] - stage.stops[step]) * (position - step);
  // Keep sub-percent movement for the bar; only the displayed number is rounded down.
  // Both still follow this phase, and neither can claim completion before preparation finishes.
  const visualPercent = Math.min(99, phase * 25 + fraction * 25);
  const percent = Math.min((phase + 1) * 25 - 1, Math.floor(visualPercent));
  return { phase, percent, visualPercent, completedStages: phase, ready: false, statusText: IMPORT_STAGES[phase] };
}
