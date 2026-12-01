import type { MiraSchedule } from "./use-mira-insights";

/** Keep dated commitments in order and completed ones at the bottom without mutating API state. */
export function orderedSchedules(items: readonly MiraSchedule[]): MiraSchedule[] {
  return [...items].sort((a, b) => {
    const state = Number(a.status === "done") - Number(b.status === "done");
    if (state) return state;
    if (a.status === "done") {
      const completed = (a.completedAt ?? a.updatedAt).localeCompare(b.completedAt ?? b.updatedAt);
      if (completed) return completed;
    }
    const date = (a.date ?? "9999-99-99").localeCompare(b.date ?? "9999-99-99");
    return date || a.title.localeCompare(b.title) || a.id.localeCompare(b.id);
  });
}
