"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { memoryGet, memoryPost } from "./memory-api";

export type MiraTodo = {
  kind?: "next_step" | "revisit"; historical?: boolean;
  id: string; title: string; reason: string; prompt: string; status: "open" | "done" | "dismissed";
  rank: number; updatedAt: string;
};
export type MiraSchedule = {
  id: string; title: string; date: string | null; status: "open" | "done";
  updatedAt: string; completedAt?: string; responsibility?: string; needsReplan?: boolean;
};
export type KnowledgeTriple = {
  subject: string; predicate: string; object: string;
  valid_time?: { date?: string; start?: string; end?: string };
};
export type KnowledgeOption = KnowledgeTriple & { id: string; label: string };
export type KnowledgeUpdate = {
  title?: string;
  id: string; fact_id: string; turn_id: string; user_turn_id?: string; session_id?: string;
  claim: string; issue: string;
  source?: { turn_id?: string; date?: string; text?: string };
  current: KnowledgeTriple; options: KnowledgeOption[];
  status: "pending" | "applied" | "dismissed";
  createdAt: string; updatedAt: string;
  resolution?: { choice: string; triple?: KnowledgeTriple; at?: string };
};
export type ScheduleConflict = {
  id: string; title: string; message: string; affectedIds: string[]; status: "pending";
  options: { id: string; action: "replan" | "reschedule"; label: string; requiresDate?: boolean }[];
  anchorId?: string; anchorDate?: string; anchorTitle?: string; session_id?: string;
};
export type MiraInsights = {
  recap: { text: string; updatedAt: string } | null;
  todos: MiraTodo[]; topTodo: MiraTodo | null; schedules: MiraSchedule[];
  knowledgeUpdates: KnowledgeUpdate[]; knowledgeArchive: KnowledgeUpdate[];
  scheduleUpdates?: ScheduleConflict[];
  context: { sourceCount: number; latestDate: string; sessionId: string; historical: boolean };
  updatedAt: string; stale: boolean; status: "empty" | "ready" | "refreshing" | "error" | "disabled"; error?: string;
};

// Recap, TODO, Schedule and Knowledge Update share the insights API.
export const RECAP_ENABLED = true;
export const DISABLED_RECAP = "Recap generation is temporarily disabled while testing.";

/** Insights are cached by recent conversation context, separate from retrieval and answering. */
export function useMiraInsights(memoryId: string | null, refreshKey: string | number) {
  const [data, setData] = useState<MiraInsights | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [updatingTodo, setUpdatingTodo] = useState<string | null>(null);
  const [updatingKnowledge, setUpdatingKnowledge] = useState<string | null>(null);
  const [updatingSchedule, setUpdatingSchedule] = useState<string | null>(null);
  const [updatingScheduleConflict, setUpdatingScheduleConflict] = useState<string | null>(null);
  const generation = useRef(0);
  const currentId = useRef(memoryId);
  const controller = useRef<AbortController | null>(null);
  const previousId = useRef<string | null>(null);
  const mutation = useRef<{ memoryId: string; token: number } | null>(null);
  const pendingReload = useRef(false);
  const lifecycle = useRef(0);

  const load = useCallback(async (force = false) => {
    if (!memoryId) return;
    if (mutation.current?.memoryId === memoryId) { pendingReload.current = true; return; }
    const version = ++generation.current;
    controller.current?.abort();
    const request = new AbortController();
    controller.current = request;
    const active = () => !request.signal.aborted && version === generation.current;
    setBusy(true); setError("");
    try {
      let next = force
        ? await memoryPost<MiraInsights>({ op: "insights-refresh", memory_id: memoryId })
        : await memoryGet<MiraInsights>("insights", { memory_id: memoryId }, request.signal);
      if (!active()) return;
      setData(next);
      // A new turn can arrive while another generation is running. Follow it through
      // to the latest context instead of leaving the new conversation on an old result.
      const deadline = Date.now() + 150_000;
      while ((next.status === "refreshing" || (next.stale && next.status !== "error")) && Date.now() < deadline) {
        if (next.status === "refreshing") {
          await new Promise<void>((resolve) => {
            const done = () => { clearTimeout(timer); request.signal.removeEventListener("abort", done); resolve(); };
            const timer = setTimeout(done, 1500);
            request.signal.addEventListener("abort", done, { once: true });
          });
          if (!active()) return;
          next = await memoryGet<MiraInsights>("insights", { memory_id: memoryId }, request.signal);
        } else {
          next = await memoryPost<MiraInsights>({ op: "insights-refresh", memory_id: memoryId });
        }
        if (!active()) return;
        setData(next);
      }
      if (next.status === "error") setError(next.error || "Insights could not be refreshed. You can try again.");
      if (next.status === "refreshing") setError("Insights are still being prepared. Refresh again in a moment.");
    } catch (e) {
      if (active()) setError(e instanceof Error ? e.message : "Insights could not be loaded.");
    } finally { if (active()) setBusy(false); }
  }, [memoryId]);

  const cancelCurrent = useCallback(() => {
    ++generation.current; ++lifecycle.current; controller.current?.abort(); currentId.current = null;
  }, []);

  useEffect(() => {
    ++lifecycle.current;
    currentId.current = memoryId;
    if (previousId.current !== memoryId) {
      setData(null); setError(""); setUpdatingTodo(null); setUpdatingKnowledge(null); setUpdatingSchedule(null); setUpdatingScheduleConflict(null); pendingReload.current = false;
    }
    previousId.current = memoryId;
    if (memoryId) void load();
    else setBusy(false);
    return cancelCurrent;
  }, [memoryId, refreshKey, load, cancelCurrent]);

  const beginMutation = useCallback(() => {
    if (!memoryId || mutation.current?.memoryId === memoryId) return null;
    const token = ++generation.current;
    const life = lifecycle.current;
    mutation.current = { memoryId, token };
    controller.current?.abort(); // A read issued before this write must not restore an older state.
    setBusy(false); setError("");
    return { memoryId, token, life };
  }, [memoryId]);

  const finishMutation = useCallback((token: number) => {
    const ownsMutation = mutation.current?.token === token;
    if (ownsMutation) mutation.current = null;
    if (ownsMutation && currentId.current === memoryId) {
      setUpdatingTodo(null); setUpdatingKnowledge(null); setUpdatingSchedule(null); setUpdatingScheduleConflict(null);
      if (pendingReload.current) { pendingReload.current = false; void load(); }
    }
  }, [memoryId, load]);

  const updateTodo = useCallback(async (todo: MiraTodo, status: MiraTodo["status"]) => {
    if (!memoryId || mutation.current?.memoryId === memoryId) return;
    const token = beginMutation();
    if (!token) return;
    const active = () => currentId.current === memoryId && lifecycle.current === token.life;
    setUpdatingTodo(todo.id);
    try {
      const next = await memoryPost<MiraInsights>({ op: "todo-update", memory_id: memoryId, todo_id: todo.id, status });
      if (active()) { setData(next); if (next.stale && next.status !== "error") pendingReload.current = true; }
    } catch (e) { if (active()) setError(e instanceof Error ? e.message : "The TODO could not be updated."); }
    finally { finishMutation(token.token); }
  }, [memoryId, beginMutation, finishMutation]);

  const updateSchedule = useCallback(async (item: MiraSchedule, status: MiraSchedule["status"]) => {
    if (!memoryId || mutation.current?.memoryId === memoryId) return;
    const token = beginMutation();
    if (!token) return;
    const active = () => currentId.current === memoryId && lifecycle.current === token.life;
    setUpdatingSchedule(item.id);
    try {
      const next = await memoryPost<MiraInsights>({ op: "schedule-update", memory_id: memoryId, schedule_id: item.id, status });
      if (active()) { setData(next); if (next.stale && next.status !== "error") pendingReload.current = true; }
    } catch (e) { if (active()) setError(e instanceof Error ? e.message : "The schedule could not be updated."); }
    finally { finishMutation(token.token); }
  }, [memoryId, beginMutation, finishMutation]);

  const resolveScheduleConflict = useCallback(async (update: ScheduleConflict, optionId: string, date?: string) => {
    if (!memoryId || mutation.current?.memoryId === memoryId) return;
    const token = beginMutation();
    if (!token) return;
    const active = () => currentId.current === memoryId && lifecycle.current === token.life;
    setUpdatingScheduleConflict(update.id);
    try {
      const next = await memoryPost<MiraInsights>({ op: "schedule-resolve", memory_id: memoryId,
        update_id: update.id, option_id: optionId, ...(date ? { date } : {}) });
      if (active()) setData(next);
    } catch (e) { if (active()) setError(e instanceof Error ? e.message : "The schedule could not be adjusted."); }
    finally { finishMutation(token.token); }
  }, [memoryId, beginMutation, finishMutation]);

  const resolveKnowledge = useCallback(async (
    update: KnowledgeUpdate,
    resolution: "applied" | "dismissed",
    optionId?: string,
    custom?: { subject: string; predicate: string; object: string },
  ) => {
    if (!memoryId || mutation.current?.memoryId === memoryId) return;
    const token = beginMutation();
    if (!token) return;
    const active = () => currentId.current === memoryId && lifecycle.current === token.life;
    setUpdatingKnowledge(update.id);
    try {
      const next = await memoryPost<MiraInsights>({
        op: "knowledge-update", memory_id: memoryId, update_id: update.id, resolution,
        ...(optionId ? { option_id: optionId } : {}), ...(custom ? { custom } : {}),
      });
      if (active()) { setData(next); if (next.stale && next.status !== "error") pendingReload.current = true; }
    } catch (e) { if (active()) setError(e instanceof Error ? e.message : "The memory update could not be applied."); }
    finally { finishMutation(token.token); }
  }, [memoryId, beginMutation, finishMutation]);

  return {
    data, busy, error, updatingTodo, updatingKnowledge, updatingSchedule, updatingScheduleConflict,
    refresh: () => load(true), updateTodo, updateSchedule, resolveKnowledge, resolveScheduleConflict,
  };
}
export type MiraInsightsState = ReturnType<typeof useMiraInsights>;
