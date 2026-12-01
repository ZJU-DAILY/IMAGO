import type { MemoryJob } from "./memory-api";
import { IDLE_PIPELINE, type PipelineState } from "./mock";

const ms = (seconds?: number | null) => (seconds == null ? undefined : Math.round(seconds * 1000));

/** Pipeline steps of a console QA job, from its status and the evidence it reported. */
export function pipelineFromJob(job: MemoryJob | null | undefined): PipelineState {
  if (!job || job.action !== "ask") return IDLE_PIPELINE;
  const failed = job.status === "failed";
  const evidence = job.result?.evidence;
  if (!evidence) return { ...IDLE_PIPELINE, routing: { status: failed ? "pending" : "active" } };
  const { executed_route: route, timing } = evidence;
  const answered = !!job.result?.answer;
  return {
    routing: { status: "done", ms: ms(timing.planner) },
    factual: route === "context" ? { status: "skipped" } : { status: "done", ms: ms(timing.retrieval - (timing.echo ?? 0)) },
    background: route === "fact" ? { status: "skipped" } : { status: "done", ms: ms(timing.echo) },
    organize: { status: "done" },
    generate: answered ? { status: "done", ms: ms(timing.reader) } : { status: failed ? "pending" : "active" },
    update: { status: job.status === "completed" ? "done" : "pending" },
  };
}
