import type { RetrievalEvidence } from "./evidence-notes";

export type StepStatus = "pending" | "active" | "done" | "skipped";

export interface StepState {
  status: StepStatus;
  ms?: number;
}

export interface PipelineState {
  routing: StepState;
  factual: StepState;
  background: StepState;
  organize: StepState;
  generate: StepState;
  update: StepState;
}

export type EvidenceKind = "factual" | "background";

export interface ChatMessage {
  id: string;
  role: "user" | "agent";
  text: string;
  time: string;
  evidenceIds?: string[];
  /** Preserve the source of this answer when later questions replace the live evidence panel. */
  retrievalEvidence?: RetrievalEvidence;
  evidenceJobId?: string;
  /** Reader explanation shown under the answer */
  detail?: string;
  streaming?: boolean;
  images?: ChatImage[];
}

export type ChatImage = { id: string; name: string; src: string; file?: File };

/** Switchable memory methods: ours + baselines */
export const METHODS: string[] = ["IMAGO", "MMA", "M2A", "Omni-SimpleMem", "VisualMem"];

export const IDLE_PIPELINE: PipelineState = {
  routing: { status: "pending" }, factual: { status: "pending" },
  background: { status: "pending" }, organize: { status: "pending" },
  generate: { status: "pending" }, update: { status: "pending" },
};
