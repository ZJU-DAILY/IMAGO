import { memoryAsset, memoryGet, memoryPost, type ChatSession, type SessionHistory } from "./memory-api";
import { buildNotes, evidenceForSession } from "./evidence-notes";
import type { ChatMessage } from "./mock";

export type SessionListing = { sessions: ChatSession[]; active_session_id?: string | null };
export async function fetchSessions(memoryId: string): Promise<SessionListing> {
  return memoryGet<SessionListing>("sessions", { memory_id: memoryId });
}

let selectionWrites: Promise<unknown> = Promise.resolve();
export function selectSession(memoryId: string, sessionId: string): Promise<unknown> {
  // Keep rapid selections in user order even when individual requests have different latency.
  const next = selectionWrites.catch(() => undefined).then(() => memoryPost({
    op: "session-select", memory_id: memoryId, session_id: sessionId,
  }));
  selectionWrites = next;
  return next;
}

export async function createSession(memoryId: string, title?: string): Promise<ChatSession> {
  const result = await memoryPost<{ session: ChatSession }>({ op: "session-create", memory_id: memoryId, ...(title ? { title } : {}) });
  return result.session;
}

export async function fetchSessionHistory(memoryId: string, sessionId: string): Promise<SessionHistory> {
  return memoryGet<SessionHistory>("session-history", { memory_id: memoryId, session_id: sessionId });
}

export async function requestSessionTitle(memoryId: string, sessionId: string): Promise<ChatSession | null> {
  try {
    const result = await memoryPost<{ session: ChatSession }>({ op: "session-title", memory_id: memoryId, session_id: sessionId });
    return result.session;
  } catch {
    return null;
  }
}

export function historyMessages(history: SessionHistory, memoryId: string): ChatMessage[] {
  return history.messages.map((message) => {
    const evidence = evidenceForSession(message.evidence ?? null, history.session.id);
    const notes = buildNotes(evidence);
    return {
      id: message.id, role: message.role, text: message.text, time: message.date,
      ...(evidence ? { retrievalEvidence: evidence, evidenceJobId: message.evidence_job_id,
        evidenceIds: [...notes.factual.filter((note) => note.used), ...notes.background].map((note) => note.id) } : {}),
      images: message.images.map((image) => ({ id: image.id, name: image.id, src: image.src ?? memoryAsset(memoryId, image.id) })),
    };
  });
}
