import { useCallback, useEffect, useRef, useState } from "react";
import { memoryGet, memoryPost } from "./memory-api";

/** A chat model configured on the server: llm.json (the default) or one file in llm-models/. */
export type ChatModel = {
  id: string; name: string; default: boolean; file: string;
  model?: string; provider?: string; provider_label?: string; vision?: boolean;
  /** ok: selectable; unsupported: lacks image input; invalid: the file cannot be used */
  status: "ok" | "unsupported" | "invalid";
  error?: string | null;
};
type Listing = { models: ChatModel[]; default: string; directory: string; selected: string | null };
/** The server's order (the default, then by file name) with the models that cannot be chosen moved to the end. */
const usableFirst = (models: ChatModel[]) => [...models.filter((m) => m.status === "ok"), ...models.filter((m) => m.status !== "ok")];

/** The server's model list, re-read on every refresh, and the selection of the open memory.
 * Without a memory the selection is local, e.g. for the next import. */
export function useChatModels(memoryId: string | null, memoryModel?: string | null) {
  const [models, setModels] = useState<ChatModel[]>([]);
  const [selected, setSelected] = useState<string>(memoryModel || "default");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const version = useRef(0);

  const refresh = useCallback(async () => {
    const current = ++version.current;
    setLoading(true); setError("");
    try {
      const listing = await memoryGet<Listing>("models", memoryId ? { memory_id: memoryId } : {});
      if (current !== version.current) return;
      setModels(usableFirst(listing.models));
      if (listing.selected) setSelected(listing.selected);
      else setSelected((old) => listing.models.some((m) => m.id === old && m.status === "ok") ? old : listing.default);
    } catch (e) {
      if (current === version.current) setError(e instanceof Error ? e.message : "Could not load the models");
    } finally { if (current === version.current) setLoading(false); }
  }, [memoryId]);

  useEffect(() => { setSelected(memoryModel || "default"); }, [memoryId, memoryModel]);
  useEffect(() => { void refresh(); }, [refresh]);

  const select = useCallback(async (id: string) => {
    setError("");
    if (!memoryId) { setSelected(id); return; }
    const previous = selected;
    setSelected(id); setSaving(true);
    try {
      const listing = await memoryPost<Listing>({ op: "model-select", memory_id: memoryId, model: id });
      setModels(usableFirst(listing.models));
      if (listing.selected) setSelected(listing.selected);
    } catch (e) {
      setSelected(previous);
      setError(e instanceof Error ? e.message : "Could not switch the model");
      void refresh();
    } finally { setSaving(false); }
  }, [memoryId, selected, refresh]);

  const current = models.find((m) => m.id === selected) ?? null;
  return { models, selected, current, loading, saving, error, refresh, select };
}
export type ChatModelsState = ReturnType<typeof useChatModels>;
