import { NextRequest, NextResponse } from "next/server";
import { mkdir, readFile, unlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { bridge as run, response, root, type BridgeResult } from "@/lib/bridge";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const incoming = path.join(root, "runs", "console-memories", "incoming");
const limit = 512 * 1024 * 1024;
const bridge = (request: Record<string, unknown>): Promise<BridgeResult> => run("mira_mem.web_memory", request);

export async function GET(request: NextRequest) {
  try {
    const params = Object.fromEntries(request.nextUrl.searchParams);
    if (!["list", "info", "graph", "record", "job", "asset", "export", "service", "demo", "insights", "sessions", "session-history", "search", "models"].includes(params.op)) return NextResponse.json({ ok: false, error: "Unknown operation" }, { status: 400 });
    const result = await bridge(params);
    if (result.ok && (params.op === "asset" || params.op === "export")) {
      const file = result.data as { path: string; type?: string; filename?: string };
      return new NextResponse(await readFile(file.path), { headers: {
        "Content-Type": file.type ?? "application/zip", "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...(file.filename ? { "Content-Disposition": `attachment; filename="${file.filename}"` } : {}),
      } });
    }
    return response(result);
  } catch (error) { return response({ ok: false, error: error instanceof Error ? error.message : "Memory request failed", status: 500 }); }
}

const imageTypes = [".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"];

export async function POST(request: NextRequest) {
  const uploads: string[] = [];
  async function save(file: File, extension: string) {
    await mkdir(incoming, { recursive: true });
    const target = path.join(incoming, randomUUID() + extension);
    uploads.push(target);
    await writeFile(target, Buffer.from(await file.arrayBuffer()));
    return target;
  }
  try {
    const origin = request.headers.get("origin");
    if (origin && new URL(origin).host !== request.headers.get("host")) return NextResponse.json({ ok: false, error: "Cross-origin writes are not allowed" }, { status: 403 });
    if (request.headers.get("content-type")?.includes("multipart/form-data")) {
      if (Number(request.headers.get("content-length")) > limit + 1024 * 1024) return response({ ok: false, error: "Upload limit is 512 MB", status: 413 });
      const form = await request.formData();
      const op = form.get("op");
      if (op === "ask") {
        const files = form.getAll("images").filter((item): item is File => typeof item !== "string");
        if (files.length > 8) return response({ ok: false, error: "Attach at most 8 images", status: 413 });
        const images = [];
        for (const image of files) {
          const extension = path.extname(image.name).toLowerCase();
          if (!imageTypes.includes(extension) || !image.size || image.size > 10 * 1024 * 1024) return response({ ok: false, error: `${image.name}: choose a JPG, PNG, WebP, GIF or AVIF image under 10 MB`, status: 422 });
          images.push({ path: await save(image, extension), name: image.name });
        }
        return response(await bridge({ op, memory_id: form.get("memory_id"), question: String(form.get("question") ?? ""), date: form.get("date"), session_id: form.get("session_id"), model: form.get("model") || null, images }));
      }
      if (op === "search") {
        const files = form.getAll("image").filter((item): item is File => typeof item !== "string");
        if (files.length > 1) return response({ ok: false, error: "Attach one image to search", status: 422 });
        let image_path: string | null = null;
        if (files[0]) {
          const image = files[0];
          const extension = path.extname(image.name).toLowerCase() || ".png";
          if (!imageTypes.includes(extension) || !image.size || image.size > 10 * 1024 * 1024) return response({ ok: false, error: "Choose a JPG, PNG, WebP, GIF or AVIF image under 10 MB", status: 422 });
          image_path = await save(image, extension);
        }
        return response(await bridge({ op, memory_id: form.get("memory_id"), mode: "images", query: String(form.get("query") ?? ""), scope: form.get("scope") || "both", image_path }));
      }
      const file = form.get("file");
      if (!["import-memory", "import-history"].includes(String(op)) || !file || typeof file === "string") return response({ ok: false, error: "Choose a file to import", status: 400 });
      if (!file.size || file.size > limit) return response({ ok: false, error: "Choose a nonempty file smaller than 512 MB", status: 413 });
      const extension = path.extname(file.name).toLowerCase();
      if (!(op === "import-memory" ? [".zip", ".sqlite3", ".db"] : [".json", ".zip"]).includes(extension)) return response({ ok: false, error: "Unsupported file format", status: 422 });
      return response(await bridge({ op, path: await save(file, extension), name: form.get("name") || file.name, date: form.get("date") || null, group: form.get("group") || null }));
    }
    const body = await request.json();
    if (!["revise", "replay", "ask", "demo-open", "insights-refresh", "todo-update", "schedule-update", "knowledge-update", "session-create", "session-title", "session-select", "schedule-resolve", "model-select"].includes(body.op)) return response({ ok: false, error: "Unsupported operation", status: 400 });
    return response(await bridge(body));
  } catch (error) { return response({ ok: false, error: error instanceof Error ? error.message : "Memory request failed", status: 500 }); }
  // Accepted chat images were moved into the memory; anything left in incoming is removed.
  finally { await Promise.all(uploads.map((file) => unlink(file).catch(() => {}))); }
}
