import { NextRequest, NextResponse } from "next/server";
import { mkdir, readFile, unlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { BASELINES } from "@/lib/baseline";
import { bridge as run, response, root, type BridgeResult } from "@/lib/bridge";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const limit = 512 * 1024 * 1024;
// The baselines served by baselines.web_memory; each keeps its memories under runs/console-memories/<method>.
const methods = Object.values(BASELINES);
const bridge = (request: Record<string, unknown>): Promise<BridgeResult> => run("baselines.web_memory", request);
const badMethod = () => NextResponse.json({ ok: false, error: "Unknown memory method" }, { status: 400 });

export async function GET(request: NextRequest) {
  try {
    const params = Object.fromEntries(request.nextUrl.searchParams);
    if (!methods.includes(params.method)) return badMethod();
    if (!["list", "info", "structure", "job", "asset", "export", "service"].includes(params.op)) return NextResponse.json({ ok: false, error: "Unknown operation" }, { status: 400 });
    const result = await bridge(params);
    if (result.ok && (params.op === "asset" || params.op === "export")) {
      const file = result.data as { path: string; type?: string; filename?: string };
      return new NextResponse(await readFile(file.path), { headers: {
        "Content-Type": file.type ?? "application/zip", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        ...(file.filename ? { "Content-Disposition": `attachment; filename*=UTF-8''${encodeURIComponent(file.filename)}` } : {}),
      } });
    }
    return response(result);
  } catch (error) { return response({ ok: false, error: error instanceof Error ? error.message : "Memory request failed", status: 500 }); }
}

const imageTypes = [".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"];

export async function POST(request: NextRequest) {
  const uploads: string[] = [];
  let incoming = "";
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
      const op = String(form.get("op")), method = String(form.get("method"));
      if (!methods.includes(method)) return badMethod();
      incoming = path.join(root, "runs", "console-memories", method, "incoming");
      if (op === "ask") {
        const files = form.getAll("images").filter((item): item is File => typeof item !== "string");
        if (files.length > 8) return response({ ok: false, error: "Attach at most 8 images", status: 413 });
        const images = [];
        for (const image of files) {
          const extension = path.extname(image.name).toLowerCase();
          if (!imageTypes.includes(extension) || !image.size || image.size > 10 * 1024 * 1024) return response({ ok: false, error: `${image.name}: choose a JPG, PNG, WebP, GIF or AVIF image under 10 MB`, status: 422 });
          images.push({ path: await save(image, extension), name: image.name });
        }
        return response(await bridge({ method, op, memory_id: form.get("memory_id"), question: String(form.get("question") ?? ""), date: form.get("date"), images }));
      }
      const file = form.get("file");
      if (!["import-history", "import-memory"].includes(op) || !file || typeof file === "string") return response({ ok: false, error: "Choose a file to import", status: 400 });
      if (!file.size || file.size > limit) return response({ ok: false, error: "Choose a nonempty file smaller than 512 MB", status: 413 });
      const extension = path.extname(file.name).toLowerCase();
      if (!(op === "import-memory" ? [".zip"] : [".json", ".zip"]).includes(extension)) return response({ ok: false, error: "Unsupported file format", status: 422 });
      return response(await bridge({ method, op, path: await save(file, extension), name: form.get("name") || file.name, date: form.get("date") || null, group: form.get("group") || null }));
    }
    const body = await request.json();
    if (!methods.includes(body.method)) return badMethod();
    if (!["ingest", "ask"].includes(body.op)) return response({ ok: false, error: "Unsupported operation", status: 400 });
    return response(await bridge(body));
  } catch (error) { return response({ ok: false, error: error instanceof Error ? error.message : "Memory request failed", status: 500 }); }
  // Imported files are copied into their memory and question images moved into it; anything left in incoming is removed.
  finally { await Promise.all(uploads.map((file) => unlink(file).catch(() => {}))); }
}
