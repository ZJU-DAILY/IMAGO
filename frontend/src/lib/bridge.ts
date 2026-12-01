import { spawn } from "node:child_process";
import path from "node:path";
import { NextResponse } from "next/server";

/** The repository root: the console runs from frontend/. */
export const root = path.resolve(process.cwd(), "..");
export type BridgeResult = { ok: boolean; data?: unknown; error?: string; status?: number };

/** One request to a Python memory bridge (python -m module), which reads JSON on stdin and answers on stdout. */
export async function bridge(module: string, request: Record<string, unknown>): Promise<BridgeResult> {
  return new Promise((resolve, reject) => {
    const process = spawn(path.join(root, ".venv", "bin", "python"), ["-m", module], {
      cwd: root, env: { ...global.process.env, PYTHONPATH: path.join(root, "src") }, stdio: ["pipe", "pipe", "pipe"],
    });
    let output = "";
    let error = "";
    const timer = setTimeout(() => { process.kill(); reject(new Error("Memory operation timed out. Reload to check its saved state before retrying.")); }, 180000);
    process.stdout.on("data", (chunk) => {
      output += chunk.toString();
      if (output.length > 64 * 1024 * 1024) { process.kill(); reject(new Error("Memory response is too large")); }
    });
    process.stderr.on("data", (chunk) => { error = (error + chunk.toString()).slice(-2000); });
    process.on("error", (cause) => { clearTimeout(timer); reject(cause); });
    process.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) { console.error("Memory bridge exited", module, code, error); reject(new Error("Memory service could not complete the operation")); return; }
      try { resolve(JSON.parse(output)); } catch { reject(new Error("Memory service returned an invalid response")); }
    });
    process.stdin.end(JSON.stringify(request));
  });
}

export function response(result: BridgeResult) {
  return NextResponse.json(result, { status: result.ok ? 200 : result.status ?? 500, headers: { "Cache-Control": "no-store" } });
}
