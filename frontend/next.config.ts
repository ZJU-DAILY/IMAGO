import type { NextConfig } from "next";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

// Stable across build/start paths, and changed whenever the delivered interface changes.
const fingerprint = createHash("sha256");
const root = process.cwd();
function include(directory: string) {
  for (const entry of readdirSync(path.join(root, directory), { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    if (entry.name.startsWith(".")) continue;
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) include(file);
    else if (entry.isFile()) fingerprint.update(file).update(readFileSync(path.join(root, file)));
  }
}
include("src");
include("public");
include("postcss");
for (const file of ["next.config.ts", "postcss.config.mjs", "tailwind.config.ts"]) {
  fingerprint.update(file).update(readFileSync(path.join(root, file)));
}
const appVersion = fingerprint.digest("hex").slice(0, 16);

const nextConfig: NextConfig = {
  // Origins other than localhost that may load the dev server, comma-separated in MIRA_DEV_ORIGINS.
  allowedDevOrigins: (process.env.MIRA_DEV_ORIGINS ?? "").split(",").map((origin) => origin.trim()).filter(Boolean),
  env: { NEXT_PUBLIC_APP_VERSION: appVersion },
  generateBuildId: async () => appVersion,
};

export default nextConfig;
