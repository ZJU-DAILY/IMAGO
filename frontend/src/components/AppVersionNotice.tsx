"use client";

import { useEffect, useState } from "react";

export function AppVersionNotice() {
  const [changed, setChanged] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let checking = false;
    async function check() {
      if (checking || document.visibilityState !== "visible") return;
      checking = true;
      try {
        const response = await fetch("/api/app-version", { cache: "no-store", signal: controller.signal });
        if (!response.ok) return;
        const data = await response.json() as { version?: string };
        if (data.version && process.env.NEXT_PUBLIC_APP_VERSION && data.version !== process.env.NEXT_PUBLIC_APP_VERSION) setChanged(true);
      } catch { /* Keep an offline or restarting application usable. */ }
      finally { checking = false; }
    }
    void check();
    const timer = setInterval(() => void check(), 30_000);
    const onFocus = () => void check();
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onFocus);
    return () => { controller.abort(); clearInterval(timer); window.removeEventListener("focus", onFocus); document.removeEventListener("visibilitychange", onFocus); };
  }, []);
  if (!changed) return null;
  return <aside role="status" className="fixed bottom-5 right-5 z-[70] flex max-w-sm items-center gap-4 rounded-xl border border-[#D4D4D8] bg-white px-4 py-3 text-[#3F3F46] shadow-lg">
    <div><p className="text-[12px] font-medium">An update is available.</p><p className="mt-1 text-[11px] text-[#71717A]">Reload when you’re ready to use the latest version.</p></div>
    <button type="button" onClick={() => window.location.reload()} className="shrink-0 rounded-lg bg-[#27272A] px-3 py-2 text-[11px] text-white">Reload</button>
  </aside>;
}
