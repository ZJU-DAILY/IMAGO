"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

export function GraphViewport({ children, width, height, expanded = false, resetKey = "", focus, fit = false, viewHeight = 420, surface = "grid" }: {
  children: ReactNode | ((scale: number) => ReactNode); width: number; height: number; expanded?: boolean; resetKey?: string;
  focus?: { x: number; y: number; width: number; height: number };
  /** Start (and reset) with the whole content centred, scaled down only when it does not fit. */
  fit?: boolean; viewHeight?: number; surface?: "grid" | "plain";
}) {
  const host = useRef<HTMLDivElement>(null);
  const [transform, setTransform] = useState({ x: 20, y: 20, scale: 1 });
  const current = useRef(transform);
  const dragging = useRef<{ pointer: number; x: number; y: number; baseX: number; baseY: number } | null>(null);
  const [isDragging, setDragging] = useState(false);
  current.current = transform;

  const zoom = useCallback((factor: number, x: number, y: number) => {
    setTransform((before) => {
      const scale = Math.max(0.08, Math.min(4, before.scale * factor));
      const ratio = scale / before.scale;
      return { scale, x: x - (x - before.x) * ratio, y: y - (y - before.y) * ratio };
    });
  }, []);

  const home = useCallback(() => {
    const box = host.current?.getBoundingClientRect();
    if (!fit || !box) return { x: 20, y: 20, scale: 1 };
    if (box.width <= 0 || box.height <= 0) return current.current;
    const scale = Math.max(surface === "plain" ? 0.08 : 0.3, Math.min(1, (box.width - 24) / width, (box.height - 24) / height));
    return { scale, x: (box.width - width * scale) / 2, y: Math.max(12, (box.height - height * scale) / 2) };
  }, [fit, width, height, surface]);
  useLayoutEffect(() => { setTransform(home()); }, [resetKey, home]);
  useEffect(() => {
    const element = host.current;
    if (!element || surface !== "plain") return;
    let previous = { width: 0, height: 0 };
    const observer = new ResizeObserver(([entry]) => {
      const box = entry.contentRect;
      if (box.width <= 0 || box.height <= 0) return;
      if (!previous.width) setTransform(home());
      else {
        const dx = (box.width - previous.width) / 2, dy = (box.height - previous.height) / 2;
        setTransform((before) => ({ ...before, x: before.x + dx, y: before.y + dy }));
      }
      previous = { width: box.width, height: box.height };
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [home, surface]);
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      const box = element.getBoundingClientRect();
      zoom(Math.exp(-event.deltaY * 0.0015), event.clientX - box.left, event.clientY - box.top);
    };
    element.addEventListener("wheel", wheel, { passive: false });
    return () => element.removeEventListener("wheel", wheel);
  }, [zoom]);

  function centerZoom(factor: number) {
    const box = host.current?.getBoundingClientRect();
    if (box) zoom(factor, box.width / 2, box.height / 2);
  }

  function locate() {
    const box = host.current?.getBoundingClientRect();
    if (!focus || !box) return;
    const scale = Math.max(0.08, Math.min(1, (box.width - 100) / Math.max(100, focus.width), (box.height - 120) / Math.max(100, focus.height)));
    setTransform({ scale, x: box.width / 2 - (focus.x + focus.width / 2) * scale, y: box.height / 2 - (focus.y + focus.height / 2) * scale });
  }

  return <div className={`relative overflow-hidden rounded-lg border border-[#DADBDD] ${surface === "plain" ? "bg-white" : "bg-[#F2F2F3]"} ${expanded ? "h-full min-h-0" : ""}`} style={expanded ? undefined : { height: viewHeight }}>
    <div ref={host} aria-label="Memory graph canvas" tabIndex={0} data-small-scale={transform.scale < 0.55}
      className={`absolute inset-0 touch-none select-none overflow-hidden outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#B7A58F] data-[small-scale=true]:[&_[data-node-label]]:hidden ${isDragging ? "cursor-grabbing" : "cursor-grab"}`}
      style={surface === "grid" ? { backgroundImage: "radial-gradient(#0000001a 1px, transparent 1px)", backgroundSize: "20px 20px" } : undefined}
      onPointerDown={(event) => {
        if (event.button !== 0 || (event.target as Element).closest('[role="button"], button, input')) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        dragging.current = { pointer: event.pointerId, x: event.clientX, y: event.clientY, baseX: current.current.x, baseY: current.current.y };
        setDragging(true);
      }}
      onPointerMove={(event) => {
        const drag = dragging.current;
        if (!drag || drag.pointer !== event.pointerId) return;
        setTransform((old) => ({ ...old, x: drag.baseX + event.clientX - drag.x, y: drag.baseY + event.clientY - drag.y }));
      }}
      onPointerUp={() => { dragging.current = null; setDragging(false); }}
      onPointerCancel={() => { dragging.current = null; setDragging(false); }}
      onKeyDown={(event) => {
        if (event.target !== event.currentTarget) return;
        if (event.key === "+" || event.key === "=") { event.preventDefault(); centerZoom(1.2); }
        else if (event.key === "-") { event.preventDefault(); centerZoom(1 / 1.2); }
        else if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) {
          event.preventDefault();
          setTransform((old) => ({ ...old, x: old.x + (event.key === "ArrowLeft" ? 50 : event.key === "ArrowRight" ? -50 : 0), y: old.y + (event.key === "ArrowUp" ? 50 : event.key === "ArrowDown" ? -50 : 0) }));
        }
      }}>
      <div data-graph-transform style={{ position: "absolute", width, height, transformOrigin: "0 0", transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})` }}>{typeof children === "function" ? children(transform.scale) : children}</div>
    </div>
    <div className="absolute bottom-3 left-3 flex max-w-[calc(100%_-_24px)] flex-wrap items-center gap-1 rounded-lg border border-[#D4D6D8] bg-[#F4F4F5]/95 p-1 shadow-lg">
      <button type="button" aria-label="Zoom out" onClick={() => centerZoom(1 / 1.25)} className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded leading-none text-[#162A47] hover:bg-[#E0E1E3]"><svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" className="h-4 w-4"><path d="M3 8h10" /></svg></button>
      <span className="inline-flex h-8 min-w-[3.5rem] shrink-0 items-center justify-center px-1 text-center font-mono text-[10px] leading-none tabular-nums text-[#595D64]">{Math.round(transform.scale * 100)}%</span>
      <button type="button" aria-label="Zoom in" onClick={() => centerZoom(1.25)} className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded leading-none text-[#162A47] hover:bg-[#E0E1E3]"><svg aria-hidden="true" focusable="false" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" className="h-4 w-4"><path d="M3 8h10M8 3v10" /></svg></button>
      <button type="button" onClick={() => setTransform(home())} className="ml-1 border-l border-[#D4D6D8] px-2 text-[10px] text-[#4F5359]">Reset view</button>
      {focus && <button type="button" onClick={locate} className="border-l border-[#D4D6D8] px-2 text-[10px] text-[#0E3361]">Locate selection</button>}
    </div>
  </div>;
}
