"use client";

/** A thin progress bar: filled to value (0–1) when it is known, a moving stripe otherwise. */
export function Progress({ label, detail, value, className = "" }: { label: string; detail?: string; value: number | null; className?: string }) {
  return <div className={className} role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={value == null ? undefined : Math.round(value * 100)}>
    <div className="mb-1.5 flex justify-between gap-2 text-[11px] text-[#1D3352]"><span>{label}</span>{detail && <span>{detail}</span>}</div>
    <div className="h-1.5 overflow-hidden rounded bg-[#DCDEE0]">
      {value == null ? <div className="progress-moving h-full w-1/3 rounded bg-[#81C9B3]" />
        : <div className="h-full rounded bg-[#81C9B3] transition-[width] duration-300" style={{ width: `${Math.max(3, value * 100)}%` }} />}
    </div>
  </div>;
}
