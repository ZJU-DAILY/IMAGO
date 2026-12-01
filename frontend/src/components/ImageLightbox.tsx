"use client";

import { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';

export type PreviewImage = { src: string; caption: string };
export function ImageLightbox({ image, onClose }: { image: PreviewImage; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return createPortal(<dialog ref={dialog} aria-label="Image preview" onCancel={(e) => { e.preventDefault(); onClose(); }} className="m-auto h-[min(92dvh,64rem)] max-h-[92dvh] w-[min(1100px,92vw)] max-w-none overflow-hidden rounded-2xl border border-[#D3D5D7] bg-[#F2F3F4] p-0 text-[#111C31] backdrop:bg-black/85">
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex shrink-0 items-start justify-between gap-3 border-b border-[#DADBDD] px-3 py-3 sm:px-5">
        <p className="max-h-[min(22dvh,10rem)] min-w-0 flex-1 overflow-y-auto overscroll-contain pr-1 text-[13px] [overflow-wrap:anywhere]">{image.caption}</p>
        <button type="button" aria-label="Close image" onClick={onClose} className="shrink-0 rounded-lg border border-[#D3D5D7] px-3 py-1.5 text-[12px] hover:bg-[#E4E5E7]">Close</button>
      </header>
      <div className="min-h-0 flex-1 overflow-hidden bg-[#F5F6F7]">
        {/* Blob uploads and local evidence fixtures do not use the image optimizer. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={image.src} alt={image.caption} className="h-full w-full object-contain" />
      </div>
    </div>
  </dialog>, document.body);
}
