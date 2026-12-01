"use client";

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import type { CommunityCrop, CommunityEdge, CommunityNote } from '@/lib/evidence-notes';
import type { RecordSelection } from '@/lib/memory-api';
import { communityScene } from '@/lib/memory-scene';
import { COMMUNITY_IMAGE_ZOOM } from '@/lib/graph-style';
import { MemoryGraphCanvas } from './StoredMemoryGraph';
import type { PreviewImage } from './ImageLightbox';

function CommunityDialog({ children, onClose }: { children: ReactNode; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    element?.showModal();
    return () => { element?.close(); if (previous?.isConnected) previous.focus(); };
  }, []);
  return createPortal(<dialog ref={dialog} aria-label="Expanded background evidence" onCancel={(event) => { event.preventDefault(); onClose(); }}
    onClick={(event) => {
      if (event.target !== event.currentTarget) return;
      const box = event.currentTarget.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) onClose();
    }} className="m-auto h-[92dvh] max-h-none w-[96vw] max-w-[1600px] overflow-hidden rounded-2xl border border-paper-line bg-white p-0 text-[#27272A] shadow-2xl backdrop:bg-black/45">
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex shrink-0 items-center justify-between gap-4 border-b border-paper-line px-5 py-3">
        <h2 className="text-[14px] font-medium">Background evidence</h2>
        <button type="button" autoFocus onClick={onClose} className="rounded-lg border border-paper-line px-3 py-1.5 text-[12px] text-[#52525B] hover:bg-[#F4F4F5]">Close</button>
      </header>
      <div className="min-h-0 flex-1 p-3">{children}</div>
    </div>
  </dialog>, document.body);
}


/** Background and MMKG share their actual layout, canvas, hit testing and camera controls. */
export function CommunityGraph({ note, edges, crops, memoryId, onImage }: {
  note: CommunityNote; edges: CommunityEdge[];
  crops: Record<string, CommunityCrop[]>;
  memoryId: string | null; onImage: (image: PreviewImage) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const expandButton = useRef<HTMLButtonElement>(null);
  const close = () => { setExpanded(false); requestAnimationFrame(() => expandButton.current?.focus()); };
  const [selection, setSelection] = useState<RecordSelection | null>(null);
  const scene = useMemo(() => communityScene(note.entities, edges, crops),
    [note.entities, edges, crops]);
  const identity = `${memoryId ?? 'none'}:background:${note.entities.map((node) => node.id).join('|')}:${edges.map((edge) => edge.id).join('|')}`;
  useEffect(() => { setSelection(null); }, [identity]);
  const graph = (large: boolean) => <MemoryGraphCanvas scene={scene} memoryId={memoryId}
    selection={selection} onSelect={setSelection} imageZoom={large ? COMMUNITY_IMAGE_ZOOM : 0} imagePixels={large ? undefined : 28} thumbnailAbove={!large}
    labelsVisible={large} labelZoom={1.2} connectEdges readOnly onImage={onImage}
    cameraKey={`${identity}:${large ? 'expanded' : 'inline'}`} className={large ? 'h-full min-h-0' : 'h-[420px]'}
    toolbar={!large && <button ref={expandButton} type="button" aria-haspopup="dialog" onClick={() => setExpanded(true)}
      className="border-l border-[#D4D6D8] px-2 text-[10px] text-[#4F5359]">Expand</button>} />;
  return <div>
    <div className="h-[420px]">{!expanded && graph(false)}</div>
    {expanded && <CommunityDialog onClose={close}>{graph(true)}</CommunityDialog>}
  </div>;
}
