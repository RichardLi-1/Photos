import { useEffect, useState } from "react";
import { Glass } from "./Glass";

export type ToastData = { id: number; text: string; undo?: () => void; error?: boolean };

const SHOW_MS = 6000, ERROR_MS = 9000;
const MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform);

/**
 * A short glass note above the search pill after a change ("Moved 3 photos to Recently deleted"), with Undo. It goes
 * after a few seconds, but waits while the pointer or focus is on it; Cmd/Ctrl+Z also undoes (outside text fields).
 * Screen readers hear it through App's live region, so this element isn't one.
 */
export function Toast({ toast, onDone }: { toast: ToastData; onDone: () => void }) {
  const [held, setHeld] = useState(0);  // pointer and/or focus on it
  const { undo } = toast;

  useEffect(() => {
    if (held) return;
    const t = setTimeout(onDone, toast.error ? ERROR_MS : SHOW_MS);
    return () => clearTimeout(t);
  }, [toast, held, onDone]);

  useEffect(() => {
    if (!undo) return;
    const key = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() !== "z" || !(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey || e.defaultPrevented) return;
      const a = document.activeElement;
      if (a instanceof HTMLInputElement || a instanceof HTMLTextAreaElement || (a as HTMLElement | null)?.isContentEditable) return;
      e.preventDefault();
      undo();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [undo]);

  const hold = (d: number) => () => setHeld((h) => Math.max(0, h + d));
  return (
    <div onPointerEnter={hold(1)} onPointerLeave={hold(-1)} onFocus={hold(1)} onBlur={hold(-1)}
      className="pointer-events-auto max-w-full transition-[opacity,translate] duration-200 starting:translate-y-1.5 starting:opacity-0 motion-reduce:transition-none">
      <Glass variant="regular" refract={false} frost={12}
        className="flex max-w-full items-center gap-3 py-2 pl-4 pr-2 text-[14px] text-black/85 dark:text-white/90">
        {toast.error && <span aria-hidden className="size-2 shrink-0 rounded-full bg-red-500" />}
        <span className="min-w-0 truncate py-1">{toast.text}</span>
        {undo ? (
          <button onClick={undo} title={MAC ? "Undo (⌘Z)" : "Undo (Ctrl+Z)"}
            className="shrink-0 rounded-full px-3 py-1 text-[14px] font-medium text-accent outline-none hover:bg-black/[0.05] focus-visible:ring-2 focus-visible:ring-accent dark:hover:bg-white/10">
            Undo
          </button>
        ) : (
          <button onClick={onDone} aria-label="Dismiss"
            className="shrink-0 rounded-full p-1.5 text-black/55 outline-none hover:bg-black/[0.05] focus-visible:ring-2 focus-visible:ring-accent dark:text-white/60 dark:hover:bg-white/10">
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden><path d="M3 3l6 6M9 3l-6 6" /></svg>
          </button>
        )}
      </Glass>
    </div>
  );
}
