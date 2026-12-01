import { useEffect, useRef, useState } from "react";
import { Glass } from "./Glass";

// The newest GitHub release's disk image. desktop/macos/scripts/build.sh keeps the file name fixed, so this link
// follows every release without a web deploy.
export const MAC_DMG = "https://github.com/RichardLi-1/Photos/releases/latest/download/PhotoSearch-macOS.dmg";
const RELEASES = "https://github.com/RichardLi-1/Photos/releases/latest";

// Phones and tablets can't run it (iPadOS Safari says "Macintosh", but has touch points).
const NOT_A_MAC = typeof navigator !== "undefined" &&
  (/iPhone|iPad|iPod|Android/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1));

/**
 * "Download for Mac": a blue pill in the top-right corner. Clicking starts the DMG download and opens a short card on
 * how to open it, since the app is signed ad hoc and macOS blocks its first launch until you click Open Anyway.
 * On a phone it only opens the card, which says to come back on a Mac.
 */
export function MacDownload() {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLAnchorElement>(null);

  useEffect(() => {
    if (!open) return;
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { setOpen(false); button.current?.focus({ preventScroll: true }); } };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [open]);

  return (
    <div className="fixed top-[calc(max(12px,env(safe-area-inset-top))+10px)] right-[calc(max(12px,env(safe-area-inset-right))+10px)] z-[35] flex flex-col items-end gap-2">
      <a ref={button} href={MAC_DMG} aria-expanded={open} aria-controls="mac-download-help"
        onClick={(e) => { if (NOT_A_MAC) e.preventDefault(); setOpen(true); }}
        title="Apple silicon, macOS 15 or later, about 700 MB"
        className="flex h-9 shrink-0 items-center gap-1.5 rounded-full bg-accent pr-4 pl-3 text-sm font-semibold text-white shadow-[0_8px_24px_-8px_rgba(10,132,255,0.7)] outline-none transition hover:brightness-110 focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 active:brightness-95 dark:focus-visible:ring-offset-black">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
          <path d="M12 4v11" /><path d="m7 10.5 5 5 5-5" /><path d="M5 19.5h14" />
        </svg>
        Download for Mac
      </a>
      {open && (
        <Glass id="mac-download-help" variant="regular" radius={20} refract={false} role="region" aria-label="Opening Photo Search"
          className="w-[min(340px,calc(100vw-24px))] p-4 pr-10 text-[13px] leading-snug text-ink transition-[opacity,translate] duration-200 starting:-translate-y-1 starting:opacity-0 motion-reduce:transition-none">
          <button onClick={() => { setOpen(false); button.current?.focus({ preventScroll: true }); }} aria-label="Close" title="Close"
            className="absolute top-3 right-3 grid size-6 place-items-center rounded-full text-ink/60 outline-none hover:bg-black/[0.06] hover:text-ink focus-visible:ring-2 focus-visible:ring-accent dark:hover:bg-white/10">
            <svg width="12" height="12" viewBox="0 0 12 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden><path d="M2 2l8 8M10 2l-8 8" /></svg>
          </button>
          {NOT_A_MAC ? (
            <>
              <p className="font-semibold">Photo Search runs on a Mac</p>
              <p className="mt-1.5">It needs a Mac with Apple silicon and macOS 15 or later. Open this page on your Mac to download it.</p>
            </>
          ) : (
            <>
              <p className="font-semibold">Your download is starting</p>
              <ol className="mt-2 list-decimal space-y-1.5 pl-4.5">
                <li>Open <b>PhotoSearch-macOS.dmg</b> and drag <b>PhotoSearch</b> onto <b>Applications</b>.</li>
                <li>Open it from Applications. This build isn’t notarized by Apple yet, so macOS stops it the first time. Click <b>Done</b>.</li>
                <li>In <b>System Settings → Privacy &amp; Security</b>, scroll down and click <b>Open Anyway</b>. macOS asks only once.</li>
              </ol>
              <p className="mt-2.5 text-xs text-ink-soft">
                Apple silicon, macOS 15 or later, about 700 MB. Everything runs on your Mac with no network access.{" "}
                <a href={RELEASES} className="text-accent underline underline-offset-2">Release notes</a>
              </p>
            </>
          )}
        </Glass>
      )}
    </div>
  );
}
