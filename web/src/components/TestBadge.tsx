// The hosted demo's public address. Everywhere else this UI runs (Vite dev, the local search/server.py, a `docker run`
// of the demo, any other deploy) is a test build. The native Mac, iOS and Android apps don't load this UI at all.
const PRODUCTION_HOSTS = ["photos-demo.fly.dev", "photos.richardli.dev"];

/**
 * "Test build" pill. Top-left, since the search bar owns the bottom; never takes clicks. Sentence case, no tracking.
 * `inline`: placed by the parent (the search page's top-left toolbar, right of the sidebar button) instead of fixed.
 */
export function TestBadge({ inline = false }: { inline?: boolean }) {
  if (PRODUCTION_HOSTS.includes(location.hostname)) return null;
  const at = inline ? "shrink-0" : "fixed top-[max(16px,env(safe-area-inset-top))] left-[max(16px,env(safe-area-inset-left))] z-50";
  return (
    <span className={`pointer-events-none ${at} rounded-full border border-amber-500/40 bg-amber-100/95 px-3.5 py-1.5 text-xs font-semibold text-amber-800 shadow-[0_10px_30px_-10px_rgba(23,55,58,0.45)]`}>
      Test build
    </span>
  );
}
