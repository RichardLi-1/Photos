import type { CSSProperties } from "react";

type Side = "left" | "right" | "top" | "bottom";

const DIR: Record<Side, string> = { left: "to right", right: "to left", top: "to bottom", bottom: "to top" };
// Over photos: deep frosted glass that reaches well into the strip.
const LAYERS = [
  { b: "24px", from: "0%", to: "25%" },
  { b: "12px", from: "0%", to: "45%" },
  { b: "6px", from: "10%", to: "70%" },
  { b: "2px", from: "30%", to: "100%" },
];
// Over text (writeups): a light blur only at the very edge; the page color fades in on top (`.edge.soft::after`),
// so text dissolves into the background instead of smearing into a grey haze.
const SOFT = [
  { b: "6px", from: "0%", to: "30%" },
  { b: "2px", from: "0%", to: "60%" },
];

function Edge({ side, size, soft }: { side: Side; size: string; soft: boolean }) {
  const pos: CSSProperties = side === "left" || side === "right"
    ? { [side]: 0, top: 0, bottom: 0, width: size }
    : { [side]: 0, left: 0, right: 0, height: size };
  return (
    <div className={soft ? "edge soft" : "edge"} style={{ ...pos, ["--dir" as string]: DIR[side] }} aria-hidden>
      {(soft ? SOFT : LAYERS).map((l) => (
        <i key={l.b} style={{ ["--b" as string]: l.b, ["--from" as string]: l.from, ["--to" as string]: l.to }} />
      ))}
    </div>
  );
}

/**
 * Frosted, progressively blurred glass along the sides (and a thin top) of the viewport. The search page has no
 * bottom edge: its search pill must refract the sharp photos, not an already-blurred strip. Writeups pass `bottom`
 * and `soft` (the lighter edge for text).
 */
export function Edges({ bottom = false, soft = false, left = true }: { bottom?: boolean; soft?: boolean; left?: boolean }) {
  return (
    <>
      {left && <Edge side="left" size="clamp(20px, 5vw, 84px)" soft={soft} />}{/* off beside a docked sidebar */}
      <Edge side="right" size="clamp(20px, 5vw, 84px)" soft={soft} />
      <Edge side="top" size="clamp(16px, 4vh, 48px)" soft={soft} />
      {bottom && <Edge side="bottom" size="clamp(24px, 5vh, 56px)" soft={soft} />}
    </>
  );
}
