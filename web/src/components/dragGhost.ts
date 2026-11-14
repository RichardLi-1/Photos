/**
 * The picture under the pointer while photos are dragged: the photo as a small rounded card and, for several, a
 * stack of cards with a red count badge (as the Mac does). Drawn on a canvas from the tile's already-loaded <img>, so
 * it's complete the moment dragstart asks for it. The caller adds it to the page for setDragImage, then removes it.
 */
const SIZE = 84, PAD = 16, RADIUS = 10, BORDER = 2.5;

export function dragGhost(img: HTMLImageElement | null, count: number): HTMLCanvasElement {
  const W = SIZE + 2 * PAD, dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
  const c = document.createElement("canvas");
  c.width = c.height = Math.round(W * dpr);
  c.setAttribute("aria-hidden", "true");
  Object.assign(c.style, { position: "fixed", left: "-1000px", top: "-1000px", width: `${W}px`, height: `${W}px`, pointerEvents: "none" });
  const g = c.getContext("2d");
  if (!g) return c;
  g.scale(dpr, dpr);

  const card = (rot: number, photo: boolean, dx = 0, dy = 0) => {
    g.save();
    g.translate(W / 2 + dx, W / 2 + dy);
    g.rotate(rot);
    g.shadowColor = "rgba(0, 0, 0, 0.3)";
    g.shadowBlur = 10;
    g.shadowOffsetY = 3;
    rounded(g, -SIZE / 2, -SIZE / 2, SIZE, SIZE, RADIUS);
    g.fillStyle = "#fff";
    g.fill();
    g.shadowColor = "transparent";
    const s = SIZE - 2 * BORDER;
    rounded(g, -s / 2, -s / 2, s, s, RADIUS - BORDER);
    g.clip();
    if (photo && img?.complete && img.naturalWidth) {
      const n = Math.min(img.naturalWidth, img.naturalHeight);  // centre crop, like the tile (object-cover)
      g.drawImage(img, (img.naturalWidth - n) / 2, (img.naturalHeight - n) / 2, n, n, -s / 2, -s / 2, s, s);
    } else {
      g.fillStyle = photo ? "#d8d8dc" : "#e4e4ea";
      g.fill();
    }
    g.restore();
  };
  if (count > 2) card(0.13, false, 5, -2);  // the cards behind fan out a little, so the stack reads as several
  if (count > 1) card(-0.09, false, -4, 1);
  card(0, true);

  if (count > 1) {
    const label = count > 999 ? "999+" : String(count);
    g.font = "600 13px -apple-system, BlinkMacSystemFont, system-ui, sans-serif";
    const h = 22, w = Math.max(h, g.measureText(label).width + 13);
    const x = W - PAD + 6 - w, y = PAD - 10;  // over the top-right corner
    g.shadowColor = "rgba(0, 0, 0, 0.25)";
    g.shadowBlur = 3;
    g.shadowOffsetY = 1;
    rounded(g, x, y, w, h, h / 2);
    g.fillStyle = "#ff3b30";
    g.fill();
    g.shadowColor = "transparent";
    g.lineWidth = 1.5;
    g.strokeStyle = "#fff";
    g.stroke();
    g.fillStyle = "#fff";
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.fillText(label, x + w / 2, y + h / 2 + 0.5);
  }
  return c;
}

function rounded(g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
}
