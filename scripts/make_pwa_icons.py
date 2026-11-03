"""
Generates the PWA icon set into web/public/icons/.

Run by hand when the mark changes; the output is committed, because the Vercel
build does not run Python:

    venv/Scripts/python.exe scripts/make_pwa_icons.py

The mark is drawn, not photographed, so it is generated here rather than kept
as a binary nobody can edit. Colours are the same tokens as web/src/index.css
(--color-ink, --color-paper, --color-risk); if those change, change them here.

Three shapes come out of this, and they are not interchangeable:

  icon-192 / icon-512   The plain icons. The glyph runs close to the edges,
                        which is what the install prompt expects.
  icon-maskable-512     Android may crop this to a circle, a squircle or a
                        rounded square depending on the launcher. Everything
                        that matters is kept inside the centre 80% safe zone,
                        so the crop never takes a bite out of the glyph.
  apple-touch-icon      iOS applies its own rounded-rect mask and does NOT
                        read the manifest, so this one is linked from the HTML
                        and must be full-bleed - a transparent background
                        would come out black on the home screen.

Everything is drawn at 8x and downsampled, because Pillow's draw methods are
not antialiased and a jagged checkmark is obvious at 48px.
"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parents[1] / "web" / "public" / "icons"

# web/src/index.css @theme
INK = "#17202a"
PAPER = "#f4f6f4"
RISK = "#b42318"

SS = 8  # supersampling factor


def _draw_mark(size: int, glyph_scale: float, background: str) -> Image.Image:
    """
    One icon. `glyph_scale` shrinks the glyph about the centre: 1.0 fills the
    tile for the plain icons, less than that pulls the mark into the maskable
    safe zone.
    """
    px = size * SS
    img = Image.new("RGBA", (px, px), background)
    draw = ImageDraw.Draw(img)

    def pt(x: float, y: float) -> tuple[float, float]:
        """Unit square -> pixels, scaled about the centre of the tile."""
        return (
            (0.5 + (x - 0.5) * glyph_scale) * px,
            (0.5 + (y - 0.5) * glyph_scale) * px,
        )

    # The message bubble: the object the whole app is about.
    draw.rounded_rectangle(
        [pt(0.15, 0.17), pt(0.85, 0.66)],
        radius=0.13 * glyph_scale * px,
        fill=PAPER,
    )
    # Tail, bottom left, so the bubble reads as a received message.
    draw.polygon([pt(0.28, 0.60), pt(0.49, 0.60), pt(0.28, 0.85)], fill=PAPER)

    # The checkmark cut into the bubble - "this message has been checked".
    # Drawn as a thick polyline with round joins so the corner stays clean.
    draw.line(
        [pt(0.31, 0.41), pt(0.43, 0.53), pt(0.69, 0.27)],
        fill=INK,
        width=int(0.075 * glyph_scale * px),
        joint="curve",
    )
    # Round the two open ends, which `joint` does not do.
    for x, y in ((0.31, 0.41), (0.69, 0.27)):
        r = 0.0375 * glyph_scale * px
        cx, cy = pt(x, y)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=INK)

    # A single risk-red pip, overlapping the bubble's bottom-right corner so it
    # reads as a badge ON the message. Detached, it just looks like a stray blob
    # once the icon is down at 48px. It is the one spot of colour, and what
    # keeps the mark from reading as a generic chat app.
    r = 0.082 * glyph_scale * px
    cx, cy = pt(0.78, 0.655)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=RISK)

    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    written = []
    for name, size, scale in (
        ("icon-192.png", 192, 1.0),
        ("icon-512.png", 512, 1.0),
        # 0.76 keeps the glyph inside the maskable safe zone (centre 80%).
        ("icon-maskable-512.png", 512, 0.76),
        # iOS draws its own mask and adds no padding of its own.
        ("apple-touch-icon.png", 180, 0.92),
    ):
        path = OUT_DIR / name
        _draw_mark(size, scale, INK).convert("RGB").save(path, "PNG", optimize=True)
        written.append(path)

    root = Path(__file__).resolve().parents[1]
    for path in written:
        print(f"wrote {path.relative_to(root)} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
