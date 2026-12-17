"""Plate furniture: border, scale bar, north arrow, plate label. No coordinates, no place names."""
from PIL import Image, ImageDraw, ImageFont

PAPER, INK = (253, 249, 238), (42, 26, 14)


def _font(size, italic=False):
    for f in (("/System/Library/Fonts/Supplemental/Baskerville.ttc", 2 if italic else 0),
              ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", 0)):
        try:
            return ImageFont.truetype(f[0], size, index=f[1])
        except Exception:
            pass
    return ImageFont.load_default()


def plate(rgb, m_per_px, label="Plate I", bar_m=100, sub="Bare earth from airborne LiDAR, 2023", north=True):
    """rgb: uint8 array, north up. Returns a PIL image on a paper margin."""
    im = Image.fromarray(rgb); w, h = im.size
    u = max(w // 100, 8)                      # one unit of margin
    W, H = w + 8 * u, h + 13 * u
    out = Image.new("RGB", (W, H), PAPER); out.paste(im, (4 * u, 4 * u))
    d = ImageDraw.Draw(out)
    d.rectangle([4 * u - 1, 4 * u - 1, 4 * u + w, 4 * u + h], outline=INK, width=max(u // 6, 1))
    d.rectangle([2.6 * u, 2.6 * u, W - 2.6 * u, 4 * u + h + 1.4 * u], outline=INK, width=1)
    y = 4 * u + h + 4.2 * u
    # scale bar, split in four
    px = bar_m / m_per_px; x0 = 4 * u; t = max(u // 2, 4)
    for i in range(4):
        d.rectangle([x0 + i * px / 4, y, x0 + (i + 1) * px / 4, y + t], outline=INK, fill=INK if i % 2 == 0 else PAPER)
    f = _font(int(1.5 * u)); d.text((x0, y + t + u * 0.5), "0", font=f, fill=INK)
    d.text((x0 + px, y + t + u * 0.5), f"{bar_m} m", font=f, fill=INK, anchor="ra")
    # label
    d.text((W / 2, y + u * 0.2), label, font=_font(int(2.4 * u)), fill=INK, anchor="mm")
    if sub:
        d.text((W / 2, y + u * 2.6), sub, font=_font(int(1.5 * u), italic=True), fill=INK, anchor="mm")
    if not north:                             # rotated plates carry no north arrow
        return out
    # north arrow
    cx, top, bot = W - 5.5 * u, y - 1.6 * u, y + 2.6 * u
    d.line([cx, bot, cx, top], fill=INK, width=max(u // 6, 1))
    d.polygon([(cx, top - u), (cx - 0.7 * u, top + 0.8 * u), (cx, top + 0.3 * u)], fill=INK)
    d.polygon([(cx, top - u), (cx + 0.7 * u, top + 0.8 * u), (cx, top + 0.3 * u)], outline=INK, fill=PAPER)
    d.text((cx, bot + 1.2 * u), "N", font=_font(int(1.8 * u)), fill=INK, anchor="mm")
    return out
