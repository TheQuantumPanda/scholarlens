from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


def build(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((60, 55), "Synthetic Control: Known Geometry", fontsize=16)
    page.insert_text((60, 90), "The control value is 17.5 mm at 20 C.", fontsize=11)
    page.insert_text((60, 115), "Panel A precedes Panel B in reading order.", fontsize=11)
    page.insert_text((60, 490), "Section: Methods", fontsize=9)
    for i in range(9):
        page.insert_text((60, 508 + i * 9), f"Control passage {i+1:02d}: value {i+1} equals {i+1}.0 mm.", fontsize=7)
    page.insert_text((60, 610), "Section: Results", fontsize=9)
    for i in range(9, 20):
        page.insert_text((60, 628 + (i - 10) * 9), f"Control passage {i+1:02d}: value {i+1} equals {i+1}.0 mm.", fontsize=7)
    # Ruled table: header + four values, with stable known cell bounds.
    x0, y0, cw, rh = 60, 160, 150, 32
    cells = [["Condition", "Value"], ["A", "17.5 mm"], ["B", "21.0 mm"]]
    for r, row in enumerate(cells):
        for c, value in enumerate(row):
            rect = pymupdf.Rect(x0+c*cw, y0+r*rh, x0+(c+1)*cw, y0+(r+1)*rh)
            page.draw_rect(rect, color=(0, 0, 0), width=0.7)
            page.insert_text((rect.x0+8, rect.y0+20), value, fontsize=10)
    # Vector chart with two labeled panels, axes, legend, and caption.
    for panel, left in (("A", 60), ("B", 310)):
        page.draw_rect(pymupdf.Rect(left, 290, left+210, 430), color=(0, 0, 0), width=1)
        page.insert_text((left+8, 310), f"Panel {panel}", fontsize=11)
        page.draw_line((left+28, 405), (left+28, 330), color=(0, 0, 0), width=1)
        page.draw_line((left+28, 405), (left+185, 405), color=(0, 0, 0), width=1)
        points = [(left+35, 390), (left+80, 370), (left+130, 365), (left+180, 340)]
        for a, b in zip(points, points[1:]): page.draw_line(a, b, color=(0.1, 0.25, 0.8), width=2)
        page.insert_text((left+35, 425), "time (s)", fontsize=8)
    page.insert_text((60, 450), "Figure 1. Two-panel vector control chart.", fontsize=9)
    # Page 2 contains raster-only text; no PDF text objects in the image region.
    raster = Image.new("RGB", (900, 1160), "white")
    draw = ImageDraw.Draw(raster)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 40)
    except OSError: font = ImageFont.load_default()
    draw.text((70, 100), "Raster-only known phrase", fill="black", font=font)
    raster_path = path.with_suffix(".raster.png")
    raster.save(raster_path)
    page2 = doc.new_page(width=612, height=792)
    page2.insert_image(pymupdf.Rect(40, 80, 572, 765), filename=str(raster_path))
    raster_path.unlink()
    # Page 3 carries crop-box and rotation cases for coordinate mapping.
    page3 = doc.new_page(width=612, height=792)
    page3.insert_text((72, 100), "Rotated page coordinate marker R-3", fontsize=12)
    page3.set_cropbox(pymupdf.Rect(36, 36, 576, 756))
    page3.set_rotation(90)
    # Page 4 intentionally blank.
    doc.new_page(width=612, height=792)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path, garbage=4, deflate=True)
    doc.close()


if __name__ == "__main__":
    import sys
    build(Path(sys.argv[1]))
