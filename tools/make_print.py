"""Make the printable ArUco markers and the calibration checkerboard as PDFs.

    python tools/make_print.py

Print every PDF at 100 % / "Actual size" (never "Fit to page"), then measure the
printed black square with a ruler and write the measured size in
data/room/marker_survey.csv (size_m column).
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

DICT_NAME = "DICT_4X4_50"


def png_reader(img: np.ndarray) -> ImageReader:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return ImageReader(io.BytesIO(buf.tobytes()))


def make_markers(out: Path, ids, size_mm: float):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    pw, ph = A4
    c = canvas.Canvas(str(out / "aruco_markers_A4.pdf"), pagesize=A4)
    for i in ids:
        img = cv2.aruco.generateImageMarker(d, int(i), 600, borderBits=1)
        s = size_mm * mm
        x, y = (pw - s) / 2, (ph - s) / 2 + 10 * mm
        c.drawImage(png_reader(img), x, y, s, s)
        c.setFont("Helvetica-Bold", 28)
        c.drawCentredString(pw / 2, y - 18 * mm, f"ID {i}")
        c.setFont("Helvetica", 10)
        c.drawCentredString(pw / 2, y - 26 * mm,
                            f"{DICT_NAME}  |  black square must measure {size_mm:.0f} mm  |  print at 100% (Actual size)")
        # 100 mm ruler to check the print scale
        c.line(pw / 2 - 50 * mm, 20 * mm, pw / 2 + 50 * mm, 20 * mm)
        for k in range(11):
            xx = pw / 2 - 50 * mm + k * 10 * mm
            c.line(xx, 20 * mm, xx, (23 if k % 5 else 26) * mm)
        c.drawCentredString(pw / 2, 13 * mm, "this line must be exactly 100 mm")
        c.showPage()
    c.save()
    for i in ids:
        cv2.imwrite(str(out / f"marker_{i:02d}.png"),
                    cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, int(i), 600, borderBits=1),
                                       100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255))


def make_checkerboard(out: Path, cols: int, rows: int, square_mm: float):
    """cols x rows SQUARES -> (cols-1) x (rows-1) inner corners."""
    pw, ph = landscape(A4)
    c = canvas.Canvas(str(out / "checkerboard_A4.pdf"), pagesize=landscape(A4))
    s = square_mm * mm
    x0, y0 = (pw - cols * s) / 2, (ph - rows * s) / 2 + 5 * mm
    for r in range(rows):
        for q in range(cols):
            if (r + q) % 2 == 0:
                c.rect(x0 + q * s, y0 + r * s, s, s, stroke=0, fill=1)
    c.setFont("Helvetica", 10)
    c.drawCentredString(pw / 2, y0 - 8 * mm,
                        f"{cols}x{rows} squares = {cols - 1}x{rows - 1} inner corners | square {square_mm:.0f} mm | "
                        "print at 100%, glue on flat cardboard")
    c.showPage()
    c.save()


def make_charuco(out: Path, cols=7, rows=5, square_mm=35.0, marker_mm=26.0, dict_name="DICT_5X5_100"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    board = cv2.aruco.CharucoBoard((cols, rows), square_mm / 1000, marker_mm / 1000, d)
    ppm = 20  # pixels per mm
    img = board.generateImage((int(cols * square_mm * ppm), int(rows * square_mm * ppm)), marginSize=0, borderBits=1)
    pw, ph = landscape(A4)
    c = canvas.Canvas(str(out / "charuco_A4.pdf"), pagesize=landscape(A4))
    w, h = cols * square_mm * mm, rows * square_mm * mm
    x0, y0 = (pw - w) / 2, (ph - h) / 2 + 5 * mm
    c.drawImage(png_reader(img), x0, y0, w, h)
    c.setFont("Helvetica", 10)
    c.drawCentredString(pw / 2, y0 - 8 * mm,
                        f"ChArUco {cols}x{rows} squares | square {square_mm:.0f} mm | marker {marker_mm:.0f} mm | "
                        f"{dict_name} | print at 100%, measure both after printing")
    c.showPage()
    c.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="print")
    ap.add_argument("--ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--size-mm", type=float, default=170)
    ap.add_argument("--square-mm", type=float, default=25)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    make_markers(out, a.ids, a.size_mm)
    make_checkerboard(out, 10, 7, a.square_mm)
    make_charuco(out)
    print(f"wrote {out}/aruco_markers_A4.pdf ({len(a.ids)} pages), {out}/checkerboard_A4.pdf, {out}/charuco_A4.pdf")
