"""Print-ready A4 PNG pages (300 dpi) for every room marker and both calibration boards, zipped.

    python tools/make_png_pages.py         -> print/png/*.png and print/IE415_team7_print.zip

Print every PNG at 100 % / "Actual size" on A4. Each page carries a 100 mm check line.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DPI = 300
A4 = (210, 297)                      # mm, portrait
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "print" / "png"


def mm(x):
    return int(round(x * DPI / 25.4))


def page(portrait=True):
    w, h = (A4 if portrait else A4[::-1])
    return np.full((mm(h), mm(w)), 255, np.uint8)


def text(img, s, y_mm, scale=1.6, thick=3):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(s, font, scale, thick)
    cv2.putText(img, s, ((img.shape[1] - tw) // 2, mm(y_mm)), font, scale, 0, thick, cv2.LINE_AA)


def ruler(img, y_mm):
    x0 = (img.shape[1] - mm(100)) // 2
    y = mm(y_mm)
    cv2.line(img, (x0, y), (x0 + mm(100), y), 0, 4)
    for k in range(11):
        x = x0 + mm(10 * k)
        cv2.line(img, (x, y), (x, y - mm(5 if k % 5 == 0 else 3)), 0, 4)
    text(img, "check: this line must be exactly 100 mm", y_mm + 7, 1.0, 2)


def save(img, name):
    Image.fromarray(img).save(OUT / name, dpi=(DPI, DPI))
    return OUT / name


def markers(ids=range(10), size_mm=170.0, dict_name="DICT_4X4_50"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    files = []
    for i in ids:
        img = page()
        s = mm(size_mm)
        m = cv2.aruco.generateImageMarker(d, int(i), s, borderBits=1)
        x0 = (img.shape[1] - s) // 2
        y0 = mm(45)
        img[y0:y0 + s, x0:x0 + s] = m
        text(img, f"ID {i}", 35, 3.0, 7)
        text(img, f"{dict_name}  |  black square = {size_mm:.0f} mm", 45 + size_mm + 15, 1.4, 3)
        text(img, "print at 100% / Actual size on A4 - do not cut the white border", 45 + size_mm + 25, 1.1, 2)
        text(img, "IE415 Team 7 - stick with the ID title at the TOP", 45 + size_mm + 35, 1.1, 2)
        ruler(img, 270)
        files.append(save(img, f"marker_{i:02d}.png"))
    return files


def checkerboard(cols=10, rows=7, square_mm=25.0):
    img = page(portrait=False)
    s = mm(square_mm)
    x0 = (img.shape[1] - cols * s) // 2
    y0 = mm(15)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[y0 + r * s:y0 + (r + 1) * s, x0 + c * s:x0 + (c + 1) * s] = 0
    text(img, f"Checkerboard {cols}x{rows} squares = {cols - 1}x{rows - 1} inner corners | square {square_mm:.0f} mm "
              f"| print 100%", 15 + rows * square_mm + 10, 1.2, 3)
    ruler(img, 195)
    return save(img, "checkerboard_9x6_25mm.png")


def charuco(cols=7, rows=5, square_mm=35.0, marker_mm=26.0, dict_name="DICT_5X5_100"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    board = cv2.aruco.CharucoBoard((cols, rows), square_mm / 1000, marker_mm / 1000, d)
    img = page(portrait=False)
    w, h = mm(cols * square_mm), mm(rows * square_mm)
    b = board.generateImage((w, h), marginSize=0, borderBits=1)
    x0 = (img.shape[1] - w) // 2
    y0 = mm(10)
    img[y0:y0 + h, x0:x0 + w] = b
    text(img, f"ChArUco {cols}x{rows} | square {square_mm:.0f} mm | marker {marker_mm:.0f} mm | {dict_name} "
              f"| print 100%", 10 + rows * square_mm + 9, 1.2, 3)
    ruler(img, 200)
    return save(img, "charuco_7x5_35mm_26mm.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = markers() + [checkerboard(), charuco()]
    readme = OUT / "PRINT_INSTRUCTIONS.txt"
    readme.write_text(
        "IE415 Team 7 - print files (A4, 300 dpi)\n\n"
        "marker_00.png ... marker_09.png : room markers, DICT_4X4_50, black square 170 mm. Stick IDs 0-7, keep 8-9 spare.\n"
        "checkerboard_9x6_25mm.png        : plain calibration board (only if no ChArUco board).\n"
        "charuco_7x5_35mm_26mm.png        : ChArUco calibration board (only if the friends' board is not available).\n\n"
        "PRINT: A4, scale 100% / Actual size (NOT fit to page), black & white, thick paper if possible.\n"
        "CHECK: the line at the bottom of every page must measure exactly 100 mm.\n"
        "Do not cut off the white border around the markers.\n")
    zp = ROOT / "print" / "IE415_team7_print.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + [readme]:
            z.write(f, f.name)
    print(f"{len(files)} pages -> {zp} ({zp.stat().st_size / 1e6:.1f} MB)")
