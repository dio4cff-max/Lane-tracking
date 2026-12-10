#!/usr/bin/env python3
"""A4 checkerboard for calibrate_camera.py: 10 x 7 squares of 25 mm (9 x 6 inner corners), 300 dpi.
Print at 100 % ("actual size", no fit-to-page) and check one square with a ruler: it must be 25 mm.
Tape it flat to a board.

    make_checkerboard.py [out.png]"""
import sys
import numpy as np, cv2
dpi, sq_mm, nx, ny = 300, 25.0, 10, 7
px = int(round(sq_mm / 25.4 * dpi))                       # 295 px per square
W, H = int(round(210 / 25.4 * dpi)), int(round(297 / 25.4 * dpi))
img = np.full((W, H), 255, np.uint8)                       # landscape A4
ox, oy = (H - nx * px) // 2, (W - ny * px) // 2
for j in range(ny):
    for i in range(nx):
        if (i + j) % 2 == 0:
            img[oy + j * px:oy + (j + 1) * px, ox + i * px:ox + (i + 1) * px] = 0
cv2.putText(img, "9 x 6 inner corners, 25 mm squares - print at 100 %", (ox, oy + ny * px + 80),
            cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3, cv2.LINE_AA)
out = sys.argv[1] if len(sys.argv) > 1 else "checkerboard_A4_9x6_25mm.png"
cv2.imwrite(out, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
print("wrote", out)
