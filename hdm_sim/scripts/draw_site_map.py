#!/usr/bin/env python3
"""Draw the real-scale map of the hospital covered walkway (metres, north up).

    draw_site_map.py OUT_DIR [satellite.png]   -> hospital_map.png/.pdf (+ hospital_overlay.png)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hospital_site as H  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans Thai", "Loma", "DejaVu Sans"]

TH_NAMES = {
    "North building": "อาคาร (เหนือ)",
    "Pathology building": "อาคารพยาธิวิทยา",
    "Pathology annex": "อาคารพยาธิฯ (ส่วนต่อ)",
    "Pathology store": "อาคารเก็บของ",
    "Middle building": "อาคาร (กลาง)",
    "Shop (7-Eleven)": "ร้านค้าสวัสดิการ\n(7-Eleven)",
    "Medical Excellence (main)": "อาคารความเป็นเลิศ\nทางการแพทย์",
    "Medical Excellence (west wing)": "",
    "Small building": "",
}
XLIM, YLIM = (-38, 212), (-80, 74)
C = dict(walk="#c9826f", walk_edge="#8c4a3a", road="#b9bcbf", park="#e8dcc4", bldg="#c7ccd6", bldg_edge="#5c6470",
         route="#1d63a8", text="#1c2328", turn="#e0a800", warn="#c2470f")


def walkway(ax, c, z=3):
    left, right = H.offset(c, H.WALK_W / 2), H.offset(c, -H.WALK_W / 2)
    ax.add_patch(Polygon(np.vstack([left, right[::-1]]), closed=True, fc=C["walk"], ec=C["walk_edge"], lw=0.8, zorder=z))
    for d in (1.5, -1.5):
        ax.plot(*H.offset(c, d).T, color="white", lw=0.6, zorder=z + 1)
    ax.plot(*c.T, color="white", lw=0.6, ls=(0, (4, 4)), zorder=z + 1)


def main(out_dir, sat=None):
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(19, 11.5), dpi=120)
    ax.set_facecolor("#f4f5f2")

    for _, x0, x1, y0, y1 in H.ROADS_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        ax.add_patch(Rectangle((a, c0), b - a, d - c0, fc=C["road"], ec="none", zorder=1))
    for _, x0, x1, y0, y1 in H.PARKING_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        ax.add_patch(Rectangle((a, c0), b - a, d - c0, fc=C["park"], ec="#cdbf9f", hatch="///", lw=0.5, zorder=1))
    for name, x0, x1, y0, y1, h in H.BUILDINGS_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        ax.add_patch(Rectangle((a, c0), b - a, d - c0, fc=C["bldg"], ec=C["bldg_edge"], lw=1.0, zorder=2))
        # label at the centre of the part that is inside the view
        va, vb, vc, vd = max(a, XLIM[0]), min(b, XLIM[1]), max(c0, YLIM[0]), min(d, YLIM[1])
        if TH_NAMES.get(name) and vb - va > 12 and vd - vc > 8:
            ax.text((va + vb) / 2, (vc + vd) / 2, TH_NAMES[name], ha="center", va="center", fontsize=9, color=C["text"], zorder=8)

    for c in H.branch_centerlines().values():
        walkway(ax, c, z=3)
    rc = H.route_centerline()
    walkway(ax, rc, z=4)

    # robot path: centre of the left cart lane
    rp = H.offset(rc, H.ROBOT_LANE_OFFSET)
    ax.plot(*rp.T, color=C["route"], lw=2.0, zorder=6, label="เส้นทางหุ่น (กลางเลนรถฝั่งซ้าย)")
    for i in range(40, len(rp) - 40, 160):
        ax.add_patch(FancyArrowPatch(rp[i], rp[i + 8], arrowstyle="-|>", mutation_scale=14, color=C["route"], zorder=7))

    # turns, segment lengths, start/goal
    pts = H.to_m(H.ROUTE_PX)
    for k, (p, t) in enumerate(zip(pts[1:-1], H.ROUTE_TURNS), 1):
        ax.plot(*p, "o", ms=17, mfc=C["turn"], mec="black", zorder=9)
        ax.text(*p, str(k), ha="center", va="center", fontsize=10, weight="bold", zorder=10)
        ax.text(p[0] + 3.2, p[1] + 3.2, "เลี้ยวซ้าย" if t == "left" else "เลี้ยวขวา", fontsize=9, zorder=10,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    for a, b in zip(pts[:-1], pts[1:]):
        mid = (a + b) / 2
        L = np.linalg.norm(b - a)
        horiz = abs(b[0] - a[0]) > abs(b[1] - a[1])
        ax.text(mid[0] + (0 if horiz else 4.5), mid[1] + (-5.5 if horiz else 0), f"{L:.0f} m", fontsize=9, color=C["walk_edge"],
                ha="center", va="center", rotation=0 if horiz else 90, zorder=10)
    ax.plot(*pts[0], "s", ms=12, color="#2b7848", zorder=10)
    ax.annotate("เริ่ม: ทางออกอาคารพยาธิวิทยา", pts[0], (pts[0][0] + 8, pts[0][1] + 10), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#2b7848"), zorder=10)
    ax.plot(*pts[-1], "*", ms=20, color="#2b7848", zorder=10)
    ax.annotate("ปลายทาง: อาคารความเป็นเลิศทางการแพทย์", pts[-1], (pts[-1][0] - 66, pts[-1][1] + 6), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#2b7848"), zorder=10)

    # road crossing warning
    a, b, c0, d = H.rect_m(*H.ROAD_CROSSING_PX)
    ax.add_patch(Rectangle((a, c0), b - a, d - c0, fc="none", ec=C["warn"], lw=2, ls="--", zorder=9))
    ax.annotate("ทางเดินตัดถนนรถยนต์", ((a + b) / 2, d), ((a + b) / 2 - 6, d + 14), fontsize=9, color=C["warn"],
                arrowprops=dict(arrowstyle="->", color=C["warn"]), zorder=10)

    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-30, 211, 10))
    ax.set_yticks(np.arange(-80, 74, 10))
    ax.tick_params(labelsize=8)
    ax.grid(color="#d8dcdc", lw=0.5, zorder=0)
    ax.set_xlabel("ตะวันออก (m)")
    ax.set_ylabel("เหนือ (m)")
    total = H.length(rp)
    ax.set_title(f"แผนที่ทางเดินมีหลังคา (มาตราส่วนจริง)  ·  ระยะเส้นทาง {total:.0f} m  ·  route: {H.ROUTE_STRING}", fontsize=13)
    ax.legend(loc="lower left", fontsize=9)

    # cross-section inset
    ins = ax.inset_axes([42, 24, 78, 44], transform=ax.transData, zorder=12)
    ins.patch.set_alpha(0.0)
    ax.add_patch(Rectangle((40, 22), 82, 50, fc="white", ec="#c6cdce", lw=0.8, zorder=11))
    x = 0.0
    cols = {"pedestrian": "#d9c3a5", "cart": "#c9826f"}
    names = {"pedestrian": "ทางเท้า", "cart": "เลนรถ"}
    for kind, w in H.LANES:
        ins.add_patch(Rectangle((x, 0), w, 0.25, fc=cols[kind], ec="white", lw=1.2))
        ins.text(x + w / 2, -0.35, f"{names[kind]}\n{w:.1f} m", ha="center", va="top", fontsize=8)
        x += w
    for xp in (0.08, H.WALK_W - 0.08):
        ins.add_patch(Rectangle((xp - 0.08, 0.25), 0.16, 2.5, fc="#7d8b93"))
    ins.add_patch(Rectangle((-0.3, 2.75), H.WALK_W + 0.6, 0.12, fc="#8c4a3a"))
    rx = H.LANES[0][1] + H.LANES[1][1] / 2
    ins.add_patch(Rectangle((rx - 0.3, 0.25), 0.6, 0.9, fc="#ff8c1a", ec="black", lw=0.6))
    ins.text(rx, 1.3, "AMR", ha="center", fontsize=8)
    ins.annotate("", (0, 3.25), (H.WALK_W, 3.25), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ins.text(H.WALK_W / 2, 3.35, f"กว้างรวม {H.WALK_W:.1f} m (วัดจากหลังคา)", ha="center", fontsize=8)
    ins.set_xlim(-0.6, H.WALK_W + 0.6)
    ins.set_ylim(-1.3, 3.9)
    ins.axis("off")
    ins.set_title("หน้าตัดทางเดิน (มองตามทิศเดินรถ) — สมมติ", fontsize=9)

    notes = ("มาตราส่วน 0.274 m/px จาก scale bar 20 m (ตรวจกับขนาดรถ ~4.4 m)\n"
             "สมมติ (ต้องยืนยันหน้างาน): แบ่ง 4 เลน 1.0/1.5/1.5/1.0 m, เสาหลังคาที่ขอบนอก,\n"
             "ขอบทางยกต่ำ ๆ ตลอดแนว, ทางเชื่อมอาคารกว้าง < 4 m ไม่นับเป็นทางแยก")
    fig.text(0.075, 0.035, notes, fontsize=9, va="bottom", bbox=dict(boxstyle="round", fc="white", ec="#c6cdce"))
    fig.savefig(os.path.join(out_dir, "hospital_map.png"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "hospital_map.pdf"), bbox_inches="tight")
    print("wrote", os.path.join(out_dir, "hospital_map.png"))

    if sat:
        from PIL import Image, ImageDraw
        im = Image.open(sat).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        P = lambda poly: [H.px(x, y) for x, y in poly]  # noqa: E731
        for c in [rc] + list(H.branch_centerlines().values()):
            for off in (2.5, -2.5):
                d.line(P(H.offset(c, off)), fill=(0, 255, 255, 255), width=2)
        d.line(P(rp), fill=(255, 220, 0, 255), width=2)
        for _, x0, x1, y0, y1, _ in H.BUILDINGS_PX:
            d.rectangle([x0, y0, x1, y1], outline=(255, 0, 255, 255), width=2)
        Image.alpha_composite(im, ov).convert("RGB").save(os.path.join(out_dir, "hospital_overlay.png"))
        print("wrote", os.path.join(out_dir, "hospital_overlay.png"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
