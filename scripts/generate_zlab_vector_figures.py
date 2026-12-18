#!/usr/bin/env python3
"""Generate Princeton ZLab-compliant true vector PDF figures from v3 JSON results.

Renders exact SVG plots (Arial/Helvetica, pure black primary ink, ZLab palette,
integer ticks, zero legend overlap) via headless Chrome --print-to-pdf and
verifies single-page vector output with pypdf.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "colab_run_v3_complete"
OUT_PAPER_FIGS = ROOT / "paper" / "figures"
OUT_REPO_FIGS = ROOT / "figures" / "pdf"

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME_PROFILE = Path("/tmp/chrome_zlab_vector_profile")

# Princeton ZLab curated colors
C_PURPLE = "#483e8c"
C_BLUE = "#1b76d2"
C_BLUE_LT = "#84b5e6"
C_CORAL = "#dc8969"
C_AMBER = "#dfa855"
C_GREEN = "#2d7d5a"
C_BLACK = "#000000"
C_SLATE = "#666666"
C_GRID = "#cccccc"

FONT_STACK = "Arial, Helvetica, sans-serif"

PAIR_FILES = [
    ("v3_qwen05_to_smol360.json", "Qwen2.5-0.5B \u2192 SmolLM2-360M", "Q0.5B\u2192S360M"),
    ("v3_smol360_to_qwen05.json", "SmolLM2-360M \u2192 Qwen2.5-0.5B", "S360M\u2192Q0.5B"),
    ("v3_qwen3b_to_smol17b.json", "Qwen2.5-3B \u2192 SmolLM2-1.7B", "Q3B\u2192S1.7B"),
    ("v3_smol17b_to_qwen3b.json", "SmolLM2-1.7B \u2192 Qwen2.5-3B", "S1.7B\u2192Q3B"),
]


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def load_all_pairs() -> list[tuple[str, str, dict[str, Any]]]:
    out = []
    for fname, full_label, short_label in PAIR_FILES:
        data = json.loads((DATA_DIR / fname).read_text(encoding="utf-8"))
        out.append((full_label, short_label, data))
    return out


def svg_to_vector_pdf(
    svg: str, width_in: float, height_in: float, pdf_path: Path, png_path: Path | None = None
) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_doc = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{ size: {width_in}in {height_in}in; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: {width_in}in; height: {height_in}in; overflow: hidden; background: #ffffff; }}
svg {{ display: block; width: {width_in}in; height: {height_in}in; }}
</style>
</head>
<body>
{svg}
</body>
</html>
"""
    with tempfile.TemporaryDirectory(prefix="zlab_svg_") as td:
        html_file = Path(td) / "fig.html"
        html_file.write_text(html_doc, encoding="utf-8")
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={CHROME_PROFILE}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            f"file://{html_file}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"Chrome PDF export failed ({res.returncode}): {res.stderr[:500]}")

        if png_path is not None:
            from PIL import Image

            png_path.parent.mkdir(parents=True, exist_ok=True)
            scale = 3
            w_px = int(round(width_in * 96))
            h_px = int(round(height_in * 96))
            raw_png = Path(td) / "raw.png"
            cmd_png = [
                CHROME_BIN,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--user-data-dir={CHROME_PROFILE}",
                "--hide-scrollbars",
                f"--force-device-scale-factor={scale}",
                f"--window-size={w_px},{h_px + 180}",
                f"--screenshot={raw_png}",
                f"file://{html_file}",
            ]
            res_png = subprocess.run(cmd_png, capture_output=True, text=True, check=False)
            if res_png.returncode != 0 or not raw_png.exists():
                raise RuntimeError(f"Chrome PNG export failed ({res_png.returncode}): {res_png.stderr[:500]}")
            with Image.open(raw_png) as im:
                cropped = im.crop((0, 0, min(im.width, w_px * scale), min(im.height, h_px * scale)))
                cropped.save(png_path)

    reader = PdfReader(str(pdf_path))
    if len(reader.pages) != 1:
        raise RuntimeError(f"Expected 1 page in {pdf_path.name}, got {len(reader.pages)}")
    page = reader.pages[0]
    if len(page.images) != 0:
        raise RuntimeError(f"Raster image detected in vector PDF {pdf_path.name}!")


def map_x(val: float, xmin: float, xmax: float, x0: float, pw: float) -> float:
    return x0 + (val - xmin) / (xmax - xmin) * pw


def map_y(val: float, ymin: float, ymax: float, y0: float, ph: float) -> float:
    return y0 + ph - (val - ymin) / (ymax - ymin) * ph


def polyline_pts(xs: list[float], ys: list[float]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))


def build_fig1_x_curves(pairs: list[tuple[str, str, dict[str, Any]]]) -> tuple[str, float, float]:
    """2x2 Universal Spatial-Depth Double Dissociation (X-Curve)."""
    W, H = 550.0, 378.0
    width_in, height_in = 5.5, 3.78
    el: list[str] = []

    # Shared top legend (single clean row with generous breathing room)
    leg_y = 14.0
    legend_items = [
        (10.0, "line_circle", C_CORAL, "", "Subj: Cross-Model Rot"),
        (134.0, "line_dash", C_SLATE, "3.5,2.2", "Subj: Self-swap"),
        (232.0, "line_square", C_PURPLE, "", "Final: Cross-Model Rot"),
        (356.0, "line_dash", C_BLUE, "3.5,2.2", "Final: Self-swap"),
        (456.0, "line_dot", C_BLACK, "1.2,2.0", "Crossover"),
    ]
    for lx, kind, color, dash, label in legend_items:
        if kind == "line_circle":
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+15}" y2="{leg_y}" stroke="{color}" stroke-width="1.8"/>')
            el.append(f'<circle cx="{lx+7.5}" cy="{leg_y}" r="2.2" fill="{color}"/>')
        elif kind == "line_square":
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+15}" y2="{leg_y}" stroke="{color}" stroke-width="1.8"/>')
            el.append(f'<rect x="{lx+5.5}" y="{leg_y-2}" width="4" height="4" fill="{color}"/>')
        elif kind == "line_dash":
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+15}" y2="{leg_y}" stroke="{color}" stroke-width="1.3" stroke-dasharray="{dash}"/>')
        else:
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+14}" y2="{leg_y}" stroke="{color}" stroke-width="1.2" stroke-dasharray="{dash}"/>')
        tx = lx + (17.5 if kind == "line_dot" else 19.0)
        el.append(f'<text x="{tx}" y="{leg_y+3.2}" font-family="{FONT_STACK}" font-size="9.2" fill="{C_BLACK}">{esc(label)}</text>')

    # 2x2 Panel geometry (optically centered gutter)
    pw, ph = 224.0, 128.0
    col_x = [48.0, 306.0]
    row_y = [46.0, 212.0]
    yticks = [0, 20, 40, 60, 80, 100]
    xticks = [0, 20, 40, 60, 80, 100]

    for idx, (full_label, _short, d) in enumerate(pairs):
        r, c = divmod(idx, 2)
        x0, y0 = col_x[c], row_y[r]
        scan = d["depth_scan"]
        depths = [100.0 * row["recipient_depth"] for row in scan]
        subj_self = [row["subj_self"] for row in scan]
        subj_rot = [row["subj_rot"] for row in scan]
        last_self = [row["last_self"] for row in scan]
        last_rot = [row["last_rot"] for row in scan]
        cross_d = 100.0 * d["crossover"]["recipient_depth"]

        # Panel title
        n_clean = d["clean_joint_facts"]
        title_str = f"{full_label} (n={n_clean:,})"
        el.append(
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 9:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="10.8" font-weight="700" fill="{C_BLACK}">{esc(title_str)}</text>'
        )

        # Subtle dashed grid
        for yt in yticks:
            yy = map_y(yt, -3, 104, y0, ph)
            el.append(
                f'<line x1="{x0}" y1="{yy:.2f}" x2="{x0+pw}" y2="{yy:.2f}" '
                f'stroke="{C_GRID}" stroke-width="0.6" stroke-dasharray="2.5,2.5"/>'
            )
            if c == 0:
                el.append(
                    f'<text x="{x0-6}" y="{yy+3.2:.2f}" text-anchor="end" '
                    f'font-family="{FONT_STACK}" font-size="9.5" fill="{C_BLACK}">{yt}</text>'
                )
            el.append(f'<line x1="{x0-3}" y1="{yy:.2f}" x2="{x0}" y2="{yy:.2f}" stroke="{C_BLACK}" stroke-width="0.8"/>')

        for xt in xticks:
            xx = map_x(xt, 0, 100, x0, pw)
            if xt > 0:
                el.append(
                    f'<line x1="{xx:.2f}" y1="{y0}" x2="{xx:.2f}" y2="{y0+ph}" '
                    f'stroke="{C_GRID}" stroke-width="0.55" stroke-dasharray="2.5,2.5"/>'
                )
            el.append(f'<line x1="{xx:.2f}" y1="{y0+ph}" x2="{xx:.2f}" y2="{y0+ph+3}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            if r == 1:
                el.append(
                    f'<text x="{xx:.2f}" y="{y0+ph+13.5:.2f}" text-anchor="middle" '
                    f'font-family="{FONT_STACK}" font-size="9.5" fill="{C_BLACK}">{xt}</text>'
                )

        # Crossover vertical dotted line + direct clean label
        cx = map_x(cross_d, 0, 100, x0, pw)
        el.append(
            f'<line x1="{cx:.2f}" y1="{y0}" x2="{cx:.2f}" y2="{y0+ph}" '
            f'stroke="{C_BLACK}" stroke-width="1.1" stroke-dasharray="1.5,2.2"/>'
        )
        el.append(
            f'<text x="{cx - 4:.2f}" y="{y0 + 11:.2f}" text-anchor="end" '
            f'font-family="{FONT_STACK}" font-size="8.8" fill="{C_BLACK}">{cross_d:.0f}%</text>'
        )

        # Curves
        xs_px = [map_x(v, 0, 100, x0, pw) for v in depths]
        ys_ss = [map_y(v, -3, 104, y0, ph) for v in subj_self]
        ys_sr = [map_y(v, -3, 104, y0, ph) for v in subj_rot]
        ys_ls = [map_y(v, -3, 104, y0, ph) for v in last_self]
        ys_lr = [map_y(v, -3, 104, y0, ph) for v in last_rot]

        el.append(f'<polyline fill="none" stroke="{C_SLATE}" stroke-width="1.25" stroke-dasharray="3.5,2.2" points="{polyline_pts(xs_px, ys_ss)}"/>')
        el.append(f'<polyline fill="none" stroke="{C_BLUE}" stroke-width="1.25" stroke-dasharray="3.5,2.2" points="{polyline_pts(xs_px, ys_ls)}"/>')
        el.append(f'<polyline fill="none" stroke="{C_CORAL}" stroke-width="1.75" points="{polyline_pts(xs_px, ys_sr)}"/>')
        el.append(f'<polyline fill="none" stroke="{C_PURPLE}" stroke-width="1.75" points="{polyline_pts(xs_px, ys_lr)}"/>')

        for xp, yp in zip(xs_px, ys_sr):
            el.append(f'<circle cx="{xp:.2f}" cy="{yp:.2f}" r="1.85" fill="{C_CORAL}"/>')
        for xp, yp in zip(xs_px, ys_lr):
            el.append(f'<rect x="{xp-1.75:.2f}" y="{yp-1.75:.2f}" width="3.5" height="3.5" fill="{C_PURPLE}"/>')

        # Left & bottom spines (pure black)
        el.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')
        el.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')

    # Shared axis titles
    el.append(
        f'<text x="15" y="{row_y[0] + ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 15 {row_y[0] + ph/2:.1f})" '
        f'font-family="{FONT_STACK}" font-size="10.2" fill="{C_BLACK}">Test Swap Accuracy (%)</text>'
    )
    el.append(
        f'<text x="15" y="{row_y[1] + ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 15 {row_y[1] + ph/2:.1f})" '
        f'font-family="{FONT_STACK}" font-size="10.2" fill="{C_BLACK}">Test Swap Accuracy (%)</text>'
    )
    for c in range(2):
        el.append(
            f'<text x="{col_x[c] + pw/2:.1f}" y="{H - 8:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="10.2" fill="{C_BLACK}">Matched Relative Depth (% of layers)</text>'
        )

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">\n' + "\n".join(el) + "\n</svg>"
    return svg, width_in, height_in


def build_fig2_static_metrics(pairs: list[tuple[str, str, dict[str, Any]]]) -> tuple[str, float, float]:
    """1x2 Dual Failure Mode of All 4 Static Geometric Metrics (Qwen2.5-3B -> SmolLM2-1.7B)."""
    W, H = 550.0, 232.0
    width_in, height_in = 5.5, 2.32
    d = pairs[2][2]  # Qwen2.5-3B -> SmolLM2-1.7B
    scan = d["depth_scan"]
    depths = [100.0 * r["recipient_depth"] for r in scan]

    el: list[str] = []

    # Shared top legend (ZERO overlap with data curves!)
    leg_y = 13.5
    items = [
        (26.0, "rot", C_PURPLE, "Cross-Model Rotation (%)"),
        (170.0, "mknn", C_BLUE, "mKNN (k=10)"),
        (258.0, "ckal", C_CORAL, "Linear CKA"),
        (340.0, "ckad", C_GREEN, "Debiased CKA"),
        (438.0, "rsa", C_BLACK, "RSA"),
    ]
    for lx, kind, color, label in items:
        if kind == "rot":
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+16}" y2="{leg_y}" stroke="{color}" stroke-width="2.0"/>')
            el.append(f'<circle cx="{lx+8}" cy="{leg_y}" r="2.2" fill="{color}"/>')
        elif kind == "mknn":
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+16}" y2="{leg_y}" stroke="{color}" stroke-width="1.35" stroke-dasharray="4,2.2"/>')
            el.append(f'<polygon points="{lx+8},{leg_y-2.4} {lx+5.8},{leg_y+2.0} {lx+10.2},{leg_y+2.0}" fill="{color}"/>')
        elif kind == "ckal":
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+16}" y2="{leg_y}" stroke="{color}" stroke-width="1.35" stroke-dasharray="4,1.6,1.2,1.6"/>')
            el.append(f'<polygon points="{lx+8},{leg_y-2.4} {lx+10.4},{leg_y} {lx+8},{leg_y+2.4} {lx+5.6},{leg_y}" fill="{color}"/>')
        elif kind == "ckad":
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+16}" y2="{leg_y}" stroke="{color}" stroke-width="1.3" stroke-dasharray="6,2.2"/>')
        else:
            el.append(f'<line x1="{lx}" y1="{leg_y}" x2="{lx+16}" y2="{leg_y}" stroke="{color}" stroke-width="1.35" stroke-dasharray="1.3,2.0"/>')
        el.append(f'<text x="{lx+20}" y="{leg_y+3.3}" font-family="{FONT_STACK}" font-size="9.5" fill="{C_BLACK}">{esc(label)}</text>')

    pw, ph = 204.0, 146.0
    col_x = [42.0, 304.0]
    y0 = 46.0

    panels = [
        (
            "A. Subject Token (Peaks Too Late)",
            "subj",
            [0, 10, 20, 30, 40, 50],
            (-2.0, 53.0),
            (70.0, 96.0, "Semantic fossils", 83.0, 14.0),
        ),
        (
            "B. Final Prompt Token (Peaks Too Early)",
            "last",
            [0, 20, 40, 60, 80, 100],
            (-3.5, 104.0),
            (33.0, 72.0, "Template syntax (0% transfer)", 52.5, 14.0),
        ),
    ]

    for idx, (ptitle, pref, lticks, (lymin, lymax), band) in enumerate(panels):
        x0 = col_x[idx]
        el.append(
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 10:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="10.6" font-weight="700" fill="{C_BLACK}">{esc(ptitle)}</text>'
        )

        # Highlighted failure zone (soft background tint)
        bx1 = map_x(band[0], 0, 100, x0, pw)
        bx2 = map_x(band[1], 0, 100, x0, pw)
        el.append(f'<rect x="{bx1:.2f}" y="{y0}" width="{bx2-bx1:.2f}" height="{ph}" fill="#f2eff8"/>')

        # Grid & Left Y-ticks (integer!)
        for yt in lticks:
            yy = map_y(yt, lymin, lymax, y0, ph)
            el.append(f'<line x1="{x0}" y1="{yy:.2f}" x2="{x0+pw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.6" stroke-dasharray="2.5,2.5"/>')
            el.append(f'<line x1="{x0-3}" y1="{yy:.2f}" x2="{x0}" y2="{yy:.2f}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            el.append(f'<text x="{x0-5.5}" y="{yy+3.1:.2f}" text-anchor="end" font-family="{FONT_STACK}" font-size="9.2" fill="{C_PURPLE}">{yt}</text>')

        # Right Y-ticks (0.0 to 1.0)
        for rt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            yy = map_y(rt, -0.04, 1.06, y0, ph)
            el.append(f'<line x1="{x0+pw}" y1="{yy:.2f}" x2="{x0+pw+3}" y2="{yy:.2f}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            el.append(f'<text x="{x0+pw+5.5}" y="{yy+3.1:.2f}" text-anchor="start" font-family="{FONT_STACK}" font-size="9.0" fill="{C_BLACK}">{rt:.1f}</text>')

        # X-ticks (integer!)
        for xt in [0, 20, 40, 60, 80, 100]:
            xx = map_x(xt, 0, 100, x0, pw)
            if xt > 0:
                el.append(f'<line x1="{xx:.2f}" y1="{y0}" x2="{xx:.2f}" y2="{y0+ph}" stroke="{C_GRID}" stroke-width="0.5" stroke-dasharray="2.5,2.5"/>')
            el.append(f'<line x1="{xx:.2f}" y1="{y0+ph}" x2="{xx:.2f}" y2="{y0+ph+3}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            el.append(f'<text x="{xx:.2f}" y="{y0+ph+13:.2f}" text-anchor="middle" font-family="{FONT_STACK}" font-size="9.2" fill="{C_BLACK}">{xt}</text>')

        xs_px = [map_x(v, 0, 100, x0, pw) for v in depths]
        ys_rot = [map_y(r[f"{pref}_rot"], lymin, lymax, y0, ph) for r in scan]
        ys_mknn = [map_y(r[f"{pref}_mknn"], -0.04, 1.06, y0, ph) for r in scan]
        ys_ckal = [map_y(r[f"{pref}_cka_lin"], -0.04, 1.06, y0, ph) for r in scan]
        ys_ckad = [map_y(r[f"{pref}_cka_deb"], -0.04, 1.06, y0, ph) for r in scan]
        ys_rsa = [map_y(r[f"{pref}_rsa"], -0.04, 1.06, y0, ph) for r in scan]

        # Plot static metrics first, causal rotation on top
        el.append(f'<polyline fill="none" stroke="{C_BLACK}" stroke-width="1.25" stroke-dasharray="1.3,2.0" points="{polyline_pts(xs_px, ys_rsa)}"/>')
        el.append(f'<polyline fill="none" stroke="{C_GREEN}" stroke-width="1.25" stroke-dasharray="5.5,2.2" points="{polyline_pts(xs_px, ys_ckad)}"/>')
        el.append(f'<polyline fill="none" stroke="{C_CORAL}" stroke-width="1.3" stroke-dasharray="4,1.6,1.2,1.6" points="{polyline_pts(xs_px, ys_ckal)}"/>')
        el.append(f'<polyline fill="none" stroke="{C_BLUE}" stroke-width="1.3" stroke-dasharray="4,2.2" points="{polyline_pts(xs_px, ys_mknn)}"/>')
        el.append(f'<polyline fill="none" stroke="{C_PURPLE}" stroke-width="2.0" points="{polyline_pts(xs_px, ys_rot)}"/>')

        for xp, yp in zip(xs_px, ys_mknn):
            el.append(f'<polygon points="{xp:.2f},{yp-2.1:.2f} {xp-1.9:.2f},{yp+1.7:.2f} {xp+1.9:.2f},{yp+1.7:.2f}" fill="{C_BLUE}"/>')
        for xp, yp in zip(xs_px, ys_ckal):
            el.append(f'<polygon points="{xp:.2f},{yp-2.1:.2f} {xp+2.0:.2f},{yp:.2f} {xp:.2f},{yp+2.1:.2f} {xp-2.0:.2f},{yp:.2f}" fill="{C_CORAL}"/>')
        for xp, yp in zip(xs_px, ys_rot):
            el.append(f'<circle cx="{xp:.2f}" cy="{yp:.2f}" r="2.0" fill="{C_PURPLE}"/>')

        # Zone callout label (placed cleanly where space is open)
        if idx == 0:
            lx_mid = map_x(90.0, 0, 100, x0, pw)
            el.append(
                f'<text x="{lx_mid:.1f}" y="{y0 + ph - 38:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="8.0" fill="{C_BLACK}">Semantic</text>'
            )
            el.append(
                f'<text x="{lx_mid:.1f}" y="{y0 + ph - 28:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="8.0" fill="{C_BLACK}">fossils</text>'
            )
        else:
            lx_mid = (bx1 + bx2) / 2.0
            el.append(
                f'<text x="{lx_mid:.1f}" y="{y0 + ph - 34:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="8.3" fill="{C_BLACK}">Template syntax</text>'
            )
            el.append(
                f'<text x="{lx_mid:.1f}" y="{y0 + ph - 24:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="8.3" fill="{C_BLACK}">(0% transfer)</text>'
            )

        # Spines
        el.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')
        el.append(f'<line x1="{x0+pw}" y1="{y0}" x2="{x0+pw}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')
        el.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')

        # Axis titles (outer left & outer right only—keeps center gutter completely clean!)
        if idx == 0:
            el.append(
                f'<text x="{x0 - 28:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" '
                f'transform="rotate(-90 {x0 - 28:.1f} {y0 + ph/2:.1f})" '
                f'font-family="{FONT_STACK}" font-size="9.6" fill="{C_PURPLE}">Causal Swap Accuracy (%)</text>'
            )
        else:
            el.append(
                f'<text x="{x0 + pw + 31:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" '
                f'transform="rotate(-90 {x0 + pw + 31:.1f} {y0 + ph/2:.1f})" '
                f'font-family="{FONT_STACK}" font-size="9.6" fill="{C_BLACK}">Static Similarity Score</text>'
            )
        el.append(
            f'<text x="{x0 + pw/2:.1f}" y="{H - 8:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="9.8" fill="{C_BLACK}">Matched Relative Depth (%)</text>'
        )

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">\n' + "\n".join(el) + "\n</svg>"
    return svg, width_in, height_in


def build_fig3_unembedding(pairs: list[tuple[str, str, dict[str, Any]]]) -> tuple[str, float, float]:
    """1x2 Unembedding Decomposition Bar Charts with ZERO legend overlap."""
    W, H = 550.0, 246.0
    width_in, height_in = 5.5, 2.46
    el: list[str] = []

    # Shared compact 2-row centered top legend (100% outside plot area!)
    legend_rows = [
        [
            (72.0, C_PURPLE, 'Hidden Rot (Subj-Disj)'),
            (218.0, C_BLUE, 'Pure W<tspan dy="2" font-size="7.2">U</tspan><tspan dy="-2"> (Subj-Disj)</tspan>'),
            (350.0, C_CORAL, 'Hidden Rot (100% Unseen Ans)'),
        ],
        [
            (118.0, C_AMBER, 'Pure W<tspan dy="2" font-size="7.2">U</tspan><tspan dy="-2"> (100% Unseen Ans)</tspan>'),
            (296.0, C_SLATE, 'Best Control (100% Unseen Ans)'),
        ],
    ]
    for r_idx, row in enumerate(legend_rows):
        ly = 11.0 + r_idx * 14.0
        for lx, col, lbl in row:
            el.append(f'<rect x="{lx}" y="{ly-6.5}" width="10" height="7" fill="{col}"/>')
            el.append(f'<text x="{lx+14}" y="{ly}" font-family="{FONT_STACK}" font-size="9.2" fill="{C_BLACK}">{lbl}</text>')

    pw, ph = 230.0, 140.0
    col_x = [42.0, 304.0]
    y0 = 56.0
    yticks = [0, 20, 40, 60, 80, 100]
    bar_colors = [C_PURPLE, C_BLUE, C_CORAL, C_AMBER, C_SLATE]

    panel_specs = [
        ("A. Mid-Layer Subject Token", "mid_subject_token"),
        ("B. Late-Layer Final Token", "late_final_token"),
    ]

    for p_idx, (ptitle, key) in enumerate(panel_specs):
        x0 = col_x[p_idx]
        el.append(
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 9:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="10.8" font-weight="700" fill="{C_BLACK}">{esc(ptitle)}</text>'
        )

        # Horizontal dashed grid + integer Y-ticks
        for yt in yticks:
            yy = map_y(yt, 0, 108, y0, ph)
            if yt > 0:
                el.append(f'<line x1="{x0}" y1="{yy:.2f}" x2="{x0+pw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.6" stroke-dasharray="2.5,2.5"/>')
            el.append(f'<line x1="{x0-3}" y1="{yy:.2f}" x2="{x0}" y2="{yy:.2f}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            if p_idx == 0:
                el.append(f'<text x="{x0-5.5}" y="{yy+3.1:.2f}" text-anchor="end" font-family="{FONT_STACK}" font-size="9.3" fill="{C_BLACK}">{yt}</text>')

        # Bars (sharp 90-degree rectangles, clean spacing between bar value labels)
        n_groups = len(pairs)
        group_span = pw / n_groups
        bw = 8.4
        gap = 1.6
        total_bw = 5 * bw + 4 * gap

        for g_idx, (_full, short_label, d) in enumerate(pairs):
            sub = d["unembedding_decomposition"][key]
            vals = [
                sub["subject_disjoint_all"]["rotation_hidden"],
                sub["subject_disjoint_all"]["rotation_vocab_wu"],
                sub["answer_disjoint_100pct_unseen"]["rotation_hidden"],
                sub["answer_disjoint_100pct_unseen"]["rotation_vocab_wu"],
                sub["answer_disjoint_100pct_unseen"]["best_control"],
            ]
            gx_center = x0 + (g_idx + 0.5) * group_span
            start_x = gx_center - total_bw / 2.0
            y_base = map_y(0, 0, 108, y0, ph)

            for b_idx, val in enumerate(vals):
                bx = start_x + b_idx * (bw + gap)
                by = map_y(val, 0, 108, y0, ph)
                bh = max(0.0, y_base - by)
                if bh > 0.1:
                    el.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{bar_colors[b_idx]}"/>')
                el.append(
                    f'<text x="{bx + bw/2:.2f}" y="{by - 3.0:.2f}" text-anchor="middle" '
                    f'font-family="{FONT_STACK}" font-size="7.4" fill="{C_BLACK}">{val:.0f}</text>'
                )

            el.append(f'<line x1="{gx_center:.2f}" y1="{y_base:.2f}" x2="{gx_center:.2f}" y2="{y_base+3:.2f}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            src_lbl, dst_lbl = short_label.split("\u2192")
            el.append(
                f'<text x="{gx_center:.2f}" y="{y_base+13.5:.2f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="8.6" fill="{C_BLACK}">{esc(src_lbl)}</text>'
            )
            el.append(
                f'<text x="{gx_center:.2f}" y="{y_base+24.0:.2f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="8.6" fill="{C_BLACK}">\u2192 {esc(dst_lbl)}</text>'
            )

        # Left & bottom spines
        el.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')
        el.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')

    el.append(
        f'<text x="14" y="{y0 + ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {y0 + ph/2:.1f})" '
        f'font-family="{FONT_STACK}" font-size="10.0" fill="{C_BLACK}">Test Swap Accuracy (%)</text>'
    )

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">\n' + "\n".join(el) + "\n</svg>"
    return svg, width_in, height_in


def build_fig4_correlations(pairs: list[tuple[str, str, dict[str, Any]]]) -> tuple[str, float, float]:
    """1x2 Spearman Correlation Summary across all 4 pairs and 2 positions."""
    W, H = 550.0, 224.0
    width_in, height_in = 5.5, 2.24
    el: list[str] = []

    pair_colors = [C_BLUE, C_BLUE_LT, C_PURPLE, C_CORAL]

    # Single clean centered top legend
    leg_y = 13.0
    leg_xs = [76.0, 186.0, 296.0, 396.0]
    for idx, (_full, short_label, _d) in enumerate(pairs):
        lx = leg_xs[idx]
        el.append(f'<rect x="{lx}" y="{leg_y-6.5}" width="10" height="7" fill="{pair_colors[idx]}"/>')
        el.append(f'<text x="{lx+14}" y="{leg_y}" font-family="{FONT_STACK}" font-size="9.4" fill="{C_BLACK}">{esc(short_label)}</text>')

    pw, ph = 224.0, 140.0
    col_x = [46.0, 306.0]
    y0 = 42.0
    yticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
    metrics = [
        ("self", "Self-swap"),
        ("mknn", "mKNN"),
        ("cka_lin", "Lin. CKA"),
        ("cka_deb", "Deb. CKA"),
        ("rsa", "RSA"),
    ]
    panels = [
        ("A. Subject Token (All Layers)", "subj"),
        ("B. Final Prompt Token (All Layers)", "last"),
    ]

    for p_idx, (ptitle, pos_key) in enumerate(panels):
        x0 = col_x[p_idx]
        el.append(
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 9:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="10.8" font-weight="700" fill="{C_BLACK}">{esc(ptitle)}</text>'
        )

        # Grid & Y-ticks
        for yt in yticks:
            yy = map_y(yt, -1.08, 1.08, y0, ph)
            if abs(yt) > 1e-6:
                el.append(f'<line x1="{x0}" y1="{yy:.2f}" x2="{x0+pw}" y2="{yy:.2f}" stroke="{C_GRID}" stroke-width="0.6" stroke-dasharray="2.5,2.5"/>')
            el.append(f'<line x1="{x0-3}" y1="{yy:.2f}" x2="{x0}" y2="{yy:.2f}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            if p_idx == 0:
                lbl = f"{yt:+.1f}" if yt > 0 else f"{yt:.1f}"
                el.append(f'<text x="{x0-5.5}" y="{yy+3.1:.2f}" text-anchor="end" font-family="{FONT_STACK}" font-size="9.2" fill="{C_BLACK}">{lbl}</text>')

        y_zero = map_y(0.0, -1.08, 1.08, y0, ph)

        # Grouped bars
        group_span = pw / len(metrics)
        bw = 8.4
        gap = 0.8
        total_bw = 4 * bw + 3 * gap

        for m_idx, (m_key, m_lbl) in enumerate(metrics):
            gx_center = x0 + (m_idx + 0.5) * group_span
            start_x = gx_center - total_bw / 2.0
            for pair_idx, (_full, _short, d) in enumerate(pairs):
                val = d["correlations"][pos_key][m_key]["rho"]
                bx = start_x + pair_idx * (bw + gap)
                y_val = map_y(val, -1.08, 1.08, y0, ph)
                top = min(y_zero, y_val)
                bh = abs(y_val - y_zero)
                el.append(f'<rect x="{bx:.2f}" y="{top:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{pair_colors[pair_idx]}"/>')

            el.append(f'<line x1="{gx_center:.2f}" y1="{y0+ph}" x2="{gx_center:.2f}" y2="{y0+ph+3}" stroke="{C_BLACK}" stroke-width="0.8"/>')
            el.append(
                f'<text x="{gx_center:.2f}" y="{y0+ph+14:.2f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="8.8" fill="{C_BLACK}">{esc(m_lbl)}</text>'
            )

        # Solid black zero axis line + left/bottom spines
        el.append(f'<line x1="{x0}" y1="{y_zero:.2f}" x2="{x0+pw}" y2="{y_zero:.2f}" stroke="{C_BLACK}" stroke-width="0.9"/>')
        el.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')
        el.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{C_BLACK}" stroke-width="0.95"/>')

    el.append(
        f'<text x="13" y="{y0 + ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 13 {y0 + ph/2:.1f})" '
        f'font-family="{FONT_STACK}" font-size="9.8" fill="{C_BLACK}">Spearman \u03c1 with Cross-Model Rot</text>'
    )

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">\n' + "\n".join(el) + "\n</svg>"
    return svg, width_in, height_in


def main() -> None:
    pairs = load_all_pairs()
    builders = [
        ("fig1_4pair_x_curves.pdf", build_fig1_x_curves),
        ("fig2_all_static_metrics_failure.pdf", build_fig2_static_metrics),
        ("fig3_unembedding_decomposition.pdf", build_fig3_unembedding),
        ("fig4_correlation_summary.pdf", build_fig4_correlations),
    ]
    out_png_dir = ROOT / "figures" / "png"
    for fname, fn in builders:
        svg, w_in, h_in = fn(pairs)
        paper_pdf = OUT_PAPER_FIGS / fname
        repo_pdf = OUT_REPO_FIGS / fname
        repo_png = out_png_dir / fname.replace(".pdf", ".png")
        svg_to_vector_pdf(svg, w_in, h_in, paper_pdf, png_path=repo_png)
        repo_pdf.parent.mkdir(parents=True, exist_ok=True)
        repo_pdf.write_bytes(paper_pdf.read_bytes())
        print(
            f"Generated verified 1-page vector PDF + PNG: {paper_pdf.name} "
            f"({paper_pdf.stat().st_size/1024:.1f} KB PDF, {repo_png.stat().st_size/1024:.1f} KB PNG)"
        )


if __name__ == "__main__":
    main()
