"""
Render README GIFs for rag-mcp-pipeline.
  pip install cairocffi   # plus ffmpeg on PATH
  python scripts/render_readme_gifs.py docs/assets
Produces how-it-works.gif and rrf-fusion.gif.
"""

import math
import os
import subprocess
import sys
import tempfile

import cairocffi as cairo

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
W, H, FPS = 960, 540, 15

# GitHub-dark-ish palette
BG = (0x0D, 0x11, 0x17)
PANEL = (0x16, 0x1B, 0x22)
BORDER = (0x30, 0x36, 0x3D)
TEXT = (0xE6, 0xED, 0xF3)
MUTED = (0x8B, 0x94, 0x9E)
TEAL = (0x2D, 0xD4, 0xBF)
VIOLET = (0xA7, 0x8B, 0xFA)
AMBER = (0xFB, 0xBF, 0x24)
BLUE = (0x58, 0xA6, 0xFF)
GREEN = (0x3F, 0xB9, 0x50)

SANS, MONO = "Inter", "DejaVu Sans Mono"


def rgb(c, a=1.0):
    return (c[0] / 255, c[1] / 255, c[2] / 255, a)


def mix(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def seg(t, a, b):
    """Progress 0..1 of t within [a, b]."""
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def rrect(cx, x, y, w, h, r):
    cx.new_path()
    cx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    cx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    cx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cx.close_path()


def text(cx, s, x, y, size, color, weight="normal", align="center", font=SANS, alpha=1.0):
    cx.select_font_face(
        font,
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if weight == "bold" else cairo.FONT_WEIGHT_NORMAL,
    )
    cx.set_font_size(size)
    xb, _, width, _, _, _ = cx.text_extents(s)
    if align == "center":
        x -= width / 2 + xb
    elif align == "right":
        x -= width + xb
    cx.set_source_rgba(*rgb(color, alpha))
    cx.move_to(x, y)
    cx.show_text(s)
    return width


def background(cx, title, subtitle):
    cx.set_source_rgba(*rgb(BG))
    cx.paint()
    text(cx, title, 32, 44, 22, TEXT, "bold", "left")
    text(cx, subtitle, 32, 68, 13.5, MUTED, align="left")


def node(cx, x, y, w, h, title, sub, act, accent, glow=0.0):
    """act: 0 idle → 1 active. glow: 0..1 pulse when a packet arrives."""
    if glow > 0:
        for i in range(4, 0, -1):
            rrect(cx, x - i * 3, y - i * 3, w + i * 6, h + i * 6, 12 + i * 3)
            cx.set_source_rgba(*rgb(accent, 0.05 * glow))
            cx.fill()
    rrect(cx, x, y, w, h, 10)
    cx.set_source_rgba(*rgb(mix(PANEL, accent, 0.10 * act)))
    cx.fill_preserve()
    cx.set_line_width(1.5 + 0.5 * act)
    cx.set_source_rgba(*rgb(mix(BORDER, accent, act)))
    cx.stroke()
    text(
        cx,
        title,
        x + w / 2,
        y + h / 2 - (3 if sub else -5),
        14.5,
        mix(MUTED, TEXT, 0.4 + 0.6 * act),
        "bold",
    )
    if sub:
        text(cx, sub, x + w / 2, y + h / 2 + 15, 11, mix(MUTED, accent, 0.6 * act), font=MONO)


def edge(cx, pts, prog, accent, dim_alpha=1.0):
    """Polyline; dim base always, bright overlay up to prog (0..1)."""
    cx.set_line_width(2)
    cx.set_line_cap(cairo.LINE_CAP_ROUND)
    cx.set_line_join(cairo.LINE_JOIN_ROUND)
    cx.set_source_rgba(*rgb(BORDER, dim_alpha))
    cx.move_to(*pts[0])
    for p in pts[1:]:
        cx.line_to(*p)
    cx.stroke()
    if prog <= 0:
        return
    lens = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    target = sum(lens) * clamp(prog)
    cx.set_source_rgba(*rgb(accent))
    cx.move_to(*pts[0])
    acc = 0
    for i, L in enumerate(lens):
        if acc + L >= target:
            f = (target - acc) / L if L else 1
            cx.line_to(
                pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f,
                pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f,
            )
            break
        cx.line_to(*pts[i + 1])
        acc += L
    cx.stroke()
    # arrowhead at the end once complete
    if prog >= 1:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ang = math.atan2(y1 - y0, x1 - x0)
        cx.move_to(x1, y1)
        cx.line_to(x1 - 9 * math.cos(ang - 0.45), y1 - 9 * math.sin(ang - 0.45))
        cx.line_to(x1 - 9 * math.cos(ang + 0.45), y1 - 9 * math.sin(ang + 0.45))
        cx.close_path()
        cx.fill()


def point_on(pts, prog):
    lens = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    target = sum(lens) * clamp(prog)
    acc = 0
    for i, L in enumerate(lens):
        if acc + L >= target:
            f = (target - acc) / L if L else 1
            return (
                pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f,
                pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f,
            )
        acc += L
    return pts[-1]


def packet(cx, p, accent, label=None):
    for r, a in ((11, 0.18), (7, 0.35)):
        cx.arc(p[0], p[1], r, 0, 2 * math.pi)
        cx.set_source_rgba(*rgb(accent, a))
        cx.fill()
    cx.arc(p[0], p[1], 4.5, 0, 2 * math.pi)
    cx.set_source_rgba(*rgb(accent))
    cx.fill()
    if label:
        text(cx, label, p[0], p[1] - 16, 10.5, accent, font=MONO)


def section_label(cx, x, y, num, label, accent, alpha):
    cx.arc(x + 11, y - 5, 11, 0, 2 * math.pi)
    cx.set_source_rgba(*rgb(accent, alpha))
    cx.fill()
    text(cx, num, x + 11, y, 12.5, BG, "bold", alpha=alpha)
    text(cx, label, x + 30, y, 13, accent, "bold", "left", alpha=alpha)


def encode(frames_dir, n, out_path, hold_last=0):
    pal = os.path.join(frames_dir, "pal.png")
    pattern = os.path.join(frames_dir, "f%04d.png")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            pattern,
            "-vf",
            "palettegen=max_colors=96:stats_mode=full:reserve_transparent=0",
            pal,
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            pattern,
            "-i",
            pal,
            "-lavfi",
            "paletteuse=dither=none:diff_mode=rectangle",
            "-loop",
            "0",
            out_path,
        ],
        check=True,
    )


def render(name, dur, draw):
    n = int(dur * FPS)
    with tempfile.TemporaryDirectory() as td:
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        for i in range(n):
            cx = cairo.Context(surf)
            cx.set_antialias(cairo.ANTIALIAS_BEST)
            draw(cx, i / FPS)
            surf.write_to_png(os.path.join(td, f"f{i:04d}.png"))
        out = os.path.join(OUT, name)
        encode(td, n, out)
    print(f"{name}: {n} frames, {os.path.getsize(out) / 1024:.0f} KB")


# ─────────────────────────────── GIF 1: how it works ───────────────────────────────
NW, NH = 132, 62
ROW1_Y, ROW2_Y = 132, 352
ING = [  # x, title, sub, caption shown once reached
    (32, "Sources", "CSV·JSON·SQL·API", "messy, multi-source"),
    (188, "Normalize", "aliases · dedup", "e_mail → email"),
    (344, "Profile", "quality score", None),  # caption = animated score
    (500, "Chunk", "sentence · 512w", "source kept on chunk"),
    (656, "Embed", "OpenAI 1536-d", "batched"),
    (812, "pgvector", "HNSW + GIN", "rag_chunks"),
]
T_ING0, T_ING_HOP = 0.8, 0.85  # start, seconds per hop
T_Q0 = T_ING0 + T_ING_HOP * 5 + 0.9
QD = 0.8  # query hop


def how_it_works(cx, t):
    background(
        cx,
        "How rag-mcp-pipeline works",
        "Messy data in → cleaned, profiled, chunked, embedded → Claude queries it over MCP with hybrid search",
    )

    # ── ① INGEST row ──
    section_label(cx, 32, ROW1_Y - 22, "1", "INGEST  ·  POST /ingest", TEAL, 1.0)
    cy = ROW1_Y + NH / 2
    for k in range(5):
        x0 = ING[k][0] + NW
        x1 = ING[k + 1][0]
        prog = seg(t, T_ING0 + k * T_ING_HOP, T_ING0 + (k + 1) * T_ING_HOP)
        edge(cx, [(x0 + 4, cy), (x1 - 4, cy)], ease(prog), TEAL)
    for k, (x, title, sub, cap) in enumerate(ING):
        arrive = T_ING0 + k * T_ING_HOP - (0.4 if k == 0 else 0)
        act = ease(seg(t, arrive - 0.1, arrive + 0.2))
        glow = max(0.0, 1 - abs(t - arrive) / 0.45) if t < T_Q0 else 0
        node(cx, x, ROW1_Y, NW, NH, title, sub, act, TEAL, glow)
        ca = ease(seg(t, arrive + 0.05, arrive + 0.4))
        if ca > 0:
            if k == 2:
                score = 0.94 * ease_out(seg(t, arrive, arrive + 0.9))
                col = mix(AMBER, GREEN, ease(seg(t, arrive + 0.5, arrive + 0.9)))
                text(
                    cx,
                    f"score {score:.2f}",
                    x + NW / 2,
                    ROW1_Y + NH + 22,
                    12.5,
                    col,
                    "bold",
                    font=MONO,
                    alpha=ca,
                )
            else:
                text(cx, cap, x + NW / 2, ROW1_Y + NH + 22, 11.5, MUTED, font=MONO, alpha=ca)
    # ingest packet
    if T_ING0 <= t <= T_ING0 + T_ING_HOP * 5:
        k = min(int((t - T_ING0) / T_ING_HOP), 4)
        prog = ease(seg(t, T_ING0 + k * T_ING_HOP, T_ING0 + (k + 1) * T_ING_HOP))
        labels = ["raw rows", "clean rows", "profiled", "chunks", "vectors"]
        packet(cx, point_on([(ING[k][0] + NW, cy), (ING[k + 1][0], cy)], prog), TEAL, labels[k])

    # divider
    cx.set_source_rgba(*rgb(BORDER, 0.6))
    cx.set_line_width(1)
    cx.set_dash([4, 6])
    cx.move_to(32, 268)
    cx.line_to(W - 32, 268)
    cx.stroke()
    cx.set_dash([])

    # ── ② QUERY row ──
    qa = ease(seg(t, T_Q0 - 0.6, T_Q0))
    section_label(
        cx, 32, ROW2_Y - 22, "2", "QUERY  ·  Claude → MCP tool call", VIOLET, max(0.35, qa)
    )

    claude = (32, ROW2_Y)
    mcp = (210, ROW2_Y)
    dense = (420, ROW2_Y - 46)
    fts = (420, ROW2_Y + 46)
    rrf = (630, ROW2_Y)
    out = (812, ROW2_Y)
    db_bottom = (ING[5][0] + 16, ROW1_Y + NH)
    ccy = ROW2_Y + NH / 2

    t1 = T_Q0  # claude → mcp
    t2 = t1 + QD  # mcp → dense/fts
    t3 = t2 + QD  # dense/fts ↔ db
    t4 = t3 + QD  # → rrf
    t5 = t4 + QD  # rrf → out
    t6 = t5 + QD

    paths = {
        "cm": [(claude[0] + NW, ccy), (mcp[0], ccy)],
        "md": [
            (mcp[0] + NW, ccy),
            (mcp[0] + NW + 20, ccy),
            (mcp[0] + NW + 20, dense[1] + NH / 2),
            (dense[0], dense[1] + NH / 2),
        ],
        "mf": [
            (mcp[0] + NW, ccy),
            (mcp[0] + NW + 20, ccy),
            (mcp[0] + NW + 20, fts[1] + NH / 2),
            (fts[0], fts[1] + NH / 2),
        ],
        "dr": [
            (dense[0] + NW, dense[1] + NH / 2),
            (rrf[0] - 22, dense[1] + NH / 2),
            (rrf[0] - 22, ccy),
            (rrf[0], ccy),
        ],
        "fr": [
            (fts[0] + NW, fts[1] + NH / 2),
            (rrf[0] - 22, fts[1] + NH / 2),
            (rrf[0] - 22, ccy),
            (rrf[0], ccy),
        ],
        "ro": [(rrf[0] + NW, ccy), (out[0], ccy)],
        "db": [
            (dense[0] + NW / 2, dense[1]),
            (dense[0] + NW / 2, 300),
            (db_bottom[0], 300),
            (db_bottom[0], db_bottom[1] + 4),
        ],
    }
    edge(cx, paths["cm"], ease(seg(t, t1, t2)), VIOLET)
    edge(cx, paths["md"], ease(seg(t, t2, t3)), VIOLET)
    edge(cx, paths["mf"], ease(seg(t, t2, t3)), VIOLET)
    # db lookup (dotted feel: dim, then lit)
    edge(cx, paths["db"], ease(seg(t, t2 + 0.3, t3)), BLUE, dim_alpha=0.6)
    edge(cx, paths["dr"], ease(seg(t, t3, t4)), VIOLET)
    edge(cx, paths["fr"], ease(seg(t, t3, t4)), VIOLET)
    edge(cx, paths["ro"], ease(seg(t, t4, t5)), VIOLET)

    def qnode(pos, title, sub, arrive):
        act = max(0.0, ease(seg(t, arrive - 0.1, arrive + 0.2)))
        glow = max(0.0, 1 - abs(t - arrive) / 0.45)
        node(cx, pos[0], pos[1], NW, NH, title, sub, act, VIOLET, glow)

    qnode(claude, "Claude", "MCP client", t1 - 0.2)
    qnode(mcp, "MCP server", "search_data()", t2)
    qnode(dense, "Dense", "cosine · HNSW", t3)
    qnode(fts, "Full-text", "ts_rank · GIN", t3)
    qnode(rrf, "RRF fuse", "Σ 1/(60+rank)", t4)
    qnode(out, "Context", "chunks + sources", t5)

    # tool-call bubble
    ba = ease(seg(t, t1, t1 + 0.4))
    if ba > 0:
        text(
            cx,
            'search_data("late shipments")',
            mcp[0] + NW / 2 - 30,
            ROW2_Y + NH + 24,
            11.5,
            VIOLET,
            font=MONO,
            alpha=ba,
        )
    ra = ease(seg(t, t5, t5 + 0.5))
    if ra > 0:
        text(
            cx,
            "→ back to Claude",
            out[0] + NW / 2,
            ROW2_Y + NH + 24,
            11.5,
            GREEN,
            font=MONO,
            alpha=ra,
        )

    # query packets
    if t1 <= t < t2:
        packet(cx, point_on(paths["cm"], ease(seg(t, t1, t2))), VIOLET, "query")
    elif t2 <= t < t3:
        p = ease(seg(t, t2, t3))
        packet(cx, point_on(paths["md"], p), VIOLET)
        packet(cx, point_on(paths["mf"], p), VIOLET)
        packet(cx, point_on(paths["db"], ease(seg(t, t2 + 0.3, t3))), BLUE)
    elif t3 <= t < t4:
        p = ease(seg(t, t3, t4))
        packet(cx, point_on(paths["dr"], p), VIOLET, "top-k")
        packet(cx, point_on(paths["fr"], p), VIOLET, "top-k")
    elif t4 <= t < t5:
        packet(cx, point_on(paths["ro"], ease(seg(t, t4, t5))), GREEN, "ranked")

    # footer
    fa = ease(seg(t, t5 + 0.3, t6 + 0.3))
    text(
        cx,
        "Also exposed as REST: /search · /ingest · /profile · /sources · /evaluate",
        W / 2,
        H - 26,
        12,
        MUTED,
        alpha=max(0.0, fa),
    )

    # fade-out to loop cleanly
    fo = seg(t, HOW_DUR - 0.6, HOW_DUR)
    if fo > 0:
        cx.set_source_rgba(*rgb(BG, ease(fo)))
        cx.paint()


HOW_DUR = T_Q0 + QD * 5 + 2.6


# ─────────────────────────────── GIF 2: RRF fusion ───────────────────────────────
DENSE = ["late-ship-1042", "delay-policy", "refund-2210", "weather-ops", "carrier-sla"]
FTS = ["refund-2210", "late-ship-1042", "refund-policy", "carrier-sla", "returns-faq"]
K = 60


def fused():
    scores = {}
    for lst in (DENSE, FTS):
        for r, d in enumerate(lst, start=1):
            scores[d] = scores.get(d, 0) + 1 / (K + r)
    return sorted(scores.items(), key=lambda kv: -kv[1])


FUSED = fused()[:5]
COLX = {"dense": 40, "fts": 340, "fused": 650}
CW, RH, RY0 = 270, 50, 168
BOTH = set(DENSE) & set(FTS)


def item(cx, x, y, w, label, rank, accent, alpha=1.0, score=None, score_a=0.0, hl=0.0, bar=None):
    rrect(cx, x, y, w, RH - 10, 8)
    cx.set_source_rgba(*rgb(mix(PANEL, AMBER, 0.12 * hl), alpha))
    cx.fill_preserve()
    cx.set_line_width(1.5)
    cx.set_source_rgba(*rgb(mix(BORDER, AMBER if hl else accent, 0.6 if hl else 0.35), alpha))
    cx.stroke()
    text(cx, f"#{rank}", x + 14, y + 25, 12.5, accent, "bold", "left", font=MONO, alpha=alpha)
    text(cx, label, x + 48, y + 25, 13, TEXT, align="left", font=MONO, alpha=alpha)
    if score is not None and score_a > 0:
        text(
            cx,
            score,
            x + w - 12,
            y + 25,
            11.5,
            AMBER,
            align="right",
            font=MONO,
            alpha=alpha * score_a,
        )
    if bar is not None:
        bw = (w - 20) * bar
        rrect(cx, x + 10, y + RH - 16, max(bw, 2), 3, 1.5)
        cx.set_source_rgba(*rgb(GREEN, alpha))
        cx.fill()


def rrf_frame(cx, t):
    background(
        cx,
        "Hybrid search: Reciprocal Rank Fusion",
        "Dense and full-text retrievers each return a ranking; RRF merges them so chunks both agree on rise to the top",
    )
    # query chip
    qa = ease(seg(t, 0.2, 0.7))
    rrect(cx, 32, 92, 300, 30, 15)
    cx.set_source_rgba(*rgb(PANEL, qa))
    cx.fill_preserve()
    cx.set_source_rgba(*rgb(VIOLET, 0.7 * qa))
    cx.set_line_width(1.5)
    cx.stroke()
    text(
        cx,
        'query: "late shipment refund"',
        46,
        112,
        12.5,
        VIOLET,
        align="left",
        font=MONO,
        alpha=qa,
    )
    # formula
    fa = ease(seg(t, 3.0, 3.5))
    text(
        cx,
        "score(chunk) = Σ  1 / (60 + rank)",
        W - 40,
        112,
        15,
        AMBER,
        "bold",
        "right",
        font=MONO,
        alpha=fa,
    )

    heads = [
        ("dense", "Dense · cosine (HNSW)", BLUE),
        ("fts", "Full-text · ts_rank (GIN)", TEAL),
        ("fused", "Fused · RRF", GREEN),
    ]
    for key, label, col in heads:
        a = ease(seg(t, 0.8 if key != "fused" else 5.0, 1.3 if key != "fused" else 5.5))
        text(cx, label, COLX[key], 154, 14, col, "bold", "left", alpha=a)

    # source lists
    T_MOVE = 5.4
    for key, lst, col in (("dense", DENSE, BLUE), ("fts", FTS, TEAL)):
        for r, d in enumerate(lst, start=1):
            appear = ease_out(
                seg(
                    t,
                    1.0 + 0.15 * r + (0.5 if key == "fts" else 0),
                    1.5 + 0.15 * r + (0.5 if key == "fts" else 0),
                )
            )
            if appear <= 0:
                continue
            x0, y0 = COLX[key], RY0 + (r - 1) * RH
            sa = ease(seg(t, 3.3 + 0.08 * r, 3.7 + 0.08 * r))
            hl = ease(seg(t, 4.3, 4.8)) if d in BOTH else 0.0
            # ghost stays in place, copy flies to fused slot
            in_fused = [f[0] for f in FUSED]
            ghost_alpha = (
                1.0 if d not in in_fused else 1 - 0.55 * ease(seg(t, T_MOVE, T_MOVE + 0.6))
            )
            item(
                cx,
                x0 - 30 * (1 - appear),
                y0,
                CW,
                d,
                r,
                col,
                appear * ghost_alpha,
                f"1/{K + r}={1 / (K + r):.4f}".replace("=0.", "=."),
                sa,
                hl,
            )

    # flying copies → fused
    for fi, (d, s) in enumerate(FUSED):
        tgt = (COLX["fused"], RY0 + fi * RH)
        start = T_MOVE + 0.42 * fi
        p = ease(seg(t, start, start + 0.9))
        if p <= 0:
            continue
        sources = [(COLX["dense"], RY0 + DENSE.index(d) * RH)] if d in DENSE else []
        sources += [(COLX["fts"], RY0 + FTS.index(d) * RH)] if d in FTS else []
        if p < 1:
            for sx, sy in sources:
                # small chip flying from the label position to the fused slot
                x = sx + 40 + (tgt[0] + 40 - sx - 40) * p
                y = sy + 7 + (tgt[1] - sy) * p
                rrect(cx, x, y, 150, 26, 13)
                cx.set_source_rgba(*rgb(mix(PANEL, GREEN, 0.18)))
                cx.fill_preserve()
                cx.set_line_width(1.2)
                cx.set_source_rgba(*rgb(GREEN, 0.8))
                cx.stroke()
                text(cx, d, x + 75, y + 17.5, 12, TEXT, font=MONO)
        else:
            bar = ease(seg(t, start + 0.9, start + 1.5)) * (s / FUSED[0][1])
            n = len(sources)
            item(
                cx,
                tgt[0],
                tgt[1],
                CW,
                d,
                fi + 1,
                GREEN,
                1.0,
                f"{s:.4f}",
                1.0,
                1.0 if n == 2 else 0.0,
                bar,
            )
            if n == 2:
                text(
                    cx,
                    "both",
                    tgt[0] + CW + 8,
                    tgt[1] + 25,
                    11,
                    AMBER,
                    "bold",
                    "left",
                    font=MONO,
                    alpha=ease(seg(t, start + 1.0, start + 1.4)),
                )

    ca = ease(seg(t, 9.0, 9.6))
    text(
        cx,
        "Chunks found by both retrievers (amber) outrank strong single-retriever hits — no score normalization needed.",
        W / 2,
        H - 30,
        12.5,
        MUTED,
        alpha=ca,
    )

    fo = seg(t, RRF_DUR - 0.6, RRF_DUR)
    if fo > 0:
        cx.set_source_rgba(*rgb(BG, ease(fo)))
        cx.paint()


RRF_DUR = 13.0

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[2] if len(sys.argv) > 2 else None
    if only in (None, "how"):
        render("how-it-works.gif", HOW_DUR, how_it_works)
    if only in (None, "rrf"):
        render("rrf-fusion.gif", RRF_DUR, rrf_frame)
