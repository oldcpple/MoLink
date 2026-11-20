#!/usr/bin/env python
"""Figure 1: PP2 architecture schematic -> figs/fig01_architecture.svg.

Pure SVG (no external assets, system sans-serif fonts), so it renders in
GitHub markdown, browsers and vector editors. All coordinates are computed
here; edit this file and re-run:  python make_arch.py
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figs" / "fig01_architecture.svg"

W, H = 1040, 590
INK, INK2, MUTED = "#1f2328", "#57606a", "#8c959f"
BLUE, BLUE_L, BLUE_BG = "#0b5cad", "#d7e7f8", "#f3f8fd"
VERM, VERM_L = "#c2410c", "#fbe3d6"
GREEN = "#0f7b5f"
LINE = "#d0d7de"
FONT = "Helvetica, Arial, 'DejaVu Sans', sans-serif"

els: list[str] = []


def add(s: str):
    els.append(s)


def rect(x, y, w, h, fill="#fff", stroke=LINE, sw=1.2, rx=8, extra=""):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')


def text(x, y, s, size=13, fill=INK, weight="normal", anchor="start",
         style=""):
    add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}" {style}>{s}</text>')


def line(x1, y1, x2, y2, stroke=INK2, sw=1.6, dash="", marker=True):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = ' marker-end="url(#arr)"' if marker else ""
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
        f'stroke-width="{sw}"{d}{m}/>')


def arrow_poly(x1, x2, ymid, hh, fill, stroke):
    """Block arrow pointing right (x1 -> x2) centred on ymid."""
    head = min(16, (x2 - x1) / 3)
    pts = [(x1, ymid - hh), (x2 - head, ymid - hh), (x2 - head, ymid - hh - 6),
           (x2, ymid), (x2 - head, ymid + hh + 6), (x2 - head, ymid + hh),
           (x1, ymid + hh)]
    p = " ".join(f"{a},{b}" for a, b in pts)
    add(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1.2" stroke-linejoin="round"/>')


def layer_stack(x, y, n, w, h, gap, fill, stroke):
    for i in range(n):
        rect(x, y + i * (h + gap), w, h, fill, stroke, 1, 2)


# ---------------------------------------------------------------- canvas
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
    f'width="{W}" height="{H}" font-family="{FONT}">')
add('<defs>'
    f'<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
    f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
    f'fill="{INK2}"/></marker>'
    '</defs>')
rect(0, 0, W, H, "#ffffff", "#ffffff", 0, 0)

# ---------------------------------------------------------------- machines
AX, BX, MY, MW, MH = 28, 712, 44, 300, 326


def machine(x, name, gpu, color, bg):
    rect(x, MY, MW, MH, bg, color, 1.6, 12)
    add(f'<path d="M{x},{MY + 12} a12,12 0 0 1 12,-12 h{MW - 24} a12,12 0 0 1 '
        f'12,12 v34 h-{MW} z" fill="{color}"/>')
    text(x + 16, MY + 24, name, 15, "#fff", "bold")
    text(x + MW - 16, MY + 24, gpu, 13, "#fff", "normal", "end")


machine(AX, "Machine A", "1 × RTX 4090 (24 GB)", BLUE, BLUE_BG)
machine(BX, "Machine B", "1 × RTX 3090 (24 GB)", VERM, "#fdf6f2")

# --- A contents
ix, iw = AX + 18, MW - 36
rect(ix, MY + 52, iw, 50, "#fff", LINE, 1.1, 6)
text(ix + 12, MY + 73, "API server + scheduler", 13, INK, "bold")
text(ix + 12, MY + 91, "--tok-tail: lean control plane", 11.5, INK2)

rect(ix, MY + 112, iw, 110, "#fff", BLUE, 1.4, 6)
text(ix + 12, MY + 133, "Stage 0 · layers 0 – 19", 13, BLUE, "bold")
text(ix + 12, MY + 151, "Model Runner V2, 3 batches in flight", 11.5, INK2)
for i in range(10):  # 20 layers drawn as 10 pairs of thin bars
    rect(ix + 12 + i * ((iw - 24) / 10), MY + 164, (iw - 24) / 10 - 3, 22,
         BLUE_L, BLUE, 1, 2)
text(ix + iw / 2, MY + 205, "20 transformer layers (bf16)", 11.5, INK2,
     anchor="middle")

rect(ix, MY + 232, iw, 80, "#fff", LINE, 1.1, 6)
text(ix + 12, MY + 253, "Boundary encoder (on GPU)", 13, INK, "bold")
text(ix + 12, MY + 272, "s = h + r   (merge two vectors into one)", 11.5, INK2)
text(ix + 12, MY + 290, "s → int4, group 32 + fp16 scale", 11.5, INK2)
text(ix + 12, MY + 306, "", 11)

# --- B contents
bx = BX + 18
rect(bx, MY + 52, iw, 62, "#fff", LINE, 1.1, 6)
text(bx + 12, MY + 73, "Boundary decoder (on GPU)", 13, INK, "bold")
text(bx + 12, MY + 92, "int4 → bf16, sliced; residual := 0", 11.5, INK2)
text(bx + 12, MY + 108, "", 11)

rect(bx, MY + 124, iw, 110, "#fff", VERM, 1.4, 6)
text(bx + 12, MY + 145, "Stage 1 · layers 20 – 35", 13, VERM, "bold")
text(bx + 12, MY + 163, "same runner, same CUDA graphs", 11.5, INK2)
for i in range(8):  # 16 layers as 8 pairs
    rect(bx + 12 + i * ((iw - 24) / 8), MY + 176, (iw - 24) / 8 - 3, 22,
         VERM_L, VERM, 1, 2)
text(bx + iw / 2, MY + 217, "16 transformer layers (bf16)", 11.5, INK2,
     anchor="middle")

rect(bx, MY + 244, iw, 68, "#fff", LINE, 1.1, 6)
text(bx + 12, MY + 265, "LM head + sampling", 13, INK, "bold")
text(bx + 12, MY + 284, "samples the next token ids", 11.5, INK2)
text(bx + 12, MY + 300, "", 11)

# ---------------------------------------------------------------- WAN link
LX1, LX2 = AX + MW + 12, BX - 12          # 340 .. 700
mid = (LX1 + LX2) / 2
rect(LX1, MY, LX2 - LX1, MH, "#fafbfc", LINE, 1.2, 12,
     'stroke-dasharray="5 4"')
text(mid, MY + 26, "WAN link", 14, INK, "bold", "middle")
text(mid, MY + 44, "tc-shaped to 100 / 250 / 500 / 1000 Mbps", 11.5, INK2,
     anchor="middle")

# forward lanes (A -> B)
text(mid, MY + 80, "pp_link (ZMQ over TCP), A → B", 12.5, BLUE, "bold",
     "middle")
arrow_poly(LX1 + 14, LX2 - 14, MY + 106, 8, BLUE_L, BLUE)
text(LX1 + 24, MY + 110, "hi lane: decode steps", 11, BLUE, "bold")
arrow_poly(LX1 + 14, LX2 - 14, MY + 142, 8, "#eef2f6", MUTED)
text(LX1 + 24, MY + 146, "lo lane: prefill steps, 32 KiB slices", 11, INK2,
     "bold")
text(mid, MY + 172, "hi preempts lo at slice boundaries; 8 MB ack window",
     11, INK2, anchor="middle")

# per-token payload
rect(LX1 + 22, MY + 184, LX2 - LX1 - 44, 56, "#fff", BLUE, 1.2, 6)
text(mid, MY + 202, "one message per step: JSON header + payload", 11.5, INK,
     anchor="middle")
text(mid, MY + 219, "1 merged vector per token:", 11.5, INK2, anchor="middle")
text(mid, MY + 234, "2,048 B int4 + 256 B scales = 2,304 B", 12, BLUE, "bold",
     "middle")

# return path
line(LX2 - 14, MY + 262, LX1 + 14, MY + 262, MUTED, 1.6, "6 4")
text(mid, MY + 254, "sampled token ids, B → A", 11.5, INK2, anchor="middle")
text(mid, MY + 284, "a few bytes per request", 11, MUTED, anchor="middle")
text(mid, MY + 304, "A waits for it only before the next decode of that request",
     10.5, MUTED, anchor="middle")

# vertical flow inside machines (boundary -> link -> decoder)
def poly(pts, arrow=False):
    p = " ".join(f"{a},{b}" for a, b in pts)
    m = ' marker-end="url(#arr)"' if arrow else ""
    add(f'<polyline points="{p}" fill="none" stroke="{BLUE}" '
        f'stroke-width="1.6" stroke-linejoin="round"{m}/>')


def dot(x, y):
    add(f'<circle cx="{x}" cy="{y}" r="3" fill="{BLUE}"/>')


bus_a, bus_b = AX + MW + 6, BX - 6
# A: encoder -> bus -> hi / lo lane
poly([(ix + iw, MY + 272), (bus_a, MY + 272), (bus_a, MY + 106),
      (LX1 + 14, MY + 106)])
poly([(bus_a, MY + 142), (LX1 + 14, MY + 142)])
dot(bus_a, MY + 142)
# B: hi / lo lane -> bus -> decoder
poly([(LX2 - 14, MY + 106), (bus_b, MY + 106), (bus_b, MY + 83), (bx, MY + 83)],
     True)
poly([(LX2 - 14, MY + 142), (bus_b, MY + 142), (bus_b, MY + 106)])
dot(bus_b, MY + 106)

# ---------------------------------------------------------------- bytes bar
BY = MY + MH + 26
rect(AX, BY, BX + MW - AX, 176, "#fff", LINE, 1.2, 12)
text(AX + 18, BY + 26, "Bytes crossing the WAN per token  (Qwen3-8B, hidden = 4096)",
     14, INK, "bold")

full = 640
lx = AX + 220
# native
text(lx - 12, BY + 66, "Native vLLM", 13, VERM, "bold", "end")
text(lx - 12, BY + 83, "NCCL + gloo metadata", 11, INK2, anchor="end")
rect(lx, BY + 46, full * 0.5 - 2, 28, VERM_L, VERM, 1.2, 4)
rect(lx + full * 0.5 + 2, BY + 46, full * 0.5 - 2, 28, VERM_L, VERM, 1.2, 4)
text(lx + full * 0.25, BY + 65, "hidden_states, bf16", 12, VERM, "bold",
     "middle")
text(lx + full * 0.75, BY + 65, "residual, bf16", 12, VERM, "bold", "middle")
text(lx + full + 14, BY + 65, "16,384 B", 13, INK, "bold")
# ours
r = 2304 / 16384
text(lx - 12, BY + 120, "Ours (--best)", 13, BLUE, "bold", "end")
text(lx - 12, BY + 137, "merge + int4 + pp_link", 11, INK2, anchor="end")
rect(lx, BY + 100, full * r, 28, BLUE_L, BLUE, 1.2, 4)
text(lx + full * r + 14, BY + 119, "2,304 B   =  0.14 ×", 13, INK, "bold")
text(lx + full * r + 14, BY + 138,
     "computed from the codec format; measured on Qwen3-30B-A3B: 0.14 × (§5.1)",
     10.5, INK2)
# legend for the two ours components
text(lx, BY + 160, "native: 2 vectors × 4096 × 2 B;  ours: 4096 × 0.5 B + 128 groups × 2 B", 10.5, MUTED)

add("</svg>")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(els), encoding="utf-8")
print("wrote", OUT)
