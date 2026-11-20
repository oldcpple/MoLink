#!/usr/bin/env python
"""Reproduce the PP2 roofline and scheduling schematic without running an engine."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INK = "#20252b"
BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"
NATIVE = "#D55E00"
GREY = "#7f858c"
COLORS = {
    "a": "#205c83",
    "b": "#ffbc42",
    "codec": GREEN,
    "d2h": "#9fc6d7",
    "h2d": "#ffe7ab",
    "wan": "#0b2c40",
    "feedback": "#969da6",
}
ROW_NAMES = ["GPU A (4090)", "D2H", "WAN A → B", "H2D", "GPU B (3090)", "Token B → A"]


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "svg.fonttype": "none",
        "svg.hashsalt": "molink-pp2-models",
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.65,
    })


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def linear_flops(config):
    """Count Q/K/V/O and gate/up/down GEMMs; one multiply-add is two FLOPs."""
    model = config["model"]
    hidden = model["hidden_size"]
    query = model["num_attention_heads"] * model["head_dim"]
    key_value = model["num_key_value_heads"] * model["head_dim"]
    attention_params = 2 * hidden * query + 2 * hidden * key_value
    ffn_params = 3 * hidden * model["intermediate_size"]
    return 2 * (attention_params + ffn_params) * model["num_hidden_layers"]


def boundary_bytes(config):
    hidden = config["model"]["hidden_size"]
    group = config["int4_group_size"]
    if hidden % group:
        raise ValueError("The hidden size must be divisible by the int4 group size")
    quantized = hidden // 2 + hidden // group * config["scale_bytes"]
    return {
        "native_bf16": 4 * hidden,
        "merged_bf16": 2 * hidden,
        "int4_pair": 2 * quantized,
        "merged_int4": quantized,
    }


def pp2_ceilings(config, batch):
    layers = config["model"]["num_hidden_layers"]
    compute, memory = [], []
    for hardware, stage_layers in zip(config["hardware"], config["partition"], strict=True):
        fraction = stage_layers / layers
        compute.append(hardware["dense_bf16_fp32_accumulate_tflops"] * 1000 / fraction)
        intensity = 2 * batch / config["model"]["weight_bytes"]
        memory.append(hardware["device_bandwidth_gbytes_s"] * intensity / fraction)
    return min(compute), min(memory)


def observed(config, band, batch):
    if config["partition"] != [20, 16]:
        return {}
    rows = load_csv(DATA / "q8_pp2_cells.csv")
    matches = [row for row in rows if row["cell"] == f"dec{batch}"
               and int(row["band_mbps"]) == band]
    if not matches:
        return {}
    row = matches[0]
    return {"native_bf16": float(row["native_default_v2_value"]),
            "merged_int4": float(row["ours_best_value"])}


def roofline_rows(config):
    flops = linear_flops(config)
    rows = []
    for batch in (4, 32, 128, 4096):
        compute, memory = pp2_ceilings(config, batch)
        for band in config["network_bands_mbps"]:
            measurements = observed(config, band, batch)
            for mode, payload in boundary_bytes(config).items():
                intensity = flops / payload
                network = band / 8000 * intensity
                ceiling = min(compute, memory, network)
                throughput = measurements.get(mode)
                rows.append({
                    "partition": ",".join(map(str, config["partition"])),
                    "batch_tokens": batch,
                    "band_mbps": band,
                    "mode": mode,
                    "linear_flops_per_token": flops,
                    "payload_bytes_per_token": payload,
                    "wan_intensity_flops_per_byte": intensity,
                    "compute_ceiling_gflops_s": compute,
                    "weight_memory_ceiling_gflops_s": memory,
                    "wan_ceiling_gflops_s": network,
                    "ideal_pp2_ceiling_gflops_s": ceiling,
                    "ideal_pp2_ceiling_tokens_s": ceiling * 1e9 / flops,
                    "observed_output_tokens_s": throughput if throughput is not None else "",
                    "observed_linear_equivalent_gflops_s":
                        throughput * flops / 1e9 if throughput is not None else "",
                })
    return rows


def save_figure(figure, output, name, formats):
    output.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
        if extension == "svg":
            metadata = {"Date": None}
        path = output / f"{name}.{extension}"
        figure.savefig(path, bbox_inches="tight", pad_inches=0.12, metadata=metadata)
        print(path)
    plt.close(figure)


def figure_roofline(config, band, output, formats):
    figure, (device, network) = plt.subplots(1, 2, figsize=(13.6, 6.7))
    figure.subplots_adjust(left=0.072, right=0.975, bottom=0.25, top=0.79, wspace=0.23)
    figure.suptitle("MoLink PP2: Hierarchical Roofline Model", fontsize=17, y=0.98)
    partition = config["partition"]
    figure.text(0.5, 0.923,
                f"Qwen3-8B · 1× RTX 4090 ({partition[0]} layers) | "
                f"1× RTX 3090 ({partition[1]} layers) · BF16 weights and KV cache",
                ha="center", fontsize=11, color=GREY)
    device.set_title("(a) Device-memory hierarchy", loc="left", pad=16, fontweight="bold")
    network.set_title("(b) Inter-node hierarchy", loc="left", pad=16, fontweight="bold")
    for axis in (device, network):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_ylim(1e2, 1e6)
        axis.grid(which="major")
        axis.spines[["top", "right"]].set_visible(False)

    device_intensity = np.logspace(-1, 4, 600)
    device.set_xlim(0.1, 1e4)
    device.set_xlabel("Device intensity (linear FLOPs / weight byte)")
    device.set_ylabel("Per-GPU linear performance (GFLOP/s)")
    for hardware, color in zip(config["hardware"], (BLUE, GREEN), strict=True):
        peak = hardware["dense_bf16_fp32_accumulate_tflops"] * 1000
        bandwidth = hardware["device_bandwidth_gbytes_s"]
        roof = np.minimum(peak, bandwidth * device_intensity)
        device.plot(device_intensity, roof, color=color, linewidth=2.3,
                    label=f'{hardware["name"]} memory: {bandwidth:,} GB/s')
        device.axhline(peak, color=color, linestyle="--", linewidth=1.8,
                       label=f'{hardware["name"]} dense BF16: {peak / 1000:g} TFLOP/s')
        device.fill_between(device_intensity, 1e2, roof, color=color, alpha=0.045)
        for batch in (4, 32, 128, 4096):
            device.plot(batch, min(peak, bandwidth * batch), "o", color=color,
                        markeredgecolor="white", markeredgewidth=0.6, markersize=6, zorder=5)
    for batch in (4, 32, 128, 4096):
        device.axvline(batch, color=GREY, linestyle=(0, (4, 4)), linewidth=1, alpha=0.6)
        device.text(batch, 160, f"M={batch}", ha="center", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    device.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.23), ncol=2,
                  columnspacing=1.0, handlelength=2.4, fontsize=8.5)
    device.text(0.04, 0.93, r"Weight-only intensity: $I_{\rm dev}=M$ (BF16)",
                transform=device.transAxes, fontsize=10)

    flops = linear_flops(config)
    payloads = boundary_bytes(config)
    compute, memory = pp2_ceilings(config, 32)
    wan_intensity = np.logspace(4, 7.5, 600)
    network.set_xlim(1e4, 10 ** 7.5)
    network.set_xlabel("WAN intensity (linear FLOPs / payload byte)")
    network.set_ylabel("PP2 linear-equivalent throughput (GFLOP/s)")
    for bandwidth, color in zip(config["network_bands_mbps"], (NATIVE, ORANGE, GREEN),
                                strict=True):
        roof = np.minimum(compute, bandwidth / 8000 * wan_intensity)
        network.plot(wan_intensity, roof, color=color, linewidth=2,
                     label=f"WAN {bandwidth} Mbps")
    network.axhline(compute, color=BLUE, linestyle="--", linewidth=1.5)
    network.axhline(memory, color=GREY, linestyle=":", linewidth=1.7)
    selected_roof = np.minimum(min(compute, memory), band / 8000 * wan_intensity)
    network.plot(wan_intensity, selected_roof, color=INK, linestyle="-.", linewidth=2.1,
                 label=f"PP2 ideal roof, M=32, {band} Mbps")
    network.text(1.35e4, compute * 1.12,
                 f"PP2 compute ceiling: {compute / 1000:.1f} TFLOP/s", color=BLUE, fontsize=9,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    network.text(1.35e4, memory * 1.12,
                 f"PP2 weight-memory ceiling, M=32: {memory / 1000:.1f} TFLOP/s",
                 color=GREY, fontsize=9,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    measurements = observed(config, band, 32)
    for mode, color, tag in (("native_bf16", NATIVE, "P1"), ("merged_int4", BLUE, "P2")):
        intensity = flops / payloads[mode]
        ideal = min(compute, memory, band / 8000 * intensity)
        network.vlines(intensity, 1e2, ideal, color=color, linestyle=(0, (5, 3)), linewidth=1.4)
        network.plot(intensity, ideal, "o", color=INK, markersize=6, zorder=7)
        network.annotate(tag, (intensity, ideal), xytext=(-22, 12) if tag == "P1" else (10, 12),
                         textcoords="offset points", fontsize=12, fontweight="bold")
        if mode in measurements:
            performance = measurements[mode] * flops / 1e9
            network.plot(intensity, performance, "s" if tag == "P1" else "D", color=color,
                         markersize=7, markeredgecolor="white", markeredgewidth=0.6, zorder=8)
            label = "Native" if tag == "P1" else "MoLink"
            network.annotate(f"{label}: {measurements[mode]:.1f} tok/s\nobserved decode M=32",
                             (intensity, performance),
                             xytext=(-86, -37) if tag == "P1" else (12, -37),
                             textcoords="offset points", fontsize=9, color=color,
                             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                             arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8})
    native_intensity = flops / payloads["native_bf16"]
    compressed_intensity = flops / payloads["merged_int4"]
    arrow_height = 4.8e5
    network.annotate("", (compressed_intensity, arrow_height), (native_intensity, arrow_height),
                     arrowprops={"arrowstyle": "<->", "color": INK, "linewidth": 1.2})
    network.text(np.sqrt(native_intensity * compressed_intensity), arrow_height * 1.18,
                 f'{payloads["native_bf16"] / payloads["merged_int4"]:.2f}× WAN intensity',
                 ha="center", fontsize=10, fontweight="bold")
    network.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.23), ncol=2,
                   columnspacing=1.0, handlelength=2.4, fontsize=8.5)
    figure.text(0.072, 0.145,
                "P1 / P2 are analytical ceilings, not measured kernels. "
                "Observation markers = end-to-end output tok/s × linear FLOPs/token.", fontsize=10)
    figure.text(0.072, 0.108,
                f'Boundary payload: hidden + residual BF16 = {payloads["native_bf16"]:,} B/token; '
                f'merged int4 (group 32 + FP16 scales) = {payloads["merged_int4"]:,} B/token.',
                fontsize=10)
    small_batch = observed(config, band, 4)
    if small_batch:
        figure.text(0.072, 0.071,
                    f'Overhead still matters: decode M=4 at {band} Mbps, '
                    f'{small_batch["native_bf16"]:.1f} → {small_batch["merged_int4"]:.1f} tok/s '
                    f'({small_batch["merged_int4"] / small_batch["native_bf16"]:.2f}×).',
                    fontsize=10, color=GREY)
    figure.text(0.072, 0.034,
                "Ideal roofs omit KV/attention traffic, embeddings/LM head, host copies, "
                "codec cost, protocol overhead and token feedback.", fontsize=9, color=GREY)
    save_figure(figure, output, "fig16_pp2_roofline", formats)


@dataclass(frozen=True)
class Event:
    row: int
    start: float
    end: float
    kind: str
    slot: int
    iteration: int


def pipeline_schedule(config, compressed):
    """Illustrate FIFO resources and token-dependent reuse, not a profiler replay."""
    durations = config["schematic"]
    inflight = durations["inflight_batches"]
    slots_ready = [0.0] * inflight
    resources = [0.0] * len(ROW_NAMES)
    events = []
    payloads = boundary_bytes(config)
    ratio = payloads["merged_int4"] / payloads["native_bf16"] if compressed else 1

    def enqueue(row, ready, duration, kind, slot, iteration):
        start = max(resources[row], ready)
        end = start + duration
        events.append(Event(row, start, end, kind, slot, iteration))
        resources[row] = end
        return end

    for batch_index in range(inflight * durations["rounds"]):
        slot = batch_index % inflight
        iteration = batch_index // inflight
        ready = enqueue(0, slots_ready[slot], durations["a_forward"], "a", slot, iteration)
        if compressed:
            ready = enqueue(0, ready, durations["merge_quant"], "codec", slot, iteration)
            ready = enqueue(1, ready, durations["copy"], "d2h", slot, iteration)
            resources[0] = ready
        ready = enqueue(2, ready, durations["native_wan"] * ratio, "wan", slot, iteration)
        if not compressed:
            resources[0] = ready
        if compressed:
            ready = enqueue(3, max(ready, resources[4]), durations["copy"], "h2d",
                            slot, iteration)
            ready = enqueue(4, ready, durations["dequant"], "codec", slot, iteration)
        ready = enqueue(4, ready, durations["b_forward"], "b", slot, iteration)
        slots_ready[slot] = enqueue(5, ready, durations["feedback"], "feedback", slot, iteration)
    return events


def event_label(event, compressed):
    prime = "^{\\prime}" if event.iteration else ""
    suffix = f"_{event.slot + 1}{prime}"
    if event.kind == "a":
        return f"$A{suffix}$"
    if event.kind == "b":
        return f"$B{suffix}$"
    if event.kind == "wan":
        return f"$q{suffix}$" if compressed else f"$h{suffix},r{suffix}$"
    return ""


def draw_pipeline(axis, events, horizon, compressed):
    axis.set_xlim(-0.2, horizon)
    axis.set_ylim(5.7, -1.6)
    axis.set_yticks(range(len(ROW_NAMES)), ROW_NAMES, fontsize=10)
    axis.set_xticks([])
    axis.tick_params(axis="y", length=0, pad=12)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.annotate("", (horizon, -0.85), (0, -0.85),
                  arrowprops={"arrowstyle": "->", "linewidth": 1.3, "color": INK})
    axis.text(horizon, -1.05, "Time (schematic; shared scale)", ha="right", fontsize=10)
    axis.vlines(0, -0.5, 5.45, color=INK, linewidth=1)
    completion = max(event.end for event in events)
    for row in range(len(ROW_NAMES)):
        axis.add_patch(Rectangle((0, row - 0.28), completion, 0.56, facecolor="#fafafa",
                                 edgecolor="#d8dadd", linewidth=0.7))
        if row not in (0, 4):
            continue
        previous = 0.0
        for event in sorted((item for item in events if item.row == row),
                            key=lambda item: item.start):
            if event.start > previous + 0.015:
                axis.add_patch(Rectangle((previous, row - 0.28), event.start - previous, 0.56,
                                         facecolor="#fff8f7", edgecolor="#edb9b4", hatch="////",
                                         linewidth=0.4))
            previous = max(previous, event.end)
    if not compressed:
        for row in (1, 3):
            axis.text(completion / 2, row, "NCCL-internal staging (not separated)",
                      ha="center", va="center", color=GREY, fontsize=9, fontstyle="italic")
    for event in events:
        axis.add_patch(Rectangle((event.start, event.row - 0.28), event.end - event.start, 0.56,
                                 facecolor=COLORS[event.kind], edgecolor=INK, linewidth=0.7,
                                 zorder=4))
        label = event_label(event, compressed)
        if label:
            axis.text((event.start + event.end) / 2, event.row, label, ha="center", va="center",
                      fontsize=9 if event.kind != "wan" or not compressed else 8,
                      color="white" if event.kind in ("a", "wan") else INK, zorder=5)
    axis.vlines(completion, -0.4, 5.45, color=GREY, linestyle=":", linewidth=1)
    if compressed:
        axis.text((completion + horizon) / 2, 2.1,
                  "End of displayed batch sequence\n(blank area is not a measured bubble)",
                  ha="center", va="center", color=GREY, fontsize=10)


def measured_bubbles(config, band):
    partition = ",".join(map(str, config["partition"]))
    rows = load_csv(DATA / "q8_pp2_bubble.csv")
    result = {}
    for system in ("native_default_v2", "ours"):
        stages = {row["stage"]: float(row["bubble"]) for row in rows
                  if row["system"] == system and row["partition"] == partition
                  and int(row["band"]) == band}
        if "A" in stages and "B" in stages:
            result[system] = stages
    return result


def figure_pipeline(config, band, output, formats, schedules):
    figure = plt.figure(figsize=(13.8, 8.1))
    figure.suptitle("MoLink PP2: Compute / Transport Pipeline", fontsize=17, y=0.985)
    partition = config["partition"]
    figure.text(0.5, 0.937,
                f"Qwen3-8B · RTX 4090 / RTX 3090 · {partition[0]}/{partition[1]} layer split · "
                f'both systems use V2 with {config["schematic"]["inflight_batches"]} in-flight batches',
                ha="center", color=GREY, fontsize=11)
    native_axis = figure.add_axes((0.14, 0.595, 0.83, 0.26))
    ours_axis = figure.add_axes((0.14, 0.245, 0.83, 0.26))
    horizon = max(event.end for events in schedules.values() for event in events) + 0.55
    payloads = boundary_bytes(config)
    bubbles = measured_bubbles(config, band)
    for axis, system, compressed in ((native_axis, "native_default_v2", False),
                                     (ours_axis, "ours", True)):
        title = "(a) Native vLLM V2 · BF16 hidden + residual · NCCL" if not compressed else \
            "(b) MoLink --best · merge + int4 · asynchronous pp_link"
        axis.text(-0.14, 1.06, title, transform=axis.transAxes,
                  fontsize=12, fontweight="bold", color=INK)
        draw_pipeline(axis, schedules[system], horizon, compressed)
        payload = payloads["merged_int4" if compressed else "native_bf16"]
        caption = f"Boundary payload: {payload:,} B/token"
        if system in bubbles:
            caption += (f'     |     separately measured GPU bubbles at {band} Mbps: '
                        f'A {bubbles[system]["A"]:.1f}% / B {bubbles[system]["B"]:.1f}%')
        axis.text(0, -0.105, caption, transform=axis.transAxes, fontsize=9,
                  color=BLUE if compressed else NATIVE)
    legend = [Patch(facecolor=COLORS["a"], edgecolor=INK, label="A: front-stage model"),
              Patch(facecolor=COLORS["b"], edgecolor=INK, label="B: back-stage model + sampling"),
              Patch(facecolor=COLORS["wan"], edgecolor=INK, label="Boundary payload over WAN"),
              Patch(facecolor=COLORS["codec"], edgecolor=INK, label="Merge / quantize / dequantize"),
              Patch(facecolor=COLORS["d2h"], edgecolor=INK, label="D2H to pinned host memory"),
              Patch(facecolor=COLORS["h2d"], edgecolor=INK, label="H2D from pinned host memory"),
              Patch(facecolor=COLORS["feedback"], edgecolor=INK, label="Sampled-token feedback"),
              Patch(facecolor="#fff8f7", edgecolor="#edb9b4", hatch="////",
                    label="Model idle: input / feedback / queue")]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.53, 0.114),
                  ncol=4, fontsize=9, frameon=False, columnspacing=1.8, handlelength=1.7)
    figure.text(0.07, 0.086,
                r"$A_i^{\prime}$ waits for the token returned by $B_i$. "
                "Native V2 already pipelines; MoLink shortens the boundary and decouples host I/O.",
                fontsize=10)
    figure.text(0.07, 0.055,
                "Schematic only: forward / copy / codec times are illustrative. "
                "Only WAN service width uses the exact 2,304 / 16,384 payload ratio.",
                fontsize=9, color=GREY)
    figure.text(0.07, 0.025,
                "Bubble percentages come from profiler summaries, not these bars. "
                "No CPU attention, weight paging or cross-node KV offload is used.",
                fontsize=9, color=GREY)
    save_figure(figure, output, "fig17_pp2_pipeline", formats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DATA / "q8_pp2_model_config.json")
    parser.add_argument("--band", type=int, choices=(100, 250, 1000), default=250,
                        help="WAN band for the highlighted roof and separately measured captions")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figs")
    parser.add_argument("--data-dir", type=Path, default=DATA,
                        help="Destination for derived CSV and schematic event JSON")
    parser.add_argument("--formats", nargs="+", choices=("png", "svg", "pdf"),
                        default=("png", "svg", "pdf"))
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if len(config["partition"]) != 2 or len(config["hardware"]) != 2:
        parser.error("This drawing requires PP2: exactly two stages and two GPUs")
    if sum(config["partition"]) != config["model"]["num_hidden_layers"]:
        parser.error("The partition must cover all transformer layers")
    if any(stage_layers <= 0 for stage_layers in config["partition"]):
        parser.error("Each PP2 stage must contain at least one layer")
    style()
    rows = roofline_rows(config)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.data_dir / "q8_pp2_roofline_model.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(csv_path)
    schedules = {"native_default_v2": pipeline_schedule(config, False),
                 "ours": pipeline_schedule(config, True)}
    schedule_path = args.data_dir / "q8_pp2_pipeline_schedule.json"
    with schedule_path.open("w", encoding="utf-8") as handle:
        json.dump({"kind": "normalized schematic, NOT a measured timeline",
                   "units": "illustrative; native A forward = 1",
                   "partition": config["partition"], "durations": config["schematic"],
                   "payload_bytes_per_token": boundary_bytes(config),
                   "events": {system: [asdict(event) for event in events]
                              for system, events in schedules.items()}},
                  handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(schedule_path)
    figure_roofline(config, args.band, args.output_dir, args.formats)
    figure_pipeline(config, args.band, args.output_dir, args.formats, schedules)


if __name__ == "__main__":
    main()
