"""
RNS ECoG plotting: render raw, PSD, line length, and IEA plots to PNG bytes.
"""

import io
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from rns_ecog.core import (
    compute_line_length,
    compute_ll_baseline,
    detect_iea_events,
    mask_ll_at_stim,
)


def _draw_stim_spans(axes, t_min, t_max, stim_segments, n_chan):
    """Draw axvspan for each stim segment in [t_min, t_max] on all axes."""
    if not stim_segments or n_chan == 0:
        return
    for seg in stim_segments:
        start_sec = seg["start_sec"] if isinstance(seg, dict) else seg[0]
        end_sec = seg["end_sec"] if isinstance(seg, dict) else seg[1]
        if end_sec <= t_min or start_sec >= t_max:
            continue
        for ax in axes:
            ax.axvspan(start_sec, end_sec, alpha=0.3, color="red")


def plot_raw_to_png_bytes(raw, sec=5.0, dpi=120, stim_segments=None):
    """Render first N seconds of raw ECoG to PNG bytes. Figure height capped to fit one screen."""
    n_chan = len(raw.ch_names)
    sfreq = raw.info["sfreq"]
    duration = min(sec, raw.times[-1] - raw.times[0]) if len(raw.times) > 0 else sec
    n_plot = min(int(duration * sfreq), raw.times.size)
    data, times = raw.get_data(return_times=True)
    t = times[:n_plot]
    d = data[:, :n_plot]
    max_fig_height_in = 7.0  # cap so plot fits one screen
    fig_height = min(2.0 * n_chan, max_fig_height_in)
    fig, axes = plt.subplots(n_chan, 1, figsize=(12, fig_height), sharex=True)
    if n_chan == 1:
        axes = [axes]
    for i, ch in enumerate(raw.ch_names):
        axes[i].plot(t, d[i], linewidth=0.5)
        axes[i].set_ylabel(ch, fontsize=8)
        axes[i].grid(True, alpha=0.3)
    t_min, t_max = float(t[0]), float(t[-1])
    _draw_stim_spans(axes, t_min, t_max, stim_segments, n_chan)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_raw_shared_scale_to_png_bytes(raw, sec=5.0, dpi=120, stim_segments=None):
    """Render first N seconds of raw ECoG with shared y-axis (global min/max) and no normalization."""
    n_chan = len(raw.ch_names)
    sfreq = raw.info["sfreq"]
    duration = min(sec, raw.times[-1] - raw.times[0]) if len(raw.times) > 0 else sec
    n_plot = min(int(duration * sfreq), raw.times.size)
    data, times = raw.get_data(return_times=True)
    t = times[:n_plot]
    d = data[:, :n_plot]
    global_min, global_max = d.min(), d.max()
    margin = max((global_max - global_min) * 0.05, 1e-6)
    y_lo, y_hi = global_min - margin, global_max + margin
    max_fig_height_in = 7.0
    fig_height = min(2.0 * n_chan, max_fig_height_in)
    fig, axes = plt.subplots(n_chan, 1, figsize=(12, fig_height), sharex=True, sharey=True)
    if n_chan == 1:
        axes = [axes]
    for i, ch in enumerate(raw.ch_names):
        axes[i].plot(t, d[i], linewidth=0.5)
        axes[i].set_ylabel(ch, fontsize=8)
        axes[i].grid(True, alpha=0.3)
    axes[0].set_ylim(y_lo, y_hi)
    t_min, t_max = float(t[0]), float(t[-1])
    _draw_stim_spans(axes, t_min, t_max, stim_segments, n_chan)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_raw_shared_scale_fixed_to_png_bytes(raw, sec=5.0, dpi=120, stim_segments=None, y_min=-100, y_max=100, figsize=None, y_axis_percent=False):
    """Render first N seconds of raw ECoG with shared y-axis fixed to [y_min, y_max] (default -100 to 100). If figsize is given, use it; else (12, fig_height). If y_axis_percent is True, scale data to -100..100 and label y-axis as percentage."""
    n_chan = len(raw.ch_names)
    sfreq = raw.info["sfreq"]
    duration = min(sec, raw.times[-1] - raw.times[0]) if len(raw.times) > 0 else sec
    n_plot = min(int(duration * sfreq), raw.times.size)
    data, times = raw.get_data(return_times=True)
    t = times[:n_plot]
    d = data[:, :n_plot].astype(np.float64)
    if y_axis_percent and y_max > 0:
        scale = 100.0 / y_max
        d = d * scale
        plot_ymin, plot_ymax = -100.0, 100.0
    else:
        plot_ymin, plot_ymax = y_min, y_max
    max_fig_height_in = 7.0
    fig_height = min(2.0 * n_chan, max_fig_height_in)
    size = figsize if figsize is not None else (12, fig_height)
    fig, axes = plt.subplots(n_chan, 1, figsize=size, sharex=True, sharey=True)
    if n_chan == 1:
        axes = [axes]
    for i, ch in enumerate(raw.ch_names):
        axes[i].plot(t, d[i], linewidth=0.5)
        axes[i].set_ylabel(ch, fontsize=8)
        axes[i].grid(True, alpha=0.3)
    for ax in axes:
        ax.set_ylim(plot_ymin, plot_ymax)
    if y_axis_percent:
        for ax in axes:
            ax.set_yticks([-100, -50, 0, 50, 100])
            ax.set_yticklabels(["-100%", "-50%", "0%", "50%", "100%"])
    t_min, t_max = float(t[0]), float(t[-1])
    for ax in axes:
        ax.margins(x=0)
    _draw_stim_spans(axes, t_min, t_max, stim_segments, n_chan)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.2)
    plt.subplots_adjust(left=0.10, bottom=0.08, right=0.98, top=0.96)
    for ax in axes:
        ax.set_ylim(plot_ymin, plot_ymax)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_raw_normalize_to_png_bytes(raw, sec=5.0, dpi=120, stim_segments=None):
    """Render first N seconds of raw ECoG with z-score per channel and shared y-axis to PNG bytes."""
    n_chan = len(raw.ch_names)
    sfreq = raw.info["sfreq"]
    duration = min(sec, raw.times[-1] - raw.times[0]) if len(raw.times) > 0 else sec
    n_plot = min(int(duration * sfreq), raw.times.size)
    data, times = raw.get_data(return_times=True)
    t = times[:n_plot]
    d = data[:, :n_plot].astype(np.float64)
    mean_per_ch = d.mean(axis=1)
    std_per_ch = d.std(axis=1) + 1e-10
    d = (d - mean_per_ch[:, np.newaxis]) / std_per_ch[:, np.newaxis]
    max_fig_height_in = 7.0
    fig_height = min(2.0 * n_chan, max_fig_height_in)
    fig, axes = plt.subplots(n_chan, 1, figsize=(12, fig_height), sharex=True, sharey=True)
    if n_chan == 1:
        axes = [axes]
    for i, ch in enumerate(raw.ch_names):
        axes[i].plot(t, d[i], linewidth=0.5)
        axes[i].set_ylabel(ch, fontsize=8)
        axes[i].grid(True, alpha=0.3)
        axes[i].text(0.02, 0.98, f"Mean={mean_per_ch[i]:.2f}  Std={std_per_ch[i]:.2f}",
                     transform=axes[i].transAxes, fontsize=7, va="top", ha="left",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="wheat", alpha=0.8))
    axes[0].set_ylim(-5, 5)
    t_min, t_max = float(t[0]), float(t[-1])
    _draw_stim_spans(axes, t_min, t_max, stim_segments, n_chan)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_raw_normalize_robust_to_png_bytes(raw, sec=5.0, dpi=120, stim_segments=None):
    """Render first N seconds of raw ECoG with robust z-score (median/IQR) per channel and shared y-axis to PNG bytes."""
    n_chan = len(raw.ch_names)
    sfreq = raw.info["sfreq"]
    duration = min(sec, raw.times[-1] - raw.times[0]) if len(raw.times) > 0 else sec
    n_plot = min(int(duration * sfreq), raw.times.size)
    data, times = raw.get_data(return_times=True)
    t = times[:n_plot]
    d = data[:, :n_plot].astype(np.float64)
    med = np.median(d, axis=1)
    iqr = np.percentile(d, 75, axis=1) - np.percentile(d, 25, axis=1)
    iqr = np.maximum(iqr, 1e-10)
    d = (d - med[:, np.newaxis]) / iqr[:, np.newaxis]
    max_fig_height_in = 7.0
    fig_height = min(2.0 * n_chan, max_fig_height_in)
    fig, axes = plt.subplots(n_chan, 1, figsize=(12, fig_height), sharex=True, sharey=True)
    if n_chan == 1:
        axes = [axes]
    for i, ch in enumerate(raw.ch_names):
        axes[i].plot(t, d[i], linewidth=0.5)
        axes[i].set_ylabel(ch, fontsize=8)
        axes[i].grid(True, alpha=0.3)
        axes[i].text(0.02, 0.98, f"Median={med[i]:.2f}  IQR={iqr[i]:.2f}",
                     transform=axes[i].transAxes, fontsize=7, va="top", ha="left",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="wheat", alpha=0.8))
    axes[0].set_ylim(-5, 5)
    t_min, t_max = float(t[0]), float(t[-1])
    _draw_stim_spans(axes, t_min, t_max, stim_segments, n_chan)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_psd_to_png_bytes(raw, fmax=120.0, dpi=120):
    """Render PSD plot to PNG bytes with one color per channel and a legend."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        psd = raw.compute_psd(fmax=fmax, verbose=False)
    freqs = psd.freqs
    power = psd.get_data()  # (n_channels, n_freqs)
    # dB scale: 10 * log10(power), avoid log(0)
    power_db = 10 * np.log10(np.maximum(power, 1e-20))
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(psd.ch_names), 1)))
    for i, ch_name in enumerate(psd.ch_names):
        ax.plot(freqs, power_db[i], color=colors[i % len(colors)], label=ch_name, linewidth=1)
    ax.set_title("Power spectral density (per channel)")
    ax.set_ylabel("Power (dB/Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_line_length_to_png_bytes(raw, window_sec=1.0, dpi=120, stim_segments=None):
    """Render line length plot to PNG bytes. If stim_segments given, LL is set to NaN in those intervals."""
    sfreq = raw.info["sfreq"]
    n_chan = len(raw.ch_names)
    window_samples = max(1, int(window_sec * sfreq))
    data, _ = raw.get_data(return_times=True)
    ll = compute_line_length(data, window_samples)
    if stim_segments:
        mask_ll_at_stim(ll, raw.times, stim_segments)
    fig, axes = plt.subplots(n_chan, 1, figsize=(12, 2 * n_chan), sharex=True)
    if n_chan == 1:
        axes = [axes]
    t = raw.times
    for i, ch in enumerate(raw.ch_names):
        axes[i].plot(t, ll[i])
        axes[i].set_ylabel(f"{ch}\n(line length)")
        axes[i].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Line length (window = {window_sec} s)")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_raw_and_line_length_to_png_bytes(raw, sec=5.0, window_sec=1.0, dpi=120, y_axis="per_channel", ll_y_axis="10", stim_segments=None):
    """Render raw ECoG + line length overlaid: one subplot per channel, raw on left y-axis, LL on right (twin) y-axis. y_axis: raw scaling. ll_y_axis: max for LL right axis, e.g. '5','10','15','20' for 0-5, 0-10, 0-15, 0-20. If stim_segments given, LL is set to NaN in those intervals and red spans drawn on raw."""
    n_chan = len(raw.ch_names)
    sfreq = raw.info["sfreq"]
    duration_avail = float(raw.times[-1] - raw.times[0]) if len(raw.times) > 1 else sec
    duration = min(sec, duration_avail)
    n_plot = min(int(duration * sfreq), raw.times.size)
    data, times = raw.get_data(return_times=True)
    t = times[:n_plot]
    d = data[:, :n_plot].astype(np.float64)
    mean_per_ch = std_per_ch = med = iqr = None
    if y_axis == "normalize":
        mean_per_ch = d.mean(axis=1)
        std_per_ch = d.std(axis=1) + 1e-10
        d = (d - mean_per_ch[:, np.newaxis]) / std_per_ch[:, np.newaxis]
    elif y_axis == "normalize_robust":
        med = np.median(d, axis=1)
        iqr = np.percentile(d, 75, axis=1) - np.percentile(d, 25, axis=1)
        iqr = np.maximum(iqr, 1e-10)
        d = (d - med[:, np.newaxis]) / iqr[:, np.newaxis]
    window_samples = max(1, int(window_sec * sfreq))
    ll = compute_line_length(d, window_samples)
    if stim_segments:
        mask_ll_at_stim(ll, t, stim_segments)
    max_ll = np.nanmax(ll, axis=1)
    baseline_ll = np.nanmean(ll, axis=1)
    max_fig_height_in = 7.0
    fig_height = min(2.0 * n_chan, max_fig_height_in)
    sharey = y_axis in ("shared_scale", "shared_scale_100", "shared_scale_25", "shared_scale_50", "normalize", "normalize_robust")
    fig, axes = plt.subplots(n_chan, 1, figsize=(12, fig_height), sharex=True, sharey=sharey)
    if n_chan == 1:
        axes = [axes]
    if y_axis == "shared_scale":
        y_lo = d.min() - max((d.max() - d.min()) * 0.05, 1e-6)
        y_hi = d.max() + max((d.max() - d.min()) * 0.05, 1e-6)
    elif y_axis == "shared_scale_100":
        y_lo, y_hi = -100, 100
    elif y_axis == "shared_scale_25":
        y_lo, y_hi = -25, 25
    elif y_axis == "shared_scale_50":
        y_lo, y_hi = -50, 50
    elif y_axis in ("normalize", "normalize_robust"):
        y_lo, y_hi = -5, 5
    ll_color = "tab:orange"
    ll_hi = None
    if ll_y_axis in ("5", "10", "15", "20"):
        ll_hi = int(ll_y_axis)
    twin_axes = []
    t_min, t_max = float(t[0]), float(t[-1])
    for i in range(n_chan):
        axes[i].plot(t, d[i], linewidth=0.5)
        axes[i].set_ylabel(raw.ch_names[i], fontsize=8)
        axes[i].grid(True, alpha=0.3)
        if y_axis == "normalize" and mean_per_ch is not None:
            axes[i].text(0.02, 0.98, f"Mean={mean_per_ch[i]:.2f}  Std={std_per_ch[i]:.2f}",
                        transform=axes[i].transAxes, fontsize=7, va="top", ha="left",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="wheat", alpha=0.8))
        elif y_axis == "normalize_robust" and med is not None:
            axes[i].text(0.02, 0.98, f"Median={med[i]:.2f}  IQR={iqr[i]:.2f}",
                        transform=axes[i].transAxes, fontsize=7, va="top", ha="left",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="wheat", alpha=0.8))
        if sharey and i == 0:
            axes[0].set_ylim(y_lo, y_hi)
        elif sharey:
            axes[i].set_ylim(y_lo, y_hi)
        ax2 = axes[i].twinx()
        ax2.plot(t, ll[i], color=ll_color, linewidth=0.5)
        ax2.set_ylabel(f"{raw.ch_names[i]} (LL)", fontsize=8, color=ll_color)
        ax2.tick_params(axis="y", labelcolor=ll_color)
        if ll_hi is not None:
            ax2.set_ylim(0, ll_hi)
        twin_axes.append(ax2)
        mx_s = f"{max_ll[i]:.2f}" if np.isfinite(max_ll[i]) else "—"
        bl_s = f"{baseline_ll[i]:.2f}" if np.isfinite(baseline_ll[i]) else "—"
        ch_leg = Line2D([], [], linestyle="", label=f"Max LL: {mx_s}  Baseline: {bl_s}")
        leg = ax2.legend(handles=[ch_leg], loc="upper right", fontsize=7, facecolor="lightgreen")
        leg.set_zorder(1e6)
    _draw_stim_spans(axes, t_min, t_max, stim_segments, n_chan)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
    if sharey:
        for ax in axes:
            ax.set_ylim(y_lo, y_hi)
    if ll_hi is not None:
        for ax2 in twin_axes:
            ax2.set_ylim(0, ll_hi)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_ecog_iea_to_png_bytes(
    raw,
    window_sec=0.04,
    baseline_sec=60,
    z_levels=(3, 5, 7),
    z_detect=3,
    session_title=None,
    dpi=120,
    stim_segments=None,
):
    """
    Render 4-panel ECoG + line length + IEA detection plot to PNG bytes.
    If stim_segments given, LL is masked in those intervals before baseline and detection.
    """
    sfreq = raw.info["sfreq"]
    n_chan = len(raw.ch_names)
    data, times = raw.get_data(return_times=True)
    duration_sec = times[-1] - times[0] if len(times) > 1 else 0.0
    baseline_sec = min(baseline_sec, duration_sec) if duration_sec > 0 else baseline_sec

    window_samples = max(1, int(window_sec * sfreq))
    ll = compute_line_length(data, window_samples)
    if stim_segments:
        mask_ll_at_stim(ll, times, stim_segments)
    baseline_mean, baseline_std, baseline_mask = compute_ll_baseline(ll, times, baseline_sec)
    events_per_channel = detect_iea_events(
        ll, times, baseline_mean, baseline_std, baseline_mask, sfreq,
        z_threshold=z_detect, min_duration_sec=0.05, merge_gap_sec=0.5,
    )

    fig, axes = plt.subplots(n_chan, 1, figsize=(14, 2.5 * n_chan), sharex=True)
    if n_chan == 1:
        axes = [axes]

    # Legend label for line length: match reference "LL 40Hz (NPZ)" when 40 ms window
    ll_legend = "LL 40Hz (NPZ)" if abs(window_sec - 0.04) < 0.001 else f"LL ({window_sec*1000:.0f} ms)"
    dark_grey = "0.35"

    for i, ax in enumerate(axes):
        ax_left = ax
        ax_right = ax.twinx()
        t = times
        ax_left.plot(t, data[i], color="C0", linewidth=0.5, label="Raw ECoG")
        ax_left.set_ylabel("Raw ECoG", color="C0", fontsize=8)
        ax_left.tick_params(axis="y", labelcolor="C0")
        ax_left.set_ylim(np.nanpercentile(data[i], 0.5), np.nanpercentile(data[i], 99.5))
        ax_right.plot(t, ll[i], color="salmon", linewidth=0.8, label=ll_legend)
        ax_right.set_ylabel("LineLength", color="salmon", fontsize=8)
        ax_right.tick_params(axis="y", labelcolor="salmon")
        bl = baseline_mean[i]
        sd = baseline_std[i]
        ax_right.axhline(bl, color=dark_grey, linestyle="--", linewidth=0.8, label="Baseline (Mean)")
        colors_z = ["orange", "green", "red"]
        for zi, z in enumerate(z_levels):
            thresh = bl + z * sd
            ax_right.axhline(thresh, color=colors_z[zi % 3], linestyle="--", linewidth=0.7, label=f"Z-score Z{z}")
        for ev in events_per_channel[i]:
            ax_right.axvspan(ev["t_start"], ev["t_end"], alpha=0.2, color="blue")
            mid = (ev["t_start"] + ev["t_end"]) / 2
            text = f"LL={ev['max_ll']:.1f} Z={ev['z_max']:.1f}"
            ax_right.annotate(
                text,
                xy=(mid, ev["max_ll"]),
                fontsize=6,
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
            )
        ch_label = raw.ch_names[i].replace(" - ", "-")
        ax_left.set_title(ch_label, fontsize=9)
        ax_left.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (seconds)")
    legend_elements = [
        Line2D([0], [0], color="C0", linewidth=1, label="Raw ECoG"),
        Line2D([0], [0], color="salmon", linewidth=1, label=ll_legend),
        Line2D([0], [0], color=dark_grey, linestyle="--", linewidth=1, label="Baseline (Mean)"),
        Line2D([0], [0], color="orange", linestyle="--", linewidth=1, label="Z-score Z3"),
        Line2D([0], [0], color="green", linestyle="--", linewidth=1, label="Z-score Z5"),
        Line2D([0], [0], color="red", linestyle="--", linewidth=1, label="Z-score Z7"),
    ]
    fig.legend(handles=legend_elements, loc="upper right", fontsize=7)
    title = session_title or "ECoG with IEA Detection"
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
