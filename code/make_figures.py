"""Turn the run files into the figures, tables and summary numbers of the paper.

Only numpy and matplotlib are needed, so this script can run in a different
environment from the experiments.
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

METHODS = ["Gradient", "SmoothGrad", "Grad x Input", "Integrated Gradients",
           "GradientSHAP", "Grad-CAM", "Occlusion"]
TEX_NAME = {"Grad x Input": r"Grad $\times$ Input"}
BLUE, ORANGE = "#257de0", "#f47230"          # cue A, cue B (fixed throughout)
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
ACC_MIN = 0.95                                # models below this accuracy are not analysed
IGNORED = 0.02                                # reliance share below which a cue counts as ignored
AREA = 64 / 1024                              # share of the image covered by one cue

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.5, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load_runs(out):
    runs = []
    for f in sorted(glob.glob(os.path.join(out, "runs", "*.json"))):
        r = json.load(open(f))
        r["npz"] = f[:-5] + ".npz"
        r["ratio"] = r["amp_b"] / r["amp_a"]
        r["family"] = "redundant" if r["condition"].startswith("redundant") else r["condition"]
        runs.append(r)
    return runs


def rank(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for u in np.unique(v):                    # average ranks for ties
        m = v == u
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def box(ax, r0, c0, color, lw=0.9):
    ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), 8, 8, fill=False, edgecolor=color, linewidth=lw))


def show(ax, img):
    ax.imshow(np.clip(img.transpose(1, 2, 0), 0, 1), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- figure 1
def fig_examples(out, figdir, ratio):
    ex = np.load(os.path.join(out, "cue_examples.npz"))
    i = 0
    panels = [("clean image", ex["clean"][i]), ("label 0", ex[f"label0_r{ratio:g}"][i]),
              ("label 1", ex[f"label1_r{ratio:g}"][i]), ("cue conflict", ex[f"conflict_r{ratio:g}"][i])]
    fig, axes = plt.subplots(1, 4, figsize=(3.25, 1.05))
    for ax, (title, img) in zip(axes, panels):
        show(ax, img)
        box(ax, 0, 0, BLUE); box(ax, 24, 24, ORANGE)
        ax.set_title(title, pad=2)
    fig.subplots_adjust(wspace=0.06, left=0, right=1, top=0.86, bottom=0.12)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.2, label="cue A (watermark)"),
                        Line2D([], [], color=ORANGE, lw=1.2, label="cue B (tint)")],
               loc="lower center", ncol=2, frameon=False, handlelength=1.2, columnspacing=1.5,
               bbox_to_anchor=(0.5, -0.06))
    fig.savefig(os.path.join(figdir, "fig_examples.pdf")); plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_reliance(red, figdir):
    ratios = sorted({r["ratio"] for r in red})
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.75))
    specs = [
        ("(a) Interventional reliance on cue B", [("reliance_B", INK, "o", None)], "share of the margin due to B", None),
        ("(b) Accuracy with one cue removed", [("acc_A_only", BLUE, "o", "only A left"), ("acc_B_only", ORANGE, "s", "only B left")], "test accuracy", "lower center"),
        ("(c) Cue conflict", [("conflict_follow_A", BLUE, "o", "follows A"), ("conflict_follow_B", ORANGE, "s", "follows B")], "fraction of predictions", "center left"),
    ]
    for ax, (title, series, ylabel, legend_loc) in zip(axes, specs):
        for key, color, marker, label in series:
            xs = np.array([r["ratio"] for r in red]); ys = np.array([r[key] for r in red])
            ax.scatter(xs, ys, s=9, color=color, alpha=0.35, linewidths=0, marker=marker, zorder=2)
            means = [ys[np.isclose(xs, q)].mean() for q in ratios]
            ax.plot(ratios, means, color=color, lw=1.4, marker=marker, ms=3.5, label=label, zorder=3)
        ticks = [q for q in ratios if float(q).is_integer()]
        ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([f"{q:g}" for q in ticks])
        ax.minorticks_off(); ax.set_ylim(-0.04, 1.04); ax.grid(axis="y")
        ax.set_xlabel(r"relative strength of cue B  ($\alpha_B/\alpha_A$)"); ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        if legend_loc:
            ax.legend(frameon=False, loc=legend_loc, handlelength=1.6)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(figdir, "fig_reliance.pdf")); plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_split(runs, stats, figdir):
    short = {"Integrated Gradients": "Integrated Grad."}
    fig, axes = plt.subplots(1, 7, figsize=(6.75, 1.62), sharey=True)
    x_red = np.array([r["reliance_B"] for r in runs if r["family"] == "redundant"])
    x_ctl = np.array([r["reliance_B"] for r in runs if r["family"] != "redundant"])
    for ax, m in zip(axes, METHODS):
        y_red = np.array([r["methods"][m]["share_B"] for r in runs if r["family"] == "redundant"])
        y_ctl = np.array([r["methods"][m]["share_B"] for r in runs if r["family"] != "redundant"])
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.scatter(x_red, y_red, s=8, color=INK, alpha=0.55, linewidths=0, zorder=3)
        ax.scatter(x_ctl, y_ctl, s=11, facecolors="none", edgecolors=ORANGE, linewidths=0.8, marker="D", zorder=2)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.grid(True)
        ax.set_title(short.get(m, m), loc="left", pad=3, fontsize=7.5)
        ax.text(0.04, 0.97, f"MAE {stats[m]['mae']:.2f}", transform=ax.transAxes, ha="left", va="top", color=INK2, fontsize=6.5)
    axes[0].set_ylabel("attribution share of B")
    fig.supxlabel("reliance on cue B (intervention)", fontsize=7.5, y=0.15)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", color=INK, alpha=0.6, ms=3.5, label="redundant cues"),
        Line2D([], [], marker="D", ls="", markerfacecolor="none", markeredgecolor=ORANGE, ms=3.5, label="control (one cue random)"),
        Line2D([], [], color=INK2, lw=0.7, ls=(0, (3, 2)), label="attribution = reliance"),
    ], loc="lower center", ncol=3, frameon=False, handlelength=1.6, columnspacing=2.2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(w_pad=0.5, rect=(0, 0.16, 1, 1))
    fig.savefig(os.path.join(figdir, "fig_split.pdf")); plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig_maps(runs, figdir):
    seed0 = [r for r in runs if r["seed"] == 0 and r["family"] == "redundant"]
    pick = [min(seed0, key=lambda r: r["reliance_B"]),
            min(seed0, key=lambda r: abs(r["reliance_B"] - 0.5)),
            max(seed0, key=lambda r: r["reliance_B"])]
    fig, axes = plt.subplots(3, 8, figsize=(6.75, 2.62))
    for row, r in zip(axes, pick):
        d = np.load(r["npz"])
        show(row[0], d["example_images"][0])
        box(row[0], 0, 0, BLUE); box(row[0], 24, 24, ORANGE)
        row[0].set_ylabel(f"reliance on B\n{r['reliance_B']:.2f}", rotation=0, ha="right", va="center", labelpad=4)
        for ax, m in zip(row[1:], METHODS):
            mp = d["maps__" + m.replace(" ", "_")][0]
            ax.imshow(mp / (mp.max() + 1e-12), cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
            box(ax, 0, 0, BLUE, 0.7); box(ax, 24, 24, ORANGE, 0.7)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True); s.set_color(GRID); s.set_linewidth(0.5)
            ax.set_xlabel(f"B share {r['methods'][m]['share_B']:.2f}", labelpad=1.5, color=INK2, fontsize=6.5)
    for ax, t in zip(axes[0], ["input"] + [m.replace("Integrated Gradients", "Integrated Grad.") for m in METHODS]):
        ax.set_title(t, pad=3, fontsize=7.5)
    fig.subplots_adjust(wspace=0.08, hspace=0.3, left=0.1, right=1, top=0.93, bottom=0.05)
    fig.savefig(os.path.join(figdir, "fig_maps.pdf")); plt.close(fig)
    return [r["condition"] for r in pick]


# ---------------------------------------------------------------- numbers
def method_stats(runs):
    x = np.array([r["reliance_B"] for r in runs])
    ratio = np.array([r["ratio"] for r in runs])
    mixed = (x > 0.1) & (x < 0.9)
    clear = np.abs(x - 0.5) > 0.1                 # models with a clearly dominant cue
    ign_b, ign_a = x < IGNORED, x > 1 - IGNORED
    stats = {}
    for m in METHODS:
        y = np.array([r["methods"][m]["share_B"] for r in runs])
        a_a = np.array([r["methods"][m]["attr_A"] for r in runs])
        a_b = np.array([r["methods"][m]["attr_B"] for r in runs])
        # attribution received by a cue the model ignores, pooled over both cues
        ign_share = np.concatenate([y[ign_b], 1 - y[ign_a]])
        ign_attr = np.concatenate([a_b[ign_b], a_a[ign_a]])
        # first-order correction for cue amplitude: mass times the size of the cue's swing
        y_amp = ratio * a_b / (a_a + ratio * a_b)
        stats[m] = {
            "dominant_agree": float(((y > 0.5) == (x > 0.5))[clear].mean()),
            "mae_amp": float(np.abs(y_amp - x).mean()),
            "mae_amp_mixed": float(np.abs(y_amp - x)[mixed].mean()),
            "bias_amp_mixed": float((y_amp - x)[mixed].mean()),
            "mae": float(np.abs(y - x).mean()),
            "bias": float((y - x).mean()),
            "mae_mixed": float(np.abs(y - x)[mixed].mean()) if mixed.any() else float("nan"),
            "bias_mixed": float((y - x)[mixed].mean()) if mixed.any() else float("nan"),
            "spearman": spearman(x, y),
            "ignored_share": float(ign_share.mean()) if len(ign_share) else float("nan"),
            "ignored_attr": float(ign_attr.mean()) if len(ign_attr) else float("nan"),
            "ignored_density": float(ign_attr.mean() / AREA) if len(ign_attr) else float("nan"),
            "union": float((a_a + a_b).mean()),
        }
    counts = {"n_models": len(runs), "n_mixed": int(mixed.sum()), "n_clear": int(clear.sum()), "n_ignored_B": int(ign_b.sum()), "n_ignored_A": int(ign_a.sum())}
    return stats, counts


def condition_table(all_runs):
    rows = []
    for cond in sorted({r["condition"] for r in all_runs}, key=lambda c: (not c.startswith("redundant"), float(c.split("_r")[1]) if "_r" in c else 0, c)):
        rs = [r for r in all_runs if r["condition"] == cond]
        ok = [r for r in rs if r["acc_test"] >= ACC_MIN]
        g = lambda k: np.array([r[k] for r in ok])
        rows.append({"condition": cond, "ratio": rs[0]["ratio"], "n": len(rs), "n_ok": len(ok),
                     "acc": float(g("acc_test").mean()), "acc_A_only": float(g("acc_A_only").mean()),
                     "acc_B_only": float(g("acc_B_only").mean()), "follow_B": float(g("conflict_follow_B").mean()),
                     "follow_A": float(g("conflict_follow_A").mean()),
                     "reliance_B": float(g("reliance_B").mean()), "reliance_B_min": float(g("reliance_B").min()),
                     "reliance_B_max": float(g("reliance_B").max()), "reliance_B_sd": float(g("reliance_B").std())})
    return rows


def write_tables(rows, stats, tabdir):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"$\alpha_B/\alpha_A$ & A only & B only & Follows B & $\rho_B$ (range) \\", r"\midrule"]
    for r in rows:
        name = f"{r['ratio']:g}"
        if r["condition"] == "control_A":
            lines.append(r"\midrule")
            name += ", B random"
        elif r["condition"] == "control_B":
            name += ", A random"
        lines.append(f"{name} & {r['acc_A_only']:.3f} & {r['acc_B_only']:.3f} & "
                     f"{r['follow_B']:.3f} & {r['reliance_B']:.2f} ({r['reliance_B_min']:.2f}--{r['reliance_B_max']:.2f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tabdir, "tab_models.tex"), "w").write("\n".join(lines) + "\n")

    best = lambda key, fn: fn(stats[m][key] for m in METHODS)
    lo_mae, lo_mix, hi_dom, lo_amp = best("mae", min), best("mae_mixed", min), best("dominant_agree", max), best("mae_amp", min)
    hi_sp, lo_den = best("spearman", max), best("ignored_density", min)
    b = lambda v, ref, fmt: (r"\textbf{" + format(v, fmt) + "}") if abs(v - ref) < 1e-12 else format(v, fmt)
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{5}{c}{Split between the two cues ($s_B$ against $\rho_B$)} & Ignored cue & Union & Amp.-corr. \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-7}\cmidrule(lr){8-8}\cmidrule(lr){9-9}",
             r"Method & MAE $\downarrow$ & MAE, mixed $\downarrow$ & Bias, mixed & Spearman $\uparrow$ & Dom.\ cue $\uparrow$ & Density $\downarrow$ & Attr\% & MAE $\downarrow$ \\",
             r"\midrule"]
    for m in METHODS:
        s = stats[m]
        lines.append(f"{TEX_NAME.get(m, m)} & {b(s['mae'], lo_mae, '.3f')} & {b(s['mae_mixed'], lo_mix, '.3f')} & "
                     f"${s['bias_mixed']:+.3f}$ & {b(s['spearman'], hi_sp, '.3f')} & {b(s['dominant_agree'], hi_dom, '.2f')} & "
                     f"{b(s['ignored_density'], lo_den, '.2f')} & {s['union']:.2f} & {b(s['mae_amp'], lo_amp, '.3f')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tabdir, "tab_methods.tex"), "w").write("\n".join(lines) + "\n")


def write_percue_table(red, tabdir, ratios=(4.0, 8.0)):
    """Attr% per cue against the rest of the image, for two ratios where both cues are in use."""
    short = {"Grad x Input": r"Grad $\times$ Input", "Integrated Gradients": "Integrated Grad."}
    groups = [[r for r in red if abs(r["ratio"] - q) < 1e-6] for q in ratios]
    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{$r={q:g}$ ($\rho_B={np.mean([r['reliance_B'] for r in g]):.2f}$)}}"
                      for q, g in zip(ratios, groups))
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule", " & " + head + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Method & A & B & rest & A & B & rest \\", r"\midrule"]
    out = {}
    for m in METHODS:
        cells = []
        for q, g in zip(ratios, groups):
            a = float(np.mean([r["methods"][m]["attr_A"] for r in g]))
            b = float(np.mean([r["methods"][m]["attr_B"] for r in g]))
            cells += [f"{a:.2f}", f"{b:.2f}", f"{1 - a - b:.2f}"]
            out.setdefault(m, {})[f"r{q:g}"] = {"attr_A": a, "attr_B": b, "rest": 1 - a - b}
        lines.append(f"{short.get(m, m)} & " + " & ".join(cells) + r" \\")
    area = 64 / 1024
    uni = [f"{area:.2f}", f"{area:.2f}", f"{1 - 2 * area:.2f}"]
    lines += [r"\midrule", "Uniform map & " + " & ".join(uni + uni) + r" \\", r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tabdir, "tab_percue.tex"), "w").write("\n".join(lines) + "\n")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results")
    p.add_argument("--paper", default=None, help="paper directory (figures/ and tables/ are written inside)")
    p.add_argument("--example-ratio", type=float, default=None)
    args = p.parse_args()
    figdir = os.path.join(args.paper or args.out, "figures"); tabdir = os.path.join(args.paper or args.out, "tables")
    os.makedirs(figdir, exist_ok=True); os.makedirs(tabdir, exist_ok=True)

    all_runs = load_runs(args.out)
    runs = [r for r in all_runs if r["acc_test"] >= ACC_MIN]
    red = [r for r in runs if r["family"] == "redundant"]
    stats, counts = method_stats(runs)
    rows = condition_table(all_runs)
    ratios = sorted({r["ratio"] for r in red})
    ex_ratio = args.example_ratio or ratios[len(ratios) // 2]

    fig_examples(args.out, figdir, ex_ratio)
    fig_reliance(red, figdir)
    fig_split(runs, stats, figdir)
    picked = fig_maps(runs, figdir)
    write_tables(rows, stats, tabdir)
    percue = write_percue_table(red, tabdir)

    summary = {"counts": {**counts, "n_runs": len(all_runs), "n_excluded": len(all_runs) - len(runs)},
               "conditions": rows, "methods": stats, "attr_per_cue": percue, "map_examples": picked, "example_ratio": ex_ratio}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary["counts"]))
    for m in METHODS:
        s = stats[m]
        print(f"dominant {s['dominant_agree']:.2f} ampMAE {s['mae_amp']:.3f} | {m:22s} MAE {s['mae']:.3f}  mixed {s['mae_mixed']:.3f} (bias {s['bias_mixed']:+.3f})  rho {s['spearman']:.3f}  "
              f"ignored share {s['ignored_share']:.3f} density {s['ignored_density']:.2f}  union {s['union']:.2f}")


if __name__ == "__main__":
    main()
