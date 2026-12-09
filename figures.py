"""기본 학습 곡선과 학습률별 검증 곡선을 저장한다."""
from collections import defaultdict
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np

from permit_study import read_json

BLUE, RUST, GRAY = "#105d79", "#a65329", "#54666d"


def style():
    families = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Malgun Gothic","AppleGothic","Noto Sans CJK KR","Noto Sans CJK JP") if f in families), "DejaVu Sans")
    return plt.rc_context({"font.family":family,"axes.spines.top":False,"axes.spines.right":False,
                           "axes.spines.left":False,"axes.unicode_minus":False,"font.size":11,
                           "axes.labelcolor":GRAY,"axes.edgecolor":"#a3b5ba"})


def save(fig, path):
    fig.savefig(path,dpi=145,facecolor="white",bbox_inches="tight",pad_inches=.13)
    plt.close(fig)


def plot_learning_curve(result, path, limit):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP")
                   if f in fonts), None)
    ko = family is not None
    style = {"font.family": family or "DejaVu Sans", "axes.unicode_minus": False, "font.size": 12}
    points = [c for c in result["curve"] if c["episodes"] <= limit]
    x = [c["episodes"] / 1000 for c in points]
    y = [c["mean"] for c in points]
    available = [c for c in points if c["seed95"] is not None]
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(9.8, 3.85), dpi=120)
        fig.subplots_adjust(left=.085, right=.97, top=.86, bottom=.19)
        if available:
            low, high = zip(*(c["seed95"] for c in available))
            ax.fill_between([c["episodes"]/1000 for c in available], low, high, color="#a5ceda", alpha=.60, linewidth=0, zorder=1)
        ax.plot(x, y, color="#075c78", lw=2.8, marker="o", ms=5.5, label="Q-learning", zorder=4)
        for key, color, label in (("curve_rule","#a05228","마진 규칙" if ko else "Margin rule"),
                                  ("curve_random","#646c72","무작위" if ko else "Random")):
            ax.axhline(result[key], color=color, lw=1.6, ls="--" if key=="curve_rule" else ":",
                       label=label, zorder=2)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b5c3c6")
        ax.grid(axis="y", color="#d9e1e2", lw=.8)
        ax.tick_params(axis="both", which="both", length=0, pad=6, labelcolor="#46555a")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
        ax.set_xlim(-max(x)*.013, max(x)*1.013)
        ax.set_xlabel("학습 횟수 (천 판)" if ko else "Training episodes (thousands)", color="#37454b")
        ax.set_title("평균 총실질이익 (만 원)" if ko else "Mean total real profit (KRW 10,000)",
                     loc="left", fontsize=12, pad=13, color="#37454b")
        ax.legend(loc="lower right", bbox_to_anchor=(1.012,1.007), ncol=3, frameon=False, fontsize=10,
                  columnspacing=1.5, handlelength=2.4)
        fig.savefig(path, dpi=135, facecolor="white")
        plt.close(fig)


def plot_alpha(ext):
    with (ext / "alpha_curve.csv").open(encoding="utf-8-sig") as source:
        data = list(csv.DictReader(source))
    grouped = defaultdict(list)
    for r in data:
        grouped[float(r["alpha"]),int(r["episodes"])].append(float(r["mean_return"]))
    with style():
        fig,ax = plt.subplots(figsize=(9,3.1),layout="constrained")
        for alpha,color in zip(sorted({a for a,_ in grouped}),(GRAY,BLUE,RUST,"#755599")):
            x = sorted(n for a,n in grouped if a==alpha)
            ax.plot(np.array(x)/1000,[np.mean(grouped[alpha,n]) for n in x],
                    marker="o",ms=3.5,label=f"α = {alpha:.2f}",color=color)
        ax.set_xlabel("Training episodes (thousands)")
        ax.set_ylabel("Validation profit\n(KRW 10,000)")
        ax.grid(axis="y",alpha=.2)
        ax.legend(loc="lower right",frameon=False,ncol=2)
        alpha_plot = ext/"alpha_curves.png"
        save(fig,alpha_plot)


def save_figures(results):
    base = results / "base"
    report = read_json(base / "summary.json")
    plot_learning_curve(report, base / "learning_curve.png", report["config"]["episodes"])
    plot_alpha(results / "sensitivity")
