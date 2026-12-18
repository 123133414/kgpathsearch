# -*- coding: utf-8 -*-
"""生成论文插图：系统框架图与消融对比图。"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "04_演示")
INK = "#1f2933"
BLUE = "#2f6fb0"
LIGHT = "#eef4fb"
GREY = "#f4f5f7"


def box(ax, x, y, w, h, text, *, fc=LIGHT, ec=BLUE, fs=10, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.012",
                                linewidth=1.3, edgecolor=ec, facecolor=fc, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, fontweight="bold" if bold else "normal", linespacing=1.5)


def arrow(ax, p1, p2, *, style="-|>", ls="-", color=BLUE):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                                 linewidth=1.3, color=color, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def framework():
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 输入
    box(ax, 0.015, 0.44, 0.10, 0.12, "输入问题\n（实体带[]标注）", fc=GREY, ec="#8a94a6", fs=8.5)

    # 阶段一
    box(ax, 0.145, 0.30, 0.235, 0.52, "", fc="#fbfcfe")
    ax.text(0.2625, 0.785, "阶段一  关系骨架搜索", ha="center", fontsize=10,
            fontweight="bold", color=BLUE)
    box(ax, 0.16, 0.645, 0.205, 0.10, "语义打分与候选移动集\nsim(r,q) 阈值剪枝", fs=8.2)
    box(ax, 0.16, 0.505, 0.092, 0.10, "MCTS\nUCT 序贯构造", fs=8.2)
    box(ax, 0.273, 0.505, 0.092, 0.10, "GA\n交叉/变异精修", fs=8.2)
    box(ax, 0.16, 0.355, 0.205, 0.10, "骨骼适应度评估\n语义·覆盖·特异度·焦点", fs=8.2)

    # 阶段二
    box(ax, 0.405, 0.30, 0.235, 0.52, "", fc="#fbfcfe")
    ax.text(0.5225, 0.785, "阶段二  路径实例化", ha="center", fontsize=10,
            fontweight="bold", color=BLUE)
    box(ax, 0.42, 0.645, 0.205, 0.10, "A* 束搜索（beam=220）\n在真实图上走通骨架", fs=8.2)
    box(ax, 0.42, 0.505, 0.205, 0.10, "双向邻接索引\n出边 / 入边 O(1) 定位", fs=8.2)
    box(ax, 0.42, 0.365, 0.205, 0.10, "候选路径集\n（含每步语义分）", fs=8.2)

    # 阶段三
    box(ax, 0.665, 0.30, 0.235, 0.52, "", fc="#fbfcfe")
    ax.text(0.7825, 0.785, "阶段三  对比式聚合", ha="center", fontsize=10,
            fontweight="bold", color=BLUE)
    box(ax, 0.68, 0.645, 0.205, 0.10, "证据强度\n骨架分平方 × 逐步语义", fs=8.2)
    box(ax, 0.68, 0.505, 0.205, 0.10, "多骨架支持度\n与度数（hub）惩罚", fs=8.2)
    box(ax, 0.68, 0.365, 0.205, 0.10, "答案类型一致性\nentity / numeric", fs=8.2)

    # 输出
    box(ax, 0.925, 0.50, 0.062, 0.16, "答案\n排序\n+证据链", fc="#e8f6ee", ec="#2f9e5f", fs=8.5)

    # 拒答闸门
    box(ax, 0.145, 0.075, 0.235, 0.145, "拒答闸门\n主题实体缺失 / 无可行路径\n→ 拒绝作答",
        fc="#fdeeee", ec="#c0504d", fs=7.8)

    # 校准
    box(ax, 0.665, 0.075, 0.235, 0.145, "小样本特征校准\ndev 360 题 · 81 组权重网格",
        fc="#fff8e6", ec="#c9a227", fs=7.8)

    # 箭头
    arrow(ax, (0.117, 0.50), (0.143, 0.50))
    arrow(ax, (0.382, 0.62), (0.403, 0.62))
    arrow(ax, (0.642, 0.62), (0.663, 0.62))
    arrow(ax, (0.902, 0.58), (0.923, 0.58))
    arrow(ax, (0.2625, 0.298), (0.2625, 0.223), ls="--", color="#c0504d")
    arrow(ax, (0.7825, 0.298), (0.7825, 0.223), style="-", ls="--", color="#c9a227")

    fig.tight_layout(pad=0.2)
    path = os.path.join(OUT, "fig_framework.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved:", path)


def ablation_chart():
    data = {
        "完整框架": [0.9520, 0.9020, 0.5840],
        "去语义引导": [0.8880, 0.4520, 0.2800],
        "去 MCTS": [0.9520, 0.8460, 0.5780],
        "去 GA": [0.9520, 0.6520, 0.5520],
        "仅语义单跳": [0.6620, 0.0000, 0.2200],
    }
    hops = ["1-hop", "2-hop", "3-hop"]
    x = np.arange(len(hops))
    n = len(data)
    width = 0.16
    colors = ["#2f6fb0", "#7aa7d4", "#c0504d", "#e0a458", "#8a94a6"]

    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    for i, (name, vals) in enumerate(data.items()):
        offs = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offs, vals, width * 0.92, label=name, color=colors[i],
                      edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(hops, fontsize=9)
    ax.set_ylabel("H@1", fontsize=9)
    ax.set_ylim(0, 1.10)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, color="#c9ced6")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, 1.13), handlelength=1.2, columnspacing=1.1)
    fig.tight_layout(pad=0.3)
    path = os.path.join(OUT, "fig_ablation.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved:", path)


if __name__ == "__main__":
    framework()
    ablation_chart()
