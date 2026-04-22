"""
ablation_plot_v2.py — 改进版消融实验绘图脚本
================================================

改进内容：
  1. 支持通过 --select 参数选择要绘制的实验子集（按 name 或 label）
  2. 移除图名（fig suptitle）
  3. 图例横排显示在图的顶部（而非右上角浮窗）
  4. 每条曲线颜色清晰可见

使用示例：
  # 绘制全部实验（默认）
  python ablation_plot_v2.py --dataset ds25

  # 只绘制指定实验（按 name）
  python ablation_plot_v2.py --dataset ds25 --select alpha_fixed_1.0 alpha_adaptive_v5

  # 只绘制指定实验（按 label 关键词）
  python ablation_plot_v2.py --dataset ds25 --select "CF only" "adaptive"

  # 列出可用的实验名
  python ablation_plot_v2.py --dataset ds25 --list
"""

import argparse
import json
import os
import sys
from typing import Optional, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.ticker
import numpy as np


# ── 样式定义 ────────────────────────────────────────────────────────────────

STYLE_MAP_A = {
    "α=0 (CBN only)":                      {"color": "#222222", "ls": "--", "lw": 1.8, "zorder": 2},
    "α adaptive (CLLM v5, default)":        {"color": "#E74C3C", "ls": "-",  "lw": 2.6, "zorder": 5},
    "α=1.0 (CF only)":                      {"color": "#5DADE2", "ls": "--", "lw": 1.8, "zorder": 3},
    "α=0.5 (static mix)":                   {"color": "#27AE60", "ls": "-.", "lw": 1.8, "zorder": 3},
    "α=0.7 (static, CF-biased)":            {"color": "#2980B9", "ls": "-.", "lw": 1.8, "zorder": 3},
    "α dynamic v4 (1.0→0.20, legacy)":      {"color": "#E67E22", "ls": "--", "lw": 1.8, "zorder": 4},
    "alpha RAG local-BoW (1-cosine_sim)":   {"color": "#E74C3C", "ls": "-",  "lw": 2.6, "zorder": 5},
    "alpha RAG API-embed  (1-cosine_sim, APIYI)": {"color": "#1ABC9C", "ls": ":", "lw": 1.8, "zorder": 3},
    "alpha Jaccard-based (1-max_jaccard)":  {"color": "#F39C12", "ls": "-.", "lw": 1.8, "zorder": 3},
    "alpha Entropy-based (H_norm CBN posterior)": {"color": "#95A5A6", "ls": ":", "lw": 1.5, "zorder": 1},
}

# ── ★ 在这里控制 Group A 要绘制哪些曲线，以及每条曲线在图例里的显示名 ────────
# key   = JSON 中的原始 label（用于匹配数据 & 查找样式，不要改）
# value = 图例中实际显示的名称（可以随意自定义）
# 顺序即图例顺序，删除某行即不绘制该曲线。
PLOT_SELECT_A = {
    "α=1.0 (CF only)":                    "α=1.0",
    "α=0.5 (static mix)":                 "α=0.5",
    "α=0 (CBN only)":                     "α=0",
    # "α dynamic v4 (1.0→0.20, legacy)":    "α dynamic v4 (legacy)",
    "alpha RAG local-BoW (1-cosine_sim)": "adaptive", #Adjust α by cosine distance to retrieved history cases
    # "α adaptive (CLLM v5, default)":      "α adaptive (CLLM, default)",
}

# ── ★ 跳过开头若干 case，避免初始抖动干扰图形（单位：cases，对应 snapshot 的 step）
# 设为 0 则不跳过任何点。
PLOT_START_STEP: int = 20

STYLE_MAP_B = {
    "window=20":    {"color": "#A569BD", "ls": ":",  "lw": 1.6, "zorder": 2},
    "window=40":    {"color": "#5DADE2", "ls": "--", "lw": 1.8, "zorder": 3},
    "window=60 ★":  {"color": "#E74C3C", "ls": "-",  "lw": 2.6, "zorder": 5},
    "window=80":    {"color": "#27AE60", "ls": "-.", "lw": 1.8, "zorder": 3},
    "window=120":   {"color": "#E67E22", "ls": "--", "lw": 1.8, "zorder": 4},
}

DEFAULT_STYLE = {"color": "#95A5A6", "ls": "-", "lw": 1.5, "zorder": 1}

METRIC_META = {
    "top1_rate": {"title": "Top-1 Accuracy", "ylabel": "Hit Rate @ 1"},
    "top3_rate": {"title": "Top-3 Accuracy", "ylabel": "Hit Rate @ 3"},
    "top5_rate": {"title": "Top-5 Accuracy", "ylabel": "Hit Rate @ 5"},
}

# 当 style_map 中没有对应 label 时，按顺序分配的备用颜色
FALLBACK_COLORS = [
    "#E74C3C", "#2980B9", "#27AE60", "#E67E22",
    "#8E44AD", "#16A085", "#D35400", "#2C3E50",
    "#F39C12", "#1ABC9C",
]


# ── 工具函数 ─────────────────────────────────────────────────────────────────

def load_results(json_path: str):
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def extract_curve(result: dict, metric: str, start_step: int = 0):
    xs, ys = [], []
    for snap in result["snapshots"]:
        if snap["evaluated"] > 0 and snap["step"] >= start_step:
            xs.append(snap["step"])
            ys.append(snap[metric])
    return np.array(xs), np.array(ys)


def _find_json(results_dir: str, prefix: str, dataset: str) -> Optional[str]:
    p1 = os.path.join(results_dir, f"ablation_{prefix}_{dataset}.json")
    if os.path.exists(p1):
        return p1
    p2 = os.path.join(results_dir, f"ablation_{prefix}.json")
    if os.path.exists(p2):
        return p2
    return None


def filter_results(results: list, select: Optional[List[str]]) -> list:
    """
    按 --select 参数过滤实验列表。
    匹配规则：select 中的每个关键词只要出现在 name 或 label 中即可（大小写不敏感）。
    若 select 为 None 或空，返回全部。
    """
    if not select:
        return results
    out = []
    for r in results:
        name  = r.get("name",  "").lower()
        label = r.get("label", "").lower()
        for kw in select:
            if kw.lower() in name or kw.lower() in label:
                out.append(r)
                break
    return out


def resolve_style(label: str, style_map: dict, color_index: int) -> dict:
    """
    优先从 style_map 取样式；找不到则从 FALLBACK_COLORS 按索引取色，
    确保每条曲线颜色不重复。
    """
    if label in style_map:
        return style_map[label]
    color = FALLBACK_COLORS[color_index % len(FALLBACK_COLORS)]
    return {"color": color, "ls": "-", "lw": 1.8, "zorder": 2}


def list_experiments(json_path: str):
    """打印 JSON 中所有实验的 name 和 label，方便用户选择。"""
    results = load_results(json_path)
    print(f"\n{'No.':<4}  {'name':<35}  label")
    print("─" * 80)
    for i, r in enumerate(results, 1):
        print(f"{i:<4}  {r.get('name',''):<35}  {r.get('label','')}")
    print()


# ── 核心绘图函数 ──────────────────────────────────────────────────────────────

def plot_group(results, metrics, out_path, style_map=None):
    """
    绘制 Group A / C / D 样式的折线图。

    改动说明：
      - 移除 fig.suptitle（图名）
      - 图例放在顶部，水平排列，颜色与曲线一一对应
      - top 留出足够空间给图例
    """
    if style_map is None:
        style_map = STYLE_MAP_A

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5.5 * n_metrics, 4.8))
    if n_metrics == 1:
        axes = [axes]

    # 不设置 suptitle —— 图名已去掉

    legend_handles = []
    legend_labels  = []
    color_counter  = 0

    # ── 绘制曲线 ──────────────────────────────────────────────────────────
    for result in results:
        label         = result["label"]
        display_label = result.get("display_label", label)   # 自定义显示名，默认回退到原始label
        style = resolve_style(label, style_map, color_counter)
        color_counter += 1

        for ax, metric in zip(axes, metrics):
            xs, ys = extract_curve(result, metric, start_step=PLOT_START_STEP)
            if len(xs) == 0:
                continue
            ax.plot(
                xs, ys,
                color=style["color"],
                linestyle=style["ls"],
                linewidth=style["lw"],
                zorder=style["zorder"],
            )

        if display_label not in legend_labels:
            handle = mlines.Line2D(
                [], [],
                color=style["color"],
                linestyle=style["ls"],
                linewidth=style["lw"],
                label=display_label,
            )
            legend_handles.append(handle)
            legend_labels.append(display_label)

    # ── 坐标轴装饰 ────────────────────────────────────────────────────────
    for ax, metric in zip(axes, metrics):
        meta = METRIC_META[metric]
        ax.set_title(meta["title"], fontsize=11, pad=6)
        ax.set_xlabel("Cases Processed", fontsize=10)
        ax.set_ylabel(meta["ylabel"], fontsize=10)

        all_ys = []
        for result in results:
            _, ys = extract_curve(result, metric, start_step=PLOT_START_STEP)
            all_ys.extend(ys.tolist())
        if all_ys:
            y_min, y_max = min(all_ys), max(all_ys)
            pad = max((y_max - y_min) * 0.15, 0.02)
            ax.set_ylim(max(0.0, y_min - pad), min(1.0, y_max + pad))
        else:
            ax.set_ylim(0.0, 1.0)

        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}")
        )
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.tick_params(labelsize=9)

        # 标注末尾数值
        for result in results:
            xs, ys = extract_curve(result, metric, start_step=PLOT_START_STEP)
            if len(ys) == 0:
                continue
            style = resolve_style(result["label"], style_map,
                                   results.index(result))
            # ax.annotate(
            #     f"{ys[-1]:.1%}",
            #     xy=(xs[-1], ys[-1]),
            #     xytext=(4, 2), textcoords="offset points",
            #     fontsize=7.5, color=style["color"], zorder=6,
            # )

    # ── 图例：横排，放在顶部 ──────────────────────────────────────────────
    n_cols = len(legend_handles)
    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="upper center",          # ← 顶部居中
        bbox_to_anchor=(0.5, 1.0),   # ← 贴近顶边
        ncol=n_cols,                 # ← 全部横排一行
        fontsize=8.5,
        framealpha=0.92,
        edgecolor="#cccccc",
        handlelength=2.0,
        handleheight=0.9,
        columnspacing=1.2,
        borderpad=0.6,
    )

    # top 留出空间给图例（无 suptitle 后可适当减少，但图例需要空间）
    fig.subplots_adjust(
        left=0.07, right=0.97,
        top=0.82,   # ← 留出顶部空间给图例
        bottom=0.14,
        wspace=0.35,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Plot] Saved → {os.path.abspath(out_path)}")


def plot_alpha_trajectory(results, out_path, style_map=None):
    """
    Group B：alpha trajectory + LOO Top-1。
    同样去掉图名，图例横排在顶部。
    """
    if style_map is None:
        style_map = STYLE_MAP_B

    fig, (ax_alpha, ax_loo) = plt.subplots(1, 2, figsize=(11, 4.2))

    legend_handles = []
    legend_labels  = []
    color_counter  = 0

    for result in results:
        label     = result["label"]
        style     = resolve_style(label, style_map, color_counter)
        color_counter += 1
        alpha_log = result.get("alpha_log", [])
        if not alpha_log:
            continue

        xs     = [e["total"]          for e in alpha_log]
        alphas = [e["alpha_optimal"]   for e in alpha_log]
        loos   = [e["loo_top1"]        for e in alpha_log]

        ax_alpha.plot(xs, alphas,
                      color=style["color"], linestyle=style["ls"],
                      linewidth=style["lw"], zorder=style["zorder"],
                      marker="o", markersize=4)

        ax_loo.plot(xs, loos,
                    color=style["color"], linestyle=style["ls"],
                    linewidth=style["lw"], zorder=style["zorder"],
                    marker="s", markersize=3.5)

        if label not in legend_labels:
            handle = mlines.Line2D(
                [], [], color=style["color"],
                linestyle=style["ls"], linewidth=style["lw"],
                marker="o", markersize=4, label=label,
            )
            legend_handles.append(handle)
            legend_labels.append(label)

    ax_alpha.set_title("α Trajectory  (per tune event)", fontsize=11, pad=6)
    ax_alpha.set_xlabel("Accumulated Cases at Tune", fontsize=10)
    ax_alpha.set_ylabel("α Optimal  (lower = more CBN)", fontsize=10)
    ax_alpha.set_ylim(0.15, 0.70)
    ax_alpha.axhline(y=0.20, color="#aaaaaa", linestyle=":", linewidth=1.0)
    ax_alpha.axhline(y=0.65, color="#aaaaaa", linestyle=":", linewidth=1.0)
    ax_alpha.fill_between([0, 999], 0.20, 0.65, color="#dddddd", alpha=0.18)
    ax_alpha.grid(True, alpha=0.3, linestyle=":")
    ax_alpha.tick_params(labelsize=9)

    ax_loo.set_title("LOO Top-1 at Tune  (CBN quality signal)", fontsize=11, pad=6)
    ax_loo.set_xlabel("Accumulated Cases at Tune", fontsize=10)
    ax_loo.set_ylabel("LOO Top-1 Estimate", fontsize=10)
    ax_loo.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}")
    )
    ax_loo.grid(True, alpha=0.3, linestyle=":")
    ax_loo.tick_params(labelsize=9)

    # 图例横排在顶部
    fig.legend(
        handles=legend_handles, labels=legend_labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=len(legend_handles),
        fontsize=8.5, framealpha=0.92, edgecolor="#cccccc",
        handlelength=2.0, columnspacing=1.2, borderpad=0.6,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.82, bottom=0.14, wspace=0.35)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Plot] Saved → {os.path.abspath(out_path)}")


# ── 打印汇总表（不变）────────────────────────────────────────────────────────

def print_summary_table(results, title, out_path):
    W = 74
    lines = [
        "=" * W,
        f"  {title}",
        "=" * W,
        f"  {'Configuration':<42}  {'Top-1':>7}  {'Top-3':>7}  {'Top-5':>7}",
        "  " + "─" * (W - 2),
    ]
    for r in results:
        f = r["final"]
        is_default = ("adaptive_v5" in r["name"] and "window" not in r.get("label", "")) \
                     or "★" in r.get("label", "")
        marker = " ◀" if is_default else ""
        lines.append(
            f"  {r['label']:<42}  "
            f"{f['top1_rate']:>6.2%}   {f['top3_rate']:>6.2%}   {f['top5_rate']:>6.2%}{marker}"
        )
    lines += ["=" * W, ""]
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  [Table] Saved → {os.path.abspath(out_path)}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="CLLM 消融实验绘图（支持选择实验子集）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 绘制全部 Group A 实验
  python ablation_plot_v2.py --dataset ds25

  # 只绘制两条曲线（按 name 关键词）
  python ablation_plot_v2.py --dataset ds25 --select alpha_fixed_1.0 alpha_adaptive_v5

  # 按 label 关键词筛选
  python ablation_plot_v2.py --dataset ds25 --select "CF only" "adaptive"

  # 先查看 JSON 里有哪些实验
  python ablation_plot_v2.py --dataset ds25 --list
        """,
    )
    p.add_argument("--dataset",  default="ds25",
                   help="数据集标识符，与 ablation_run.py 保持一致，如 ds25 或 tt")
    p.add_argument("--results",  default=None,
                   help="JSON 结果目录（默认：ablation/results）")
    p.add_argument("--out",      default=None,
                   help="图片输出目录（默认：ablation/figures）")
    p.add_argument("--group",    default="A",
                   choices=["A", "B", "all"],
                   help="要绘制的实验组：A（默认）| B | all")
    p.add_argument("--select",   nargs="*", default=None,
                   metavar="KW",
                   help="只绘制 name 或 label 中包含指定关键词的实验（可多个，空格分隔）")
    p.add_argument("--list",     action="store_true",
                   help="列出 JSON 中可用的实验名后退出，不绘图")
    args = p.parse_args()

    dataset     = args.dataset
    # 脚本位于 <project_root>/ablation/ablation_plot.py
    # __file__ 的 parent = <project_root>/ablation/
    # dirname(dirname(__file__)) = <project_root>/   (即 cllm_v8/)
    _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = args.results or os.path.join(
        _project_root, "outputs", dataset, "ablation", "results"
    )
    out_dir     = args.out or os.path.join(
        _project_root, "outputs", dataset, "ablation", "figures"
    )
    os.makedirs(out_dir, exist_ok=True)
    metrics = ["top1_rate", "top3_rate", "top5_rate"]

    plot_a = args.group in ("A", "all")
    plot_b = args.group in ("B", "all")

    # ── Group A ────────────────────────────────────────────────────────────
    if plot_a:
        path_a = _find_json(results_dir, "group_A", dataset)
        if path_a:
            if args.list:
                list_experiments(path_a)
                return

            print(f"\n[Plot] Group A  ·  dataset={dataset}  ·  {path_a}")
            results_a = load_results(path_a)

            # 按 PLOT_SELECT_A 过滤，保持字典中定义的顺序，同时注入显示名
            results_a_f = []
            for orig_label, display_name in PLOT_SELECT_A.items():
                for r in results_a:
                    if r.get("label", "") == orig_label:
                        # 浅拷贝，注入 display_label 供图例使用，原始 label 保留供样式查找
                        rc = dict(r)
                        rc["display_label"] = display_name
                        results_a_f.append(rc)
                        break
            if not results_a_f:
                print("[Plot] 警告：PLOT_SELECT_A 中没有匹配的实验，请检查 label 拼写。")
                print(f"  JSON 中的 labels: {[r.get('label') for r in results_a]}")
                return

            # --select 作为额外的命令行过滤（可选，用于临时调试）
            results_a_f = filter_results(results_a_f, args.select)
            if not results_a_f:
                print("[Plot] 警告：--select 过滤后没有匹配的实验，请检查关键词。")
                return

            print(f"  绘制 {len(results_a_f)} 条曲线：{[r['display_label'] for r in results_a_f]}")

            for ext in ("pdf", "png"):
                plot_group(
                    results_a_f, metrics=metrics,
                    out_path=os.path.join(out_dir, f"group_A_{dataset}.{ext}"),
                    style_map=STYLE_MAP_A,
                )
            print_summary_table(
                results_a_f,
                title=f"Group A — Alpha Strategy  [{dataset.upper()}]",
                out_path=os.path.join(out_dir, f"group_A_{dataset}_summary.txt"),
            )
        else:
            print(f"[Plot] Group A 结果文件未找到：{results_dir}")

    # ── Group B ────────────────────────────────────────────────────────────
    if plot_b:
        path_b = _find_json(results_dir, "group_B", dataset)
        if path_b:
            if args.list:
                list_experiments(path_b)
                return

            print(f"\n[Plot] Group B  ·  dataset={dataset}  ·  {path_b}")
            results_b = load_results(path_b)
            results_b = filter_results(results_b, args.select)
            if not results_b:
                print("[Plot] 警告：--select 过滤后没有匹配的实验。")
                return

            print(f"  绘制 {len(results_b)} 条曲线：{[r['label'] for r in results_b]}")

            for ext in ("pdf", "png"):
                plot_group(
                    results_b, metrics=metrics,
                    out_path=os.path.join(out_dir, f"group_B_{dataset}.{ext}"),
                    style_map=STYLE_MAP_B,
                )
            for ext in ("pdf", "png"):
                plot_alpha_trajectory(
                    results_b,
                    out_path=os.path.join(out_dir, f"group_B_alpha_trajectory_{dataset}.{ext}"),
                    style_map=STYLE_MAP_B,
                )
            print_summary_table(
                results_b,
                title=f"Group B — eval_window Sensitivity  [{dataset.upper()}]",
                out_path=os.path.join(out_dir, f"group_B_{dataset}_summary.txt"),
            )
        else:
            print(f"[Plot] Group B 结果文件未找到：{results_dir}")

    print("\n[Plot] 全部完成。")


if __name__ == "__main__":
    main()