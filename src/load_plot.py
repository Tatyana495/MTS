"""Anonymous examples chosen using train activity only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(out, grid, y, j, t, pred, history, test):
    idx = np.argsort(-history[1])[:20]
    with plt.rc_context(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#ccd6de",
            "text.color": "#14344a",
        }
    ):
        fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
        mat = np.nanmean(y[idx, test:].reshape(len(idx), -1, 24, 4), axis=(1, 3))
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0)
        ax.set_xticks(range(24))
        ax.set_yticks(range(len(idx)), [f"T{i + 1:02}" for i in range(len(idx))])
        ax.set_xlabel("Час суток • Шанхай")
        ax.set_title(
            "Ноябрь   /   Среднее число одновременных сессий",
            loc="left",
            weight="bold",
            pad=18,
        )
        fig.colorbar(im, ax=ax, shrink=0.82, label="Сессии")
        fig.savefig(out / "heatmap.png", dpi=165)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
        pick = (j == idx[0]) & (t < test + 96 * 3)
        xx = t[pick]
        ax.plot(xx - test, y[idx[0], xx], label="Факт", color="#143855", lw=2)
        ax.plot(
            xx - test, pred[pick], label="Прогноз на 15 мин", color="#e37339", lw=1.6
        )
        ax.axhline(
            history[2][idx[0]],
            ls="--",
            color="#008477",
            label="95-й процентиль обучения",
        )
        ticks = np.arange(0, 288, 48)
        ax.set_xticks(ticks, [grid[test + i].strftime("%d.%m  %H:%M") for i in ticks])
        ax.set_ylabel("Одновременные сессии")
        ax.set_title(
            "Точка T01   /   Первые три дня ноября", loc="left", weight="bold", pad=25
        )
        ax.legend(
            ncol=3, loc="lower right", bbox_to_anchor=(1, 1), frameon=False, fontsize=9
        )
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(out / "forecast.png", dpi=165)
        plt.close(fig)
