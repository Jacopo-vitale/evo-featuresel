import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

SURFACE_BG = "#0d1117"
PANEL_BG = "#151b23"
GRID_COLOR = "#2a3441"
TEXT_COLOR = "#e6edf3"
MUTED_TEXT = "#8b949e"
CHAMPION_COLOR = "#f6c177"
MEAN_COLOR = "#58a6ff"
BAND_COLOR = "#58a6ff"
ACCENT_GREEN = "#7ee787"
ACCENT_PURPLE = "#d2a8ff"
ACCENT_CORAL = "#ffa198"
ACCENT_TEAL = "#56d4dd"

MODEL_PALETTE = [
    "#58a6ff",
    "#7ee787",
    "#d2a8ff",
    "#56d4dd",
    "#ffa657",
    "#ff7b72",
    "#e3b341",
]

SHORT_MODEL_NAMES = {
    "RandomForestClassifier": "RandomForest",
    "GradientBoostingClassifier": "GradBoost",
    "ExtraTreesClassifier": "ExtraTrees",
    "LogisticRegression": "LogReg",
    "KNeighborsClassifier": "KNN",
    "SVC": "SVC",
    "Failed/Timeout": "Failed",
}


def shorten_model_name(name: str) -> str:
    return SHORT_MODEL_NAMES.get(name, name.replace("Classifier", ""))


class MplCanvas(FigureCanvasQTAgg):
    """
    Scientific EA Telemetry Canvas with three coordinated panels:
    1. Top Wide: Convergence Trajectory (Champion, Population Mean, +/-1 SD Spread Band)
    2. Bottom Left: Live Pareto Front (Selected Features vs. MCC across current population)
    3. Bottom Right: Switchable Horizontal Bars (Model Survival | Top Features Consensus | Complexity)
    """

    def __init__(self, parent=None, width=9, height=7.5, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.fig.patch.set_facecolor(SURFACE_BG)
        gs = self.fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.26, left=0.07, right=0.97, top=0.93, bottom=0.09)

        self.ax_fitness = self.fig.add_subplot(gs[0, :])
        self.ax_pareto = self.fig.add_subplot(gs[1, 0])
        self.ax_right = self.fig.add_subplot(gs[1, 1])

        self.right_view_mode = "models"  # "models" | "features" | "complexity"
        self._last_stats = {}

        super().__init__(self.fig)
        self.render_convergence([], [], [], [], metric_label="Fitness (Objective)")
        self.render_population({})

    def _style_axis(self, axis, title: str, xlabel: str = "", ylabel: str = "", grid: bool = True):
        axis.set_facecolor(PANEL_BG)
        axis.set_title(title, fontsize=10, fontweight="bold", color=TEXT_COLOR, loc="left", pad=8)
        axis.set_xlabel(xlabel, color=MUTED_TEXT, fontsize=8.5)
        axis.set_ylabel(ylabel, color=MUTED_TEXT, fontsize=8.5)
        axis.tick_params(axis="both", colors=MUTED_TEXT, labelsize=8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color(GRID_COLOR)
        axis.spines["bottom"].set_color(GRID_COLOR)
        if grid:
            axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.45, color=GRID_COLOR)

    def _draw_empty_hint(self, axis, message: str):
        axis.text(
            0.5,
            0.5,
            message,
            transform=axis.transAxes,
            ha="center",
            va="center",
            color=MUTED_TEXT,
            fontsize=9,
            style="italic",
        )

    def set_right_view_mode(self, mode: str):
        self.right_view_mode = mode
        self.render_population(self._last_stats)

    def render_convergence(
        self,
        steps: list,
        best_series: list,
        avg_series: list,
        std_series: list | None = None,
        metric_label: str = "Fitness (Objective)",
        x_label: str = "Generation",
    ):
        self.ax_fitness.clear()
        self._style_axis(
            self.ax_fitness,
            f"Evolutionary Convergence — {metric_label}",
            xlabel=x_label,
            ylabel=metric_label,
            grid=True,
        )

        if not steps or not best_series:
            self._draw_empty_hint(
                self.ax_fitness,
                "Press 'Run Evolution' to stream live generation telemetry.\n"
                "Tracks Champion trajectory, population mean, and genetic spread (+/-1 SD).",
            )
            self.draw_idle()
            return

        x = np.asarray(steps, dtype=np.float64)
        best = np.asarray(best_series, dtype=np.float64)
        avg = np.asarray(avg_series, dtype=np.float64)

        if std_series and len(std_series) == len(avg_series):
            std = np.asarray(std_series, dtype=np.float64)
            lo = avg - std
            hi = np.minimum(best, avg + std)
            self.ax_fitness.fill_between(x, lo, hi, color=BAND_COLOR, alpha=0.14, label="Pop Spread (+/-1 SD)")

        self.ax_fitness.plot(
            x,
            best,
            "o-",
            color=CHAMPION_COLOR,
            linewidth=2.2,
            markersize=4.5,
            label=f"Champion ({best[-1]:.4f})",
            zorder=4,
        )
        self.ax_fitness.plot(
            x,
            avg,
            "--",
            color=MEAN_COLOR,
            linewidth=1.6,
            alpha=0.9,
            label=f"Pop Mean ({avg[-1]:.4f})",
            zorder=3,
        )

        # Highlight latest champion point
        self.ax_fitness.scatter([x[-1]], [best[-1]], s=55, color=CHAMPION_COLOR, edgecolors="#ffffff", linewidths=1.0, zorder=5)

        self.ax_fitness.xaxis.set_major_locator(MaxNLocator(integer=True))
        all_vals = np.concatenate([best, avg])
        vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
        pad = 0.08 * (vmax - vmin) if vmax > vmin else 0.05
        self.ax_fitness.set_ylim(vmin - pad, vmax + pad)

        leg = self.ax_fitness.legend(loc="lower right", fontsize=8, frameon=True)
        leg.get_frame().set_facecolor(SURFACE_BG)
        leg.get_frame().set_edgecolor(GRID_COLOR)
        for txt in leg.get_texts():
            txt.set_color(TEXT_COLOR)

        self.draw_idle()

    def render_population(self, stats: dict):
        self._last_stats = stats or {}
        self._render_pareto_panel(self._last_stats)
        self._render_right_panel(self._last_stats)
        self.draw_idle()

    def _render_pareto_panel(self, stats: dict):
        self.ax_pareto.clear()
        self._style_axis(
            self.ax_pareto,
            "Sparsity vs. Quality (Current Population)",
            xlabel="Selected Features",
            ylabel="Validation MCC",
            grid=True,
        )

        points = stats.get("pareto_points", [])
        if not points:
            self._draw_empty_hint(self.ax_pareto, "Population trade-off (Features vs. MCC)\nappears here during evolution.")
            return

        by_model = {}
        for n_sel, mcc_val, _fit_val, m_name in points:
            short = shorten_model_name(m_name)
            by_model.setdefault(short, ([], []))
            by_model[short][0].append(n_sel)
            by_model[short][1].append(mcc_val)

        for i, (m_short, (xs, ys)) in enumerate(sorted(by_model.items())):
            color = MODEL_PALETTE[i % len(MODEL_PALETTE)]
            self.ax_pareto.scatter(xs, ys, s=30, alpha=0.78, color=color, edgecolors="none", label=m_short, zorder=3)

        champ = stats.get("champion")
        if champ:
            cx = champ.get("n_selected", points[0][0])
            cy = stats.get("best_mcc", champ.get("mcc", points[0][1]))
            self.ax_pareto.scatter(
                [cx],
                [cy],
                marker="*",
                s=160,
                color=CHAMPION_COLOR,
                edgecolors="#ffffff",
                linewidths=0.9,
                label="Champion",
                zorder=6,
            )

        avg_feat = stats.get("avg_features")
        if avg_feat is not None:
            self.ax_pareto.axvline(avg_feat, color=MUTED_TEXT, linestyle=":", linewidth=1.1, alpha=0.8)

        self.ax_pareto.xaxis.set_major_locator(MaxNLocator(integer=True))
        leg = self.ax_pareto.legend(loc="lower right", fontsize=7.5, frameon=True, ncol=2)
        leg.get_frame().set_facecolor(SURFACE_BG)
        leg.get_frame().set_edgecolor(GRID_COLOR)
        for txt in leg.get_texts():
            txt.set_color(TEXT_COLOR)

    def _render_right_panel(self, stats: dict):
        self.ax_right.clear()
        mode = self.right_view_mode

        if mode == "features":
            self._style_axis(
                self.ax_right,
                "Top Selected Features Consensus (%)",
                xlabel="% of Population Selecting Feature",
                ylabel="",
                grid=True,
            )
            top_feats = stats.get("top_features", [])
            if not top_feats:
                self._draw_empty_hint(self.ax_right, "Feature selection consensus\nappears here during evolution.")
                return
            items = list(reversed(top_feats[:10]))
            labels = [str(it[0])[:18] for it in items]
            pcts = [float(it[1]) for it in items]
            y_pos = np.arange(len(labels))
            bars = self.ax_right.barh(y_pos, pcts, color=ACCENT_TEAL, alpha=0.85, height=0.62)
            self.ax_right.set_yticks(y_pos)
            self.ax_right.set_yticklabels(labels, fontsize=8, color=TEXT_COLOR)
            self.ax_right.set_xlim(0, 112)
            for bar, pct in zip(bars, pcts):
                self.ax_right.text(
                    bar.get_width() + 1.5,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{pct:.0f}%",
                    va="center",
                    fontsize=7.5,
                    color=TEXT_COLOR,
                )
            return

        if mode == "complexity":
            self._style_axis(
                self.ax_right,
                "Feature Subset Size Distribution",
                xlabel="Number of Selected Features",
                ylabel="Individuals",
                grid=True,
            )
            dist = stats.get("complexity_dist", [])
            if not dist:
                self._draw_empty_hint(self.ax_right, "Feature count histogram\nappears here during evolution.")
                return
            unique_span = max(1, max(dist) - min(dist) + 1)
            bins = min(20, max(5, unique_span))
            self.ax_right.hist(dist, bins=bins, color=ACCENT_PURPLE, edgecolor=SURFACE_BG, alpha=0.85)
            avg_c = float(np.mean(dist))
            self.ax_right.axvline(avg_c, color=MEAN_COLOR, linestyle="--", linewidth=1.4, label=f"Mean ({avg_c:.1f})")
            champ = stats.get("champion")
            if champ:
                self.ax_right.axvline(
                    champ.get("n_selected", 0),
                    color=CHAMPION_COLOR,
                    linestyle="-",
                    linewidth=1.6,
                    label=f"Champ ({champ.get('n_selected', 0)})",
                )
            leg = self.ax_right.legend(loc="upper right", fontsize=7.5, frameon=True)
            leg.get_frame().set_facecolor(SURFACE_BG)
            leg.get_frame().set_edgecolor(GRID_COLOR)
            for txt in leg.get_texts():
                txt.set_color(TEXT_COLOR)
            return

        # Default: "models" — Clean Horizontal Bar Chart of Competing Classifiers
        self._style_axis(
            self.ax_right,
            "Competing Classifiers in Population",
            xlabel="Individuals in Generation",
            ylabel="",
            grid=True,
        )
        model_counts = stats.get("model_counts", {})
        if not model_counts:
            self._draw_empty_hint(self.ax_right, "Classifier survival distribution\nappears here during evolution.")
            return

        champ_model = stats.get("champion", {}).get("model")
        sorted_items = sorted(model_counts.items(), key=lambda kv: kv[1])
        total_pop = max(1, sum(v for _, v in sorted_items))
        labels = [
            f"* {shorten_model_name(k)}" if k == champ_model else shorten_model_name(k)
            for k, _ in sorted_items
        ]
        counts = [int(v) for _, v in sorted_items]
        colors = [
            CHAMPION_COLOR if k == champ_model else MODEL_PALETTE[i % len(MODEL_PALETTE)]
            for i, (k, _) in enumerate(sorted_items)
        ]

        y_pos = np.arange(len(labels))
        bars = self.ax_right.barh(y_pos, counts, color=colors, alpha=0.88, height=0.58)
        self.ax_right.set_yticks(y_pos)
        self.ax_right.set_yticklabels(labels, fontsize=8.5, color=TEXT_COLOR)
        max_c = max(counts) if counts else 1
        self.ax_right.set_xlim(0, max_c * 1.28 + 0.5)
        self.ax_right.xaxis.set_major_locator(MaxNLocator(integer=True))

        for bar, cnt in zip(bars, counts):
            pct = 100.0 * cnt / total_pop
            self.ax_right.text(
                bar.get_width() + max_c * 0.03 + 0.1,
                bar.get_y() + bar.get_height() / 2.0,
                f"{cnt} ({pct:.0f}%)",
                va="center",
                fontsize=8,
                color=TEXT_COLOR,
            )

    # --- Backward-compatibility wrappers ---

    def plot_multi_data(self, generations, fitness_data, metric_data, metric_name="MCC"):
        best_f, avg_f = fitness_data
        best_m, avg_m = metric_data
        if metric_name == "Fitness" or not best_m:
            self.render_convergence(generations, list(best_f), list(avg_f), None, "Fitness (Objective)")
        else:
            self.render_convergence(generations, list(best_m), list(avg_m), None, metric_name)

    def plot_stats(self, stats):
        self.render_population(stats)
