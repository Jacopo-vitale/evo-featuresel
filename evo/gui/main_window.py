import json
import logging
import os
import subprocess
import sys
import tempfile

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QAction, QGuiApplication, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from evo.gui.fitness_config_dialog import DEFAULT_FITNESS_CODE, FitnessConfigDialog
from evo.gui.individual_config_dialog import IndividualConfigDialog
from evo.gui.logger import QtLoggingHandler
from evo.gui.widgets import MplCanvas, shorten_model_name
from evo.gui.worker import EvolutionWorker
from evo.utils import create_demo_csv, get_default_individual_config


def _resolve_icon_path() -> str:
    pkg_icon = os.path.join(os.path.dirname(__file__), "assets", "dna.png")
    if os.path.exists(pkg_icon):
        return pkg_icon
    return os.path.join("assets", "dna.png")


class KpiCard(QFrame):
    """Compact live metric card for at-a-glance EA monitoring."""

    def __init__(self, title: str, accent_color: str = "#58a6ff", parent=None):
        super().__init__(parent)
        self.setObjectName("KpiCard")
        self.accent_color = accent_color
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(2)

        self.title_lbl = QLabel(title.upper())
        self.title_lbl.setStyleSheet("color: #8b949e; font-size: 8pt; font-weight: 700; letter-spacing: 0.6px;")

        self.value_lbl = QLabel("—")
        self.value_lbl.setStyleSheet(f"color: {accent_color}; font-size: 15pt; font-weight: 800;")

        self.sub_lbl = QLabel("Waiting for run")
        self.sub_lbl.setStyleSheet("color: #8b949e; font-size: 8pt;")
        self.sub_lbl.setWordWrap(False)

        layout.addWidget(self.title_lbl)
        layout.addWidget(self.value_lbl)
        layout.addWidget(self.sub_lbl)

    def apply_style(self, scale: float, theme_name: str):
        muted = "#475569" if theme_name == "light" else "#8b949e"
        t_pt = max(7, int(round(8.0 * scale)))
        v_pt = max(12, int(round(15.0 * scale)))
        self.title_lbl.setStyleSheet(f"color: {muted}; font-size: {t_pt}pt; font-weight: 700; letter-spacing: 0.6px;")
        self.value_lbl.setStyleSheet(f"color: {self.accent_color}; font-size: {v_pt}pt; font-weight: 800;")
        self.sub_lbl.setStyleSheet(f"color: {muted}; font-size: {t_pt}pt;")

    def update_card(self, value_text: str, sub_text: str = ""):
        self.value_lbl.setText(value_text)
        self.sub_lbl.setText(sub_text)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("evo-featuresel — Evolutionary Feature & Model Selection")
        self.resize(1380, 900)

        icon_path = _resolve_icon_path()
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.individual_config = get_default_individual_config()
        self.fitness_code = DEFAULT_FITNESS_CODE
        self.allow_unsafe_code = False
        self.ui_scale = 1.0
        self.theme_name = "dark"
        self._demo_dir: tempfile.TemporaryDirectory | None = None
        self._last_output_folder: str | None = None
        self._latest_selected_features: list[str] = []
        self._initial_best_fitness: float | None = None
        self._x_axis_label = "Generation"

        self.history_gen: list[int] = []
        self.history_best_f: list[float] = []
        self.history_avg_f: list[float] = []
        self.history_std_f: list[float] = []

        self.history_metrics = {
            "Fitness": {"best": [], "avg": [], "std": []},
            "MCC": {"best": [], "avg": [], "std": []},
            "Accuracy": {"best": [], "avg": [], "std": []},
            "F1": {"best": [], "avg": [], "std": []},
            "Precision": {"best": [], "avg": [], "std": []},
            "Recall": {"best": [], "avg": [], "std": []},
        }
        self._inner_fold_id: int = 0
        self._inner_gen: list[int] = []
        self._inner_metrics = {
            k: {"best": [], "avg": [], "std": []} for k in self.history_metrics
        }

        self._init_ui()
        self._setup_logging()
        self._apply_theme()
        self._refresh_config_badges()
        self._refresh_dataset_status()
        self._update_cv_mode_hint()
        self._update_plot()
        self._last_saved_params = self._get_params()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        root_layout = QHBoxLayout(main_widget)
        root_layout.setSpacing(8)
        root_layout.setContentsMargins(10, 8, 10, 8)

        self.main_splitter = QSplitter(Qt.Horizontal)

        # ================= LEFT SIDEBAR (Configuration + Pinned Run Dock) =================
        sidebar_panel = QFrame()
        sidebar_panel.setObjectName("SidebarPanel")
        sidebar_panel.setMinimumWidth(335)
        sidebar_outer = QVBoxLayout(sidebar_panel)
        sidebar_outer.setContentsMargins(0, 0, 0, 0)
        sidebar_outer.setSpacing(8)

        # Quick Config Load/Save Top Strip
        cfg_strip = QHBoxLayout()
        cfg_strip.setSpacing(6)
        self.quick_load_btn = QPushButton("Load .evoconf")
        self.quick_load_btn.setToolTip("Load a saved experiment configuration file")
        self.quick_load_btn.clicked.connect(self._on_load_config)
        self.quick_save_btn = QPushButton("Save .evoconf")
        self.quick_save_btn.setToolTip("Save current parameters, model space, and fitness formula to .evoconf")
        self.quick_save_btn.clicked.connect(self._on_save_config)
        cfg_strip.addWidget(self.quick_load_btn)
        cfg_strip.addWidget(self.quick_save_btn)
        sidebar_outer.addLayout(cfg_strip)

        # Scrollable settings area
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QScrollArea.NoFrame)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        scroll_body = QWidget()
        sidebar = QVBoxLayout(scroll_body)
        sidebar.setSpacing(10)
        sidebar.setContentsMargins(0, 0, 6, 4)

        # --- 1. Dataset Splits (Tabbed to eliminate 6-textbox wall) ---
        dataset_group = QGroupBox("1. Dataset Splits")
        dataset_vbox = QVBoxLayout()
        dataset_vbox.setSpacing(6)

        self.train_path = QLineEdit("")
        self.train_path.setPlaceholderText("Select Train Features CSV...")
        self.train_labels_path = QLineEdit("")
        self.train_labels_path.setPlaceholderText("Optional (last column used if empty)")
        self.val_path = QLineEdit("")
        self.val_path.setPlaceholderText("Optional Validation CSV...")
        self.val_labels_path = QLineEdit("")
        self.val_labels_path.setPlaceholderText("Optional Validation Labels CSV")
        self.test_path = QLineEdit("")
        self.test_path.setPlaceholderText("Optional Held-Out Test CSV...")
        self.test_labels_path = QLineEdit("")
        self.test_labels_path.setPlaceholderText("Optional Test Labels CSV")

        for le in (
            self.train_path,
            self.train_labels_path,
            self.val_path,
            self.val_labels_path,
            self.test_path,
            self.test_labels_path,
        ):
            le.textChanged.connect(self._refresh_dataset_status)

        self.data_tabs = QTabWidget()
        self.data_tabs.addTab(
            self._build_split_tab(
                self.train_path,
                self.train_labels_path,
                "Required. Leave Labels empty if target is the last CSV column.",
            ),
            "Train *",
        )
        self.data_tabs.addTab(
            self._build_split_tab(
                self.val_path,
                self.val_labels_path,
                "Optional. If empty, engine runs leak-free 3-fold Inner CV on Train.",
            ),
            "Validation",
        )
        self.data_tabs.addTab(
            self._build_split_tab(
                self.test_path,
                self.test_labels_path,
                "Optional held-out test set. Evaluated strictly once after evolution ends.",
            ),
            "Held-Out Test",
        )
        dataset_vbox.addWidget(self.data_tabs)

        demo_row = QHBoxLayout()
        self.dataset_status_lbl = QLabel("")
        self.dataset_status_lbl.setWordWrap(True)
        self.dataset_status_lbl.setStyleSheet("font-size: 8.5pt; color: #7ee787; padding-top: 2px;")
        self.load_demo_btn = QPushButton("Load Demo CSV")
        self.load_demo_btn.setToolTip("Generate a built-in synthetic 20-feature dataset to try evo-featuresel immediately")
        self.load_demo_btn.clicked.connect(self._on_load_demo_dataset)
        demo_row.addWidget(self.dataset_status_lbl, 1)
        demo_row.addWidget(self.load_demo_btn)
        dataset_vbox.addLayout(demo_row)
        dataset_group.setLayout(dataset_vbox)
        sidebar.addWidget(dataset_group)

        # --- 2. Search Space & Objective (Surfaces hidden menu dialogs directly!) ---
        space_group = QGroupBox("2. Search Space & Objective")
        space_vbox = QVBoxLayout()
        space_vbox.setSpacing(7)

        self.models_btn = QPushButton("Configure Models & Hyperparameters")
        self.models_btn.setObjectName("AccentConfigBtn")
        self.models_btn.setToolTip("Enable/disable classifiers and customize bit-encoded hyperparameter ranges")
        self.models_btn.clicked.connect(self._on_config_individual)
        space_vbox.addWidget(self.models_btn)

        self.fitness_btn = QPushButton("Configure Fitness Objective")
        self.fitness_btn.setObjectName("AccentConfigBtn")
        self.fitness_btn.setToolTip("Choose a preset or write a personalized AST-verified fitness formula")
        self.fitness_btn.clicked.connect(self._on_config_fitness)
        space_vbox.addWidget(self.fitness_btn)

        obj_form = QFormLayout()
        obj_form.setSpacing(6)
        self.penalty = QDoubleSpinBox()
        self.penalty.setRange(0.0, 1.0)
        self.penalty.setSingleStep(0.01)
        self.penalty.setDecimals(3)
        self.penalty.setValue(0.01)
        self.penalty.setToolTip("Feature count penalty weight: higher values force sparser feature subsets")
        obj_form.addRow("Sparsity Penalty:", self.penalty)
        space_vbox.addLayout(obj_form)

        preproc_lbl = QLabel("Preprocessing (fit on Train -> applied to Val/Test):")
        preproc_lbl.setStyleSheet("color: #8b949e; font-size: 8.5pt; font-weight: 600; padding-top: 2px;")
        space_vbox.addWidget(preproc_lbl)

        self.impute_check = QCheckBox("Impute Missing Values (SimpleImputer)")
        self.impute_check.setChecked(True)
        self.impute_check.setToolTip("Fits mean imputation strictly on Train split, then transforms Val and Test")
        space_vbox.addWidget(self.impute_check)

        scale_row = QHBoxLayout()
        self.std_scale_check = QCheckBox("Standard Scale")
        self.std_scale_check.setChecked(True)
        self.std_scale_check.setToolTip("Fits zero-mean unit-variance StandardScaler on Train, then applies to Val/Test (untick both for raw unscaled)")
        self.minmax_scale_check = QCheckBox("MinMax Scale")
        self.minmax_scale_check.setChecked(False)
        self.minmax_scale_check.setToolTip("Fits [0, 1] MinMaxScaler on Train, then applies to Val/Test (untick both for raw unscaled)")

        # Keep hidden scaler_type combo synced for backward compatibility
        self.scaler_type = QComboBox()
        self.scaler_type.addItems(["None", "Standard", "MinMax"])
        self.scaler_type.setCurrentText("Standard")
        self.scaler_type.setVisible(False)

        def _on_std_toggled(checked: bool):
            if checked and self.minmax_scale_check.isChecked():
                self.minmax_scale_check.blockSignals(True)
                self.minmax_scale_check.setChecked(False)
                self.minmax_scale_check.blockSignals(False)
            self.scaler_type.setCurrentText("Standard" if checked else ("MinMax" if self.minmax_scale_check.isChecked() else "None"))

        def _on_mm_toggled(checked: bool):
            if checked and self.std_scale_check.isChecked():
                self.std_scale_check.blockSignals(True)
                self.std_scale_check.setChecked(False)
                self.std_scale_check.blockSignals(False)
            self.scaler_type.setCurrentText("MinMax" if checked else ("Standard" if self.std_scale_check.isChecked() else "None"))

        self.std_scale_check.toggled.connect(_on_std_toggled)
        self.minmax_scale_check.toggled.connect(_on_mm_toggled)
        scale_row.addWidget(self.std_scale_check)
        scale_row.addWidget(self.minmax_scale_check)
        space_vbox.addLayout(scale_row)

        proj_row = QHBoxLayout()
        self.pca_check = QCheckBox("PCA (95% var)")
        self.pca_check.setToolTip("Projects features via PCA inside training splits (selects PCs instead of raw columns)")
        self.lda_check = QCheckBox("Supervised LDA")
        self.lda_check.setToolTip("Projects features via LDA inside training splits")
        self.pca_check.toggled.connect(lambda c: self.lda_check.setChecked(False) if c else None)
        self.lda_check.toggled.connect(lambda c: self.pca_check.setChecked(False) if c else None)
        proj_row.addWidget(self.pca_check)
        proj_row.addWidget(self.lda_check)
        space_vbox.addLayout(proj_row)

        space_group.setLayout(space_vbox)
        sidebar.addWidget(space_group)

        # --- 3. Genetic Algorithm & Validation ---
        ga_group = QGroupBox("3. Evolution & Validation")
        ga_vbox = QVBoxLayout()
        ga_vbox.setSpacing(6)
        ga_grid = QGridLayout()
        ga_grid.setHorizontalSpacing(8)
        ga_grid.setVerticalSpacing(6)

        self.pop_size = QSpinBox()
        self.pop_size.setRange(2, 5000)
        self.pop_size.setValue(50)
        self.pop_size.setToolTip("Number of candidate genomes per generation")

        self.generations = QSpinBox()
        self.generations.setRange(1, 5000)
        self.generations.setValue(10)
        self.generations.setToolTip("Number of evolutionary generations")

        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.01, 2.5)
        self.alpha.setSingleStep(0.05)
        self.alpha.setValue(0.5)
        self.alpha.setToolTip("Controls initial bit-flip mutation probability p_0 decaying to 1/L")

        self.patience = QSpinBox()
        self.patience.setRange(1, 3600)
        self.patience.setValue(120)
        self.patience.setSuffix(" s")
        self.patience.setToolTip("Hard OS timeout per individual model fit")

        self.cv_folds = QSpinBox()
        self.cv_folds.setRange(1, 20)
        self.cv_folds.setValue(1)
        self.cv_folds.setToolTip("1 = Single run; >=2 = Leak-free Nested Stratified K-Fold Cross-Validation")
        self.cv_folds.valueChanged.connect(self._update_cv_mode_hint)

        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(42)
        self.seed.setToolTip("Master seed for deterministic SeedSequence reproducibility")

        self.workers = QSpinBox()
        self.workers.setRange(0, 128)
        self.workers.setValue(0)
        self.workers.setSpecialValueText("Auto")
        self.workers.setToolTip("Parallel worker processes (0 = Auto CPU detection)")

        self.robustness_runs = QSpinBox()
        self.robustness_runs.setRange(1, 50)
        self.robustness_runs.setValue(1)
        self.robustness_runs.setToolTip("Number of repeated multi-seed runs for feature stability reporting")

        self.early_stop_folds_check = QCheckBox("Fast Inner-Fold Pruning (Cutoff Racing)")
        self.early_stop_folds_check.setChecked(True)
        self.early_stop_folds_check.setToolTip(
            "Aborts remaining inner CV folds when Fold-0 score mathematically cannot beat current elite cutoff"
        )

        ga_grid.addWidget(QLabel("Population:"), 0, 0)
        ga_grid.addWidget(self.pop_size, 0, 1)
        ga_grid.addWidget(QLabel("Generations:"), 0, 2)
        ga_grid.addWidget(self.generations, 0, 3)

        ga_grid.addWidget(QLabel("Mut Alpha:"), 1, 0)
        ga_grid.addWidget(self.alpha, 1, 1)
        ga_grid.addWidget(QLabel("Timeout:"), 1, 2)
        ga_grid.addWidget(self.patience, 1, 3)

        ga_grid.addWidget(QLabel("Outer CV:"), 2, 0)
        ga_grid.addWidget(self.cv_folds, 2, 1)
        ga_grid.addWidget(QLabel("Seed:"), 2, 2)
        ga_grid.addWidget(self.seed, 2, 3)

        ga_grid.addWidget(QLabel("Workers:"), 3, 0)
        ga_grid.addWidget(self.workers, 3, 1)
        ga_grid.addWidget(QLabel("Multi-Seed:"), 3, 2)
        ga_grid.addWidget(self.robustness_runs, 3, 3)
        ga_vbox.addLayout(ga_grid)
        ga_vbox.addWidget(self.early_stop_folds_check)

        self.cv_hint_lbl = QLabel("")
        self.cv_hint_lbl.setWordWrap(True)
        self.cv_hint_lbl.setStyleSheet("color: #8b949e; font-size: 8.5pt;")
        ga_vbox.addWidget(self.cv_hint_lbl)
        ga_group.setLayout(ga_vbox)
        sidebar.addWidget(ga_group)

        # --- 4. Experiment Output ---
        out_group = QGroupBox("4. Artifacts & Output")
        out_form = QFormLayout()
        out_form.setSpacing(5)
        self.description = QLineEdit("Evo Experiment")
        self.exp_folder = QLineEdit("experiment")
        self.proj_prefix = QLineEdit("gui_run_")
        self.use_timestamp = QCheckBox("Append timestamp to run folder")
        self.use_timestamp.setChecked(True)

        out_form.addRow("Notes:", self.description)
        out_form.addRow("Output Dir:", self.exp_folder)
        out_form.addRow("Run Prefix:", self.proj_prefix)
        out_form.addRow(self.use_timestamp)
        out_group.setLayout(out_form)
        sidebar.addWidget(out_group)
        sidebar.addStretch()

        sidebar_scroll.setWidget(scroll_body)
        sidebar_outer.addWidget(sidebar_scroll, 1)

        # Pinned Primary Action Bar
        dock = QFrame()
        dock.setObjectName("ActionDock")
        dock_layout = QHBoxLayout(dock)
        dock_layout.setContentsMargins(6, 6, 6, 6)
        dock_layout.setSpacing(6)

        self.start_btn = QPushButton("▶  Run Evolution")
        self.start_btn.setObjectName("StartBtn")
        self.start_btn.setFixedHeight(40)
        self.start_btn.clicked.connect(self._on_start)

        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.setFixedHeight(40)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setFixedHeight(40)
        self.reset_btn.setToolTip("Restore default parameters and clear telemetry charts")
        self.reset_btn.clicked.connect(self._on_reset)

        dock_layout.addWidget(self.start_btn, 3)
        dock_layout.addWidget(self.stop_btn, 2)
        dock_layout.addWidget(self.reset_btn, 1)
        sidebar_outer.addWidget(dock, 0)

        self.main_splitter.addWidget(sidebar_panel)

        # ================= RIGHT MAIN MONITORING WORKSPACE =================
        workspace_widget = QWidget()
        workspace = QVBoxLayout(workspace_widget)
        workspace.setContentsMargins(6, 0, 0, 0)
        workspace.setSpacing(10)

        # --- Row 1: Run Status & Progress Header ---
        header_bar = QFrame()
        header_bar.setObjectName("StatusHeader")
        header_layout = QHBoxLayout(header_bar)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(12)

        self.state_badge = QLabel("IDLE")
        self.state_badge.setAlignment(Qt.AlignCenter)
        self.state_badge.setFixedWidth(96)
        self._set_badge_state("IDLE")

        self.step_title_lbl = QLabel("Ready — configure dataset and press Run Evolution")
        self.step_title_lbl.setStyleSheet("font-weight: 700; color: #e6edf3; font-size: 10pt;")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(16)
        self.progress_bar.setFixedWidth(210)

        self.gen_time_lbl = QLabel("Step: —")
        self.eta_lbl = QLabel("ETA: —")
        for t_lbl in (self.gen_time_lbl, self.eta_lbl):
            t_lbl.setStyleSheet("color: #8b949e; font-size: 9pt; font-weight: 600;")

        self.open_folder_btn = QPushButton("Open Output Folder")
        self.open_folder_btn.setEnabled(False)
        self.open_folder_btn.clicked.connect(self._on_open_output_folder)

        header_layout.addWidget(self.state_badge)
        header_layout.addWidget(self.step_title_lbl, 1)
        header_layout.addWidget(self.progress_bar)
        header_layout.addWidget(self.gen_time_lbl)
        header_layout.addWidget(self.eta_lbl)
        header_layout.addWidget(self.open_folder_btn)
        workspace.addWidget(header_bar)

        # --- Row 2: Five Live Telemetry KPI Cards ---
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_fitness = KpiCard("Champion Fitness", "#f6c177")
        self.kpi_mcc = KpiCard("Validation MCC", "#7ee787")
        self.kpi_features = KpiCard("Feature Subset", "#56d4dd")
        self.kpi_model = KpiCard("Leading Model", "#58a6ff")
        self.kpi_dynamics = KpiCard("GA Diversity & Mut", "#d2a8ff")
        for card in (self.kpi_fitness, self.kpi_mcc, self.kpi_features, self.kpi_model, self.kpi_dynamics):
            kpi_row.addWidget(card, 1)
        workspace.addLayout(kpi_row)

        # --- Row 3 + Row 4 inside resizable vertical QSplitter ---
        v_splitter = QSplitter(Qt.Vertical)

        # Top Pane of Splitter: Chart Controls Toolbar + 3-Panel MplCanvas
        chart_container = QWidget()
        chart_vbox = QVBoxLayout(chart_container)
        chart_vbox.setContentsMargins(0, 0, 0, 0)
        chart_vbox.setSpacing(6)

        chart_toolbar = QHBoxLayout()
        chart_toolbar.setContentsMargins(2, 0, 2, 0)
        chart_toolbar.addWidget(QLabel("Convergence Metric:"))
        self.metric_selector = QComboBox()
        self.metric_selector.addItems(["Fitness", "MCC", "Accuracy", "F1", "Precision", "Recall"])
        self.metric_selector.currentIndexChanged.connect(self._update_plot)
        chart_toolbar.addWidget(self.metric_selector)

        chart_toolbar.addSpacing(18)
        chart_toolbar.addWidget(QLabel("Bottom-Right Panel:"))
        self.right_chart_selector = QComboBox()
        self.right_chart_selector.addItems(
            [
                "Competing Classifiers",
                "Top Features Consensus (%)",
                "Subset Size Histogram",
            ]
        )
        self.right_chart_selector.currentIndexChanged.connect(self._on_right_chart_mode_changed)
        chart_toolbar.addWidget(self.right_chart_selector)
        chart_toolbar.addStretch()

        self.avg_feat_lbl = QLabel("Pop Avg Features: —")
        self.avg_feat_lbl.setStyleSheet("color: #8b949e; font-size: 8.5pt;")
        chart_toolbar.addWidget(self.avg_feat_lbl)
        chart_toolbar.addSpacing(8)
        self.export_plot_btn = QPushButton("Export Plots...")
        self.export_plot_btn.setToolTip("Save publication-ready 300 DPI PNG or vector PDF/SVG figure")
        self.export_plot_btn.clicked.connect(self._on_export_plots)
        chart_toolbar.addWidget(self.export_plot_btn)
        chart_vbox.addLayout(chart_toolbar)

        self.canvas = MplCanvas(self, width=9, height=7.2)
        chart_vbox.addWidget(self.canvas, 1)
        v_splitter.addWidget(chart_container)

        # Bottom Pane of Splitter: Champion Genome Inspector + Console Log Tabs
        self.bottom_tabs = QTabWidget()

        # Tab 1: Champion Genome & Selected Features
        champ_tab = QWidget()
        champ_layout = QVBoxLayout(champ_tab)
        champ_layout.setContentsMargins(8, 6, 8, 6)
        champ_layout.setSpacing(6)

        champ_top_row = QHBoxLayout()
        self.champ_headline_lbl = QLabel("No champion evaluated yet — start a run to inspect winning genes and hyperparameters.")
        self.champ_headline_lbl.setStyleSheet("color: #e6edf3; font-weight: 600;")
        self.copy_features_btn = QPushButton("Copy Selected Features")
        self.copy_features_btn.setEnabled(False)
        self.copy_features_btn.clicked.connect(self._on_copy_selected_features)
        self.export_features_btn = QPushButton("Export Features...")
        self.export_features_btn.setEnabled(False)
        self.export_features_btn.clicked.connect(self._on_export_selected_features)
        champ_top_row.addWidget(self.champ_headline_lbl, 1)
        champ_top_row.addWidget(self.copy_features_btn)
        champ_top_row.addWidget(self.export_features_btn)
        champ_layout.addLayout(champ_top_row)

        self.champion_inspector = QPlainTextEdit()
        self.champion_inspector.setReadOnly(True)
        self.champion_inspector.setPlaceholderText(
            "Live decoded phenotype (model parameters, confusion matrix, and selected feature names) appears here."
        )
        champ_layout.addWidget(self.champion_inspector, 1)
        self.bottom_tabs.addTab(champ_tab, "Champion Genome & Features")

        # Tab 2: Live Engine Console Log
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        log_layout.setContentsMargins(8, 6, 8, 6)
        log_layout.setSpacing(4)
        log_header = QHBoxLayout()
        log_header.addWidget(QLabel("Subprocess CLI Stream (evo.cli --jsonl):"))
        log_header.addStretch()
        clear_log_btn = QPushButton("Clear Log")
        clear_log_btn.clicked.connect(lambda: self.console.clear())
        log_header.addWidget(clear_log_btn)
        log_layout.addLayout(log_header)

        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(3000)
        log_layout.addWidget(self.console, 1)
        self.bottom_tabs.addTab(log_tab, "Engine Console Log")

        v_splitter.addWidget(self.bottom_tabs)
        v_splitter.setStretchFactor(0, 4)
        v_splitter.setStretchFactor(1, 1)
        v_splitter.setSizes([560, 175])

        workspace.addWidget(v_splitter, 1)
        self.main_splitter.addWidget(workspace_widget)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([375, 1005])
        root_layout.addWidget(self.main_splitter, 1)

        self._create_menu_bar()
        self._bind_shortcuts()

    def _build_split_tab(self, feat_edit: QLineEdit, lbl_edit: QLineEdit, hint: str) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(5)
        form = QFormLayout()
        form.setSpacing(5)

        for label_txt, edit in (("Features:", feat_edit), ("Labels:", lbl_edit)):
            row = QHBoxLayout()
            row.setSpacing(4)
            row.addWidget(edit)
            btn = QPushButton("...")
            btn.setFixedWidth(28)
            btn.setAccessibleName(f"Browse {label_txt.rstrip(':')}")
            btn.setToolTip(f"Browse for {label_txt.rstrip(':')} CSV file")
            btn.clicked.connect(lambda checked=False, le=edit: self._on_browse_general(le))
            row.addWidget(btn)
            form.addRow(label_txt, row)

        vbox.addLayout(form)
        hint_lbl = QLabel(hint)
        hint_lbl.setWordWrap(True)
        hint_lbl.setStyleSheet("color: #8b949e; font-size: 8pt;")
        vbox.addWidget(hint_lbl)
        return tab

    def _create_menu_bar(self):
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("File")
        load_action = QAction("Load Config (.evoconf)...", self)
        load_action.triggered.connect(self._on_load_config)
        file_menu.addAction(load_action)
        save_action = QAction("Save Config (.evoconf)...", self)
        save_action.triggered.connect(self._on_save_config)
        file_menu.addAction(save_action)
        file_menu.addSeparator()
        reset_action = QAction("Reset Dashboard", self)
        reset_action.triggered.connect(self._on_reset)
        file_menu.addAction(reset_action)
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        edit_menu = menu_bar.addMenu("Configure")
        ind_config_action = QAction("Models & Hyperparameters...", self)
        ind_config_action.triggered.connect(self._on_config_individual)
        edit_menu.addAction(ind_config_action)
        fit_config_action = QAction("Fitness Objective Formula...", self)
        fit_config_action.triggered.connect(self._on_config_fitness)
        edit_menu.addAction(fit_config_action)

        view_menu = menu_bar.addMenu("View")
        toggle_theme_act = QAction("Toggle Light / Dark Theme (Ctrl+T)", self)
        toggle_theme_act.setShortcut(QKeySequence("Ctrl+T"))
        toggle_theme_act.triggered.connect(self._on_toggle_theme)
        view_menu.addAction(toggle_theme_act)
        export_plot_act = QAction("Export Telemetry Plots (PDF/SVG/PNG)...", self)
        export_plot_act.triggered.connect(self._on_export_plots)
        view_menu.addAction(export_plot_act)
        view_menu.addSeparator()
        scale_menu = view_menu.addMenu("Text & UI Scale")
        for label, val in [("Compact (85%)", 0.85), ("Normal (100%)", 1.0), ("Large (115%)", 1.15), ("Extra Large (130%)", 1.30)]:
            act = QAction(label, self)
            act.triggered.connect(lambda checked=False, s=val: self._on_change_ui_scale(s))
            scale_menu.addAction(act)

        help_menu = menu_bar.addMenu("Help")
        about_action = QAction("About evo-featuresel...", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._on_load_config)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._on_save_config)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=lambda: self._on_start() if self.start_btn.isEnabled() else None)
        QShortcut(QKeySequence("F5"), self, activated=lambda: self._on_start() if self.start_btn.isEnabled() else None)
        QShortcut(QKeySequence("Escape"), self, activated=lambda: self._on_stop() if self.stop_btn.isEnabled() else None)

    # ------------------------------------------------------------------
    # Theme & Live Visual Helpers
    # ------------------------------------------------------------------

    def _set_badge_state(self, state: str):
        palette = {
            "IDLE": ("#21262d", "#8b949e"),
            "EVOLVING": ("#1f3d2b", "#7ee787"),
            "NESTED CV": ("#1c344d", "#58a6ff"),
            "COMPLETED": ("#2a3f24", "#a5d6ff"),
            "STOPPED": ("#3d2e1e", "#f6c177"),
            "ERROR": ("#491f24", "#ffa198"),
        }
        bg, fg = palette.get(state, ("#21262d", "#e6edf3"))
        self.state_badge.setText(state)
        self.state_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
            "border-radius: 10px; padding: 3px 8px; font-size: 8.5pt; font-weight: 800;"
        )

    def _apply_theme(self):
        base_font = max(8, int(round(9.5 * self.ui_scale)))
        group_font = max(9, int(round(10.0 * self.ui_scale)))
        is_light = self.theme_name == "light"
        bg = "#f8fafc" if is_light else "#0b0f19"
        panel = "#ffffff" if is_light else "#131926"
        border = "#cbd5e1" if is_light else "#273247"
        text = "#0f172a" if is_light else "#e6edf3"
        muted = "#475569" if is_light else "#8b949e"
        accent = "#0284c7" if is_light else "#38bdf8"
        btn_bg = "#e2e8f0" if is_light else "#1e2636"
        btn_hover = "#cbd5e1" if is_light else "#2a354b"
        cfg_bg = "#e0f2fe" if is_light else "#172538"
        cfg_fg = "#0369a1" if is_light else "#7dd3fc"

        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: {bg};
                color: {text};
                font-size: {base_font}pt;
            }}
            QFrame#StatusHeader, QFrame#KpiCard, QFrame#ActionDock {{
                background-color: {panel};
                border: 1px solid {border};
                border-radius: 8px;
            }}
            QGroupBox {{
                background-color: {panel};
                border: 1px solid {border};
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: 700;
                color: {text};
                font-size: {group_font}pt;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: {accent};
            }}
            QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 5px;
                padding: 4px 6px;
                color: {text};
            }}
            QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
                border: 2px solid {accent};
            }}
            QPushButton {{
                background-color: {btn_bg};
                border: 1px solid {border};
                border-radius: 6px;
                color: {text};
                padding: 5px 10px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: {btn_hover};
                border-color: {accent};
            }}
            QPushButton:focus, QCheckBox:focus {{
                border: 2px solid {accent};
                outline: none;
            }}
            QPushButton:disabled {{
                background-color: {panel};
                color: {muted};
                border-color: {border};
            }}
            QPushButton#AccentConfigBtn {{
                background-color: {cfg_bg};
                border: 1px solid {accent};
                color: {cfg_fg};
                text-align: left;
                padding: 7px 10px;
            }}
            QPushButton#AccentConfigBtn:hover {{
                background-color: {btn_hover};
            }}
            QPushButton#StartBtn {{
                background-color: #16a34a;
                border: 1px solid #22c55e;
                color: #ffffff;
                font-weight: 800;
            }}
            QPushButton#StartBtn:hover {{
                background-color: #15803d;
            }}
            QPushButton#StartBtn:disabled {{
                background-color: #1a2e22;
                border-color: #23382b;
                color: #7d8f83;
            }}
            QPushButton#StopBtn {{
                background-color: #b91c1c;
                border: 1px solid #ef4444;
                color: #ffffff;
                font-weight: 800;
            }}
            QPushButton#StopBtn:hover {{
                background-color: #991b1b;
            }}
            QPushButton#StopBtn:disabled {{
                background-color: {panel};
                border-color: {border};
                color: {muted};
            }}
            QTabWidget::pane {{
                border: 1px solid {border};
                border-radius: 6px;
                background-color: {panel};
            }}
            QTabBar::tab {{
                background-color: {bg};
                color: {muted};
                border: 1px solid {border};
                border-bottom: none;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                padding: 5px 10px;
                margin-right: 2px;
                font-weight: 600;
            }}
            QTabBar::tab:selected {{
                background-color: {panel};
                color: {text};
                border-top: 2px solid {accent};
            }}
            QTabBar::tab:focus {{
                border: 2px solid {accent};
            }}
            QProgressBar {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 6px;
                text-align: center;
                color: {text};
                font-size: 8pt;
                font-weight: 700;
            }}
            QProgressBar::chunk {{
                background-color: #16a34a;
                border-radius: 5px;
            }}
            QScrollBar:vertical {{
                border: none;
                background: {bg};
                width: 9px;
            }}
            QScrollBar::handle:vertical {{
                background: {border};
                min-height: 24px;
                border-radius: 4px;
            }}
        """)
        self.step_title_lbl.setStyleSheet(f"font-weight: 700; color: {text}; font-size: {max(9, int(round(10 * self.ui_scale)))}pt;")
        self.champ_headline_lbl.setStyleSheet(f"color: {text}; font-weight: 600;")
        for card in (self.kpi_fitness, self.kpi_mcc, self.kpi_features, self.kpi_model, self.kpi_dynamics):
            card.apply_style(self.ui_scale, self.theme_name)
        if hasattr(self, "canvas"):
            self.canvas.set_theme(self.theme_name, self.ui_scale)

    def _refresh_config_badges(self):
        enabled_models = [m["name"] for m in self.individual_config.get("models", []) if m.get("enabled", True)]
        short_list = ", ".join(shorten_model_name(n) for n in enabled_models[:3])
        if len(enabled_models) > 3:
            short_list += f" +{len(enabled_models) - 3}"
        self.models_btn.setText(f"Models & Params  [{len(enabled_models)} active: {short_list or 'none'}]")

        if not self.fitness_code.strip():
            self.fitness_btn.setText("Fitness Objective  [Default: MCC - Penalty]")
        else:
            preview = self.fitness_code.strip().splitlines()[-1][:28]
            self.fitness_btn.setText(f"Fitness Objective  [Custom: {preview}]")

    def _refresh_dataset_status(self):
        tr = self.train_path.text().strip()
        va = self.val_path.text().strip()
        te = self.test_path.text().strip()

        self.data_tabs.setTabText(0, "Train *" if not os.path.exists(tr) else "Train ✓")
        self.data_tabs.setTabText(1, "Val ✓" if (va and os.path.exists(va)) else "Val (Auto CV)")
        self.data_tabs.setTabText(2, "Test ✓" if (te and os.path.exists(te)) else "Test")

        if not tr:
            self.dataset_status_lbl.setStyleSheet("font-size: 8.5pt; color: #f6c177;")
            self.dataset_status_lbl.setText("Select a Train Features CSV to begin.")
            return
        if not os.path.exists(tr):
            self.dataset_status_lbl.setStyleSheet("font-size: 8.5pt; color: #ffa198;")
            self.dataset_status_lbl.setText(f"Train file not found: {tr}")
            return

        val_mode = "Val CSV ready" if (va and os.path.exists(va)) else "3-fold Inner CV"
        test_mode = " + Held-out Test" if (te and os.path.exists(te)) else ""
        self.dataset_status_lbl.setStyleSheet("font-size: 8.5pt; color: #7ee787;")
        self.dataset_status_lbl.setText(f"Ready: Train CSV found | {val_mode}{test_mode}")

    def _update_cv_mode_hint(self):
        k = self.cv_folds.value()
        if k <= 1:
            self.cv_hint_lbl.setText("Single run: evolves on Validation split (or 3-fold inner CV if Val is empty).")
        else:
            self.cv_hint_lbl.setText(
                f"Nested {k}-Fold CV: outer folds measure unbiased generalization; inner folds guide evolution."
            )

    # ------------------------------------------------------------------
    # Actions & Dialogs
    # ------------------------------------------------------------------

    def _on_toggle_theme(self):
        self.theme_name = "light" if self.theme_name == "dark" else "dark"
        self._apply_theme()
        self.console.appendPlainText(f"Switched theme to {self.theme_name.title()} mode.")

    def _on_load_demo_dataset(self):
        if self._demo_dir is None:
            self._demo_dir = tempfile.TemporaryDirectory(prefix="evo_gui_demo_")
        demo_csv = os.path.join(self._demo_dir.name, "demo_classification.csv")
        create_demo_csv(demo_csv, seed=self.seed.value())
        self.train_path.setText(demo_csv)
        self.train_labels_path.setText("")
        self.val_path.setText("")
        self.val_labels_path.setText("")
        self.test_path.setText("")
        self.test_labels_path.setText("")
        self.console.appendPlainText(f"Loaded built-in 20-feature demo dataset: {demo_csv}")

    def _on_export_plots(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Publication Figure",
            "evo_telemetry.pdf",
            "Vector PDF (*.pdf);;Vector SVG (*.svg);;High-Res PNG 300 DPI (*.png)",
        )
        if not path:
            return
        try:
            self.canvas.export_figure(path, publication_light=True)
            self.console.appendPlainText(f"Exported publication figure to: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Could not export plot:\n{e}")

    def _on_export_selected_features(self):
        if not self._latest_selected_features:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Selected Features",
            "selected_features.csv",
            "CSV (*.csv);;Plain Text (*.txt)",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                if path.lower().endswith(".csv"):
                    f.write("rank,feature_name\n")
                    for idx, name in enumerate(self._latest_selected_features, start=1):
                        f.write(f"{idx},{name}\n")
                else:
                    f.write("\n".join(self._latest_selected_features) + "\n")
            self.console.appendPlainText(f"Exported {len(self._latest_selected_features)} selected features to: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Could not export features:\n{e}")

    def _on_change_ui_scale(self, scale: float):
        self.ui_scale = scale
        self._apply_theme()
        self.console.appendPlainText(f"UI Scale set to {int(scale * 100)}%")

    def _on_right_chart_mode_changed(self, idx: int):
        modes = ["models", "features", "complexity"]
        self.canvas.set_right_view_mode(modes[idx] if 0 <= idx < len(modes) else "models")

    def _on_config_individual(self):
        dialog = IndividualConfigDialog(self.individual_config, allow_unsafe=self.allow_unsafe_code, parent=self)
        if dialog.exec():
            self.individual_config = dialog.get_updated_config()
            self.allow_unsafe_code = dialog.get_allow_unsafe()
            self._refresh_config_badges()
            self.console.appendPlainText("Updated model search space & hyperparameter encodings.")

    def _on_config_fitness(self):
        dialog = FitnessConfigDialog(self.fitness_code, penalty_factor=self.penalty.value(), parent=self)
        if dialog.exec():
            self.fitness_code = dialog.get_code()
            self._refresh_config_badges()
            mode = "built-in MCC - Penalty" if not self.fitness_code else "AST-verified custom formula"
            self.console.appendPlainText(f"Updated fitness objective ({mode}).")

    def _on_copy_selected_features(self):
        if not self._latest_selected_features:
            return
        clipboard = QGuiApplication.clipboard()
        clipboard.setText(", ".join(self._latest_selected_features))
        self.console.appendPlainText(f"Copied {len(self._latest_selected_features)} selected feature names to clipboard.")

    def _on_open_output_folder(self):
        folder = self._last_output_folder
        if not folder or not os.path.exists(folder):
            return
        abs_folder = os.path.abspath(folder)
        try:
            if sys.platform == "win32":
                os.startfile(abs_folder)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", abs_folder])
            else:
                subprocess.Popen(["xdg-open", abs_folder])
        except Exception as e:
            self.console.appendPlainText(f"Could not open folder {abs_folder}: {e}")

    def _on_about(self):
        QMessageBox.about(
            self,
            "About evo-featuresel",
            "<h3>evo-featuresel v0.2</h3>"
            "<p>C/Cython + OpenMP Binary Evolutionary Algorithm for joint feature selection, "
            "classifier selection, and hyperparameter optimization.</p>"
            "<p>GUI runs as an isolated supervisor over <code>evo.cli --jsonl</code>.</p>",
        )

    def closeEvent(self, event):
        if hasattr(self, "worker") and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(1500)

        def _cleanup_resources():
            if hasattr(self, "log_handler"):
                logging.getLogger("evo").removeHandler(self.log_handler)
            if self._demo_dir is not None:
                try:
                    self._demo_dir.cleanup()
                except Exception:
                    pass
                self._demo_dir = None

        if self._get_params() == getattr(self, "_last_saved_params", None):
            _cleanup_resources()
            event.accept()
            return
        reply = QMessageBox.question(
            self,
            "Save Config?",
            "Save experiment configuration changes before exiting?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Save:
            self._on_save_config()
            if self._get_params() == getattr(self, "_last_saved_params", None):
                _cleanup_resources()
                event.accept()
            else:
                event.ignore()
        elif reply == QMessageBox.Cancel:
            event.ignore()
        else:
            _cleanup_resources()
            event.accept()

    # ------------------------------------------------------------------
    # Config Serialization (.evoconf)
    # ------------------------------------------------------------------

    def _get_params(self):
        return {
            "train_path": self.train_path.text(),
            "train_labels_path": self.train_labels_path.text(),
            "val_path": self.val_path.text(),
            "val_labels_path": self.val_labels_path.text(),
            "test_path": self.test_path.text(),
            "test_labels_path": self.test_labels_path.text(),
            "pop_size": self.pop_size.value(),
            "generations": self.generations.value(),
            "seed": self.seed.value(),
            "alpha": self.alpha.value(),
            "cv_folds": self.cv_folds.value(),
            "workers": self.workers.value() or None,
            "robustness_runs": self.robustness_runs.value(),
            "early_stopping_folds": self.early_stop_folds_check.isChecked(),
            "impute": self.impute_check.isChecked(),
            "pca": self.pca_check.isChecked(),
            "lda": self.lda_check.isChecked(),
            "scaler_type": (
                "Standard"
                if self.std_scale_check.isChecked()
                else ("MinMax" if self.minmax_scale_check.isChecked() else "None")
            ),
            "description": self.description.text(),
            "penalty_factor": self.penalty.value(),
            "patience": self.patience.value(),
            "experiment_folder": self.exp_folder.text(),
            "project_prefix": self.proj_prefix.text(),
            "use_timestamp": self.use_timestamp.isChecked(),
            "individual_config": self.individual_config,
            "fitness_code": self.fitness_code,
            "allow_unsafe_code": self.allow_unsafe_code,
        }

    def _set_params(self, params):
        self.train_path.setText(params.get("train_path", ""))
        self.train_labels_path.setText(params.get("train_labels_path", ""))
        self.val_path.setText(params.get("val_path", ""))
        self.val_labels_path.setText(params.get("val_labels_path", ""))
        self.test_path.setText(params.get("test_path", ""))
        self.test_labels_path.setText(params.get("test_labels_path", ""))
        self.pop_size.setValue(params.get("pop_size", 50))
        self.generations.setValue(params.get("generations", 10))
        self.seed.setValue(params.get("seed", 42))
        self.alpha.setValue(params.get("alpha", 0.5))
        self.cv_folds.setValue(params.get("cv_folds", 1))
        self.workers.setValue(int(params.get("workers") or 0))
        self.robustness_runs.setValue(int(params.get("robustness_runs", 1)))
        self.early_stop_folds_check.setChecked(bool(params.get("early_stopping_folds", True)))
        self.impute_check.setChecked(bool(params.get("impute", True)))
        self.pca_check.setChecked(params.get("pca", False))
        self.lda_check.setChecked(params.get("lda", False))
        st = str(params.get("scaler_type", "Standard") or "None")
        self.std_scale_check.blockSignals(True)
        self.minmax_scale_check.blockSignals(True)
        self.std_scale_check.setChecked(st == "Standard")
        self.minmax_scale_check.setChecked(st == "MinMax")
        self.std_scale_check.blockSignals(False)
        self.minmax_scale_check.blockSignals(False)
        idx = self.scaler_type.findText(st if st in ("None", "Standard", "MinMax") else "None")
        if idx >= 0:
            self.scaler_type.setCurrentIndex(idx)
        self.description.setText(params.get("description", "Evo Experiment"))
        self.penalty.setValue(params.get("penalty_factor", 0.01))
        self.patience.setValue(params.get("patience", 120))
        self.exp_folder.setText(params.get("experiment_folder", "experiment"))
        self.proj_prefix.setText(params.get("project_prefix", "gui_run_"))
        self.use_timestamp.setChecked(params.get("use_timestamp", True))
        if "individual_config" in params and params["individual_config"]:
            self.individual_config = params["individual_config"]
        self.fitness_code = params.get("fitness_code", "")
        self.allow_unsafe_code = bool(params.get("allow_unsafe_code", False))
        self._refresh_config_badges()
        self._refresh_dataset_status()
        self._update_cv_mode_hint()

    def _on_save_config(self):
        params = self._get_params()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Config", "", "Evo Config (*.evoconf)")
        if file_path:
            if not file_path.endswith(".evoconf"):
                file_path += ".evoconf"
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump(params, f, indent=4)
                self.console.appendPlainText(f"Saved config: {file_path}")
                self._last_saved_params = params
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save:\n{e}")

    def _on_load_config(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Config", "", "Evo Config (*.evoconf);;All Files (*)")
        if file_path:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    params = json.load(f)
                self._set_params(params)
                self.console.appendPlainText(f"Loaded config: {file_path}")
                self._last_saved_params = self._get_params()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load:\n{e}")

    def _setup_logging(self):
        self.log_handler = QtLoggingHandler()
        self.log_handler.log_signal.connect(self._append_log)
        root_logger = logging.getLogger("evo")
        root_logger.addHandler(self.log_handler)
        root_logger.setLevel(logging.INFO)

    @Slot(str)
    def _append_log(self, text):
        sb = self.console.verticalScrollBar()
        was_at_bottom = sb.value() >= sb.maximum() - 4
        self.console.appendPlainText(text)
        if was_at_bottom:
            sb.setValue(sb.maximum())

    def _on_browse_general(self, line_edit):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select CSV File", "", "CSV Files (*.csv);;All Files (*)")
        if file_path:
            line_edit.setText(file_path)

    # ------------------------------------------------------------------
    # Run Lifecycle & Live Telemetry Updates
    # ------------------------------------------------------------------

    def _on_start(self):
        params = self._get_params()
        if not os.path.exists(params["train_path"]):
            self._set_badge_state("ERROR")
            self.step_title_lbl.setText(f"Train file not found: {params['train_path']}")
            self.console.appendPlainText(f"ERROR: Train file not found: {params['train_path']}")
            return

        self._set_inputs_enabled(False)
        self.stop_btn.setEnabled(True)
        self.open_folder_btn.setEnabled(False)
        self._clear_histories()

        is_cv = params["cv_folds"] > 1
        self._x_axis_label = "Outer Nested CV Fold" if is_cv else "Generation"
        self._set_badge_state("NESTED CV" if is_cv else "EVOLVING")
        self.step_title_lbl.setText(
            f"Initializing {params['cv_folds']}-Fold Nested CV (Pop {params['pop_size']} x {params['generations']} gens)..."
            if is_cv
            else f"Initializing Population ({params['pop_size']} genomes)..."
        )
        self.progress_bar.setValue(2)
        self._update_plot()

        self.worker = EvolutionWorker(params)
        self.worker.generation_completed.connect(self._on_generation_update)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.start()

    def _on_stop(self):
        if hasattr(self, "worker") and self.worker.isRunning():
            self.console.appendPlainText("Stopping evolution subprocess...")
            self.stop_btn.setEnabled(False)
            self.worker.stop()
            self._set_badge_state("STOPPED")
            self.step_title_lbl.setText("Evolution stopped by user")
            self._set_inputs_enabled(True)

    def _set_inputs_enabled(self, enabled: bool):
        for w in [
            self.quick_load_btn,
            self.quick_save_btn,
            self.load_demo_btn,
            self.train_path,
            self.train_labels_path,
            self.val_path,
            self.val_labels_path,
            self.test_path,
            self.test_labels_path,
            self.models_btn,
            self.fitness_btn,
            self.impute_check,
            self.std_scale_check,
            self.minmax_scale_check,
            self.pca_check,
            self.lda_check,
            self.pop_size,
            self.generations,
            self.seed,
            self.alpha,
            self.cv_folds,
            self.workers,
            self.robustness_runs,
            self.early_stop_folds_check,
            self.description,
            self.penalty,
            self.patience,
            self.exp_folder,
            self.proj_prefix,
            self.use_timestamp,
            self.start_btn,
            self.reset_btn,
        ]:
            w.setEnabled(enabled)

    def _clear_histories(self):
        self._initial_best_fitness = None
        self._latest_selected_features = []
        self.copy_features_btn.setEnabled(False)
        self.export_features_btn.setEnabled(False)
        self.history_gen.clear()
        self.history_best_f.clear()
        self.history_avg_f.clear()
        self.history_std_f.clear()
        self._inner_fold_id = 0
        self._inner_gen.clear()
        for m in self.history_metrics:
            self.history_metrics[m]["best"].clear()
            self.history_metrics[m]["avg"].clear()
            self.history_metrics[m]["std"].clear()
            self._inner_metrics[m]["best"].clear()
            self._inner_metrics[m]["avg"].clear()
            self._inner_metrics[m]["std"].clear()
        self.progress_bar.setValue(0)
        self.gen_time_lbl.setText("Step: —")
        self.eta_lbl.setText("ETA: —")
        self.avg_feat_lbl.setText("Pop Avg Features: —")
        self.kpi_fitness.update_card("—", "Waiting for run")
        self.kpi_mcc.update_card("—", "Acc: — · F1: —")
        self.kpi_features.update_card("—", "Sparsity reduction")
        self.kpi_model.update_card("—", "Hyperparameters")
        self.kpi_dynamics.update_card("—", "Mutation rate")
        self.champ_headline_lbl.setText("Evaluating initial population...")
        self.champion_inspector.clear()
        self.canvas.render_convergence([], [], [], [], metric_label=self.metric_selector.currentText())
        self.canvas.render_population({})

    def _on_reset(self):
        self.individual_config = get_default_individual_config()
        self._set_params(
            {
                "train_path": "",
                "train_labels_path": "",
                "val_path": "",
                "val_labels_path": "",
                "test_path": "",
                "test_labels_path": "",
                "pop_size": 50,
                "generations": 10,
                "seed": 42,
                "alpha": 0.5,
                "cv_folds": 1,
                "workers": None,
                "robustness_runs": 1,
                "early_stopping_folds": True,
                "penalty_factor": 0.01,
                "patience": 120,
                "fitness_code": "",
                "allow_unsafe_code": False,
            }
        )
        self._x_axis_label = "Generation"
        self._clear_histories()
        self._set_badge_state("IDLE")
        self.step_title_lbl.setText("Dashboard reset — ready")
        self.champ_headline_lbl.setText("No champion evaluated yet — start a run to inspect winning genes and hyperparameters.")
        self.console.clear()
        self.console.appendPlainText("UI Reset to default configuration.")
        self._set_inputs_enabled(True)
        self.stop_btn.setEnabled(False)

    @Slot(int, float, float, dict)
    def _on_generation_update(self, gen: int, best_f: float, avg_f: float, stats: dict):
        axis_mode = stats.get("axis_mode", "generation")

        # 1. Update Progress Bar & Step Header on every event (including inner CV steps!)
        prog_cur = stats.get("progress_current")
        prog_tot = stats.get("progress_total")
        if prog_cur is not None and prog_tot and prog_tot > 0:
            pct = min(99, max(2, int(round(100.0 * float(prog_cur) / float(prog_tot)))))
            self.progress_bar.setValue(pct)

        if axis_mode == "cv_inner":
            fold_k = stats.get("cv_fold", 1)
            cv_tot = stats.get("cv_total", 1)
            tot_g = stats.get("total_generations", self.generations.value())
            self.step_title_lbl.setText(f"Fold {fold_k}/{cv_tot}  ·  Inner Generation {gen}/{tot_g}")
        elif axis_mode == "cv_outer":
            fold_k = stats.get("cv_fold", gen)
            cv_tot = stats.get("cv_total", self.cv_folds.value())
            self.step_title_lbl.setText(f"Completed Outer Fold {fold_k} / {cv_tot} (Unbiased Outer Eval)")
        else:
            tot_g = stats.get("progress_total", self.generations.value())
            label = "Initial Seeded Population (Gen 0)" if gen == 0 else f"Evolving Generation {gen} / {tot_g}"
            self.step_title_lbl.setText(label)

        if "gen_time" in stats:
            self.gen_time_lbl.setText(f"Step: {stats['gen_time']:.2f}s")
        if "eta" in stats:
            eta_s = max(0, int(round(stats["eta"])))
            self.eta_lbl.setText(f"ETA: {eta_s // 60}m {eta_s % 60:02d}s")

        # 2. Update Live KPI Cards & Population Scatter/Bars on every step
        self._update_live_kpis_and_inspector(best_f, avg_f, stats)
        self.canvas.render_population(stats, draw=False)
        self.avg_feat_lbl.setText(f"Pop Avg Features: {stats.get('avg_features', 0.0):.1f} / {stats.get('n_features', 0)}")

        # 3. Append to Convergence Line History (also live-plot Fold 1 inner gens so chart is never blank!)
        metric_keys = {"MCC": "mcc", "Accuracy": "acc", "F1": "f1", "Precision": "prec", "Recall": "recall"}
        if axis_mode == "cv_inner":
            fold_k = int(stats.get("cv_fold", 1))
            if fold_k != self._inner_fold_id:
                self._inner_fold_id = fold_k
                self._inner_gen.clear()
                for m in self._inner_metrics:
                    self._inner_metrics[m]["best"].clear()
                    self._inner_metrics[m]["avg"].clear()
                    self._inner_metrics[m]["std"].clear()
            self._inner_gen.append(gen)
            std_f = float(stats.get("std_fitness", 0.0))
            self._inner_metrics["Fitness"]["best"].append(best_f)
            self._inner_metrics["Fitness"]["avg"].append(avg_f)
            self._inner_metrics["Fitness"]["std"].append(std_f)
            for label, key in metric_keys.items():
                self._inner_metrics[label]["best"].append(float(stats.get(f"best_{key}", 0.0)))
                self._inner_metrics[label]["avg"].append(float(stats.get(f"avg_{key}", 0.0)))
                self._inner_metrics[label]["std"].append(float(stats.get(f"std_{key}", 0.0)))
            if not self.history_gen:
                self._update_plot(use_inner=True, inner_subtitle=f"Live Fold {fold_k}/{stats.get('cv_total', 1)} Inner Evolution")
            else:
                self.canvas.draw_idle()
        else:
            if self._initial_best_fitness is None:
                self._initial_best_fitness = best_f
            self.history_gen.append(gen)
            self.history_best_f.append(best_f)
            self.history_avg_f.append(avg_f)
            std_f = float(stats.get("std_fitness", 0.0))
            self.history_std_f.append(std_f)

            self.history_metrics["Fitness"]["best"].append(best_f)
            self.history_metrics["Fitness"]["avg"].append(avg_f)
            self.history_metrics["Fitness"]["std"].append(std_f)

            for label, key in metric_keys.items():
                self.history_metrics[label]["best"].append(float(stats.get(f"best_{key}", 0.0)))
                self.history_metrics[label]["avg"].append(float(stats.get(f"avg_{key}", 0.0)))
                self.history_metrics[label]["std"].append(float(stats.get(f"std_{key}", 0.0)))

            self._update_plot()

    def _update_live_kpis_and_inspector(self, best_f: float, avg_f: float, stats: dict):
        if self._initial_best_fitness is None:
            delta_txt = f"Pop Mean: {avg_f:.4f}"
        else:
            delta = best_f - self._initial_best_fitness
            sign = "+" if delta >= 0 else ""
            delta_txt = f"{sign}{delta:.4f} vs start · Mean {avg_f:.4f}"
        self.kpi_fitness.update_card(f"{best_f:.4f}", delta_txt)

        best_mcc = float(stats.get("best_mcc", 0.0))
        best_acc = float(stats.get("best_acc", 0.0))
        best_f1 = float(stats.get("best_f1", 0.0))
        self.kpi_mcc.update_card(f"{best_mcc:.4f}", f"Acc {best_acc * 100:.1f}% · F1 {best_f1:.3f}")

        champ = stats.get("champion", {})
        n_tot = max(1, int(stats.get("n_features", champ.get("n_total", 1))))
        n_sel = int(champ.get("n_selected", round(stats.get("avg_features", 0))))
        reduction_pct = 100.0 * (1.0 - n_sel / float(n_tot))
        self.kpi_features.update_card(
            f"{n_sel} / {n_tot}",
            f"{reduction_pct:.1f}% sparser · Avg {stats.get('avg_features', 0.0):.1f}",
        )

        m_name = shorten_model_name(champ.get("model", "—"))
        params = champ.get("params", {})
        param_summary = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in list(params.items())[:3]
        )
        self.kpi_model.update_card(m_name, param_summary or "Default parameters")

        uniq = 100.0 * float(stats.get("unique_ratio", 1.0))
        mut = stats.get("mutation_rate")
        mut_txt = f"Mut p_m: {mut * 100:.2f}%/bit" if mut is not None else "Seeded population"
        self.kpi_dynamics.update_card(f"{uniq:.0f}% Unique", mut_txt)

        # Update Champion Genome Inspector Tab
        if champ:
            sel_feats = champ.get("selected_features", [])
            self._latest_selected_features = list(sel_feats)
            self.copy_features_btn.setEnabled(bool(sel_feats))
            self.export_features_btn.setEnabled(bool(sel_feats))
            self.champ_headline_lbl.setText(
                f"Champion: {champ.get('model')}  |  Fitness {best_f:.4f}  |  MCC {best_mcc:.4f}  |  "
                f"{n_sel}/{n_tot} Features Selected ({reduction_pct:.1f}% reduction)"
            )
            cm = champ.get("cm")
            cm_line = f"Confusion Matrix: {cm}" if cm is not None else "Confusion Matrix: —"
            if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2:
                cm_line = f"Confusion Matrix (Binary): TN={cm[0][0]}  FP={cm[0][1]}  |  FN={cm[1][0]}  TP={cm[1][1]}"
            more_suffix = f" ... (+{n_sel - len(sel_feats)} more)" if n_sel > len(sel_feats) else ""
            inspector_lines = [
                f"Classifier      : {champ.get('model')}",
                f"Hyperparameters : {json.dumps(params)}",
                f"Metrics         : MCC={best_mcc:.4f} | Acc={best_acc:.4f} | F1={best_f1:.4f} | "
                f"Prec={float(stats.get('best_prec', 0.0)):.4f} | Recall={float(stats.get('best_recall', 0.0)):.4f}",
                cm_line,
                f"Selected ({n_sel}/{n_tot}) : {', '.join(sel_feats)}{more_suffix}",
            ]
            self.champion_inspector.setPlainText("\n".join(inspector_lines))

    def _update_plot(self, use_inner: bool = False, inner_subtitle: str | None = None):
        m = self.metric_selector.currentText()
        label = "Fitness (Objective)" if m == "Fitness" else m
        if use_inner and self._inner_gen:
            series = self._inner_metrics.get(m, self._inner_metrics["Fitness"])
            self.canvas.render_convergence(
                self._inner_gen,
                series["best"],
                series["avg"],
                series["std"],
                metric_label=label,
                x_label="Inner Generation",
                subtitle=inner_subtitle,
            )
            return
        series = self.history_metrics.get(m, self.history_metrics["Fitness"])
        self.canvas.render_convergence(
            self.history_gen,
            series["best"],
            series["avg"],
            series["std"],
            metric_label=label,
            x_label=self._x_axis_label,
        )

    @Slot(dict)
    def _on_finished(self, results: dict):
        self._set_inputs_enabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self._set_badge_state("COMPLETED")

        out_dir = results.get("output_folder")
        self._last_output_folder = out_dir
        self.open_folder_btn.setEnabled(bool(out_dir and os.path.exists(out_dir)))

        fit_val = float(results.get("fitness", 0.0))
        mcc_val = float(results.get("mcc", fit_val))
        acc_val = float(results.get("acc", 0.0))
        f1_val = float(results.get("f1", 0.0))
        feat_cnt = float(results.get("features_count", 0.0))
        model_t = str(results.get("model_type", "—"))
        test_m = results.get("test_metrics")

        if "std_mcc" in results:
            self.step_title_lbl.setText(
                f"Nested CV Finished — Mean Outer MCC: {mcc_val:.4f} ± {float(results['std_mcc']):.4f}"
            )
            self.kpi_mcc.title_lbl.setText("NESTED CV OUTER MCC")
            self.kpi_mcc.update_card(
                f"{mcc_val:.4f} ± {float(results['std_mcc']):.3f}",
                f"Mean Acc {acc_val * 100:.1f}% · Mean F1 {f1_val:.3f}",
            )
        elif test_m:
            self.step_title_lbl.setText(
                f"Evolution Finished — Val MCC: {mcc_val:.4f}  |  Held-Out Test MCC: {test_m['mcc']:.4f}"
            )
            self.kpi_mcc.title_lbl.setText("HELD-OUT TEST MCC")
            self.kpi_mcc.update_card(
                f"{test_m['mcc']:.4f}",
                f"Test Acc {test_m['acc'] * 100:.1f}% · Val MCC {mcc_val:.4f}",
            )
        else:
            self.step_title_lbl.setText(f"Evolution Finished — Champion MCC: {mcc_val:.4f} ({shorten_model_name(model_t)})")
            self.kpi_mcc.title_lbl.setText("VALIDATION MCC")
            self.kpi_mcc.update_card(f"{mcc_val:.4f}", f"Acc {acc_val * 100:.1f}% · F1 {f1_val:.3f}")

        self.kpi_fitness.update_card(f"{fit_val:.4f}", f"Final Champion ({feat_cnt:.1f} features)")
        self.eta_lbl.setText("ETA: 0m 00s")
        self.console.appendPlainText(f"COMPLETED. Artifacts saved to: {out_dir}")

    @Slot(str)
    def _on_error(self, msg: str):
        self._set_inputs_enabled(True)
        self.stop_btn.setEnabled(False)
        self._set_badge_state("ERROR")
        self.step_title_lbl.setText(f"Error: {msg}")
        self.console.appendPlainText(f"ERROR: {msg}")
