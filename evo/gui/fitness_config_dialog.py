from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from evo.fitness import FITNESS_PRESETS, FITNESS_VARIABLES_DOC, validate_fitness_code

DEFAULT_FITNESS_CODE = ""


class FitnessConfigDialog(QDialog):
    def __init__(self, current_code: str = "", penalty_factor: float = 0.01, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Personalized Fitness Configuration (AST Sandbox)")
        self.resize(760, 540)
        self.code = current_code or ""
        self.penalty_factor = float(penalty_factor)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset Template:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("-- Select a preset --")
        for name in FITNESS_PRESETS:
            self.preset_combo.addItem(name)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.preset_combo, 1)
        layout.addLayout(preset_row)

        help_lbl = QLabel(
            f"<b>Variables:</b> {FITNESS_VARIABLES_DOC}<br>"
            "<b>Safe Math:</b> min, max, abs, round, sqrt, log, log10, exp, clip(x, lo, hi)<br>"
            "<i>Zero-exec AST sandbox: imports, loops, and attribute access are blocked. "
            "Leave empty for native fast MCC - penalty_factor * feature_ratio.</i>"
        )
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color: #aab4c3; font-size: 9pt;")
        layout.addWidget(help_lbl)

        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText(
            "# Example multi-line personalized fitness:\n"
            "gmean = sqrt(max(0.0, sensitivity * specificity))\n"
            "gmean - penalty_factor * feature_ratio"
        )
        self.editor.setPlainText(self.code)
        font = QFont("Consolas", 10)
        if font.exactMatch():
            self.editor.setFont(font)
        layout.addWidget(self.editor, 3)

        self.audit_box = QPlainTextEdit()
        self.audit_box.setReadOnly(True)
        self.audit_box.setMaximumHeight(120)
        self.audit_box.setPlaceholderText("Click 'Verify Safety & Dry-Run' to test AST rules and 5 edge-case scenarios.")
        layout.addWidget(self.audit_box, 1)

        btn_layout = QHBoxLayout()
        load_btn = QPushButton("Load .evofitness")
        load_btn.clicked.connect(self._on_load)
        save_btn = QPushButton("Save .evofitness")
        save_btn.clicked.connect(self._on_save)
        reset_btn = QPushButton("Use Built-in Default")
        reset_btn.clicked.connect(self._on_reset_default)
        verify_btn = QPushButton("Verify Safety & Dry-Run")
        verify_btn.clicked.connect(self._on_verify)

        apply_btn = QPushButton("Apply")
        apply_btn.setStyleSheet("background-color: #7fbf7f; color: #11151b; font-weight: bold;")
        apply_btn.clicked.connect(self._on_apply)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)

        btn_layout.addWidget(load_btn)
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(reset_btn)
        btn_layout.addWidget(verify_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(apply_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

    def _on_preset_selected(self, idx: int):
        if idx <= 0:
            return
        name = self.preset_combo.itemText(idx)
        self.editor.setPlainText(FITNESS_PRESETS.get(name, ""))
        self._run_audit(silent=True)

    def _on_reset_default(self):
        self.preset_combo.setCurrentIndex(0)
        self.editor.setPlainText("")
        self.audit_box.setPlainText("OK: Using native built-in fitness (mcc - penalty_factor * feature_ratio).")

    def get_code(self) -> str:
        return self.editor.toPlainText().strip()

    def _run_audit(self, silent: bool = False) -> bool:
        code = self.get_code()
        try:
            report = validate_fitness_code(code, penalty_factor=self.penalty_factor)
            if report["mode"] == "builtin":
                msg = "PASS [builtin]: Using native fast `mcc - penalty_factor * feature_ratio`."
            else:
                lines = ["PASS [ast_sandbox]: Zero-exec AST check & 5 edge-case dry-runs succeeded:"]
                for k, v in report["preview_scores"].items():
                    lines.append(f"  - {k}: {v}")
                msg = "\n".join(lines)
            self.audit_box.setPlainText(msg)
            if not silent:
                QMessageBox.information(self, "Safety Check Passed", msg)
            return True
        except Exception as e:
            err_txt = f"BLOCKED: {e}"
            self.audit_box.setPlainText(err_txt)
            if not silent:
                QMessageBox.critical(self, "Fitness Safety Check Failed", str(e))
            return False

    def _on_verify(self):
        self._run_audit(silent=False)

    def _on_apply(self):
        if self._run_audit(silent=True):
            self.accept()
        else:
            QMessageBox.critical(self, "Fitness Safety Check Failed", self.audit_box.toPlainText())

    def _on_save(self):
        if not self._run_audit(silent=True):
            QMessageBox.critical(self, "Cannot Save Invalid Formula", self.audit_box.toPlainText())
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Fitness Formula", "", "Evo Fitness (*.evofitness)")
        if file_path:
            if not file_path.endswith(".evofitness"):
                file_path += ".evofitness"
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(self.get_code())
                QMessageBox.information(self, "Success", f"Fitness saved to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save: {e}")

    def _on_load(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Fitness Formula", "", "Evo Fitness (*.evofitness)")
        if file_path:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    self.editor.setPlainText(f.read())
                self._run_audit(silent=True)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load: {e}")
