import copy
import json
import math
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from evo.models_registry import (
    TRUSTED_MODEL_PREFIXES,
    USER_MODELS_PATH,
    is_trusted_import_path,
    reload_registry,
    resolve_estimator_class,
)


def _parse_categorical_list(text: str):
    items = []
    for raw in text.split(","):
        tok = raw.strip()
        if not tok:
            continue
        low = tok.lower()
        if low == "true":
            items.append(True)
        elif low == "false":
            items.append(False)
        elif low == "none":
            items.append(None)
        else:
            try:
                items.append(int(tok))
            except ValueError:
                try:
                    items.append(float(tok))
                except ValueError:
                    items.append(tok)
    return items or [True, False]


def _format_float_range(m_bits: int, e_bits: int, s_bits: int) -> str:
    max_e = (1 << e_bits) - 1 if e_bits > 0 else 0
    max_frac = ((1 << m_bits) - 1) / float(1 << m_bits) if m_bits > 0 else 0.0
    hi_exp = min(300.0, max_e + max_frac)
    hi = 10.0 ** hi_exp
    lo = (10.0 ** (-hi_exp)) if s_bits > 0 else 1.0
    n_vals = (1 << (m_bits + e_bits + s_bits))
    return f"Range: [{lo:.3g} .. {hi:.3g}] ({n_vals:,} log-spaced values)"


class NewModelDialog(QDialog):
    def __init__(self, allow_unsafe: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Custom Model")
        self.resize(540, 460)
        self.allow_unsafe = bool(allow_unsafe)
        self.detected_params = {}
        self.param_checks = {}
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. GaussianNB")
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("e.g. sklearn.naive_bayes.GaussianNB")

        self.unsafe_check = QCheckBox("Allow custom local Python imports (outside sklearn/xgboost/lightgbm/catboost)")
        self.unsafe_check.setChecked(self.allow_unsafe)
        self.unsafe_check.setStyleSheet("color: #f59e0b; font-size: 8.5pt;")
        self.unsafe_check.toggled.connect(lambda checked: setattr(self, "allow_unsafe", bool(checked)))

        verify_btn = QPushButton("Verify & Discover Parameters")
        verify_btn.clicked.connect(self._on_verify)

        form.addRow("Model Name:", self.name_edit)
        form.addRow("Import Path:", self.path_edit)
        form.addRow("", self.unsafe_check)
        form.addRow(verify_btn)

        self.param_scroll = QScrollArea()
        self.param_scroll.setWidgetResizable(True)
        self.param_content = QWidget()
        self.param_layout = QVBoxLayout(self.param_content)
        self.param_scroll.setWidget(self.param_content)
        self.param_scroll.setVisible(False)

        layout.addLayout(form)
        layout.addWidget(QLabel("Select parameters to optimize:"))
        layout.addWidget(self.param_scroll)

        btns = QHBoxLayout()
        self.add_btn = QPushButton("Add to Registry")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addStretch()
        btns.addWidget(self.add_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def _on_verify(self):
        path = self.path_edit.text().strip()
        if not path:
            return
        if not is_trusted_import_path(path, allow_unsafe=self.allow_unsafe):
            QMessageBox.warning(
                self,
                "Restricted Namespace",
                f"Only {TRUSTED_MODEL_PREFIXES} classifiers are allowed in safe mode.\n"
                "Tick 'Allow custom local Python imports' above to load arbitrary local modules.",
            )
            return
        try:
            model_class, _, _ = resolve_estimator_class(path, allow_unsafe=self.allow_unsafe)
            instance = model_class()
            self.detected_params = instance.get_params()
            if not self.name_edit.text().strip():
                self.name_edit.setText(model_class.__name__)
            self._populate_params()
            self.add_btn.setEnabled(True)
            QMessageBox.information(self, "Verified", f"Found {len(self.detected_params)} parameters.")
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Could not load model:\n{e}")

    def _populate_params(self):
        while self.param_layout.count():
            child = self.param_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.param_checks = {}
        for p_name, p_val in sorted(self.detected_params.items()):
            if p_name in ("random_state", "n_jobs", "verbose"):
                continue
            row = QHBoxLayout()
            cb = QCheckBox(p_name)
            row.addWidget(cb)

            p_type = QComboBox()
            p_type.addItems(["bool", "int", "float", "categorical"])
            if isinstance(p_val, bool):
                p_type.setCurrentText("bool")
            elif isinstance(p_val, int):
                p_type.setCurrentText("int")
            elif isinstance(p_val, float):
                p_type.setCurrentText("float")
            else:
                p_type.setCurrentText("categorical")
            row.addWidget(p_type)

            self.param_layout.addLayout(row)
            self.param_checks[p_name] = (cb, p_type, p_val)

        self.param_scroll.setVisible(True)

    def get_model_data(self):
        params = {}
        for p_name, (cb, p_type, default_val) in self.param_checks.items():
            if cb.isChecked():
                t = p_type.currentText()
                if t == "bool":
                    params[p_name] = {"enabled": True, "bits": 1, "type": "categorical", "values": [True, False]}
                elif t == "int":
                    lo = max(1, int(default_val) // 2) if isinstance(default_val, int) and default_val > 0 else 1
                    params[p_name] = {"enabled": True, "bits": 7, "type": "int", "min": lo, "max": lo + 127}
                elif t == "float":
                    params[p_name] = {"enabled": True, "type": "float", "bits_mantissa": 3, "bits_exponent": 3, "bits_sign": 1}
                else:
                    params[p_name] = {"enabled": True, "bits": 1, "type": "categorical", "values": [default_val]}

        return {
            "name": self.name_edit.text().strip() or self.path_edit.text().strip().rsplit(".", 1)[-1],
            "enabled": True,
            "import_path": self.path_edit.text().strip(),
            "params": params,
        }


class IndividualConfigDialog(QDialog):
    def __init__(self, current_config, allow_unsafe: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model & Hyperparameter Search Space")
        self.resize(940, 620)
        self.allow_unsafe = bool(allow_unsafe)
        self.config = copy.deepcopy(current_config)
        self.model_widgets = {}
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        header = QLabel("Select classifiers to include in evolution and tune their encoded hyperparameter ranges.")
        header.setStyleSheet("font-weight: bold;")
        main_layout.addWidget(header)

        self.splitter = QSplitter(Qt.Horizontal)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.model_list = QListWidget()
        self.model_list.setSpacing(2)
        self.model_list.currentRowChanged.connect(self._on_model_changed)

        left_layout.addWidget(QLabel("Available Classifiers:"))
        left_layout.addWidget(self.model_list)
        self.splitter.addWidget(left_widget)

        self.stack = QStackedWidget()
        right_container = QGroupBox("Hyperparameter Encoding & Live Range Preview")
        right_layout = QVBoxLayout(right_container)
        right_layout.addWidget(self.stack)
        self.splitter.addWidget(right_container)

        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([240, 700])
        main_layout.addWidget(self.splitter)

        for model in self.config["models"]:
            self._add_model_to_ui(model)

        self.allow_unsafe_cb = QCheckBox("Allow custom local Python model imports (allow_unsafe_code)")
        self.allow_unsafe_cb.setChecked(self.allow_unsafe)
        self.allow_unsafe_cb.setStyleSheet("color: #f59e0b; font-size: 8.5pt;")
        self.allow_unsafe_cb.toggled.connect(lambda c: setattr(self, "allow_unsafe", bool(c)))
        main_layout.addWidget(self.allow_unsafe_cb)

        btn_layout = QHBoxLayout()
        load_btn = QPushButton("Load .evoind")
        load_btn.clicked.connect(self._on_load)
        save_btn = QPushButton("Save .evoind")
        save_btn.clicked.connect(self._on_save)
        add_custom_btn = QPushButton("Add Custom Model...")
        add_custom_btn.clicked.connect(self._on_add_custom_model)

        apply_btn = QPushButton("Apply Configuration")
        apply_btn.setStyleSheet("background-color: #10b981; color: #0b0f19; font-weight: bold;")
        apply_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)

        btn_layout.addWidget(load_btn)
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(add_custom_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(apply_btn)
        btn_layout.addWidget(cancel_btn)
        main_layout.addLayout(btn_layout)

        if self.model_list.count() > 0:
            self.model_list.setCurrentRow(0)

    def get_allow_unsafe(self) -> bool:
        return bool(self.allow_unsafe)

    def _on_add_custom_model(self):
        dialog = NewModelDialog(allow_unsafe=self.allow_unsafe, parent=self)
        if dialog.exec():
            self.allow_unsafe = dialog.allow_unsafe
            self.allow_unsafe_cb.setChecked(self.allow_unsafe)
            # Preserve unsaved dialog edits before appending the new model
            self.config = self.get_updated_config()
            new_model = dialog.get_model_data()
            new_model["id"] = len(self.config["models"])

            user_models = []
            if os.path.exists(USER_MODELS_PATH):
                try:
                    with open(USER_MODELS_PATH, "r", encoding="utf-8") as f:
                        user_models = json.load(f)
                except Exception:
                    pass

            user_models.append(new_model)
            parent_dir = os.path.dirname(USER_MODELS_PATH)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            with open(USER_MODELS_PATH, "w", encoding="utf-8") as f:
                json.dump(user_models, f, indent=4)

            reload_registry()
            self.config["models"].append(copy.deepcopy(new_model))
            self._rebuild_ui()
            self.model_list.setCurrentRow(self.model_list.count() - 1)
            QMessageBox.information(self, "Added", f"Model '{new_model['name']}' added to configuration.")

    def _rebuild_ui(self):
        self.model_list.clear()
        while self.stack.count():
            w = self.stack.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.model_widgets.clear()
        for model in self.config["models"]:
            self._add_model_to_ui(model)

    def _add_model_to_ui(self, model):
        item = QListWidgetItem(model["name"])
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if model.get("enabled", True) else Qt.Unchecked)
        self.model_list.addItem(item)

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(5, 5, 5, 5)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(8)

        param_widgets = {}
        for p_name, p_data in model["params"].items():
            p_group = QGroupBox(p_name)
            p_form = QFormLayout()
            p_form.setVerticalSpacing(4)
            p_form.setLabelAlignment(Qt.AlignRight)

            p_enable = QCheckBox("Optimize this parameter")
            p_enable.setChecked(p_data.get("enabled", True))
            p_form.addRow(p_enable)

            p_type = QComboBox()
            p_type.addItems(["int", "categorical", "float"])
            p_type.setCurrentText(p_data["type"])
            p_type.setEnabled(p_enable.isChecked())
            p_form.addRow("Encoding:", p_type)

            type_container = QWidget()
            type_layout = QFormLayout(type_container)
            type_layout.setContentsMargins(0, 0, 0, 0)
            type_layout.setVerticalSpacing(4)
            type_container.setEnabled(p_enable.isChecked())
            p_form.addRow(type_container)

            widgets = {"enable": p_enable, "type": p_type, "container": type_container, "layout": type_layout}
            param_widgets[p_name] = widgets

            def update_type_ui(idx, w=widgets, data=p_data):
                while w["layout"].count():
                    child = w["layout"].takeAt(0)
                    if child.widget():
                        child.widget().deleteLater()

                t = w["type"].currentText()
                if t == "int":
                    bits = QSpinBox()
                    bits.setRange(1, 20)
                    bits.setValue(int(data.get("bits", 8)))
                    w["layout"].addRow("Bits:", bits)
                    w["bits"] = bits
                    min_val = QSpinBox()
                    min_val.setRange(-999999, 999999)
                    min_val.setValue(int(data.get("min", 0)))
                    w["layout"].addRow("Min Value:", min_val)
                    w["min"] = min_val
                    max_val = QSpinBox()
                    max_val.setRange(-999999, 999999)
                    default_max = int(data.get("max", data.get("min", 0) + (1 << int(data.get("bits", 8))) - 1))
                    max_val.setValue(default_max)
                    w["layout"].addRow("Max Value:", max_val)
                    w["max"] = max_val
                    preview = QLabel()
                    preview.setStyleSheet("color: #38bdf8; font-size: 8.5pt;")

                    def _upd_int():
                        lo, hi = min_val.value(), max_val.value()
                        n_codes = 1 << bits.value()
                        preview.setText(f"Range: [{lo} .. {max(lo, hi)}] ({n_codes:,} bit codes)")

                    bits.valueChanged.connect(_upd_int)
                    min_val.valueChanged.connect(_upd_int)
                    max_val.valueChanged.connect(_upd_int)
                    _upd_int()
                    w["layout"].addRow("Preview:", preview)
                elif t == "categorical":
                    vals = data.get("values") or [True, False]
                    vals_edit = QLineEdit(", ".join(str(v) for v in vals))
                    vals_edit.setPlaceholderText("Comma-separated values, e.g. gini, entropy, log_loss")
                    w["layout"].addRow("Values:", vals_edit)
                    w["values_edit"] = vals_edit

                    bits_lbl = QLabel()
                    bits_lbl.setStyleSheet("color: #38bdf8; font-size: 8.5pt;")

                    def _upd_cat():
                        parsed = _parse_categorical_list(vals_edit.text())
                        req_bits = max(1, int(math.ceil(math.log2(max(2, len(parsed))))))
                        bits_lbl.setText(f"{len(parsed)} option(s) -> {req_bits} bit(s) automatically allocated")

                    vals_edit.textChanged.connect(_upd_cat)
                    _upd_cat()
                    w["layout"].addRow("Bit Width:", bits_lbl)
                elif t == "float":
                    m_bits = QSpinBox()
                    m_bits.setRange(1, 16)
                    m_bits.setValue(int(data.get("bits_mantissa", 3)))
                    w["layout"].addRow("Mantissa Bits:", m_bits)
                    w["bits_mantissa"] = m_bits
                    e_bits = QSpinBox()
                    e_bits.setRange(1, 8)
                    e_bits.setValue(min(8, int(data.get("bits_exponent", 3))))
                    w["layout"].addRow("Exponent Bits:", e_bits)
                    w["bits_exponent"] = e_bits
                    s_bits = QSpinBox()
                    s_bits.setRange(0, 1)
                    s_bits.setValue(int(data.get("bits_sign", 1)))
                    w["layout"].addRow("Sign Bit:", s_bits)
                    w["bits_sign"] = s_bits

                    preview = QLabel()
                    preview.setStyleSheet("color: #38bdf8; font-size: 8.5pt;")

                    def _upd_flt():
                        preview.setText(_format_float_range(m_bits.value(), e_bits.value(), s_bits.value()))

                    m_bits.valueChanged.connect(_upd_flt)
                    e_bits.valueChanged.connect(_upd_flt)
                    s_bits.valueChanged.connect(_upd_flt)
                    _upd_flt()
                    w["layout"].addRow("Preview:", preview)

            p_type.currentIndexChanged.connect(lambda idx, w=widgets, d=p_data: update_type_ui(idx, w, d))
            p_enable.toggled.connect(p_type.setEnabled)
            p_enable.toggled.connect(type_container.setEnabled)

            update_type_ui(0, widgets, p_data)
            scroll_layout.addWidget(p_group)
            p_group.setLayout(p_form)

        scroll_layout.addStretch()
        scroll.setWidget(scroll_content)
        page_layout.addWidget(scroll)

        self.stack.addWidget(page)
        self.model_widgets[model["name"]] = {"item": item, "params": param_widgets}

    def _on_model_changed(self, index):
        if index >= 0:
            self.stack.setCurrentIndex(index)

    def get_updated_config(self):
        updated_config = {"models": []}
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            m_name = item.text()
            m_data = next(m for m in self.config["models"] if m["name"] == m_name)

            model_entry = copy.deepcopy(m_data)
            model_entry["enabled"] = item.checkState() == Qt.Checked

            widgets_info = self.model_widgets[m_name]
            for p_name, p_data in model_entry["params"].items():
                w = widgets_info["params"][p_name]
                p_data["enabled"] = w["enable"].isChecked()
                p_data["type"] = w["type"].currentText()

                if p_data["type"] == "int":
                    p_data["bits"] = w["bits"].value()
                    p_data["min"] = w["min"].value()
                    p_data["max"] = max(w["min"].value(), w["max"].value())
                elif p_data["type"] == "categorical":
                    vals = _parse_categorical_list(w["values_edit"].text())
                    p_data["values"] = vals
                    p_data["bits"] = max(1, int(math.ceil(math.log2(max(2, len(vals))))))
                elif p_data["type"] == "float":
                    p_data["bits_mantissa"] = w["bits_mantissa"].value()
                    p_data["bits_exponent"] = w["bits_exponent"].value()
                    p_data["bits_sign"] = w["bits_sign"].value()

            updated_config["models"].append(model_entry)
        return updated_config

    def _on_save(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Individual Config", "", "Evo Individual Config (*.evoind)")
        if file_path:
            if not file_path.endswith(".evoind"):
                file_path += ".evoind"
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump(self.get_updated_config(), f, indent=4)
                QMessageBox.information(self, "Saved", f"Configuration saved to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save: {e}")

    def _on_load(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Individual Config", "", "Evo Individual Config (*.evoind)")
        if file_path:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    self.config = json.load(f)
                self._rebuild_ui()
                if self.model_list.count() > 0:
                    self.model_list.setCurrentRow(0)
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load: {e}")
