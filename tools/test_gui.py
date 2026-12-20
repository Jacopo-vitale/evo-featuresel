import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication
from evo.gui.main_window import MainWindow
from evo.utils import create_demo_csv


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window._on_reset()

    with tempfile.TemporaryDirectory(prefix="evo_gui_smoke_") as tmpdir:
        csv_path = create_demo_csv(os.path.join(tmpdir, "demo.csv"), seed=42)
        window.description.setText("GUI Smoke Test")
        window.penalty.setValue(0.05)
        window.pop_size.setValue(6)
        window.generations.setValue(1)
        window.train_path.setText(csv_path)

        params = window._get_params()
        assert params["description"] == "GUI Smoke Test"
        assert params["pop_size"] == 6
        assert params["train_path"] == csv_path
        print("GUI smoke check OK:", params["description"], "| pop_size:", params["pop_size"])


if __name__ == "__main__":
    main()
