import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import traceback
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger("evo.gui.worker")


def _kill_process_tree(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class EvolutionWorker(QThread):
    """Thin supervisor driving `python -m evo.cli --config ... --jsonl` as an isolated subprocess."""

    generation_completed = Signal(int, float, float, dict)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, params: Dict[str, Any]):
        super().__init__()
        self.params = params
        self.is_running = True
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_lines: List[str] = []

    def stop(self):
        """Cooperatively stops the CLI subprocess without blocking the Qt main UI thread."""
        self.is_running = False
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.write("STOP\n")
                proc.stdin.flush()
        except Exception:
            pass

        def _escalate_kill(p: subprocess.Popen):
            try:
                p.wait(timeout=3.0)
            except Exception:
                _kill_process_tree(p)

        threading.Thread(target=_escalate_kill, args=(proc,), daemon=True).start()

    def _drain_stderr(self, stream):
        try:
            for line in stream:
                txt = line.rstrip()
                if txt:
                    self._stderr_lines.append(txt)
                    if len(self._stderr_lines) > 200:
                        self._stderr_lines.pop(0)
        except Exception:
            pass

    def run(self):
        cfg_file = None
        try:
            fd, cfg_file = tempfile.mkstemp(prefix="evo_gui_", suffix=".evoconf")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.params, f, indent=2)

            popen_kwargs: Dict[str, Any] = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "bufsize": 1,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                popen_kwargs["start_new_session"] = True

            self._proc = subprocess.Popen(
                [sys.executable, "-m", "evo.cli", "--config", cfg_file, "--jsonl", "--watch-stdin"],
                **popen_kwargs,
            )

            # Drain stderr concurrently so verbose warnings never fill the 64 KB OS pipe buffer and deadlock
            stderr_thread = None
            if self._proc.stderr is not None:
                stderr_thread = threading.Thread(target=self._drain_stderr, args=(self._proc.stderr,), daemon=True)
                stderr_thread.start()

            assert self._proc.stdout is not None
            for raw_line in self._proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    logger.info(line)
                    continue

                etype = evt.get("event")
                if etype == "log":
                    logger.info(evt.get("message", ""))
                elif etype == "generation":
                    self.generation_completed.emit(
                        int(evt["gen"]),
                        float(evt["best_f"]),
                        float(evt["avg_f"]),
                        dict(evt.get("stats", {})),
                    )
                elif etype == "finished":
                    self.finished.emit(dict(evt["results"]))
                elif etype == "cancelled":
                    logger.info("Evolution stopped by user.")
                elif etype == "error":
                    logger.error(evt.get("traceback") or evt.get("message", "CLI error"))
                    self.error.emit(evt.get("message", "Unknown CLI error"))

            rc = self._proc.wait(timeout=3.0)
            if stderr_thread is not None:
                stderr_thread.join(timeout=1.0)
            if rc not in (0, 130) and self.is_running:
                stderr_txt = "\n".join(self._stderr_lines).strip()
                if stderr_txt:
                    logger.error(stderr_txt)
                    self.error.emit(stderr_txt.splitlines()[-1])

        except Exception as e:
            logger.error(f"FATAL: {traceback.format_exc()}")
            if self.is_running:
                self.error.emit(str(e))
        finally:
            if self._proc is not None and self._proc.poll() is None:
                _kill_process_tree(self._proc)
            if cfg_file and os.path.exists(cfg_file):
                try:
                    os.remove(cfg_file)
                except OSError:
                    pass
