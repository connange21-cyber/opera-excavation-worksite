"""Load the APPO code from this notebook's project, including in a reused kernel."""

from importlib import import_module, reload
from pathlib import Path
import sys

project = Path(__file__).resolve().parents[1]
sys.path[:] = [str(project), *(p for p in sys.path if p != str(project))]
reload(import_module("Training.worksite_phase"))
for name in ("stage_worker", "build_player", "progress_plot", "run_appo", "comparison"):
    reload(import_module(f"Experiments.APPO.{name}"))

from Experiments.APPO.run_appo import prepare_run, train
