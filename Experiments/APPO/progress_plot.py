"""Read completed APPO episodes and display one updating notebook chart."""

from collections import deque
import csv
import io
import json
import math
from pathlib import Path
import struct
import time


def history_files(run_dir):
    """Yield (episodes.csv, last included episode) for APPO runs on this branch."""
    run = Path(run_dir).resolve()
    chain = {}
    cutoff = None
    while run not in chain:
        chain[run] = cutoff
        settings = run / "settings.json"
        parent_copy = run / "parent/policy.bin"
        if not settings.is_file() or not parent_copy.is_file():
            break
        info = json.loads(settings.read_text(encoding="utf-8-sig"))
        if not info.get("resumeFrom"):
            break
        source = Path(info["resumeFrom"])
        # Only APPO checkpoints have this marker. The original PPO run is plotted separately.
        marker_path = source.with_name("appo.json")
        if not marker_path.is_file():
            break
        marker = json.loads(marker_path.read_text(encoding="utf-8-sig"))
        if marker.get("phase", 2) != info["phase"]:
            break
        parent_run = next((p for p in source.parents if (p / "settings.json").is_file()
                           and (p / "episodes.csv").is_file()), None)
        if parent_run is None:
            break
        # The child keeps an immutable copy even if the parent's root policy.bin advances.
        with parent_copy.open("rb") as stream:
            signature, inputs, episode = struct.unpack("<iii", stream.read(12))
        if (signature, inputs) != (0x33535741, 158):
            raise ValueError(f"피벗 부모 정책의 헤더를 확인하세요. {parent_copy}")
        cutoff = episode if cutoff is None else min(cutoff, episode)
        run = parent_run.resolve()
    for run, cutoff in reversed(chain.items()):
        yield run / "episodes.csv", cutoff


class LiveRewardPlot:
    def __init__(self, run_dir, phase=2):
        self.run = Path(run_dir)
        self.phase = phase
        self.available = False
        self.handle = None
        self.next_refresh = 0.0
        self.offset = 0
        self.loaded_parents = False
        self.episodes, self.rewards, self.averages = [], [], []
        self.recent = deque(maxlen=100)
        try:
            from IPython import get_ipython
            if getattr(get_ipython(), "kernel", None) is None:
                return
            from IPython.display import display, Image
            from matplotlib.figure import Figure
        except ImportError:
            print("중간 보상 그래프를 보려면 노트북 커널에 matplotlib과 IPython이 필요합니다.")
            return
        self.display, self.image, self.figure = display, Image, Figure
        self.available = True

    def _read(self, path, offset=0, cutoff=None):
        # Read through the last newline. The next refresh re-reads an unfinished row.
        with path.open("rb") as stream:
            header = stream.readline()
            if not header.endswith(b"\n"):
                return 0
            fields = next(csv.reader([header.decode("utf-8-sig")]))
            start = offset or stream.tell()
            stream.seek(start)
            data = stream.read()
        end = data.rfind(b"\n") + 1
        for row in csv.DictReader(io.StringIO(data[:end].decode("utf-8")), fieldnames=fields):
            if row.get("step_id") != f"2-{self.phase}" or not row.get("end"):
                continue
            episode, reward = int(row["episode"]), float(row["reward"])
            if cutoff is not None and episode > cutoff:
                break
            if not math.isfinite(reward):
                raise ValueError(f"{episode}회 보상이 유한수가 아닙니다.")
            if self.episodes and episode != self.episodes[-1] + 1:
                self.episodes.append(math.nan)
                self.rewards.append(math.nan)
                self.averages.append(math.nan)
                self.recent.clear()
            self.recent.append(reward)
            self.episodes.append(episode)
            self.rewards.append(reward)
            self.averages.append(sum(self.recent) / len(self.recent))
        return start + end

    def refresh(self, *, force=False):
        now = time.monotonic()
        if not self.available or (not force and now < self.next_refresh):
            return
        self.next_refresh = now + 5
        path = self.run / "episodes.csv"
        if not path.is_file():
            return
        try:
            previous = len(self.episodes)
            if not self.loaded_parents:
                for parent, cutoff in history_files(self.run):
                    if cutoff is not None:
                        self._read(parent, cutoff=cutoff)
                self.loaded_parents = True
            self.offset = self._read(path, self.offset)
            if len(self.episodes) == previous:
                return
            fig = self.figure(figsize=(9, 3.3), layout="constrained")
            ax = fig.subplots()
            ax.plot(self.episodes, self.rewards, color="#aab8c3", alpha=.6, lw=.9,
                    marker=".", markersize=2, label="Episode")
            ax.plot(self.episodes, self.averages, color="#176884", lw=1.8,
                    label="100-episode average")
            ax.set(xlabel="Completed episode", ylabel="Reward",
                   title=f"APPO 2-{self.phase}  |  Episode {self.episodes[-1]:,}  |  "
                         f"Last {len(self.recent)} mean {self.averages[-1]:+.3f}")
            ax.grid(alpha=.2)
            ax.legend()
            png = io.BytesIO()
            fig.savefig(png, format="png")
            image = self.image(data=png.getvalue())
            if self.handle is None:
                self.handle = self.display(image, display_id=True)
            else:
                self.handle.update(image)
        except (PermissionError, FileNotFoundError):
            # A running Windows player may briefly hold a file during publication.
            return
        except Exception as exc:
            self.available = False
            print(f"보상 그래프를 표시할 수 없습니다. {exc}", flush=True)
