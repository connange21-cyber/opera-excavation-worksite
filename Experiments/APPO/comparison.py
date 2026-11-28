"""Compare training episodes from matching pivot phases and starting policies."""

import csv
import json
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

from .progress_plot import history_files
from .build_player import PROJECT


class _Episode(NamedTuple):
    number: int
    seed: int
    reward: float
    rear_contact: bool
    success: int
    timeout: bool


def _completed_rows(files, phase):
    rows = []
    for path, cutoff in files:
        if not path.is_file():
            print(f"비교 기록을 찾을 수 없습니다. {path}")
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("step_id") != f"2-{phase}" or not row.get("end") or None in row.values():
                    continue
                number = int(row["episode"])
                if cutoff is None or number <= cutoff:
                    rows.append(_Episode(number, int(row["layout_seed"]), float(row["reward"]),
                                         row["pivot_rear_contact"] == "1", int(row["success"]),
                                         row["end"] == "timeout"))
    return rows


def _summarize(label, rows):
    print(f"{label:5} {len(rows):5}판 | 평균 보상 {fmean(r.reward for r in rows):+.3f} | "
          f"뒷면 접촉 {fmean(r.rear_contact for r in rows):6.1%} | 단계 성공 {fmean(r.success for r in rows):6.1%} | "
          f"시간 초과 {fmean(r.timeout for r in rows):6.1%}")


def _plot(records, phase):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("그래프를 보려면 이 Python 커널에 matplotlib을 설치하세요.")
        return
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    colors = {"PPO": "#7952a1", "A3C": "#c66b24", "APPO": "#176884"}
    for name, rows in records.items():
        episodes = [r.number for r in rows]
        rewards = [r.reward for r in rows]
        success = [100 * r.success for r in rows]
        color = colors[name]
        label = f"{name} ({len(rows)} episodes)" if len(rows) < 100 else None
        axes[0].scatter(episodes, rewards, s=5, alpha=0.16, color=color, label=label)
        if len(rows) >= 100:
            for ax, values in zip(axes, (rewards, success)):
                means = [fmean(values[i-99:i+1]) for i in range(99, len(values))]
                ax.plot(episodes[99:], means, color=color, label=name)
    axes[0].set_ylabel("Reward")
    axes[1].set_ylabel(("Rear-contact" if phase == 1 else "Turn") + " success (%, last 100)")
    axes[1].set_xlabel("Completed episode")
    for ax in axes:
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    plt.show()


def compare_runs(result_dir):
    """Summarize recent episodes and compare each baseline with APPO on shared terrain seeds."""
    result = Path(result_dir).expanduser()
    if result.name == "episodes.csv":
        result = result.parent
    if not (result / "episodes.csv").is_file():
        raise FileNotFoundError(f"APPO 실행의 episodes.csv를 찾을 수 없습니다. {result}")
    print("Unity 시연용 정책", result / "policy.bin")
    print("체크포인트 폴더", result / "checkpoints")
    print("학습 배치 기록", result / "updates.csv")
    phase = json.loads((result / "settings.json").read_text(encoding="utf-8-sig"))["phase"]
    branch = list(history_files(result))
    records = {"APPO": _completed_rows(branch, phase)}
    first_parent = branch[0][0].parent / "parent/policy.bin"
    # Only compare experiments which actually started with the same weights and optimizer.
    if first_parent.is_file():
        original = first_parent.read_bytes()
        settings = PROJECT / "UserSettings"
        for name, paths in (("PPO", settings.glob("WorksiteRuns/*/pivot/run.json")),
                            ("A3C", settings.glob("WorksiteA3CRuns/*/settings.json"))):
            for manifest in sorted(paths, reverse=True):
                info = json.loads(manifest.read_text(encoding="utf-8-sig"))
                source = info.get("parentCheckpoint") if name == "PPO" else manifest.parent / "parent/policy.bin"
                if not source or info.get("stage") != "pivot" or info.get("phase") != phase:
                    continue
                csv_path = manifest.with_name("episodes.csv")
                parent = Path(source)
                if csv_path.is_file() and parent.is_file() and parent.read_bytes() == original:
                    records[name] = _completed_rows([(csv_path, None)], phase)
                    break
    print("\n각 실행의 최근 최대 100판")
    for name, rows in records.items():
        if rows:
            _summarize(name, rows[-100:])

    by_seed = {name: {r.seed: r for r in rows} for name, rows in records.items()}
    for name in ("PPO", "A3C"):
        if records.get(name) and records["APPO"]:
            common = sorted(by_seed[name].keys() & by_seed["APPO"].keys())
            print(f"\n{name} · APPO 공통 지형 시드 {len(common)}개")
            if common:
                for algorithm in (name, "APPO"):
                    _summarize(algorithm, [by_seed[algorithm][seed] for seed in common])

    try:
        status = json.loads((result / "status.json").read_text(encoding="utf-8-sig"))
        print(f"\nAPPO 완료 {status['completed']:,}회 | 학습 배치 갱신 {status['updates']:,}회")
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):
        pass  # The trainer may be publishing a fresh status while the notebook reads it.
    if any(records.values()):
        _plot({name: rows for name, rows in records.items() if rows}, phase)
