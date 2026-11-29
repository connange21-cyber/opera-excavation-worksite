"""Launch one phase of a Worksite expert or manager policy with APPO."""

from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from .build_player import PROJECT, LOGS, build_player
from Training.worksite_phase import EVALUATION_RULE, PIVOT_EVALUATION_RULE, STEP_GROUP, checkpoint_info, passed_checkpoint

RUNS = PROJECT / "UserSettings/WorksiteAPPORuns"
PHASE_NAMES = {
    "drive": ("approach", "park"),
    "pivot": ("rear_contact", "turn", "land"),
    "move": ("park",),
    "scoop": ("align", "cut", "load", "lift", "hold"),
    "dump": ("deposit", "deliver"),
}
CHILDREN = {"move": ("drive", "pivot"), "dump": ("scoop",)}
CHECKPOINT_FORMAT = "worksite-appo-v3"
LEGACY_PIVOT_FORMAT = "worksite-appo-pivot-rear-v2"


def _valid_marker(marker, stage):
    if marker.get("stage") != stage:
        return False
    if marker.get("format") == LEGACY_PIVOT_FORMAT:
        return stage == "pivot" and marker.get("phase") in (1, 2)
    return marker.get("format") == CHECKPOINT_FORMAT and marker.get("phase") in range(1, len(PHASE_NAMES[stage]) + 1)


def _completed_policy(stage, phase):
    """Resolve a finished run. A still-training run is only used by explicit checkpoint path."""
    paths = sorted(RUNS.glob("*/status.json"), reverse=True)
    pivot_turn = (stage, phase) == ("pivot", 2)
    if pivot_turn:
        experimental = PROJECT / "UserSettings/PivotTest/Neural"
        paths.extend(sorted(experimental.glob("*/run/status.json"),
                            key=lambda p: p.stat().st_mtime_ns, reverse=True))
    for path in paths:
        try:
            status = json.loads(path.read_text(encoding="utf-8-sig"))
            if status.get("state") != "complete":
                continue
            marker = json.loads(path.with_name("appo.json").read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            continue
        if not _valid_marker(marker, stage) or marker.get("phase") != phase:
            continue
        snapshot = path.parent / (marker.get("checkpoint") or "policy.bin")
        if (marker.get("completed") == status.get("completed") and snapshot.is_file()
                and snapshot.with_name("appo.json").is_file()):
            return snapshot
    try:
        return passed_checkpoint(PROJECT, stage, phase)
    except FileNotFoundError as exc:
        if pivot_turn:
            published = PROJECT / "Experiments/PivotTest/Results/Neural/episode-017288/policy.bin"
            if published.is_file():
                print("로컬 완료 실행이 없어 보관된 2-2 실험의 17,288회차를 사용합니다.")
                return _checkpoint(stage, phase, published)[0]
        raise FileNotFoundError(
            f"{STEP_GROUP[stage]}-{phase} ({stage}) 완료 APPO 정책이나 평가를 통과한 PPO 정책을 찾을 수 없습니다. "
            "해당 단계를 먼저 실행하거나 사용할 policy.bin 경로를 설정하세요."
        ) from exc


def _checkpoint(stage, phase, value):
    path = (PROJECT / Path(value).expanduser()).resolve()
    marker_path = path.with_name("appo.json")
    if path.name == "policy.bin" and marker_path.is_file():
        marker = json.loads(marker_path.read_text(encoding="utf-8-sig"))
        if not _valid_marker(marker, stage) or marker["phase"] > phase:
            raise ValueError(f"{STEP_GROUP[stage]}-{phase} ({stage})에 사용할 수 없는 APPO 체크포인트입니다. {path}")
        if marker.get("checkpoint"):
            snapshot = path.parent / "checkpoints" / f"episode-{marker['completed']:06d}" / "policy.bin"
            if (path.parent / marker["checkpoint"]).resolve() != snapshot or not snapshot.with_name("appo.json").is_file():
                raise ValueError(f"APPO 체크포인트 목록을 확인하세요. {marker_path}")
            path = snapshot
    elif path.with_name("run.json").is_file():
        prior = json.loads(path.with_name("run.json").read_text(encoding="utf-8-sig"))
        rule = PIVOT_EVALUATION_RULE if stage == "pivot" else EVALUATION_RULE
        if (prior.get("stage") != stage or prior.get("phase") not in range(1, phase + 1)
                or prior.get("evaluationRule") != rule):
            raise ValueError(f"{STEP_GROUP[stage]}-{phase} ({stage})에 사용할 수 없는 PPO 체크포인트입니다. {path}")
    return checkpoint_info(PROJECT, path, stage)


def _inputs(stage, phase, resume_from, experts):
    if stage not in PHASE_NAMES:
        raise ValueError(f"학습할 정책을 선택하세요. {', '.join(PHASE_NAMES)}")
    if phase is None:
        phase = 2 if stage == "pivot" else 1  # Preserve the original APPO launch default.
    if type(phase) is not int or not 1 <= phase <= len(PHASE_NAMES[stage]):
        raise ValueError(f"{stage}의 phase 범위는 1~{len(PHASE_NAMES[stage])}입니다.")
    if phase == 1 and resume_from == "previous":
        raise ValueError("첫 단계는 새 가중치(None) 또는 같은 정책의 체크포인트로 시작하세요.")
    if phase > 1 and resume_from in (None, "previous"):
        resume_from = _completed_policy(stage, phase - 1)
    source, start = _checkpoint(stage, phase, resume_from) if resume_from is not None else (None, 0)

    inherited = {}
    if source is not None:
        for name in ("appo.json", "run.json"):
            manifest = source.with_name(name)
            if manifest.is_file():
                inherited = json.loads(manifest.read_text(encoding="utf-8-sig"))
                break
    children = {}
    for child, value in experts.items():
        if child not in CHILDREN.get(stage, ()):
            if value is not None:
                raise ValueError(f"{stage} 학습에는 {child} 하위 정책을 사용하지 않습니다.")
            continue
        last_phase = len(PHASE_NAMES[child])
        if value in (None, "latest") and inherited.get(child):
            value = source.parent / inherited[child]
        if value in (None, "latest"):
            value = _completed_policy(child, last_phase)
        children[child], _ = _checkpoint(child, last_phase, value)
    return phase, source, start, children


def _pivot_goal(stage, phase, goal):
    if stage == "pivot" and phase in (2, 3):
        if goal is None:
            return "medium"
        if goal in ("near", "medium", "native"):
            return goal
        raise ValueError("pivot_goal은 near, medium, native 중 하나를 지정하세요.")
    if goal is not None:
        raise ValueError("pivot_goal은 피벗 2-2와 2-3에서만 설정합니다.")
    return None


def prepare_run(*, episodes=None, additional_episodes=None, stage="pivot", phase=None, resume_from=None,
                drive=None, pivot=None, scoop=None, pivot_goal=None, **options):
    """Pin the selected checkpoint and resolve either an additional count or a cumulative target."""
    phase, source, start, children = _inputs(stage, phase, resume_from, dict(drive=drive, pivot=pivot, scoop=scoop))
    if (episodes is None) == (additional_episodes is None):
        raise ValueError("episodes(누적 최종 회차)와 additional_episodes(추가 회차) 중 하나를 지정하세요.")
    if episodes is None:
        if type(additional_episodes) is not int or additional_episodes < 1:
            raise ValueError("ADDITIONAL_EPISODES는 1 이상의 정수를 입력하세요.")
        episodes = start + additional_episodes
    elif type(episodes) is not int or episodes <= start:
        raise ValueError(f"EPISODES는 누적 최종 회차입니다. {start:,}보다 큰 정수를 입력하세요.")
    goal = _pivot_goal(stage, phase, pivot_goal)
    if goal is not None:
        options["pivot_goal"] = goal
    print(f"출발 정책  {source or '새 가중치'}\n{STEP_GROUP[stage]}-{phase} {PHASE_NAMES[stage][phase - 1]}  "
          f"{start + 1:,}~{episodes:,}회 (추가 {episodes - start:,}판)")
    for child, path in children.items():
        print(f"고정 {child} 정책  {path}")
    return dict(stage=stage, phase=phase, resume_from=source, additional_episodes=episodes - start,
                **children, **options)


def _progress(player, config_file, log, destination, live_plot=False, stage="pivot", phase=2, *, env=None):
    command = [player, "-batchmode", "-nographics", "-job-worker-count", "1",
               "-worksiteAPPOTrain", config_file, "-logFile", log]
    print(f"APPO 결과 폴더 | {destination}\nUnity 로그 | {log}", flush=True)
    position = 0
    carry = b""
    error_line = ""
    plot = None
    if live_plot:
        from .progress_plot import LiveRewardPlot
        plot = LiveRewardPlot(destination, stage=stage, phase=phase)
    with subprocess.Popen(command, cwd=PROJECT, creationflags=subprocess.CREATE_NO_WINDOW, env=env) as child:
        try:
            while True:
                done = child.poll() is not None
                if log.is_file():
                    with log.open("rb") as handle:
                        handle.seek(position)
                        data = carry + handle.read()
                        position = handle.tell()
                    *lines, carry = data.split(b"\n")
                    for line in lines:
                        if line.startswith(b"APPO"):
                            message = line.decode("utf-8", errors="replace").strip()
                            if message.startswith("APPO ERROR ") and not error_line:
                                error_line = message
                            if not (plot and plot.available and message.startswith("APPO training ")):
                                print(message, flush=True)
                if plot and plot.available:
                    plot.refresh(force=done)
                if done:
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            if child.poll() is None:
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                               creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True)
            raise
    if child.returncode:
        # Unity appends shutdown messages after the exception. Surface the trainer's first error.
        try:
            status = json.loads((destination / "status.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            status = {}
        reason = (status.get("message") or error_line or carry.decode("utf-8", errors="replace")).strip()
        completed, target = status.get("completed"), status.get("target")
        progress = f" | 완료 {completed:,}/{target:,}회" if completed is not None and target is not None else ""
        raise RuntimeError(f"APPO 종료 코드 {child.returncode}{progress}\n"
                           f"{reason.splitlines()[0] if reason else '자세한 오류는 Unity 로그를 확인하세요.'}\n"
                           f"Unity 로그 | {log}")


def train(*, resume_from=None, stage="pivot", phase=None, drive=None, pivot=None, scoop=None,
          additional_episodes=1000, workers=16, rollout_steps=20, batch_steps=256,
          epochs=3, clip_epsilon=0.2, max_policy_lag=4, learning_rate=0.0001, episode_seconds=60,
          time_scale=100, seed=42, checkpoint_every=100, live_plot=False, pivot_goal=None):
    for name, value in dict(additional_episodes=additional_episodes, workers=workers, rollout_steps=rollout_steps,
                            batch_steps=batch_steps, epochs=epochs, checkpoint_every=checkpoint_every).items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name}에는 양의 정수를 입력하세요.")
    if type(max_policy_lag) is not int or max_policy_lag < 0:
        raise ValueError("max_policy_lag에는 0 이상의 정수를 입력하세요.")
    if type(seed) is not int or not -(2**31) <= seed < 2**31:
        raise ValueError("seed에는 32비트 정수를 입력하세요.")
    if not (0 < clip_epsilon < 1 and 0 < time_scale <= 100 and math.isfinite(episode_seconds)
            and episode_seconds > 0 and math.isfinite(learning_rate) and learning_rate > 0):
        raise ValueError("클립은 0~1 사이, 배속은 0 초과 100 이하, 시간과 학습률은 양의 유한수여야 합니다.")
    phase, source, start, children = _inputs(stage, phase, resume_from, dict(drive=drive, pivot=pivot, scoop=scoop))
    goal = _pivot_goal(stage, phase, pivot_goal)
    step_id = f"{STEP_GROUP[stage]}-{phase}"
    player = build_player()
    ident = uuid4().hex[:12]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = RUNS / f"{stamp}_{step_id}_{stage}_appo_{ident}"
    LOGS.mkdir(parents=True, exist_ok=True)
    config_file, log = LOGS / f"config-{ident}.json", LOGS / f"train-{ident}.log"
    config = dict(stage=stage, phase=phase, outputRoot=str(destination), resumeFrom=str(source or ""),
                  episodes=additional_episodes, workers=workers, rolloutSteps=rollout_steps,
                  batchSteps=batch_steps, epochs=epochs, clipEpsilon=clip_epsilon, maxPolicyLag=max_policy_lag,
                  seconds=episode_seconds, timeScale=time_scale, seed=seed, learningRate=learning_rate,
                  checkpointEvery=checkpoint_every, **{key: str(path) for key, path in children.items()})
    if goal is not None:
        config["pivotGoal"] = goal
        print(f"피벗 목표각 설정 | {goal}", flush=True)
    config_file.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"출발 정책 | {source or '새 가중치'}\n{step_id} {stage}/{PHASE_NAMES[stage][phase - 1]} | {start} → {start + additional_episodes}회 | "
          f"워커 {workers} | 수집 {rollout_steps}스텝 | 학습 배치 {batch_steps}스텝", flush=True)
    _progress(player, config_file, log, destination, live_plot=live_plot, stage=stage, phase=phase)
    status = json.loads((destination / "status.json").read_text(encoding="utf-8-sig"))
    if status["state"] != "complete" or status["completed"] != start + additional_episodes:
        raise RuntimeError(f"학습 종료 상태를 확인하세요. {destination / 'status.json'}")
    return destination
