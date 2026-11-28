"""Launch the pivot rear-contact and supported-turn experiments."""

from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from .build_player import PROJECT, LOGS, build_player
from Training.worksite_phase import PIVOT_EVALUATION_RULE, checkpoint_info, passed_checkpoint

RUNS = PROJECT / "UserSettings/WorksiteAPPORuns"
PHASE_NAMES = {1: "rear_contact", 2: "turn"}
CHECKPOINT_FORMAT = "worksite-appo-pivot-rear-v2"


def _previous_contact_policy():
    """A finished APPO contact run, or a contact policy certified by the PPO evaluator."""
    for path in sorted(RUNS.glob("*/status.json"), reverse=True):
        try:
            status = json.loads(path.read_text(encoding="utf-8-sig"))
            if status.get("state") != "complete":
                continue
            marker = json.loads(path.with_name("appo.json").read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            continue
        if marker.get("format") != CHECKPOINT_FORMAT or marker.get("stage") != "pivot" or marker.get("phase") != 1:
            continue
        snapshot = path.parent / (marker.get("checkpoint") or "policy.bin")
        if snapshot.is_file() and snapshot.with_name("appo.json").is_file():
            return snapshot
    return passed_checkpoint(PROJECT, "pivot", 1)


def _start(phase, value):
    if type(phase) is not int or phase not in PHASE_NAMES:
        raise ValueError("APPO 피벗 단계는 1(뒷면 접촉) 또는 2(하부 회전)입니다.")
    if value is None and phase == 1:
        return None, 0
    if value == "previous" and phase == 1:
        raise ValueError("2-1을 처음부터 시작하려면 RESUME_FROM=None으로 설정하세요.")
    if value is None or value == "previous":
        value = _previous_contact_policy()
    path = (PROJECT / Path(value).expanduser()).resolve()
    marker_path = path.with_name("appo.json")
    if path.name == "policy.bin" and marker_path.is_file():
        marker = json.loads(marker_path.read_text(encoding="utf-8-sig"))
        if marker.get("format") != CHECKPOINT_FORMAT or marker.get("phase") not in range(1, phase + 1):
            raise ValueError(f"새 2-{phase} 보상에서 이어받을 수 없는 APPO 체크포인트입니다. {path}")
        if marker.get("checkpoint"):
            path = path.parent / marker["checkpoint"]
    elif path.with_name("run.json").is_file():
        prior = json.loads(path.with_name("run.json").read_text(encoding="utf-8-sig"))
        if (prior.get("stage") != "pivot" or prior.get("phase") not in range(1, phase + 1)
                or prior.get("evaluationRule") != PIVOT_EVALUATION_RULE):
            raise ValueError(f"새 2-{phase} 보상에서 이어받을 수 없는 PPO 체크포인트입니다. {path}")
    return checkpoint_info(PROJECT, path, "pivot")


def prepare_run(*, episodes, phase=2, resume_from=None, **options):
    """Translate the notebook's cumulative target into episodes to add to this checkpoint."""
    source, start = _start(phase, resume_from)
    if type(episodes) is not int or episodes <= start:
        raise ValueError(f"EPISODES는 누적 최종 회차입니다. {start:,}보다 큰 정수를 입력하세요.")
    print(f"출발 정책  {source or '새 가중치'}\n2-{phase} {PHASE_NAMES[phase]}  "
          f"{start + 1:,}~{episodes:,}회 (추가 {episodes - start:,}판)")
    return dict(phase=phase, resume_from=source, additional_episodes=episodes - start, **options)


def _progress(player, config_file, log, destination, live_plot=False, phase=2):
    command = [player, "-batchmode", "-nographics", "-job-worker-count", "1",
               "-worksiteAPPOTrain", config_file, "-logFile", log]
    print(f"APPO 결과 폴더 | {destination}\nUnity 로그 | {log}", flush=True)
    position = 0
    carry = b""
    error_line = ""
    plot = None
    if live_plot:
        from .progress_plot import LiveRewardPlot
        plot = LiveRewardPlot(destination, phase=phase)
    with subprocess.Popen(command, cwd=PROJECT, creationflags=subprocess.CREATE_NO_WINDOW) as child:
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


def train(*, resume_from=None, phase=2, additional_episodes=1000, workers=16, rollout_steps=20, batch_steps=256,
          epochs=3, clip_epsilon=0.2, max_policy_lag=4, learning_rate=0.0001, episode_seconds=60,
          time_scale=100, seed=42, checkpoint_every=100, live_plot=False):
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
    source, start = _start(phase, resume_from)
    player = build_player()
    ident = uuid4().hex[:12]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = RUNS / f"{stamp}_2-{phase}_pivot_appo_{ident}"
    LOGS.mkdir(parents=True, exist_ok=True)
    config_file, log = LOGS / f"config-{ident}.json", LOGS / f"train-{ident}.log"
    config = dict(stage="pivot", phase=phase, outputRoot=str(destination), resumeFrom=str(source or ""),
                  episodes=additional_episodes, workers=workers, rolloutSteps=rollout_steps,
                  batchSteps=batch_steps, epochs=epochs, clipEpsilon=clip_epsilon, maxPolicyLag=max_policy_lag,
                  seconds=episode_seconds, timeScale=time_scale, seed=seed, learningRate=learning_rate,
                  checkpointEvery=checkpoint_every)
    config_file.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"출발 정책 | {source or '새 가중치'}\n2-{phase} pivot/{PHASE_NAMES[phase]} | {start} → {start + additional_episodes}회 | "
          f"워커 {workers} | 수집 {rollout_steps}스텝 | 학습 배치 {batch_steps}스텝", flush=True)
    _progress(player, config_file, log, destination, live_plot=live_plot, phase=phase)
    status = json.loads((destination / "status.json").read_text(encoding="utf-8-sig"))
    if status["state"] != "complete" or status["completed"] != start + additional_episodes:
        raise RuntimeError(f"학습 종료 상태를 확인하세요. {destination / 'status.json'}")
    return destination
