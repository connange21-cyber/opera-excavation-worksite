"""Build and run the isolated Windows player for the 2-2 pivot experiment."""

from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
from uuid import uuid4
from stage_worker import stage_worker


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OVERLAY = HERE / "Overlay~"
CACHE = PROJECT / "Library" / "WorksiteA3CTestProject"
LOGS = PROJECT / "Logs" / "WorksiteA3CTest"
RUNS = PROJECT / "UserSettings" / "WorksiteA3CRuns"


def latest_pivot_ppo():
    """Select a fully published 2-2 PPO snapshot, even if a trainer is running."""
    root = PROJECT / "UserSettings" / "WorksiteRuns"
    # run.json is copied from the phase start and can have the exact same mtime for
    # every milestone. The policy itself is written at the committed episode.
    files = [p for p in root.glob("*/pivot/checkpoints/episode-*/policy.bin")
             if p.parent.name.removeprefix("episode-").isdigit()]
    for policy in sorted(files, key=lambda p: (p.stat().st_mtime_ns, int(p.parent.name[8:])), reverse=True):
        manifest = policy.with_name("run.json")
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8-sig")).get("stepId") == "2-2":
            return policy
    raise FileNotFoundError("2-2 PPO 체크포인트가 없습니다. RESUME_FROM에 pivot policy.bin 경로 또는 None을 지정하세요.")


def _source_id():
    digest = hashlib.sha256()
    for path in [Path(__file__), HERE / "stage_worker.py", PROJECT / "Prepare-WorksiteBuild.ps1",
                 *sorted(p for p in OVERLAY.rglob("*") if p.is_file())]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    # Match the project's input sync, without hashing nearly 1 GB on each notebook run.
    for name in ("Assets", "Packages", "ProjectSettings"):
        for path in sorted((PROJECT / name).rglob("*")):
            if path.is_file():
                stat = path.stat()
                digest.update(f"{path.relative_to(PROJECT)}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:20]


@contextmanager
def _build_lock():
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "build.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("A3C 플레이어를 다른 실행에서 빌드 중입니다. 빌드 완료 후 다시 실행하세요.") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _run_player(args, log, *, progress=False):
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW, "cwd": PROJECT}
    with subprocess.Popen([str(s) for s in args] + ["-logFile", str(log)], **kwargs) as child:
        try:
            if progress:
                pos, carry = 0, b""
                while True:
                    exited = child.poll() is not None
                    if log.is_file():
                        with log.open("rb") as reader:
                            reader.seek(pos)
                            data = reader.read()
                            pos = reader.tell()
                        *lines, carry = (carry + data).split(b"\n")
                        for line in lines:
                            if line.startswith((b"A3C", b"WORKSITE A3C")):
                                print(line.decode("utf-8", errors="replace").strip(), flush=True)
                    if exited:
                        break
                    time.sleep(0.3)
            code = child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                               creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True)
            raise
    if code:
        tail = log.read_text(encoding="utf-8-sig", errors="replace").splitlines()[-45:] if log.exists() else []
        raise RuntimeError(f"Unity 종료 코드 {code}. 로그 {log}\n" + "\n".join(tail))


def build_player():
    player = PROJECT / "Builds" / "WorksiteA3CTest" / _source_id() / "WorksiteA3CTest.exe"
    ready = player.with_suffix(".ready")
    if player.is_file() and ready.is_file():
        return player
    with _build_lock():
        if player.is_file() and ready.is_file():
            return player
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-File",
                        str(PROJECT / "Prepare-WorksiteBuild.ps1"), "-A3CTest"], cwd=PROJECT, check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        # The experimental policy extends the same private network and PPO binary layout.
        net = CACHE / "Assets" / "Scripts" / "DigOnlyPpoPolicy.cs"
        original = net.read_text(encoding="utf-8-sig")
        marker = "public sealed class DigOnlyPpoPolicy"
        if original.count(marker) != 1:
            raise ValueError("A3C 빌드용 정책 클래스 선언을 확인하세요.")
        net.write_text(original.replace(marker, "public sealed partial class DigOnlyPpoPolicy"), encoding="utf-8")
        stage_worker(CACHE / "Assets/Scripts/WorksitePpoWorker.cs")
        for source in sorted(p for p in OVERLAY.rglob("*") if p.is_file()):
            target = CACHE / source.relative_to(OVERLAY)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        version = (PROJECT / "ProjectSettings/ProjectVersion.txt").read_text().splitlines()[0].split()[1]
        editor = Path(os.environ["ProgramFiles"]) / "Unity/Hub/Editor" / version / "Editor/Unity.exe"
        log = LOGS / f"build-{uuid4().hex}.log"
        print(f"A3C 테스트 플레이어 빌드 중 | {log}", flush=True)
        _run_player([editor, "-batchmode", "-nographics", "-quit", "-projectPath", CACHE,
                     "-executeMethod", "WorksitePpoWorkerBuild.Build", "-worksitePlayer", player], log)
        if not player.is_file():
            raise FileNotFoundError(player)
        ready.touch()
    return player


def train(*, resume_from, additional_episodes=4, workers=2, rollout_steps=20, episode_seconds=60,
          time_scale=100, seed=42, learning_rate=0.0001, checkpoint_every=2):
    for name, value in dict(additional_episodes=additional_episodes, workers=workers, rollout_steps=rollout_steps,
                            episode_seconds=episode_seconds, time_scale=time_scale, checkpoint_every=checkpoint_every).items():
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name}에는 양의 정수가 필요합니다.")
    if time_scale > 100:
        raise ValueError("time_scale의 최대값은 100입니다.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate에는 양의 유한수가 필요합니다.")
    source = Path(resume_from).expanduser().resolve() if resume_from is not None else None
    is_a3c = False
    if source:
        with source.open("rb") as file:
            header = file.read(24)
        if len(header) != 24 or struct.unpack_from("<ii", header) != (0x33535741, 158) or struct.unpack_from("<i", header, 20)[0] != 27:
            raise ValueError(f"Worksite v3 pivot 정책(관측 158, 행동 27)을 선택하세요. {source}")
        is_a3c = source.with_name("a3c.json").is_file()
    player = build_player()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    ident = uuid4().hex[:12]
    destination = RUNS / f"{stamp}_2-2_pivot_a3c_{ident}"
    LOGS.mkdir(parents=True, exist_ok=True)
    config_file, log = LOGS / f"config-{ident}.json", LOGS / f"train-{ident}.log"
    config = dict(stage="pivot", phase=2, outputRoot=str(destination), resumeFrom=str(source or ""),
                  resumeA3c=is_a3c, episodes=additional_episodes, workers=workers, rolloutSteps=rollout_steps,
                  seconds=episode_seconds, timeScale=time_scale, seed=seed, learningRate=learning_rate,
                  checkpointEvery=checkpoint_every)
    config_file.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"출발 정책 | {source or '새 가중치'}\n추가 {additional_episodes}판 | 워커 {workers} | "
          f"갱신 구간 {rollout_steps}행동\n결과 | {destination}\nUnity 로그 | {log}", flush=True)
    _run_player([player, "-batchmode", "-nographics", "-job-worker-count", "1", "-worksiteA3CTrain", config_file],
                log, progress=True)
    return destination
