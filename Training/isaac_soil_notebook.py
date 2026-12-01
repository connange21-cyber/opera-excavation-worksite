"""Launch the stage 4 notebooks and the physical grain demo in the project's Isaac environment."""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
from time import sleep
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]


def _policy_file(path, stage, initialdir=None):
    if not path:
        from tkinter import Tk, filedialog

        window = Tk()
        window.withdraw()
        try:
            path = filedialog.askopenfilename(parent=window, initialdir=str(initialdir or ROOT),
                                             title=f"{stage} 정책 선택", filetypes=[("Worksite 정책", "*.bin")])
        finally:
            window.destroy()
        if not path:
            raise KeyboardInterrupt("정책 파일 선택을 취소했습니다.")
    return (ROOT / Path(path).expanduser()).resolve(strict=True)


def _isaac_python():
    runtime_dir = ROOT / "UserSettings/IsaacPivot"
    python = runtime_dir / "venv/Scripts/python.exe"
    runtime_file = runtime_dir / "runtime-python.txt"
    if os.environ.get("ISAAC_PIVOT_PYTHON"):
        python = Path(os.environ["ISAAC_PIVOT_PYTHON"]).expanduser().resolve()
    elif runtime_file.is_file() and python.is_file():
        short = Path(runtime_file.read_text(encoding="utf-8-sig").strip())
        if short.is_file() and short.samefile(python):
            python = short
    if not python.is_file():
        raise FileNotFoundError("Isaac 설치 노트북의 설치 셀을 먼저 실행하세요.")
    return str(python)


def run_stage4(*, mode, step, policy, envs, episodes, seconds, save_every, seed,
               preview_rounds, accept_eula, scoop_policy=None, show_training=False,
               train_speed=100.0, preview_speed=1.0):
    preview = mode == "preview"
    if mode not in ("train", "preview") or step not in ("4A-1", "4A-2", "4A-3", "4A-4", "4A-5", "4B-1", "4B-2"):
        raise ValueError("MODE와 4단계 STEP 값을 확인하세요.")
    dump = step.startswith("4B")
    args = [_isaac_python(), "-u", "-m", "Experiments.IsaacPivot.train", "--step", step,
            "--envs", str(1 if preview else envs), "--episodes", str(preview_rounds if preview else episodes),
            "--seed", str(seed), "--seconds", str(seconds),
            "--time-scale", str(preview_speed if preview else train_speed)]
    primary = _policy_file(policy, "dump" if dump else "scoop") if preview or policy else None
    if preview:
        args.extend(["--viewer", "--preview", str(primary)])
    else:
        args.extend(["--save-every", str(save_every)])
        if show_training:
            args.append("--viewer")
        if primary:
            args.extend(["--resume", str(primary)])
    if dump:
        # The trainer also discovers the frozen child next to an Isaac run/checkpoint.
        run = primary.parent if primary else None
        if run and run.parent.name == "checkpoints":
            run = run.parent.parent
        if scoop_policy or not run or not (run / "children/scoop/policy.bin").is_file():
            args.extend(["--scoop-policy", str(_policy_file(scoop_policy, "준비 굴착용 scoop (4A-5)"))])

    _run_isaac(args, accept_eula, None if preview else ROOT / "UserSettings/IsaacWorksite/runs" / step)


def run_grain_demo(*, viewer=True, rounds=1, time_scale=1.0, accept_eula=False):
    if type(rounds) is not int or rounds < 1:
        raise ValueError("ROUNDS에 1 이상의 정수를 입력하세요.")
    if not math.isfinite(time_scale) or time_scale <= 0:
        raise ValueError("SPEED에 0보다 큰 유한한 배속을 입력하세요.")
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + uuid4().hex[:8]
    folder = ROOT / "UserSettings/IsaacWorksite/grain-tests" / name
    args = [_isaac_python(), "-u", "-m", "Experiments.IsaacPivot.grain_demo",
            "--rounds", str(rounds), "--time-scale", str(time_scale), "--output-dir", str(folder)]
    if viewer:
        args.append("--viewer")
    if _run_isaac(args, accept_eula, console_path=folder / "isaac.log"):
        metrics = folder / "metrics.json"
        results = json.loads(metrics.read_text(encoding="utf-8")) if metrics.is_file() else []
        if len(results) != rounds or not all(r["verified"] for r in results):
            raise RuntimeError(f"입자 실험을 완료하지 못했습니다. 실행 기록을 확인하세요. {folder}")
        print(f"입자 실험 결과  {metrics}", flush=True)
        return metrics


def _run_isaac(args, accept_eula, result_dir=None, console_path=None):
    env = os.environ.copy()
    if not accept_eula and env.get("OMNI_KIT_ACCEPT_EULA", "").strip().lower() not in {"yes", "y", "1"}:
        print("NVIDIA Omniverse 이용약관 https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html")
        if input("이번 실행에 이용약관을 적용할까요? (Yes/No) ").strip().lower() not in {"yes", "y"}:
            return
    # Kit's separate interpreter cannot import the notebook kernel's inline matplotlib backend.
    env.update(OMNI_KIT_ACCEPT_EULA="YES", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    print(subprocess.list2cmdline(args), flush=True)
    if result_dir is not None:
        print(f"학습 결과 폴더  {result_dir}", flush=True)
    if console_path is None:
        with subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                raise
    else:
        # Kit's Windows helpers can inherit stdout past the viewer's lifetime.
        # Tail a regular log and finish as soon as this viewer exits.
        console_path.parent.mkdir(parents=True)
        with console_path.open("wb") as writer, console_path.open(encoding="utf-8", errors="replace") as reader:
            with subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=writer,
                                  stderr=subprocess.STDOUT) as process:
                try:
                    while process.poll() is None:
                        print(reader.read(), end="", flush=True)
                        sleep(.25)
                    print(reader.read(), end="", flush=True)
                    code = process.returncode
                except KeyboardInterrupt:
                    process.terminate()
                    raise
    if code:
        raise RuntimeError(f"Isaac이 종료 코드 {code}로 중단됐습니다. 위 실행 로그를 확인하세요.")
    return True
