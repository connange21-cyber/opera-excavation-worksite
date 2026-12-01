"""Launch the numbered FEE notebooks for Isaac and Unity."""

from datetime import datetime
import json
from pathlib import Path
from runpy import run_path
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
_shared = run_path(str(ROOT / "Training/isaac_soil_notebook.py"))
_isaac_python, _run_isaac, _policy_file = (_shared[k] for k in ("_isaac_python", "_run_isaac", "_policy_file"))
RESULTS = ROOT / "UserSettings/WorksiteFEE"
STAGES = {
    "1-1": "drive", "1-2": "drive", "2-1": "pivot",
    "3-1": "move", **{f"4A-{i}": "scoop" for i in range(1, 7)}, "4B-1": "dump", "5-1": "final",
}
FINAL_SOURCES = {"move": ("3-1", ("drive", "pivot")), "dump": ("4B-1", ("scoop",))}


def _new_folder(parent):
    return parent / (datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + uuid4().hex[:8])


def _settings_arg(path):
    if path is None:
        return []
    path = (ROOT / Path(path).expanduser()).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"설정 JSON 파일을 선택하세요. {path}")
    return ["--fee-settings", str(path)]


def _latest_fee_policy(step, dependencies=()):
    folders = sorted((RESULTS / "runs" / step).glob("*/policy.bin"), reverse=True)
    for policy in folders:
        folder = policy.parent
        if (folder / "fee-settings.json").is_file() and all(
            (folder / "children" / name / "policy.bin").is_file() for name in dependencies
        ):
            numbered = []
            for checkpoint in (folder / "checkpoints").glob("episode-*/policy.bin"):
                episode = checkpoint.parent.name.removeprefix("episode-")
                if episode.isdecimal():
                    numbered.append((int(episode), checkpoint))
            return max(numbered)[1] if numbered else policy
    return None


def _latest_final_child(stage):
    return _latest_fee_policy(*FINAL_SOURCES[stage])


def run_unity_scoop(*, policy=None, additional_episodes=1000, workers=4, batch_size=16,
                    seconds=120, speed=100, seed=42, save_every=100, eval_every=0, settings=None,
                    rebuild=False):
    """Fine-tune an Isaac or Unity FEE scoop policy in the Unity 4A-5 environment."""
    source = _unity_scoop_source(policy)
    return _run_unity_fee("scoop", 5, source, None, additional_episodes, workers, batch_size,
                          seconds, speed, seed, save_every, eval_every, settings, rebuild)


def _unity_scoop_source(policy):
    isaac_runs = RESULTS / "runs/4A-5"
    initialdir = isaac_runs if isaac_runs.is_dir() else ROOT / "Training/WorksiteFEE/Examples/scoop"
    return _policy_file(policy, "4A-5 FEE scoop", initialdir=initialdir)


def run_unity_scoop_deliver(*, policy=None, additional_episodes=1000, workers=4, batch_size=16,
                            seconds=60, speed=100, seed=42, save_every=100, eval_every=0, settings=None,
                            rebuild=False):
    """Fine-tune one FEE scoop policy across all of Unity 4A-6."""
    if policy is None:
        policy = _latest_fee_policy("4A-6")
    runs = RESULTS / "runs/4A-6"
    initialdir = runs if runs.is_dir() else ROOT / "Training/WorksiteFEE/Examples/scoop"
    source = _policy_file(policy, "4A-6 FEE scoop", initialdir=initialdir)
    return _run_unity_fee("scoop", 6, source, None, additional_episodes, workers, batch_size,
                          seconds, speed, seed, save_every, eval_every, settings, rebuild)


def run_unity_dump(*, scoop_policy=None, policy=None, additional_episodes=1000, workers=4, batch_size=16,
                   seconds=120, speed=100, seed=42, save_every=100, eval_every=0, settings=None,
                   rebuild=False):
    """Train a new FEE dump policy or continue it with a frozen 4A-5 scoop."""
    source = _policy_file(policy, "4B-1 FEE dump") if policy is not None else None
    # On resume the player can reuse children/scoop/policy.bin from the source run.
    scoop = _unity_scoop_source(scoop_policy) if scoop_policy is not None or source is None else None
    return _run_unity_fee("dump", 1, source, scoop, additional_episodes, workers, batch_size,
                          seconds, speed, seed, save_every, eval_every, settings, rebuild)


def _run_unity_fee(stage, phase, source, scoop, additional_episodes, workers, batch_size,
                   seconds, speed, seed, save_every, eval_every, settings, rebuild):
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned",
               "-File", str(ROOT / "Train-WorksitePPO.ps1"), "-Fee", "-Stage", stage, "-Phase", str(phase),
               "-AdditionalEpisodes", str(additional_episodes),
               "-Workers", str(workers), "-BatchSize", str(batch_size), "-EpisodeSeconds", str(seconds),
               "-TimeScale", str(speed), "-Seed", str(seed), "-SaveEvery", str(save_every),
               "-EvalEvery", str(eval_every)]
    if source is not None:
        command.extend(["-ResumeFrom", str(source)])
    if scoop is not None:
        command.extend(["-Scoop", str(scoop)])
    if settings is not None:
        command.extend(["-FeeSettings", str((ROOT / Path(settings).expanduser()).resolve(strict=True))])
    if rebuild:
        command.append("-Rebuild")
    train_phase = run_path(str(ROOT / "Training/worksite_phase.py"))["train_phase"]
    run_dir = train_phase(command)
    if run_dir is None or not all((run_dir / name).is_file() for name in ("policy.bin", "episodes.csv", "fee-settings.json")):
        raise RuntimeError(f"Unity 학습 결과를 확인하세요. 실행 폴더  {run_dir}")
    print(f"Unity 학습 정책  {run_dir / 'policy.bin'}\n회차별 결과  {run_dir / 'episodes.csv'}", flush=True)
    return run_dir


def run_stage(*, step, mode="train", policy=None, children=None, envs=4, episodes=1000,
              save_every=100, seconds=60, seed=42, speed=100., preview_rounds=3, preview_speed=1.,
              preview_soil=None, viewer=False, grains=32, settings=None, accept_eula=False, auto_advance=False):
    if step in ("2-2", "2-3"):
        raise ValueError('FEE 2단계는 목적지 방향 정렬 한 단계입니다. STEP을 "2-1"로 설정하세요.')
    if step == "4B-2":
        raise ValueError('FEE 성토 단계가 통합되었습니다. STEP을 "4B-1"로 설정하세요. 기존 FEE dump .bin도 사용할 수 있습니다.')
    if step not in STAGES or mode not in ("train", "preview"):
        raise ValueError("STEP과 MODE를 확인하세요.")
    stage = STAGES[step]
    preview = mode == "preview"
    curriculum = auto_advance and not preview
    if curriculum and (stage != "scoop" or step == "4A-6"):
        raise ValueError("자동 승급을 사용하려면 STEP을 4A-1부터 4A-5 중에서 선택하세요.")
    if step == "4A-6" and not preview and policy is None:
        init_dir = RESULTS / "runs" / "4A-5"
        policy = _policy_file(_latest_fee_policy("4A-5"), "4A-5 FEE", initialdir=init_dir)
    primary = _policy_file(policy, f"FEE {stage}") if preview or policy else None
    folder = _new_folder(RESULTS / "launches" / step)
    receipt = folder / "completed.json"
    command = [_isaac_python(), "-u", "-m", "Experiments.IsaacPivot.train", "--fee", "--step", step,
               "--envs", str(1 if preview else envs), "--episodes", str(preview_rounds if preview else episodes),
               "--time-scale", str(preview_speed if preview else speed), "--seconds", str(seconds),
               "--save-every", str(save_every), "--seed", str(seed), "--grains", str(grains),
               "--receipt", str(receipt), *_settings_arg(settings)]
    if preview and preview_soil is not None:
        unit_weight, cohesion, friction = preview_soil
        command.extend(["--preview-soil", str(unit_weight), str(cohesion), str(friction)])
    if curriculum:
        command.append("--auto-advance")
    if viewer or preview:
        command.append("--viewer")
    if primary:
        command.extend(["--preview" if preview else "--resume", str(primary)])
    run = primary.parent if primary else None
    if run and run.parent.name == "checkpoints":
        run = run.parent.parent
    children = children or {}
    required = {"move": ("drive", "pivot"), "dump": ("scoop",), "final": ("move", "dump")}.get(stage, ())
    for child in required:
        explicit = children.get(child)
        if explicit or not (run and (run / "children" / child / "policy.bin").is_file()):
            if stage == "final" and explicit is None:
                explicit = _latest_final_child(child)
            command.extend([f"--{child}-policy", str(_policy_file(explicit, f"FEE {child}"))])
    if stage == "final":
        for child in ("drive", "pivot", "scoop"):
            if children.get(child):
                command.extend([f"--{child}-policy", str(_policy_file(children[child], f"FEE {child}"))])
    if not _run_isaac(command, accept_eula, console_path=folder / "isaac.log"):
        return None
    saved = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
    done_key = "completed" if preview else "episodes_added"
    completed = saved.get(done_key)
    if curriculum:
        remaining_stages = 6 - int(step.split("-")[1])
        manifest = Path(saved.get("curriculum_file") or "")
        valid = (type(completed) is int and 0 < completed <= episodes * remaining_stages
                 and saved.get("stop_reason") in ("mastered", "episode_limit") and manifest.is_file())
    else:
        valid = completed == (preview_rounds if preview else episodes)
    if saved.get("mode") != mode or not valid:
        raise RuntimeError(f"이번 실행의 완료 기록을 확인할 수 없습니다. {folder / 'isaac.log'}")
    if preview:
        print(f"시연 {saved['completed']}판 중 성공 {saved['successes']}판", flush=True)
        if "blade_contact_seconds" in saved:
            force = saved.get("mean_blade_reaction_n")
            value = "— (날과 흙의 접촉 없음)" if force is None else f"{force:,.1f} N"
            print(f"날이 흙에 닿은 동안의 평균 반력  {value}")
        labels = (("mean_episode_reward", "판당 평균 보상", "+.3f", "점"),
                  ("mean_cut_a_l", "판당 평균 절토부 A 굴착량", ",.1f", " L"),
                  ("mean_fill_b_l", "판당 평균 성토부 B 순성토량", "+,.1f", " L"))
        for key, label, fmt, unit in labels:
            if saved.get(key) is not None:
                print(f"{label}  {saved[key]:{fmt}}{unit}")
        print(f"시연 결과 파일  {receipt}", flush=True)
        return saved
    result = Path(saved["run_dir"])
    if not all((result / name).is_file() for name in ("policy.bin", "episodes.csv")):
        raise RuntimeError(f"정책과 회차 기록을 확인하세요. {result}")
    if curriculum:
        reason = "4A-5까지 통과" if saved["stop_reason"] == "mastered" else "현재 단계의 학습 판수 한도 도달"
        print(f"{reason} | 전체 추가 {completed:,}판\n단계별 기록  {manifest}", flush=True)
    print(f"학습 결과  {result}", flush=True)
    return result


def verify_soils(*, seed=42, viewer=True, speed=1., settings=None, accept_eula=False):
    folder = _new_folder(RESULTS / "verification")
    command = [_isaac_python(), "-u", "-m", "Experiments.WorksiteFEE.verify", "--seed", str(seed),
               "--time-scale", str(speed), "--output-dir", str(folder), *_settings_arg(settings)]
    if viewer:
        command.append("--viewer")
    if not _run_isaac(command, accept_eula, console_path=folder / "isaac.log"):
        return None
    metrics = folder / "metrics.json"
    report = json.loads(metrics.read_text(encoding="utf-8")) if metrics.is_file() else {}
    if not (report.get("verified") and report.get("calibration", {}).get("verified")):
        raise RuntimeError(f"힘 센서 교정 또는 지반 비교 기준을 충족하지 못했습니다. {folder}")
    for row in report["soils"]:
        m = row["material"]
        print(f"{m['profile']}  c {m['cohesion_pa']/1000:.2f} kPa  φ {m['friction_deg']:.2f}°  "
              f"절토 {row['terrain_debit_l']:.1f} L  생성 {row['grains']}개  인양 {row['held_aloft']}개  "
              f"최대 날 반력 {row['max_measured_blade_n']/1000:.1f} kN")
    print(f"센서와 지반 검증 결과  {metrics}")
    return metrics


def verify_transport(*, seed=42, settings=None, accept_eula=False):
    folder = _new_folder(RESULTS / "verification")
    report_file = folder / "transport.json"
    command = [_isaac_python(), "-u", "-m", "Experiments.WorksiteFEE.check_soil_training",
               "--output", str(report_file), "--seed", str(seed), *_settings_arg(settings)]
    if not _run_isaac(command, accept_eula, console_path=folder / "isaac.log"):
        return None
    report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.is_file() else {}
    if not report.get("verified"):
        raise RuntimeError(f"굴착·운반·성토 비교 조건을 충족하지 못했습니다. {folder}")
    for i, material in enumerate(report["profiles"]):
        print(f"{material['profile']} | 생성 {report['created'][i]}개 | "
              f"인양 {report['max_carried_aloft'][i]}개 | B에 안착 {report['retained_a_in_b_l'][i]:.1f} L")
    return report_file


def compare_flat_cut(*, viewer=False, accept_eula=False):
    """Compare the same zero-cohesion, zero-friction strokes in fresh GPU scenes."""
    folder = _new_folder(RESULTS / "verification")
    reports = {}
    for name in ("before", "after"):
        trial = folder / name
        command = [_isaac_python(), "-u", "-m", "Experiments.WorksiteFEE.check_flat_cut",
                   "--output-dir", str(trial)]
        if name == "before":
            command.append("--legacy")
        elif viewer:
            command.append("--viewer")
        if not _run_isaac(command, accept_eula, console_path=trial / "isaac.log"):
            return None
        reports[name] = json.loads((trial / "metrics.json").read_text(encoding="utf-8"))["results"]
    for before, after in zip(reports["before"], reports["after"], strict=True):
        print(f"{after['case']} | 굴착 {before['cut_l']:.2f} → {after['cut_l']:.2f} L | "
              f"최종 적재 {before['payload_l']:.2f} → {after['payload_l']:.2f} L | "
              f"최대 수직반력 {before['peak_ground_n']/1000:.2f} → {after['peak_ground_n']/1000:.2f} kN")
        if after["case"] == "flat_outside_A" and (
            after["cut_outside_l"] <= before["cut_outside_l"]
            or after["cut_a_l"] > .02 or min(before["peak_ground_n"], after["peak_ground_n"]) <= 1.
        ):
            raise RuntimeError(f"A 밖 평지에서 접촉 및 굴착 개선을 확인하지 못했습니다. {folder}")
    print(f"0.02초 간격 힘·토량 기록  {folder}")
    return folder


def replay_seed42_pickup(*, viewer=False, accept_eula=False, mound_height_scale=1.):
    """Replay Unity's mound stroke, then open the raised bucket and trace its clods."""
    folder = _new_folder(RESULTS / "verification")
    command = [_isaac_python(), "-u", "-m", "Experiments.WorksiteFEE.check_flat_cut",
               "--case", "mound_A", "--mound-height-scale", str(mound_height_scale),
               "--check-discharge" if mound_height_scale == 1. else "--record-discharge",
               "--output-dir", str(folder)]
    if viewer:
        command.append("--viewer")
    if not _run_isaac(command, accept_eula, console_path=folder / "isaac.log"):
        return None
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    result, discharge = report["results"][0], report["discharge"]
    print(f"시드 42 | 초기 흙더미 {result['initial_mound_l']:.1f} L | 굴착 {result['cut_l']:.2f} L | "
          f"인양 후 {result['payload_l']:.2f} L | "
          f"덤프 후 {discharge['final_payload_l']:.2f} L")
    print(f"입자별 궤적  {folder / 'grains.csv'}")
    return folder
