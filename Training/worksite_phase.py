"""Shared launcher for the numbered worksite notebooks. Unity owns rewards and PPO."""

import json
from pathlib import Path
import struct
import subprocess


WORKSITE_VERSION = 3
STAGES = ("drive", "pivot", "move", "scoop", "dump")
STEP_GROUP = dict(zip(STAGES, ("1", "2", "3", "4A", "4B")))
FINAL_PHASE = dict(zip(STAGES, (2, 3, 1, 5, 2)))


def passed_checkpoint(project, stage, phase):
    runs = project / "UserSettings" / "WorksiteRuns"
    # The trainer publishes a snapshot by renaming its .pending directory.
    histories = (path for path in runs.glob(f"*/{stage}/checkpoints/episode-*/run.json")
                 if path.parent.name.partition("-")[2].isdigit())
    for history in sorted(histories, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        number = int(history.parent.name.partition("-")[2])
        info = json.loads(history.read_text(encoding="utf-8-sig"))
        passed = info.get("phasePassedAt") or []
        if (info.get("worksiteVersion") != WORKSITE_VERSION or info.get("stage") != stage
                or len(passed) < phase or passed[phase - 1] != number):
            continue
        policy = history.with_name("policy.bin")
        if policy.is_file() and history.with_name("episodes.csv").is_file():
            return policy
    raise FileNotFoundError(
        f"version3 {STEP_GROUP[stage]}-{phase} 통과 체크포인트가 없습니다. 이전 단계를 실행하거나 "
        f"설정 셀에 직접 policy.bin 경로를 지정하세요.\n검색 폴더  {runs}"
    )


def checkpoint_info(project, value, stage):
    path = (project / Path(value).expanduser()).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{stage} 체크포인트를 찾을 수 없습니다.\n{path}")
    # V3 move also has a new signature: the two options now delegate to 27-command experts.
    with path.open("rb") as source:
        header = source.read(24)
    if len(header) == 24:
        signature, inputs, episode, actions = struct.unpack("<iii8xi", header)
        expected_actions = 2 if stage == "move" else 27
        if (signature == 0x33535740 + STAGES.index(stage) and inputs == 158
                and episode >= 0 and actions == expected_actions):
            return path, episode
    raise ValueError(f"version3 통합 작업장의 {stage} 체크포인트를 선택하세요.\n{path}")


def prepare_phase(project, stage, phase, *, episodes, resume_from=None, drive=None,
                  pivot=None, scoop=None, workers=4, batch_size=16, seconds=60,
                  time_scale=100, seed=42, eval_every=200, eval_episodes=20, rebuild=False):
    """Resolve all inputs now so the training cell uses exactly the files shown here."""
    project = Path(project).resolve()
    launcher = project / "Train-WorksitePPO.ps1"
    if not launcher.is_file():
        raise FileNotFoundError(f"프로젝트 폴더를 확인하세요.\n{launcher}")
    if stage not in STAGES or not 1 <= phase <= FINAL_PHASE[stage]:
        raise ValueError(f"지원하지 않는 학습 단계입니다. {stage}/{phase}")
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-File", str(launcher),
               "-Stage", stage, "-Phase", str(phase), "-Episodes", str(episodes), "-Workers", str(workers),
               "-BatchSize", str(batch_size), "-EpisodeSeconds", str(seconds), "-TimeScale", str(time_scale),
               "-Seed", str(seed), "-EvalEvery", str(eval_every), "-EvalEpisodes", str(eval_episodes)]
    if rebuild:
        command.append("-Rebuild")
    starting_episode = 0
    source_manifest = {}
    print(f"version3 | 선택한 학습  {STEP_GROUP[stage]}-{phase} ({stage})")
    if resume_from == "previous":
        if phase == 1:
            raise ValueError("첫 항목은 RESUME_FROM=None 또는 기존 가중치 경로로 시작하세요.")
        resume_from = passed_checkpoint(project, stage, phase - 1)
    if resume_from is not None:
        path, starting_episode = checkpoint_info(project, resume_from, stage)
        if not path.with_name("episodes.csv").is_file():
            raise FileNotFoundError(f"이어 학습용 episodes.csv를 체크포인트 옆에 두세요.\n{path.parent}")
        info_path = path.with_name("run.json")
        if info_path.is_file():
            source_manifest = json.loads(info_path.read_text(encoding="utf-8-sig"))
        command.extend(["-ResumeFrom", str(path)])
        print(f"이어받는 정책  {path}  (누적 {starting_episode:,}회)")
    else:
        print("초기 정책  새 가중치")
    if episodes <= starting_episode:
        raise ValueError(f"EPISODES는 누적 목표입니다. 현재 {starting_episode:,}회보다 크게 지정하세요.")

    dependencies = {"move": {"drive": drive, "pivot": pivot}, "dump": {"scoop": scoop}}
    for child, value in dependencies.get(stage, {}).items():
        if value == "passed":
            # A resumed manager keeps the same frozen children, even if another run has since passed.
            value = source_manifest.get(child) or passed_checkpoint(project, child, FINAL_PHASE[child])
        if value is None:
            raise ValueError(f"{child.upper()}에 'passed' 또는 해당 정책 파일 경로를 지정하세요.")
        child_path, child_episode = checkpoint_info(project, value, child)
        command.extend(["-" + child.capitalize(), str(child_path)])
        print(f"고정 {child} 정책  {child_path}  (누적 {child_episode:,}회)")
    print(f"학습 회차  {starting_episode + 1:,}~{episodes:,} | 워커 {workers} | 배속 {time_scale}배")
    metric = "차체 도달 성공률" if (stage, phase) == ("drive", 1) else "선택 항목 평균 달성도"
    print(f"평가  매 {eval_every}회 및 상한에서 {eval_episodes}판 | {metric} 80% 이상에서 통과")
    return command


def train_phase(command):
    """Stream the launcher's exact CSV and checkpoint paths into the notebook output."""
    launcher = Path(command[command.index("-File") + 1])
    with subprocess.Popen(command, cwd=launcher.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError("위에 출력된 Unity 로그에서 오류를 확인하세요.")
        except KeyboardInterrupt:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            raise
