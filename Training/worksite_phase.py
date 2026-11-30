"""Shared launcher for the numbered worksite notebooks. Unity owns rewards and PPO."""

import json
from pathlib import Path
import struct
import subprocess


WORKSITE_VERSION = 3
EVALUATION_EPISODES = 100
EVALUATION_RULE = "worksite-mean95-and-success95-of100-v1"
PIVOT_EVALUATION_RULE = "worksite-mean95-and-success95-of100-pivot-rear-v2"
SCOOP_HOLD_RULE = "retained-a-volume-2s-v1"
STAGES = ("drive", "pivot", "move", "scoop", "dump")
STEP_GROUP = dict(zip(STAGES, ("1", "2", "3", "4A", "4B")))
FINAL_PHASE = dict(zip(STAGES, (2, 3, 1, 5, 2)))


def passed_checkpoint(project, stage, phase):
    runs = project / "UserSettings" / "WorksiteRuns"
    rule = PIVOT_EVALUATION_RULE if stage == "pivot" else EVALUATION_RULE
    # The trainer publishes a snapshot by renaming its .pending directory.
    histories = (path for path in runs.glob(f"*/{stage}/checkpoints/episode-*/run.json")
                 if path.parent.name.partition("-")[2].isdigit())
    for history in sorted(histories, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        number = int(history.parent.name.partition("-")[2])
        info = json.loads(history.read_text(encoding="utf-8-sig"))
        passed = info.get("phasePassedAt") or []
        if (info.get("worksiteVersion") != WORKSITE_VERSION or info.get("evaluationRule") != rule
                or info.get("stage") != stage
                or len(passed) < phase or passed[phase - 1] != number):
            continue
        if stage == "scoop" and phase == 5 and info.get("scoopHoldRule") != SCOOP_HOLD_RULE:
            continue
        policy = history.with_name("policy.bin")
        if policy.is_file() and history.with_name("episodes.csv").is_file():
            return policy
    raise FileNotFoundError(
        f"version3 {STEP_GROUP[stage]}-{phase}에 현재 100판 평가 기준으로 통과한 체크포인트가 없습니다. 이전 단계를 실행하거나 "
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
                  time_scale=100, seed=42, eval_every=200, eval_episodes=EVALUATION_EPISODES, rebuild=False):
    """Resolve all inputs now so the training cell uses exactly the files shown here."""
    project = Path(project).resolve()
    launcher = project / "Train-WorksitePPO.ps1"
    if not launcher.is_file():
        raise FileNotFoundError(f"프로젝트 폴더를 확인하세요.\n{launcher}")
    if stage not in STAGES or not 1 <= phase <= FINAL_PHASE[stage]:
        raise ValueError(f"지원하지 않는 학습 단계입니다. {stage}/{phase}")
    if eval_episodes != EVALUATION_EPISODES:
        raise ValueError(f"현재 단계 통과 평가는 {EVALUATION_EPISODES}판입니다. 노트북 설정 셀에서 "
                         f"EVAL_EPISODES = {EVALUATION_EPISODES}으로 바꾼 뒤 다시 실행하세요.")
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
        rule = PIVOT_EVALUATION_RULE if stage == "pivot" else EVALUATION_RULE
        if source_manifest.get("evaluationRule") != rule:
            print("이전 평가 규격의 가중치와 누적 회차를 이어받습니다. 단계 통과 여부는 새 기준으로 다시 평가합니다.")
        command.extend(["-ResumeFrom", str(path)])
        print(f"이어받는 정책  {path}  (누적 {starting_episode:,}회)")
    else:
        print("초기 정책  새 가중치")
    if episodes <= starting_episode:
        raise ValueError(f"EPISODES는 누적 목표입니다. 현재 {starting_episode:,}회보다 크게 지정하세요.")

    dependencies = {"move": {"drive": drive, "pivot": pivot}, "dump": {"scoop": scoop}}
    for child, value in dependencies.get(stage, {}).items():
        if value == "passed":
            # A resumed manager keeps its frozen children only for a matching evaluation rule.
            inherited = source_manifest.get(child) if source_manifest.get("evaluationRule") == EVALUATION_RULE else None
            if child == "scoop" and source_manifest.get("scoopHoldRule") != SCOOP_HOLD_RULE:
                inherited = None
            value = inherited or passed_checkpoint(project, child, FINAL_PHASE[child])
        if value is None:
            raise ValueError(f"{child.upper()}에 'passed' 또는 해당 정책 파일 경로를 지정하세요.")
        child_path, child_episode = checkpoint_info(project, value, child)
        command.extend(["-" + child.capitalize(), str(child_path)])
        print(f"고정 {child} 정책  {child_path}  (누적 {child_episode:,}회)")
    print(f"학습 회차  {starting_episode + 1:,}~{episodes:,} | 워커 {workers} | 배속 {time_scale}배")
    print(f"평가  매 {eval_every}회 및 상한에서 독립 평가 {EVALUATION_EPISODES}판 | "
          "평균 단계 달성도 95% 이상이고 실제 성공도 95판 이상이면 통과")
    return command


def train_phase(command):
    """Stream the launcher's exact CSV and checkpoint paths into the notebook output."""
    launcher = Path(command[command.index("-File") + 1])
    run_dir = None
    with subprocess.Popen(command, cwd=launcher.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith("WORKSITE RUN "):
                    run_dir = Path(line[len("WORKSITE RUN "):].strip())
            if process.wait():
                raise RuntimeError("위에 출력된 Unity 로그에서 오류를 확인하세요.")
        except KeyboardInterrupt:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            raise
    return run_dir
