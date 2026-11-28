"""Build the experimental Windows player from a private, incrementally imported Unity project."""

from contextlib import contextmanager
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import stat
import subprocess
from uuid import uuid4

from .stage_worker import stage_worker

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CACHE = PROJECT / "Library/WorksiteAPPOTestProject"
LOGS = PROJECT / "Logs/WorksiteAPPOTest"
OVERLAY = HERE / "Overlay~"
RESOLUTION = PROJECT / "Library/PackageManager/projectResolution.json"
SENSOR = "com.frj.unity-sensors"


@contextmanager
def _locked():
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "build.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("다른 노트북에서 APPO 플레이어를 빌드하고 있습니다.") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_changed(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.chmod(stat.S_IWRITE)
        path.write_bytes(data)


def _source_id():
    digest = hashlib.sha256()
    for path in (HERE / "build_player.py", HERE / "stage_worker.py", RESOLUTION,
                 *sorted(p for p in OVERLAY.rglob("*") if p.is_file())):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    for folder in ("Assets", "Packages", "ProjectSettings"):
        for path in sorted((PROJECT / folder).rglob("*")):
            if path.is_file():
                info = path.stat()
                digest.update(f"{path.relative_to(PROJECT)}|{info.st_size}|{info.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:20]


def _prepare_inputs():
    # Mirror only managed project inputs. Unity owns the import cache under Library.
    marker = CACHE / ".worksite-appo-build-cache"
    if CACHE.exists() and not marker.is_file():
        raise RuntimeError(f"APPO 빌드 폴더 표시가 없습니다. {CACHE}")
    CACHE.mkdir(parents=True, exist_ok=True)
    marker.touch()
    packages = _read_json(RESOLUTION)["outputs"].values()
    manifest = _read_json(PROJECT / "Packages/manifest.json")
    sensor_path = next(Path(p["resolvedPath"]) for p in packages if p["name"] == SENSOR)
    for package in packages:
        name = package["name"]
        if name == SENSOR:
            manifest["dependencies"].pop(name, None)
        elif not name.startswith("com.unity.modules.") and package.get("resolvedPath"):
            path = Path(package["resolvedPath"])
            if not (path / "package.json").is_file():
                raise FileNotFoundError(f"Unity 패키지 경로를 확인하세요. {path}")
            manifest["dependencies"][name] = "file:" + path.as_posix()
    sensor_dest = CACHE / "Packages" / SENSOR
    sources = [(PROJECT / "Assets", CACHE / "Assets"),
               (PROJECT / "ProjectSettings", CACHE / "ProjectSettings"), (sensor_path, sensor_dest)]
    for source, dest in sources:
        wanted = set()
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            wanted.add(relative)
            target = dest / relative
            old = target.stat() if target.exists() else None
            new = path.stat()
            if old and (old.st_size, old.st_mtime_ns) == (new.st_size, new.st_mtime_ns):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if old:
                target.chmod(stat.S_IWRITE)
            shutil.copy2(path, target)
        for target in dest.rglob("*"):
            if target.is_file() and target.relative_to(dest) not in wanted:
                if not target.resolve().is_relative_to(CACHE.resolve()):
                    raise RuntimeError(f"APPO 빌드 폴더 밖의 파일입니다. {target}")
                target.chmod(stat.S_IWRITE)
                target.unlink()
    asmdef = sensor_dest / "Editor/UnitySensorsEditor.asmdef"
    definition = _read_json(asmdef)
    definition["includePlatforms"] = ["Editor"]
    _write_changed(asmdef, json.dumps(definition, indent=2).encode())
    _write_changed(CACHE / "Packages/manifest.json", json.dumps(manifest, indent=2).encode())


def unity_editor():
    version = (PROJECT / "ProjectSettings/ProjectVersion.txt").read_text().splitlines()[0].split()[1]
    editor = Path(os.environ["ProgramFiles"]) / "Unity/Hub/Editor" / version / "Editor/Unity.exe"
    if not editor.is_file():
        raise FileNotFoundError(editor)
    return editor


def build_player():
    if not RESOLUTION.is_file():
        raise FileNotFoundError("Unity Hub에서 프로젝트를 한 번 열어 패키지 임포트를 완료하세요.")
    player = PROJECT / "Builds/WorksiteAPPOTest" / _source_id() / "WorksiteAPPOTest.exe"
    ready = player.with_suffix(".ready")
    if player.is_file() and ready.is_file():
        return player
    with _locked():
        if player.is_file() and ready.is_file():
            return player
        _prepare_inputs()
        net = CACHE / "Assets/Scripts/DigOnlyPpoPolicy.cs"
        original = net.read_bytes()
        declaration = b"public sealed class DigOnlyPpoPolicy"
        if original.count(declaration) != 1:
            raise ValueError(f"정책 클래스 선언을 확인하세요. {net}")
        _write_changed(net, original.replace(declaration, b"public sealed partial class DigOnlyPpoPolicy"))
        stage_worker(CACHE / "Assets/Scripts/WorksitePpoWorker.cs")
        for path in OVERLAY.rglob("*"):
            if path.is_file():
                _write_changed(CACHE / path.relative_to(OVERLAY), path.read_bytes())
        log = LOGS / f"build-{uuid4().hex}.log"
        print(f"APPO 전용 Unity 플레이어 빌드 중 | {log}", flush=True)
        command = [unity_editor(), "-batchmode", "-nographics", "-quit", "-projectPath", CACHE,
                   "-executeMethod", "WorksitePpoWorkerBuild.Build", "-worksitePlayer", player, "-logFile", log]
        result = subprocess.run(command, cwd=PROJECT, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode or not player.is_file():
            raise RuntimeError(f"APPO 플레이어 빌드 실패 (코드 {result.returncode}). Unity 로그 {log}")
        ready.touch()
    return player
