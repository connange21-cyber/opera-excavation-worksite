"""Attach A3C hooks to the private build's copy of the ordinary Worksite worker."""

from pathlib import Path


def stage_worker(path: Path) -> None:
    """Call after copying the original WorksitePpoWorker.cs into the build project."""
    with path.open(encoding="utf-8", newline="") as src:
        text = src.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    hooks = (
        ("public sealed class WorksitePpoWorker : MonoBehaviour",
         "public sealed partial class WorksitePpoWorker : MonoBehaviour"),
        ("            Directory.CreateDirectory(worker.mailbox);",
         "            Directory.CreateDirectory(worker.mailbox);\n            worker.ConfigureA3C(args);"),
        ('        bool combined = settings.stage == "combined";',
         '        BeginA3CEpisode(settings);\n        bool combined = settings.stage == "combined";'),
        ("        try { Advance(Time.fixedDeltaTime); }",
         "        try { Advance(Time.fixedDeltaTime); }\n"
         "        catch (OperationCanceledException) when (a3cRolloutSteps > 0) { StopA3CWorker(); }"),
        ("                lastChoice = policy.Decide(observations);",
         "                SendCompletedA3CRollout();\n                lastChoice = policy.Decide(observations);"),
        ('            WorksiteRollout.Write(Path.Combine(mailbox, "result.bin"), job, trajectory,',
         '            if (A3CTraining) SendA3CChunk(true, 0f);\n'
         '            else WorksiteRollout.Write(Path.Combine(mailbox, "result.bin"), job, trajectory,')
    )
    for anchor, replacement in hooks:
        if text.count(anchor) != 1:
            raise ValueError(f"{path.name}: expected one A3C hook location: {anchor.strip()}")
        text = text.replace(anchor, replacement.replace("\n", newline), 1)
    with path.open("w", encoding="utf-8", newline="") as dst:
        dst.write(text)
