"""Connect the private APPO player to the production Worksite physics loop."""

from pathlib import Path


def stage_worker(path: Path) -> None:
    """Patch the copied worker only; stop the build if a hook no longer matches."""
    with path.open(encoding="utf-8", newline="") as src:
        text = src.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    hooks = (
        ("public sealed class WorksitePpoWorker : MonoBehaviour",
         "public sealed partial class WorksitePpoWorker : MonoBehaviour"),
        ("            Directory.CreateDirectory(worker.mailbox);",
         "            Directory.CreateDirectory(worker.mailbox);\n            worker.ConfigureAppo(args);"),
        ('        bool combined = settings.stage == "combined";',
         '        BeginAppoEpisode(settings);\n        bool combined = settings.stage == "combined";'),
        ("        try { Advance(Time.fixedDeltaTime); }",
         "        try { Advance(Time.fixedDeltaTime); }\n"
         "        catch (OperationCanceledException) when (appoSteps > 0) { stopping = true; Application.Quit(0); }"),
        ("                lastChoice = policy.Decide(observations);",
         "                SendReadyAppoSegment();\n                lastChoice = policy.Decide(observations);"),
        ('            WorksiteRollout.Write(Path.Combine(mailbox, "result.bin"), job, trajectory,',
         '            if (AppoTraining) SendAppoSegment(true);\n'
         '            else WorksiteRollout.Write(Path.Combine(mailbox, "result.bin"), job, trajectory,'),
    )
    for anchor, replacement in hooks:
        if text.count(anchor) != 1:
            raise ValueError(f"{path.name}: expected a single APPO hook at {anchor.strip()}")
        text = text.replace(anchor, replacement.replace("\n", newline), 1)
    with path.open("w", encoding="utf-8", newline="") as dst:
        dst.write(text)
