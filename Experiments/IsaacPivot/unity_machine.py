"""Read the saved ZX120 mass and angular drive settings from the Unity text prefab."""

import math
from pathlib import Path
import re


PREFAB = Path(__file__).resolve().parents[2] / "Assets/Prefab/zx120.prefab"
DRIVEN_LINKS = ("boom_link", "arm_link", "bucket_link", "body_link")
MASS_LINKS = ("zx120", "base_link", *DRIVEN_LINKS, "bucket_inner", "bucket_end_link")


def read_machine(path=PREFAB):
    # Unity component documents refer to their owning GameObject by fileID; neither
    # the document order nor the numerical fileIDs are an interface to the prefab.
    text = Path(path).read_text(encoding="utf-8-sig")
    blocks = re.split(r"(?m)^--- !u!\d+ &(-?\d+)\s*\n", text)
    documents = dict(zip(blocks[1::2], blocks[2::2], strict=True))
    owners = {}
    for fid, block in documents.items():
        if block.startswith("GameObject:\n"):
            name = re.search(r"(?m)^  m_Name: (.*)$", block)
            if name and name[1] in MASS_LINKS:
                owners[fid] = name[1]

    masses, drives = {}, {}
    for block in documents.values():
        if not block.startswith(("Rigidbody:\n", "ArticulationBody:\n")):
            continue
        owner = re.search(r"(?m)^  m_GameObject: \{fileID: (-?\d+)\}$", block)
        name = owners.get(owner[1]) if owner else None
        if name is None:
            continue
        if name in masses:
            raise ValueError(f"{path}: ambiguous physics component on {name}.")
        if name == "zx120" and not block.startswith("Rigidbody:\n"):
            raise ValueError(f"{path}: expected a Rigidbody on zx120.")
        if name != "zx120" and (not block.startswith("ArticulationBody:\n") or "  m_Enabled: 1\n" not in block):
            raise ValueError(f"{path}: expected an enabled ArticulationBody on {name}.")
        mass = re.search(r"(?m)^  m_Mass: (\S+)$", block)
        if not mass or not 0 < float(mass[1]) < math.inf:
            raise ValueError(f"{path}: invalid mass on {name}.")
        masses[name] = float(mass[1])
        if name in DRIVEN_LINKS:
            twist = 2 if name == "body_link" else 1
            if f"  m_Twist: {twist}\n" not in block or "  m_ArticulationJointType: 2\n" not in block:
                raise ValueError(f"{path}: {name} requires a {'free' if twist == 2 else 'limited'} revolute joint.")
            drive = re.search(r"(?m)^  m_XDrive:\n((?:    [^\n]+\n)+)", block)
            if drive is None:
                raise ValueError(f"{path}: missing X drive on {name}.")
            fields = dict(line.strip().split(": ", 1) for line in drive[1].splitlines())
            required = ("lowerLimit", "upperLimit", "stiffness", "damping", "forceLimit")
            if not set(required).issubset(fields) or fields.get("driveType") != "0":
                raise ValueError(f"{path}: unsupported X drive on {name}.")
            values = {field: float(fields[field]) for field in required}
            if (not all(map(math.isfinite, values.values())) or values["stiffness"] < 0 or
                    values["damping"] < 0 or values["forceLimit"] <= 0 or
                    name != "body_link" and values["lowerLimit"] >= values["upperLimit"]):
                raise ValueError(f"{path}: invalid angular drive values on {name}.")
            drives[name] = values
    if missing := set(MASS_LINKS).difference(masses):
        raise ValueError(f"{path}: missing ZX120 physics components: {sorted(missing)}")
    return masses, drives
