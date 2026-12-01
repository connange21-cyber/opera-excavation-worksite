"""Worksite v3 policies and their Unity BinaryWriter checkpoint format."""

from pathlib import Path
import os
import struct
import tempfile

import numpy as np
import torch
from torch import nn


OBSERVATIONS = 158
HIDDEN = 24
ACTIONS = 27
PIVOT_MAGIC = 0x33535741
STAGE_FORMATS = {
    "drive": (0x33535740, 27), "pivot": (PIVOT_MAGIC, 27), "move": (0x33535742, 2),
    "scoop": (0x33535743, 27), "dump": (0x33535744, 27),
}
FEE_OBSERVATIONS = 165
FEE_FORMATS = {stage: (0x46574540 + index, 2 if stage == "move" else 29)
               for index, stage in enumerate(("drive", "pivot", "move", "scoop", "dump"))}
FINAL_OBSERVATIONS = FEE_OBSERVATIONS + 4
FEE_FORMATS["final"] = (0x46574545, 2)
HEADER = struct.Struct("<4iIi")
HIDDEN_FLOATS = HIDDEN * (OBSERVATIONS + 1)
PARAMETERS = HIDDEN_FLOATS + (ACTIONS + 1) * (HIDDEN + 1)
CHECKPOINT_BYTES = HEADER.size + 3 * PARAMETERS * 4


class WorksitePolicy(nn.Module):
    """Worksite's shared tanh layer; the last output is the state value."""

    def __init__(self, stage, *, fee=False):
        super().__init__()
        formats = FEE_FORMATS if fee else STAGE_FORMATS
        if stage not in formats:
            raise ValueError(f"Unknown Worksite policy stage: {stage}")
        self.stage = stage
        self.magic, self.action_count = formats[stage]
        inputs = FINAL_OBSERVATIONS if stage == "final" else FEE_OBSERVATIONS if fee else OBSERVATIONS
        self.hidden = nn.Linear(inputs, HIDDEN)
        self.output = nn.Linear(HIDDEN, self.action_count + 1)
        # Fresh Unity policies start with equal probability for every action.
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, observations):
        outputs = self.output(self.hidden(observations).tanh())
        return outputs[..., :self.action_count], outputs[..., self.action_count]

    @property
    def parameter_count(self):
        return HIDDEN * (self.hidden.in_features + 1) + (self.action_count + 1) * (HIDDEN + 1)


class PivotPolicy(WorksitePolicy):
    def __init__(self):
        super().__init__("pivot")


@torch.no_grad()
def load_unity(path, policy):
    """Warm-start actor and critic weights. Return the source episode count."""
    path = Path(path)
    size = HEADER.size + 3 * policy.parameter_count * 4
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) < HEADER.size:
        raise ValueError(f"Incomplete Worksite checkpoint header: {path}")
    magic, inputs, episodes, updates, rng, actions = HEADER.unpack_from(data)
    if magic == 0x31535740 and actions == 3:
        raise ValueError(f"Legacy Worksite v1 drive checkpoint (3 actions): {path}. "
                         "Select a Unity Worksite v3 drive checkpoint (158 inputs, 27 actions).")
    if (magic, inputs, actions) != (policy.magic, policy.hidden.in_features, policy.action_count):
        version = "FEE" if policy.magic in {magic for magic, _ in FEE_FORMATS.values()} else "v3"
        raise ValueError(f"Expected Worksite {version} {policy.stage} ({policy.hidden.in_features} inputs, "
                         f"{policy.action_count} actions): {path}")
    if len(data) != size:
        raise ValueError(f"Expected a {size}-byte Worksite {policy.stage} policy: {path}")
    if episodes < 0 or updates < 0 or rng == 0:
        raise ValueError(f"Invalid Unity episode, optimizer step, or random state: {path}")
    vectors = np.frombuffer(data, dtype="<f4", offset=HEADER.size).reshape(3, policy.parameter_count)
    if not np.isfinite(vectors).all():
        raise ValueError(f"Non-finite Unity checkpoint parameters: {path}")

    weights = vectors[0]
    split = HIDDEN * (inputs + 1)
    for layer, flat in ((policy.hidden, weights[:split]), (policy.output, weights[split:])):
        # Unity interleaves the bias after the weights of each neuron.
        rows = flat.reshape(layer.out_features, layer.in_features + 1)
        layer.weight.copy_(torch.from_numpy(rows[:, :-1].copy()))
        layer.bias.copy_(torch.from_numpy(rows[:, -1].copy()))
    return episodes


@torch.no_grad()
def save_unity(path, policy, episodes):
    """Atomically export native preview weights with a fresh Unity optimizer state."""
    path = Path(path)
    if not 0 <= episodes <= 2**31 - 1:
        raise ValueError("Unity episode count must fit a nonnegative Int32")
    weights = []
    for layer in (policy.hidden, policy.output):
        rows = torch.cat((layer.weight, layer.bias[:, None]), dim=1)
        weights.append(rows.to(device="cpu", dtype=torch.float32).numpy().ravel())
    flat = np.concatenate(weights).astype("<f4", copy=False)
    if flat.size != policy.parameter_count or not np.isfinite(flat).all():
        raise ValueError(f"Invalid {policy.stage} parameters; refusing to replace the Unity checkpoint")

    # The native reader always consumes both Adam moment vectors, even for playback.
    header = HEADER.pack(policy.magic, policy.hidden.in_features, episodes, 0, 1, policy.action_count)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_bytes(header + flat.tobytes() + bytes(2 * flat.nbytes))
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path
