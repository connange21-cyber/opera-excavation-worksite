"""Run the Isaac training loop on CPU with scripted terminal scoop measurements."""

import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import train as trainer
from .policy import FEE_OBSERVATIONS, WorksitePolicy, load_unity, save_unity


class ScriptedScoopTask:
    """One learner decision per episode. Every active lane finishes in the same tick."""

    decision_dt = 0.2
    success_reason = "goal"
    end_names = ("timeout", "goal")

    def __init__(self, world, args, run_dir):
        self.world = world
        self.phase = args.phase
        self.run_dir = run_dir
        self.active = torch.zeros(args.envs, dtype=torch.bool)
        self.brake = torch.zeros(args.envs, dtype=torch.long)
        self.success = self.active.clone()
        self.unstable = self.active.clone()
        self.end_codes = self.brake.clone()
        for key in ("reward_sum", "initial", "error", "turn", "time", *trainer.SOIL_METRICS):
            setattr(self, key, torch.zeros(args.envs))
        self.soil = SimpleNamespace(
            spawned_count=self.brake.clone(), initial_mound_height_m=torch.ones(args.envs),
            initial_mound_volume_m3=torch.ones(args.envs),
        )
        self.obs = torch.full((args.envs, FEE_OBSERVATIONS), float(self.phase) / 5)
        self.local_started = 0
        self.episode_in_phase = [0] * args.envs

    def reset(self, count):
        return self.reset_lanes(torch.arange(count))

    def reset_lanes(self, ids):
        self.active[ids] = True
        for lane in ids.tolist():
            self.local_started += 1
            self.episode_in_phase[lane] = self.local_started
            self.world.material_episodes[lane] = self.world.next_material_episode
            self.world.next_material_episode += 1
        return self.obs

    def step(self, action):
        done = self.active.clone()
        for lane in done.nonzero().flatten().tolist():
            success, score = self.world.outcome(self.phase, self.episode_in_phase[lane])
            self.success[lane] = success
            self.phase_score[lane] = score
            self.end_codes[lane] = int(success)
        # A large shaped reward can accompany a failure; a goal can earn little shaping.
        self.reward_sum = torch.where(self.success, 0.1, 10.)
        self.time.fill_(self.decision_dt)
        self.active.zero_()
        return self.obs, self.reward_sum, done


def scripted_world(count, outcome):
    material = SimpleNamespace(profile="test", cohesion_pa=0., friction_deg=0.,
                               interface_friction_rad=.27, density_kg_m3=1800.)
    return SimpleNamespace(
        outcome=outcome, grain_count=32, settings={"gravity_m_s2": 9.81},
        materials=[material] * count, next_material_episode=0,
        material_episodes=[0] * count, peak_torque_nm=torch.zeros(count, 4),
        peak_blade_n=torch.zeros(count), yield_ticks=torch.zeros(count),
    )


def weights(policy):
    return torch.nn.utils.parameters_to_vector(policy.parameters()).detach().clone()


class ScoopCurriculumTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_curriculum(self, outcome, step, count, cap, resume=None):
        argv = ["--fee", "--step", step, "--auto-advance", "--device", "cpu", "--envs", str(count),
                "--episodes", str(cap), "--seconds", "1", "--save-every", "1000", "--rollout", "32",
                "--epochs", "1"]
        if resume is not None:
            argv.extend(["--resume", str(resume)])
        args = trainer.arguments(argv)
        starts = {}
        update = trainer.ppo_update

        def record_first_update(policy, optimizer, rows, tail, args):
            if args.step not in starts:
                starts[args.step] = weights(policy)
            return update(policy, optimizer, rows, tail, args)

        with patch.object(trainer, "FEE_RUNS", self.root / "runs"), \
             patch.object(trainer, "make_task", ScriptedScoopTask), \
             patch.object(trainer, "ppo_update", record_first_update), redirect_stdout(io.StringIO()):
            receipt = trainer.train_curriculum(scripted_world(count, outcome), args)
        manifest = json.loads(Path(receipt["curriculum_file"]).read_text(encoding="utf-8"))
        return receipt, manifest["stages"], starts

    def test_sliding_window_and_policy_handoff_through_final_step(self):
        source_policy = WorksitePolicy("scoop", fee=True)
        with torch.no_grad():
            source_policy.output.bias[0] = 1.5
        resumed_at = 4000
        source = save_unity(self.root / "start.bin", source_policy, resumed_at)

        def outcomes(phase, episode):
            if phase == 1 and episode <= 5:
                # First 100 episodes have precisely 95 full-score successes.
                return [(False, 1.), (True, .9), (False, .4), (False, .3), (False, .2)][episode - 1]
            return True, 1.

        receipt, stages, starts = self.run_curriculum(outcomes, "4A-1", 1, 120, source)
        self.assertEqual(receipt["stop_reason"], "mastered")
        self.assertEqual(receipt["episodes_added"], 501)
        self.assertEqual([s["step"] for s in stages], [f"4A-{i}" for i in range(1, 6)])
        self.assertEqual([s["episodes_added"] for s in stages], [101, 100, 100, 100, 100])
        self.assertEqual([s["full_score_successes"] for s in stages], [96, 100, 100, 100, 100])
        self.assertTrue(all(s["passed"] and s["window_episodes"] == 100 for s in stages))
        expected_weights = weights(source_policy)
        for stage in stages:
            step = stage["step"]
            torch.testing.assert_close(starts[step], expected_weights, atol=0, rtol=0)
            folder = Path(stage["run_dir"])
            self.assertEqual(folder.parent.name, step)
            with (folder / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            end = resumed_at + stage["episodes_added"]
            self.assertEqual([int(row["episode"]) for row in rows], list(range(resumed_at + 1, end + 1)))
            self.assertTrue(all(float(row["delta_rad"]) == .27 for row in rows))
            self.assertTrue(all(abs(float(row["unit_weight_kn_m3"]) - 17.658) < 1e-5 for row in rows))
            self.assertEqual(stage["threshold_episode"], end)
            self.assertEqual(load_unity(folder / "policy.bin", source_policy), end)
            expected_weights = weights(source_policy)
            self.assertFalse(torch.equal(expected_weights, starts[step]))
            resumed_at = end
        self.assertEqual(Path(receipt["run_dir"]), Path(stages[-1]["run_dir"]))

    def test_per_stage_cap_and_exactly_95_percent(self):
        for count, cap in [(8, 99), (7, 100)]:
            with self.subTest(count=count, cap=cap):
                def outcomes(phase, episode):
                    return episode > 5 or cap < 100, 1.

                receipt, stages, _ = self.run_curriculum(outcomes, "4A-2", count, cap)
                self.assertEqual(receipt["stop_reason"], "episode_limit")
                self.assertEqual(receipt["episodes_added"], cap)
                self.assertEqual(len(stages), 1)
                self.assertFalse(stages[0]["passed"])
                self.assertEqual(stages[0]["window_episodes"], cap)
                self.assertEqual(stages[0]["full_score_successes"], 99 if cap == 99 else 95)
                self.assertEqual(load_unity(Path(stages[0]["run_dir"]) / "policy.bin",
                                           WorksitePolicy("scoop", fee=True)), cap)

    def test_first_crossing_survives_other_completions_in_same_tick(self):
        # At completion 100 the window is 96/100. At 104 it is back down to 92/100.
        receipt, stages, _ = self.run_curriculum(lambda phase, episode: (episode <= 96, 1.),
                                                 "4A-5", 104, 208)
        self.assertEqual(receipt["stop_reason"], "mastered")
        self.assertEqual(len(stages), 1)
        self.assertEqual(stages[0]["threshold_episode"], 100)
        self.assertEqual(stages[0]["full_score_successes"], 96)
        self.assertEqual(stages[0]["episodes_added"], 104)
        self.assertEqual(load_unity(Path(receipt["run_dir"]) / "policy.bin", WorksitePolicy("scoop", fee=True)), 104)


if __name__ == "__main__":
    unittest.main()
