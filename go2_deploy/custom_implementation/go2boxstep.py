# Started by Abha Bhole (jthomforde/BigRedGym#2) in the CustomConfig format.
# AI-assisted: completed with the beat clock, clock observations and the
# time-varying joint reference from boxstep_reference (the same module the
# training task uses), ported from the earlier function-based boxstep.py.
"""Go2 waltz box step: custom deploy implementation for task "go2boxstep".

Team: James Thomforde (jht224), Max Kinder (dmk299), Abha Bhole (ab2792).

Notes for course staff
----------------------
- Task: go2boxstep. Train for 1000 iterations
  (``uv run --frozen scripts/train.py --task=go2boxstep --headless``).
- Beat clock: starts when the controller enters CUSTOM_CTRL (press "c" / A on
  beat 1 of the music) and runs at TEMPO_BPM. Before that it holds beat 1, so
  the reference is the standing pose.
- **Action space is customized.** The policy outputs corrections on top of a
  time-varying reference (absolute joint angles), and the training default
  posture is all zeros. The deploy code applies targets as
  ``action + cfg.default_dof_pos``, so update_custom_buffers writes the current
  reference into ``cfg.default_dof_pos`` every control step. For the same reason
  ``dof_pos_obs`` is overridden to the raw joint angles (training observes
  q - 0).
- **PD gains differ.** Training uses kp = 20, kd = 0.5 (randomized +/-10 % and
  +/-20 %); DeployConfig defaults to kp = 30, kd = 2. Please run at kp = 20,
  kd = 0.5 if possible.
- **Action smoothing.** Training has none; DeployConfig applies an EMA
  (0.095 s). It smooths only the corrections, not the reference.
"""

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State
from gym.envs.go2 import boxstep_reference as reference
from gym.envs.go2.go2boxstep_config import Go2BoxStepCfg

SETTINGS = Go2BoxStepCfg.boxstep
TEMPO_BPM = 70.0  # must lie inside SETTINGS.tempo_bpm_range
STEP_SIZE_M = 0.25  # smallest trained step, inside SETTINGS.step_size_range

# Unitree motor order -> canonical FL, FR, RL, RR (same as deploy_utility).
UNITREE_TO_CANONICAL_JOINT_IDX = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])


def compute_reference_angles(beat_time_s):
    """Return the absolute reference joint angles (12,) at beat_time_s."""
    return reference.compute_reference_joint_angles(
        torch.tensor([beat_time_s]),
        torch.tensor([60.0 / TEMPO_BPM]),
        SETTINGS.swing_fraction,
        torch.tensor([STEP_SIZE_M]),
        SETTINGS.standing_height_m,
        SETTINGS.swing_clearance_m,
    )[0]


class Go2BoxStepDeploy(CustomConfig):
    task_name = "go2boxstep"

    # Must match Go2BoxStepRunnerCfg.actor.obs (52 numbers).
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "beat_clock_obs",
        "tempo_bpm",
        "beat_of_box_obs",
        "step_size",
    ]

    custom_obs_sizes = {
        "beat_clock_obs": 2,
        "tempo_bpm": 1,
        "beat_of_box_obs": reference.BEATS_PER_BOX,
        "step_size": 1,
    }

    # Training uses zero default joint angles; the gait reference supplies the
    # posture. update_custom_buffers overwrites cfg.default_dof_pos with it.
    default_dof_pos = 12 * [0.0]

    class DeployScaling(Go2BoxStepCfg.scaling):
        pass

    def get_custom_buffers_dict(self):
        return {
            "beat_time": 0.0,  # seconds since beat 1 of the box
            "beat_start_time": -1.0,  # monotonic time of beat 1; -1 = not started
            "tempo_bpm": TEMPO_BPM,
            "step_size": STEP_SIZE_M,
            "gait_reference": compute_reference_angles(0.0),
        }

    def update_custom_buffers(self, main_controller, t):
        running = main_controller._state == State.CUSTOM_CTRL
        if running and main_controller.beat_start_time < 0.0:
            main_controller.beat_start_time = t
        elif not running:
            main_controller.beat_start_time = -1.0
        main_controller.beat_time = (
            t - main_controller.beat_start_time if running else 0.0
        )
        main_controller.gait_reference = compute_reference_angles(
            main_controller.beat_time
        )
        # Targets are applied as action + default_dof_pos: make that the reference.
        main_controller.cfg.default_dof_pos[:] = main_controller.gait_reference

    def get_custom_obs_pieces(self):
        return {
            "dof_pos_obs": self._get_obs_dof_pos_obs,
            "beat_clock_obs": self._get_obs_beat_clock,
            "tempo_bpm": self._get_obs_tempo_bpm,
            "beat_of_box_obs": self._get_obs_beat_of_box,
            "step_size": self._get_obs_step_size,
        }

    @staticmethod
    def _compute_beat_state(main_controller):
        return reference.compute_beat_state(
            torch.tensor([main_controller.beat_time]),
            torch.tensor([60.0 / main_controller.tempo_bpm]),
        )

    # Raw joint angles: the training default posture is zero (see notes above).
    @staticmethod
    def _get_obs_dof_pos_obs(main_controller, lowstate_msg):
        motor_states = lowstate_msg.motor_state
        joint_angles = torch.tensor([motor_states[i].q for i in range(12)])
        return joint_angles[UNITREE_TO_CANONICAL_JOINT_IDX]

    @staticmethod
    def _get_obs_beat_clock(main_controller, lowstate_msg):
        _, beat_fraction = Go2BoxStepDeploy._compute_beat_state(main_controller)
        return reference.compute_beat_clock(beat_fraction)[0]

    @staticmethod
    def _get_obs_tempo_bpm(main_controller, lowstate_msg):
        return torch.tensor([main_controller.tempo_bpm])

    @staticmethod
    def _get_obs_beat_of_box(main_controller, lowstate_msg):
        beat_index, _ = Go2BoxStepDeploy._compute_beat_state(main_controller)
        return reference.compute_beat_of_box(beat_index)[0]

    @staticmethod
    def _get_obs_step_size(main_controller, lowstate_msg):
        return torch.tensor([main_controller.step_size])
