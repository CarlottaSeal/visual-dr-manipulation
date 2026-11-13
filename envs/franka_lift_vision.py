import math

import torch

from isaaclab_physx.renderers import IsaacRtxRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.math import combine_frame_transforms

from isaaclab_tasks.contrib.lift import mdp
from isaaclab_tasks.contrib.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

IMG_SIZE = 128

# front camera looking back at the robot; aimed so both the cube on the table and
# the highest lift goal (z = 0.5) stay in frame. yaw 180 then pitch down, (x, y, z, w).
CAM_POS = (1.3, 0.0, 0.6)
CAM_TARGET = (0.5, 0.0, 0.25)
CAM_FOCAL = 28.0
CAM_APERTURE = 20.955
_half_pitch = math.atan2(CAM_POS[2] - CAM_TARGET[2], CAM_POS[0] - CAM_TARGET[0]) / 2
CAM_ROT = (-math.sin(_half_pitch), 0.0, math.cos(_half_pitch), 0.0)


@configclass
class StudentRgbCfg(ObsGroup):
    image = ObsTerm(
        func=base_mdp.image_rgb,
        params={"sensor_cfg": SceneEntityCfg("camera"), "data_type": "rgb", "normalize": False},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class StudentProprioCfg(ObsGroup):
    # no object pose here: the student has to find the cube in the image
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def _in_hand(env, max_ee_dist):
    obj = env.scene["object"].data.root_pos_w.torch
    ee = env.scene["ee_frame"].data.target_pos_w.torch[:, 0]
    return (obj - ee).norm(dim=1) < max_ee_dist


def goal_reached(env, threshold=0.05):
    """Same test as the env's Metrics/success_rate: lifted, in hand, within 5 cm of the goal."""
    obj = mdp.object_position_in_robot_root_frame(env)
    goal = env.command_manager.get_command("object_pose")[:, :3]
    return (obj[:, 2] > 0.04) & _in_hand(env, 0.05) & ((obj - goal).norm(dim=1) < threshold)


def lifted_in_hand(env, minimal_height, max_ee_dist=0.05):
    return mdp.object_is_lifted(env, minimal_height) * _in_hand(env, max_ee_dist)


class goal_distance_in_hand(mdp.object_goal_distance):
    def __call__(self, env, std, minimal_height, command_name, success_threshold=None, max_ee_dist=0.05):
        # gate the lift test itself so a flung cube also can't count as a success
        in_hand = _in_hand(env, max_ee_dist)
        obj = env.scene["object"].data.root_pos_w.torch
        lifted = (obj[:, 2] > minimal_height) & in_hand
        robot = env.scene["robot"]
        goal_w, _ = combine_frame_transforms(
            robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, env.command_manager.get_command(command_name)[:, :3]
        )
        dist = (goal_w - obj).norm(dim=1)
        if success_threshold is not None:
            self._succeeded |= lifted & (dist < success_threshold)
        return lifted.float() * (1 - torch.tanh(dist / std))


@configclass
class FrankaLiftTeacherEnvCfg(FrankaCubeLiftEnvCfg):
    """The contrib cube lift, fixed for Isaac Lab 3.0.

    3.0 swapped in a new Franka USD (primitive colliders, asset-authored gains) and the contrib
    lift was never retuned for it. PPO found a shortcut: swat the cube so it briefly clears
    the 4 cm lift threshold, collect lift reward, and let it fall off the table (~90% of
    episodes ended in object_dropping, reaching reward ~0). Lift and goal-tracking rewards
    now only count while the cube is within 5 cm of the grasp point. The 2.3 gains are
    restored as well, since the action scale was tuned against them.
    """

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.lifting_object.func = lifted_in_hand
        r.object_goal_tracking.func = goal_distance_in_hand
        r.object_goal_tracking_fine_grained.func = goal_distance_in_hand
        act = self.scene.robot.actuators
        act["panda_arm"] = replace(
            act["panda_arm"],
            joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
            stiffness=80.0,
            damping=4.0,
        )
        act["panda_hand"] = replace(act["panda_hand"], stiffness=2e3, damping=1e2)


@configclass
class FrankaLiftVisionEnvCfg(FrankaLiftTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            offset=CameraCfg.OffsetCfg(pos=CAM_POS, rot=CAM_ROT, convention="world"),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=CAM_FOCAL, focus_distance=400.0, horizontal_aperture=CAM_APERTURE, clipping_range=(0.1, 10.0)
            ),
            width=IMG_SIZE,
            height=IMG_SIZE,
            renderer_cfg=IsaacRtxRendererCfg(),
        )
        # teacher labels must come from clean state
        self.observations.policy.enable_corruption = False
        self.observations.student_rgb = StudentRgbCfg()
        self.observations.student_proprio = StudentProprioCfg()
        # goal marker would leak the target into the image
        self.commands.object_pose.debug_vis = False
