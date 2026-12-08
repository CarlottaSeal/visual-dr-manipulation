"""Shoulder joint (panda_joint2) parameters, written straight into PhysX per env.

Coulomb friction (static, dynamic), viscous friction and armature (reflected motor inertia) are
plant properties. Stiffness and damping are the PD gains the joint actually realizes: on a real
arm a torque-constant or transmission error scales them away from what the controller commands.
"""

import math

import torch

JOINT = "panda_joint2"
PARAMS = ("static", "dynamic", "viscous", "armature", "stiffness", "damping")
# the range searched by sysid and drawn from by shoulder DR: name, low, high, log-scale
BOX = [("stiffness", 20.0, 160.0, True), ("viscous", 0.0, 10.0, False),
       ("armature", 0.02, 2.0, True), ("static", 0.0, 1.0, False)]


def joint_index(robot):
    return robot.find_joints(JOINT)[0][0]


def read(robot):
    """(num_envs, 6) current values for the shoulder."""
    j = joint_index(robot)
    d = robot.data
    cols = [d.joint_friction_coeff, d.joint_dynamic_friction_coeff, d.joint_viscous_friction_coeff, d.joint_armature,
            d.joint_stiffness, d.joint_damping]
    return torch.stack([c.torch[:, j] for c in cols], 1)


def write(robot, values, env_ids=None):
    """values: (n, 6) in PARAMS order, for env_ids (all envs if None)."""
    j = joint_index(robot)
    if env_ids is None:
        env_ids = torch.arange(robot.num_instances, device=values.device)
    v = values.float()
    # dynamic friction may not exceed static friction
    stat = torch.maximum(v[:, 0], v[:, 1])
    robot.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=stat[:, None], joint_dynamic_friction_coeff=v[:, 1:2],
        joint_viscous_friction_coeff=v[:, 2:3], joint_ids=[j], env_ids=env_ids)
    robot.write_joint_armature_to_sim_index(armature=v[:, 3:4], joint_ids=[j], env_ids=env_ids)
    robot.write_joint_stiffness_to_sim_index(stiffness=v[:, 4:5], joint_ids=[j], env_ids=env_ids)
    robot.write_joint_damping_to_sim_index(damping=v[:, 5:6], joint_ids=[j], env_ids=env_ids)


def parse(spec, base):
    """'static=0.2,armature=0.5' -> base (6,) with those entries replaced."""
    v = base.clone()
    if spec and spec != "nominal":
        for kv in spec.split(","):
            k, val = kv.split("=")
            v[PARAMS.index(k)] = float(val)
    return v


def from_unit(u, base):
    """u: (n, len(BOX)) in [0, 1] -> (n, 6) values, other entries from base; dynamic tied to static."""
    v = base.expand(u.shape[0], -1).clone()
    for i, (k, lo, hi, log) in enumerate(BOX):
        if log:
            v[:, PARAMS.index(k)] = (math.log(lo) + u[:, i] * (math.log(hi) - math.log(lo))).exp()
        else:
            v[:, PARAMS.index(k)] = lo + u[:, i] * (hi - lo)
    v[:, PARAMS.index("dynamic")] = v[:, PARAMS.index("static")]
    return v


def sample_box(n, base, gen=None):
    return from_unit(torch.rand(n, len(BOX), generator=gen, device=base.device), base)
