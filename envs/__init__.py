import gymnasium as gym

gym.register(
    id="VisualDR-Lift-Franka-Teacher-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "envs.franka_lift_vision:FrankaLiftTeacherEnvCfg"},
)

gym.register(
    id="VisualDR-Lift-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "envs.franka_lift_vision:FrankaLiftVisionEnvCfg"},
)

gym.register(
    id="VisualDR-Lift-Franka-DR-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "envs.visual_dr:FrankaLiftDREnvCfg"},
)
