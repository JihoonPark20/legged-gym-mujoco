"""Go2/G1 locomotion settings from Unitree RL Mjlab @ 1425b15f."""

from importlib.metadata import version

from .base_config import BaseConfig

# Rough velocity weights adapted from mujocolab/mjlab @ 936f7a12 (Apache-2.0).
# Retain this environment's termination and robot-specific collision penalties.
ROUGH_REWARD_SCALES = {
    "tracking_lin_vel": 2.0,
    "tracking_ang_vel": 2.0,
    "orientation": 0.0,
    "upright": 1.0,
    "dof_acc": 0.0,
    "dof_pos_limits": -1.0,
    "action_rate": -0.1,
    "foot_gait": 0.0,
    "foot_clearance": -2.0,
    "foot_slip": -0.1,
    "soft_landing": -1e-5,
    "stand_still": 0.0,
}


class LeggedRobotCfg(BaseConfig):
    seed = 42

    class env:
        num_envs = 4096
        episode_length_s = 20.0
        num_actions = 0

    class sim:
        dt = 0.005
        nthread = 10
        persistent = False
        iterations = 10
        cone = "pyramidal"
        ls_iterations = 20
        tolerance = 1e-08
        ls_tolerance = 0.01
        ccd_iterations = 50

    class terrain:
        mesh_type = "plane"  # Rough tasks use one immutable, shared MuJoCo heightfield.
        seed = 42
        terrain_length = 6.0
        horizontal_scale = 0.1
        border_size = 1.0
        num_rows = 5  # Difficulty levels; columns are terrain types.
        types = ["slope", "slope_down", "stairs", "stairs_down", "noise", "obstacles"]
        max_init_terrain_level = 1
        curriculum = True
        platform_size = 2.0
        max_slope = 0.3
        max_step_height = 0.12
        step_width = 0.4
        max_noise_height = 0.06
        max_obstacle_height = 0.12
        measure_heights = False
        measured_points_x = [i * 0.1 for i in range(-8, 9)]
        measured_points_y = [i * 0.1 for i in range(-5, 6)]
        height_clip = 1.0
        height_noise = 0.05

    class control:
        decimation = 4
        action_scale = 0.25
        clip_actions = None
        frictionloss = 0.0
        stiffness = {}
        damping = {}
        effort_limits = {}
        armature = {}

    class commands:
        ranges = [[-1, 2], [-1, 1], [-1, 1]]
        limit_ranges = [[-1, 2], [-1, 1], [-1, 1]]
        initial_stage_ranges = [[-0.5, 1], [-0.5, 0.5], [-1, 1]]
        expansion_step = 120000
        resampling_time_range = [3, 8]
        standing_fraction = 0.05
        heading_command = True
        heading_fraction = 1.0
        heading_range = [-3.141592653589793, 3.141592653589793]
        heading_stiffness = 0.5
        curriculum = True

    class noise:
        add_noise = True
        ang_vel = 0.2
        gravity = 0.05
        joint_pos = 0.01
        joint_vel = 1.5

    class domain_rand:
        randomize_friction = True
        friction_range = [0.3, 1.6]
        randomize_com = True
        com_range = [-0.05, 0.05]
        randomize_encoder_bias = True
        encoder_bias_range = [-0.015, 0.015]
        push_robots = True
        push_interval_s = [5, 6]
        push_velocity_ranges = [[-0.5, 0.5], [-0.5, 0.5], [-0.4, 0.4], [-0.52, 0.52], [-0.52, 0.52], [-0.78, 0.78]]

    class rewards:
        tracking_z_weight = 2.0
        tracking_roll_pitch_weight = 0.05
        soft_dof_pos_limit = 0.9
        contact_history_length = 4
        gait_period = 0.6
        command_threshold = 0.1
        feet_clearance_target = 0.1
        scales = {
            "tracking_lin_vel": 1.0,
            "tracking_ang_vel": 1.0,
            "orientation": -1.0,
            "pose": 1.0,
            "body_ang_vel": -0.05,
            "angular_momentum": -0.025,
            "is_terminated": -200.0,
            "dof_acc": -2.5e-07,
            "dof_pos_limits": -10.0,
            "action_rate": -0.05,
            "foot_gait": 0.5,
            "foot_clearance": -1.0,
            "foot_slip": -0.25,
            "soft_landing": -0.001,
            "stand_still": -1.0,
        }
        gait_offsets = [0, 0.5]
        gait_stance_fraction = 0.56

    class asset:
        file = ""
        root_body = ""
        mass_body = ""
        joint_names = []
        feet = []
        foot_sites = []

    class init_state:
        pos = [0, 0, 0.8]
        default_joint_angles = {}

    class termination:
        max_tilt = 1.2217304763960306
        illegal_contact_threshold = None


class LeggedRobotCfgPPO(BaseConfig):
    seed = 42

    # Agent definitions select external implementations; construction is shared
    # by policy family, rather than implemented in a module per algorithm.
    agents = {
        "ppo": {
            "kind": "on_policy",
            "runner_class": "rsl_rl.runners:OnPolicyRunner",
            "algorithm_class": "rsl_rl.algorithms:PPO",
            "actor_class": "rsl_rl.models:MLPModel",
            "critic_class": "rsl_rl.models:MLPModel",
            "parameter_group": "algorithm",
            "construction": "upstream",
            "distribution": "gaussian",
            "learning_rate_fields": ["learning_rate"],
            "install_hint": "python -m pip install -e '.[ppo]'",
        },
        "sac": {
            "kind": "off_policy",
            "runner_class": "rsl_rl.runners:OffPolicyRunner",
            "algorithm_class": "rsl_rl.algorithms:SAC",
            "actor_class": "rsl_rl.models:SACActorModel",
            "critic_class": "rsl_rl.models:SACCriticModel",
            "storage_class": "rsl_rl.storage:ReplayBuffer",
            "parameter_group": "sac",
            "construction": "actor_critic_replay",
            "distribution": "squashed_gaussian",
            "action_transform": "joint_limits",
            "learning_rate_fields": ["actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"],
            "refill_replay_on_resume": True,
            "checkpoint_counters": ["update_step"],
            "install_hint": "python -m pip install -e '.[sac]' (in a separate environment)",
        },
        "flashsac": {
            "kind": "off_policy",
            "runner_class": "rsl_rl_flashsac.runners:OffPolicyRunner",
            "algorithm_class": "rsl_rl_flashsac.algorithms:FlashSAC",
            "actor_class": "rsl_rl_flashsac.models:FlashSACActor",
            "critic_class": "rsl_rl_flashsac.models:FlashSACCritic",
            "parameter_group": "flashsac",
            "construction": "upstream",
            "distribution": None,
            "action_transform": "normalized_joint_limits",
            "execution_adapter": "legged_gym.utils.off_policy_runner:FlashSACAdapter",
            "learning_rate_fields": ["learning_rate_init", "learning_rate_peak", "learning_rate_end"],
            "refill_replay_on_resume": True,
            "install_hint": "Install a compatible rsl_rl_flashsac backend with upstream rsl-rl 5.5.2 "
            "in a separate environment.",
        },
    }

    if int(version("rsl-rl-lib").split(".")[0]) >= 6:
        agents["sac"] = {
            "kind": "off_policy",
            "runner_class": "rsl_rl.runners:OffPolicyRunner",
            "algorithm_class": "rsl_rl.algorithms:SAC",
            "actor_class": "rsl_rl.models:MLPModel",
            "critic_class": "rsl_rl.models:QMLPModel",
            "parameter_group": "sac",
            "construction": "upstream",
            "distribution": "squashed_gaussian",
            "action_transform": "joint_limits",
            "execution_adapter": "legged_gym.utils.off_policy_runner:SACAdapter",
            "terminal_observation_key": "final_obs",
            "learning_rate_fields": ["actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"],
            "refill_replay_on_resume": True,
            "install_hint": "python -m pip install -e '.[sac]'",
        }

    class evaluation:
        num_envs = 16
        seeds = [0, 1, 2]
        warmup_s = 2.0
        duration_s = 5.0
        settling_hold_s = 0.5
        velocity_tolerance = [0.1, 0.1, 0.15]  # X/Y m/s, yaw rad/s; all axes must settle.
        # Scenario: (warmup command, measured command), both in X/Y/yaw order.
        commands = {
            "stand": ([0, 0, 0], [0, 0, 0]),
            "forward": ([0, 0, 0], [0.5, 0, 0]),
            "backward": ([0, 0, 0], [-0.5, 0, 0]),
            "left": ([0, 0, 0], [0, 0.3, 0]),
            "right": ([0, 0, 0], [0, -0.3, 0]),
            "turn_left": ([0, 0, 0], [0, 0, 0.5]),
            "turn_right": ([0, 0, 0], [0, 0, -0.5]),
            "combined": ([0, 0, 0], [0.5, 0.3, 0.5]),
            "stop": ([0.5, 0, 0], [0, 0, 0]),
        }

    class viewer:
        enabled = True
        history_points = 500
        host = "127.0.0.1"
        max_fps = 15
        port = 8080

    class runner:
        algorithm = "ppo"
        experiment_name = "locomotion"
        max_iterations = 10001
        num_steps_per_env = 24
        run_name = ""
        save_interval = 100

    class policy:
        # PPO/SAC MLP settings. FlashSAC uses flashsac_policy below.
        activation = "elu"
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        init_noise_std = 1.0
        obs_normalization = True

    class algorithm:
        clip_param = 0.2
        desired_kl = 0.01
        entropy_coef = 0.01
        gamma = 0.99
        lam = 0.95
        learning_rate = 0.001
        max_grad_norm = 1.0
        num_learning_epochs = 5
        num_mini_batches = 4
        schedule = "adaptive"
        use_clipped_value_loss = True
        value_loss_coef = 1.0

    class sac:
        # Separate from PPO so unsupported PPO parameters never reach SAC.
        replay_buffer_size = 262144  # Total transitions across all environments.
        mini_batch_size = 256
        num_learning_epochs = 1
        num_mini_batches = 1
        actor_learning_rate = 0.0003
        critic_learning_rate = 0.0003
        alpha_learning_rate = 0.0003
        auto_alpha = True
        alpha = 0.05
        tau = 0.005
        gamma = 0.99
        target_entropy_scale = 1.0
        max_grad_norm = 1.0
        policy_frequency = 2
        n_steps = 1

    class flashsac:
        # Portable integration defaults, not a tuned locomotion recipe.
        replay_buffer_size = 262144
        buffer_min_length = 1000
        mini_batch_size = 256
        num_learning_epochs = 1
        num_mini_batches = 1
        learning_rate_init = 0.0003
        learning_rate_peak = 0.0003
        learning_rate_end = 0.00015
        learning_rate_warmup_steps = 0
        learning_rate_decay_steps = None  # Resolved once and preserved across resume.
        buffer_optimize_memory_usage = True
        n_steps = 1
        use_compile = False
        use_amp = False

    class flashsac_policy:
        class actor:
            hidden_dim = 128
            num_blocks = 2
            log_std_min = -10.0
            log_std_max = 2.0

        class critic:
            hidden_dim = 256
            num_blocks = 2
            num_bins = 101
            min_v = -5.0
            max_v = 5.0
            num_qs = 2

    class off_policy:
        collector_mode = "auto"  # Supported accelerator learners overlap CPU physics in a process.
        collector_transport = "shared_memory"  # socket remains available for comparison.
        collector_timeout = 120.0
        replay_sampling = "auto"  # Reuse sample buffers for supported eager process backends.
        profile = "off"  # process mode: wall, or synchronized for device attribution.
        num_steps_per_env = 1
        start_training = 100  # Collection iterations before updates; also after resume.
        log_interval = 20
