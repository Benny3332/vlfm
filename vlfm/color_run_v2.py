import os
import logging
import json
import numpy as np
import torch
import cv2
from habitat_baselines.common.tensor_dict import TensorDict
from scipy.spatial.transform import Rotation as R
from omegaconf import DictConfig
import habitat_sim
from gym import spaces
import quaternion
from vlfm.obs_transformers.resize import Resize
from vlfm.policy.habitat_policies import HabitatITMPolicyV2
from vlfm.vlm.blip2itm import BLIP2ITMClient
from vlfm.utils.geometry_utils import get_fov

# MP3D 类别映射（从 habitat_policies.py）
MP3D_ID_TO_NAME = [
    "chair",
    "table|dining table|coffee table|side table|desk",
    "framed photograph",
    "cabinet",
    "pillow",
    "couch",
    "bed",
    "nightstand",
    "potted plant",
    "sink",
    "toilet",
    "stool",
    "towel",
    "tv",
    "shower",
    "bathtub",
    "counter",
    "fireplace",
    "gym equipment",
    "seating",
    "clothes",
]
ACTION_NAME_MAPPING = {
    0: "stop",
    1: "move_forward",
    2: "turn_left",
    3: "turn_right",
}

MP3D_NAME_TO_ID = {name: idx for idx, name in enumerate(MP3D_ID_TO_NAME)}
MP3D_NAME_TO_ID["sofa"] = MP3D_NAME_TO_ID["couch"]  # ID 5
camera_height = 0.88
def send_rgb(obs, obstacle_map, value_map):
    """显示RGB图像但不保存"""
    rgb = obs["color_sensor"]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # depth_obs = obs["depth_sensor"]
    # depth_normalized = cv2.normalize(depth_obs, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    # depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)

    # cv2.imshow("depth", depth_colored)
    cv2.imshow("obstacle_map", obstacle_map)
    cv2.imshow("value_map", value_map)
    cv2.imshow("rgb", bgr)
    cv2.waitKey(1)

def get_camera_intrinsics(sim, sensor_name):
    # 获取渲染相机
    render_camera = sim._sensors[sensor_name]._sensor_object.render_camera
    # 获取投影矩阵
    projection_matrix = render_camera.projection_matrix
    # 获取视口大小（分辨率）
    viewport_size = render_camera.viewport
    # 计算内参
    fx = projection_matrix[0, 0] * viewport_size[0] / 2.0
    fy = projection_matrix[1, 1] * viewport_size[1] / 2.0
    cx = (projection_matrix[2, 0] + 1.0) * viewport_size[0] / 2.0
    cy = (projection_matrix[2, 1] + 1.0) * viewport_size[1] / 2.0
    intrinsics = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    return intrinsics

# make_cfg 函数
def make_cfg(settings):
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.gpu_device_id = 0
    sim_cfg.scene_id = settings["scene"]
    sim_cfg.enable_physics = settings["enable_physics"]

    sensor_spec = []
    if settings["color_sensor"]:
        rgb_sensor_spec = habitat_sim.CameraSensorSpec()
        rgb_sensor_spec.uuid = "color_sensor"
        rgb_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_sensor_spec.resolution = [settings["height"], settings["width"]]
        rgb_sensor_spec.position = [0.0, settings["sensor_height"], 0.0]
        sensor_spec.append(rgb_sensor_spec)

    if settings["depth_sensor"]:
        depth_sensor_spec = habitat_sim.CameraSensorSpec()
        depth_sensor_spec.uuid = "depth_sensor"
        depth_sensor_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_sensor_spec.resolution = [settings["height"], settings["width"]]
        depth_sensor_spec.position = [0.0, settings["sensor_height"], 0.0]
        sensor_spec.append(depth_sensor_spec)

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.height = 1.4
    agent_cfg.sensor_specifications = sensor_spec
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward",
            habitat_sim.agent.ActuationSpec(amount=settings["move_forward"]),
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=settings["turn_right"])
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=settings["turn_right"])
        ),
        "stop": habitat_sim.agent.ActionSpec("stop", habitat_sim.agent.ActuationSpec(amount=0.0))
    }

    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

# tf2agent_state 函数
def make_tf2agent_state(tf: np.ndarray):
    p = tf[:3, 3]
    r = R.from_matrix(tf[:3, :3])
    quat = r.as_quat()  # xyzw
    state = habitat_sim.AgentState()
    p = p.reshape(-1)
    q = quat.reshape(-1)
    state.position = p
    state.rotation.x = q[0]
    state.rotation.y = q[1]
    state.rotation.z = q[2]
    state.rotation.w = q[3]
    return state

# 主函数
def main():
    logging.basicConfig(level=logging.DEBUG, format='[%(filename)s:%(lineno)d] %(message)s')
    scene_name = "5LpN3gDmAk7"
    # Simulator 配置
    sim_setting = {
        "scene": f"/home/ws/dataset/HM3D_enviroment/v1/tasks/mp3d/{scene_name}/{scene_name}.glb",
        "enable_physics": False,
        "color_sensor": True,
        "depth_sensor": True,
        "semantic_sensor": False,
        "height": 480,
        "width": 640,
        "sensor_height": camera_height,
        "move_forward": 0.25,
        "turn_right": 30.0,
        "default_agent": 0
    }
    cfg = make_cfg(sim_setting)
    cfg.sim_cfg.frustum_culling = True
    cfg.sim_cfg.enable_gfx_replay_save = True
    sim = habitat_sim.Simulator(cfg)
    agent = sim.initialize_agent(sim_setting["default_agent"])
    depth_intrinsics = get_camera_intrinsics(sim, "depth_sensor")
    print(depth_intrinsics)
    # 加载任务
    task_json_path = f"/home/ws/dataset/hm3d_color_dataset/{scene_name}/color_object_nav_dataset_vlfm.json"
    with open(task_json_path, "r") as f:
        tasks = json.load(f)
    task = tasks[2]  # task_id: 0
    tf_habitat = np.array(task["tf_habitat"])
    # tf_habitat[2,2] = camera_height
    agent.set_state(make_tf2agent_state(tf_habitat))

    # 目标指令
    target_object = task["objects_info"][0]["name"]  # "sofa"
    instruction = task["objects_info"][0]["color_name"]  # "dark grayish yellowish-brown and light grayish yellowish-brown sofa"
    text_prompt = "Seems like there is a target_object ahead."  # 模仿 eval.py
    text_prompt = text_prompt.replace("target_object", target_object)  # "Seems like there is a sofa ahead."
    object_id = task["objects_info"][0].get("category_id", MP3D_NAME_TO_ID.get(target_object, 5))  # 默认 ID 5 (couch)

    # vlfm 政策配置（参考 eval.py）
    exp_thresh = float(os.environ.get("EXPLORATION_THRESH", 0.0))
    policy_kwargs = {
        "text_prompt": text_prompt,
        "pointnav_policy_path": "data/pointnav_weights.pth",
        "depth_image_shape": [224, 224],
        "pointnav_stop_radius": 0.9,
        "object_map_erosion_size": 5,
        "use_max_confidence": False,
        "obstacle_map_area_threshold": 1.5,
        "min_obstacle_height": 0.61,
        "max_obstacle_height": 0.88,
        "hole_area_thresh": 100000,
        "camera_height": camera_height,
        "min_depth": 0.5,
        "max_depth": 5.0,
        "camera_fov": 79,
        "image_width": 640,
        "visualize": True
    }
    if exp_thresh > 0.0:
        policy_kwargs["exploration_thresh"] = exp_thresh
        policy_kwargs["text_prompt"] = (
            f"Seems like there is a {target_object} ahead.|There is a lot of area to explore ahead."
        )

    policy_cfg = DictConfig({
        "habitat_baselines": {
            "r1" : {
                "policy" : {
                    "name" : "HabitatITMPolicyV2",
                }
            },
            "policy": {
                "name": "HabitatITMPolicyV2",
                "weights_path": "data/dummy_policy.pth",
                "backbone": "resnet50",
                "rnn_type": "LSTM",
                "num_recurrent_layers": 2,
                "hidden_size": 512,
                **policy_kwargs
            }
        },
        "habitat": {
            "simulator": {
                "agents": {
                    "main_agent": {
                        "sim_sensors": {
                            "rgb_sensor": {"type": "HabitatSimRGBSensor", "height": 480, "width": 640},
                            "depth_sensor": {"type": "HabitatSimDepthSensor", "height": 480, "width": 640}
                        }
                    }
                }
            }
        }
    })

    # 模拟 observation_space
    observation_space = spaces.Dict({
        "rgb": spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.float32),
        "depth": spaces.Box(low=0, high=10, shape=(224, 224, 1), dtype=np.float32),
        "compass": spaces.Box(low=-np.pi, high=np.pi, shape=(1,), dtype=np.float32),
        "gps": spaces.Box(low=-100, high=100, shape=(2,), dtype=np.float32),
        "heading": spaces.Box(low=-np.pi, high=np.pi, shape=(1,), dtype=np.float32),
        "frontier": spaces.Box(low=0, high=1, shape=(1, 224, 224), dtype=np.float32),
        "object_map_rgbd": spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.float32),
        "value_map_rgbd": spaces.Tuple((
            spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.float32),
            spaces.Box(low=0, high=10, shape=(224, 224, 1), dtype=np.float32),
            spaces.Box(low=-np.inf, high=np.inf, shape=(4, 4), dtype=np.float32),
            spaces.Box(low=0, high=np.inf, shape=(1,), dtype=np.float32),
            spaces.Box(low=0, high=np.inf, shape=(1,), dtype=np.float32),
            spaces.Box(low=0, high=np.inf, shape=(1,), dtype=np.float32)
        )),
        "robot_xy": spaces.Box(low=-100, high=100, shape=(2,), dtype=np.float32),
        "robot_heading": spaces.Box(low=-np.pi, high=np.pi, shape=(1,), dtype=np.float32),
        "objectgoal": spaces.Box(low=0, high=255, shape=(1,), dtype=np.int64)
    })
    action_space = spaces.Discrete(4)  # 0=stop, 1=move_forward, 2=turn_left, 3=turn_right

    # 初始化政策
    policy = HabitatITMPolicyV2(
        observation_space=observation_space,
        action_space=action_space,
        hidden_size=policy_cfg.habitat_baselines.policy.hidden_size,
        num_recurrent_layers=policy_cfg.habitat_baselines.policy.num_recurrent_layers,
        rnn_type=policy_cfg.habitat_baselines.policy.rnn_type,
        backbone=policy_cfg.habitat_baselines.policy.backbone,
        config=policy_cfg,
        pointnav_policy_path=policy_cfg.habitat_baselines.policy.pointnav_policy_path,
        depth_image_shape=policy_cfg.habitat_baselines.policy.depth_image_shape,
        pointnav_stop_radius=policy_cfg.habitat_baselines.policy.pointnav_stop_radius,
        object_map_erosion_size=policy_cfg.habitat_baselines.policy.object_map_erosion_size,
        text_prompt=policy_cfg.habitat_baselines.policy.text_prompt,
        camera_height=policy_cfg.habitat_baselines.policy.camera_height,
        min_depth=policy_cfg.habitat_baselines.policy.min_depth,
        max_depth=policy_cfg.habitat_baselines.policy.max_depth,
        camera_fov=policy_cfg.habitat_baselines.policy.camera_fov,
        image_width=policy_cfg.habitat_baselines.policy.image_width,
        dataset_type="mp3d"
    )

    # 连接 BLIP2ITMClient
    try:
        policy._itm = BLIP2ITMClient(port=12182)
        logging.info("Connected to BLIP2ITMClient on port 12182")
    except Exception as e:
        logging.error(f"Failed to connect to BLIP2ITMClient: {e}")
        raise

    # 观测预处理
    # resize = Resize(size=(224, 224), channels_last=True, trans_keys=("rgb", "depth"))

    # RNN 隐藏状态（LSTM 需要 h_n 和 c_n）
    rnn_hidden_states = (
        torch.zeros(
            policy_cfg.habitat_baselines.policy.num_recurrent_layers,
            1,
            policy_cfg.habitat_baselines.policy.hidden_size,
            device="cuda"
        ),  # h_n: (2, 1, 512)
        torch.zeros(
            policy_cfg.habitat_baselines.policy.num_recurrent_layers,
            1,
            policy_cfg.habitat_baselines.policy.hidden_size,
            device="cuda"
        )   # c_n: (2, 1, 512)
    )

    # 导航循环
    done = False
    max_steps = 500
    step = 0
    # 深度归一化基数
    min_depth = policy_kwargs["min_depth"]  # 0.5
    max_depth = policy_kwargs["max_depth"]  # 5.0

    start_state = sim.get_agent(0).state
    tf_episodic_to_global = tf_habitat
    tf_global_to_episodic = np.linalg.inv(tf_episodic_to_global)
    episodic_start_yaw = np.arctan2(tf_habitat[1, 0], tf_habitat[0, 0])
    flag = True
    masks = torch.zeros(1, 1, device="cuda", dtype=torch.float)
    while not done and step < max_steps:
        obs = sim.get_sensor_observations()
        # 获取 RGB 和 Depth，保持 NumPy 格式
        rgb = obs["color_sensor"][:, :, :3]  # (480, 640, 3)
        depth = obs["depth_sensor"]  # (480, 640)
        depth_clip = np.clip(depth, min_depth, max_depth)
        depth_normalized = (depth_clip - min_depth) / (max_depth - min_depth)
        # 转换为 Torch Tensor 并调整大小
        rgb_tensor = torch.from_numpy(rgb).float().permute(0, 1, 2).unsqueeze(0).to("cuda")  # (1, 3, 480, 640)
        depth_tensor = torch.from_numpy(depth_normalized).float().unsqueeze(0).unsqueeze(-1).to("cuda")  # (1, 480, 640, 1)
        obs_dict = {"rgb": rgb_tensor, "depth": depth_tensor}
        # obs_transformed = resize.forward(obs_dict)  # rgb: (1, 224, 224, 3), depth: (1, 224, 224, 1)

        # GPS 和 Compass 计算（参考 ObjectNavEnv）
        state = sim.get_agent(0).state
        pos = state.position
        rot = state.rotation
        q = np.quaternion(rot.w, rot.x, rot.y, rot.z)
        R_mat = quaternion.as_rotation_matrix(q)
        pose_tf = np.eye(4)
        pose_tf[:3, 3] = pos
        pose_tf[:3, :3] = R_mat

        base_pose = tf_global_to_episodic @ pose_tf

        # global_xy = np.array([pos[0], pos[2]], dtype=np.float32)
        # start_xy = np.array([tf_episodic_to_global[0,3], tf_episodic_to_global[2, 3]], dtype=np.float32)
        
        robot_xy = np.array([-base_pose[2,3], base_pose[0, 3]], dtype=np.float32)

        heading_vector = base_pose[:3, :3] @ np.array([0, 0, -1])

        robot_heading = np.arctan2(heading_vector[0], -heading_vector[2]).astype(np.float32)
        robot_heading = -robot_heading
        # 构建 obs_vlfm，参照 ObjectNavEnv._get_obs 格式
        nav_depth = depth  # (480, 640)
        min_depth = 0.5
        max_depth = 5.0
        fov = 79.0
        fx = fy = 640 / (2 * np.tan(np.deg2rad(fov) / 2))
        tf = torch.eye(4).to("cuda")
        # obstacle_map_depths = [(torch.from_numpy(nav_depth).float().to("cuda"), tf, min_depth, max_depth, fx, fy, fov)]
        # value_map_rgbd = [(obs_transformed["rgb"], obs_transformed["depth"], tf, min_depth, max_depth, fov)]
        # object_map_rgbd = [(obs_transformed["rgb"], obs_transformed["depth"], tf, min_depth, max_depth, fx, fy)]

        obs_vlfm = {
            "rgb": rgb_tensor,  # (1, 224, 224, 3)
            "depth": depth_tensor,  # (1, 224, 224, 1)
            "compass": torch.tensor([robot_heading], device="cuda").unsqueeze(0),  # (1, 1)
            "gps": torch.from_numpy(robot_xy).float().to("cuda").unsqueeze(0),  # (1, 2)
            "heading": torch.tensor([0.0], device="cuda").unsqueeze(0),  # (1, 1)
            # "frontier": torch.zeros(1, 1, 224, 224, device="cuda"),  # (1, 1, 224, 224)
            "object_map_rgbd": None,
            "value_map_rgbd": None,
            "robot_xy": torch.from_numpy(robot_xy).float().to("cuda").unsqueeze(0),  # (1, 2)
            "robot_heading": torch.tensor([robot_heading], device="cuda").unsqueeze(0),  # (1, 1)
            "objectgoal": torch.tensor([object_id], dtype=torch.int64, device="cuda").unsqueeze(0)  # (1, 1)
        }
        obs_vlfm = TensorDict(obs_vlfm, batch_size=[1])

        # 验证观测格式
        # logging.info(f"rgb shape: {obs_vlfm['rgb'].shape}")
        # logging.info(f"depth shape: {obs_vlfm['depth'].shape}")
        # logging.info(f"compass shape: {obs_vlfm['compass'].shape}")
        # logging.info(f"gps shape: {obs_vlfm['gps'].shape}")
        # logging.info(f"object_map_rgbd[0][0] shape: {obs_vlfm['object_map_rgbd'][0][0].shape}")
        # logging.info(f"value_map_rgbd[0][0] shape: {obs_vlfm['value_map_rgbd'][0][0].shape}")

        # act 输入
         # (1, 1)
        prev_actions = torch.zeros(1, 1, device="cuda", dtype=torch.long)  # (1, 1)
        policy_output = policy.act(
            obs_vlfm,
            rnn_hidden_states,
            prev_actions=prev_actions,
            masks=masks,
            deterministic=True
        )
        masks[0, 0] = 1
        action_id = policy_output.actions.item()
        action_name = ACTION_NAME_MAPPING[action_id]
        rnn_hidden_states = policy_output.rnn_hidden_states
        if action_id == 0:
            done = True
            break
        sim.step(action_name)

        send_rgb(obs, policy._obstacle_map.visualize(), policy._value_map.visualize())
        step += 1
        logging.info(f"Step {step}: Action {action_name}, Position {sim.get_agent(0).state.position}")
        if action_id == 0:
            done = True

    sim.close()

if __name__ == "__main__":
    main()