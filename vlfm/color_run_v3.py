import json
import logging
import os

import cv2
import habitat_sim
import numpy as np
import quaternion
import torch
from gym import spaces
from habitat_baselines.common.tensor_dict import TensorDict
from omegaconf import DictConfig
from scipy.spatial.transform import Rotation as R

from vlfm.policy.habitat_policies import HabitatITMPolicyV2
from vlfm.vlm.blip2itm import BLIP2ITMClient


def get_dist_to_bbox_2d(center_2d, size_2d, pos_2d):
    """
    計算一個點到2D邊界框的最短距離。
    """
    min_corner = center_2d - size_2d / 2
    max_corner = center_2d + size_2d / 2
    dx = max(0, min_corner[0] - pos_2d[0], pos_2d[0] - max_corner[0])
    dy = max(0, min_corner[1] - pos_2d[1], pos_2d[1] - max_corner[1])
    return np.sqrt(dx * dx + dy * dy)


class ObjectFinder:
    """一個輔助類別，用於從Habitat場景中查找語義物體。"""

    def __init__(self, sim: habitat_sim.Simulator):
        self.sim = sim
        self.all_objects = self._get_all_objects()
        if not self.all_objects:
            logging.warning("Semantic scene might be empty or not loaded correctly. No objects found.")

    def _get_all_objects(self):
        """獲取場景中所有的語義物體。"""
        if self.sim.semantic_scene and self.sim.semantic_scene.objects:
            return self.sim.semantic_scene.objects
        return []

    def find_object_by_id(self, object_instance_id: str, agent_pos_hab: np.array):
        """
        根據物體的唯一實例ID查找物體並計算距離。
        """
        target_objects = [obj for obj in self.all_objects if obj.id == object_instance_id]
        if not target_objects:
            logging.warning(f"Object with instance ID '{object_instance_id}' not found in the scene.")
            return None, float("inf")
        target_object = target_objects[0]
        obj_pos = target_object.aabb.center
        obj_size = target_object.aabb.sizes
        dist = get_dist_to_bbox_2d(obj_pos[[0, 2]], obj_size[[0, 2]], agent_pos_hab[[0, 2]])
        return target_object, dist


MP3D_ID_TO_NAME = [
    "chair",
    "table|dining table|coffee table|side table|desk",  # "table",
    "framed photograph|picture",  # "picture",
    "cabinet",
    "pillow",  # "cushion",
    "couch|sofa",  # "sofa",
    "bed",
    "nightstand|chest of drawers",  # "chest of drawers",
    "potted plant",  # "plant",
    "sink",
    "toilet",
    "stool",
    "towel",
    "tv",  # "tv monitor",
    "shower",
    "bathtub",
    "counter",
    "fireplace",
    "gym equipment",
    "seating",
    "clothes",
]

# Create mapping from variant names to ID
variant_to_id = {}
for idx, entry in enumerate(MP3D_ID_TO_NAME):
    variants = [v.strip() for v in entry.split("|")]
    for v in variants:
        variant_to_id[v] = idx

# Add aliases from comments
variant_to_id["table"] = 1
variant_to_id["cushion"] = 4  # pillow
variant_to_id["sofa"] = 5
variant_to_id["chest of drawers"] = 7
variant_to_id["plant"] = 8  # potted plant
variant_to_id["tv monitor"] = 13  # tv

ACTION_NAME_MAPPING = {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"}
camera_height = 0.88

def limit_size(img, max_side=480):
    """把任意单通道或三通道图缩放到最长边不超过 max_side"""
    h, w = img.shape[:2]
    if max(h, w) <= max_side:          # 原图已经够小，直接返回
        return img
    scale = max_side / float(max(h, w))
    new_wh = (int(w * scale), int(h * scale))
    return cv2.resize(img, new_wh, interpolation=cv2.INTER_NEAREST)

def send_rgb_2(obs, obstacle_map, value_map):
    rgb = obs["color_sensor"]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow("obstacle_map", limit_size(obstacle_map))
    cv2.imshow("value_map", limit_size(value_map))
    cv2.imshow("rgb", bgr)
    
    cv2.moveWindow("obstacle_map", 0, 0)          # 左上角 (0,0)
    cv2.moveWindow("value_map", 320, 0)           # 右移500像素
    cv2.moveWindow("rgb", 640, 0)
    
    cv2.waitKey(1)

def send_rgb(obs, obstacle_map, value_map):
    rgb = obs["color_sensor"]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow("obstacle_map", limit_size(obstacle_map))
    cv2.imshow("value_map", limit_size(value_map))
    cv2.imshow("rgb", bgr)
    cv2.waitKey(1)
    
def get_camera_intrinsics(sim, sensor_name):
    render_camera = sim._sensors[sensor_name]._sensor_object.render_camera
    projection_matrix = render_camera.projection_matrix
    viewport_size = render_camera.viewport
    fx = projection_matrix[0, 0] * viewport_size[0] / 2.0
    fy = projection_matrix[1, 1] * viewport_size[1] / 2.0
    cx = (projection_matrix[2, 0] + 1.0) * viewport_size[0] / 2.0
    cy = (projection_matrix[2, 1] + 1.0) * viewport_size[1] / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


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
            "move_forward", habitat_sim.agent.ActuationSpec(amount=settings["move_forward"])
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=settings["turn_right"])
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=settings["turn_right"])
        ),
        "stop": habitat_sim.agent.ActionSpec("stop", habitat_sim.agent.ActuationSpec(amount=0.0)),
    }
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])


def make_tf2agent_state(tf: np.ndarray):
    p = tf[:3, 3]
    r = R.from_matrix(tf[:3, :3])
    quat = r.as_quat()  # xyzw
    state = habitat_sim.AgentState()
    state.position = p.reshape(-1)
    state.rotation.x, state.rotation.y, state.rotation.z, state.rotation.w = quat[0], quat[1], quat[2], quat[3]
    return state


def main(scene_id):
    logging.basicConfig(level=logging.INFO, format="[%(filename)s:%(lineno)d] %(message)s")

    # --- 全域設定 ---
    scene_name = scene_id
    result_path = "/data/dataset/FG_Nav/vlfm/"
    visualize = False
    sim_setting = {
        "scene": f"/data/dataset/HM3D_enviroment/v1/tasks/mp3d/{scene_name}/{scene_name}.glb",
        "enable_physics": False,
        "color_sensor": True,
        "depth_sensor": True,
        "height": 480,
        "width": 640,
        "sensor_height": camera_height,
        "move_forward": 0.25,
        "turn_right": 30.0,
        "default_agent": 0,
    }

    # --- 初始化模擬器和策略 (只需一次) ---
    cfg = make_cfg(sim_setting)
    sim = habitat_sim.Simulator(cfg)
    agent = sim.initialize_agent(sim_setting["default_agent"])

    if not sim.semantic_scene:
        logging.error("Semantic scene is not loaded. Cannot perform object distance calculation.")
        sim.close()
        return
    finder = ObjectFinder(sim)

    # 載入所有任務
    task_json_path = f"/home/ws/dataset/mp3d_color_dataset/{scene_name}/color_object_nav_dataset.json"
    with open(task_json_path, "r") as f:
        tasks = json.load(f)

    policy_kwargs = {
        "text_prompt": "Seems like there is a target_object ahead.",
        "pointnav_policy_path": "data/pointnav_weights.pth",
        "depth_image_shape": [224, 224],
        "pointnav_stop_radius": 0.5,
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
        "visualize": True,
    }
    policy_cfg = DictConfig(
        {
            "habitat_baselines": {
                "policy": {
                    "name": "HabitatITMPolicyV2",
                    "weights_path": "data/dummy_policy.pth",
                    "backbone": "resnet50",
                    "rnn_type": "LSTM",
                    "num_recurrent_layers": 2,
                    "hidden_size": 512,
                    **policy_kwargs,
                }
            },
            "habitat": {
                "simulator": {
                    "agents": {
                        "main_agent": {
                            "sim_sensors": {
                                "rgb_sensor": {"type": "HabitatSimRGBSensor", "height": 480, "width": 640},
                                "depth_sensor": {"type": "HabitatSimDepthSensor", "height": 480, "width": 640},
                            }
                        }
                    }
                }
            },
        }
    )
    observation_space = spaces.Dict(
        {
            "rgb": spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8),
            "depth": spaces.Box(low=0, high=10, shape=(224, 224, 1), dtype=np.float32),
            "compass": spaces.Box(low=-np.pi, high=np.pi, shape=(1,), dtype=np.float32),
            "gps": spaces.Box(low=-100, high=100, shape=(2,), dtype=np.float32),
            "heading": spaces.Box(low=-np.pi, high=np.pi, shape=(1,), dtype=np.float32),
            "object_map_rgbd": spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.float32),
            "value_map_rgbd": spaces.Tuple(()),
            "robot_xy": spaces.Box(low=-100, high=100, shape=(2,), dtype=np.float32),
            "robot_heading": spaces.Box(low=-np.pi, high=np.pi, shape=(1,), dtype=np.float32),
            "objectgoal": spaces.Box(low=0, high=255, shape=(1,), dtype=np.int64),
        }
    )
    policy = HabitatITMPolicyV2(
        observation_space=observation_space,
        action_space=spaces.Discrete(4),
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
        dataset_type="mp3d",
    )
    try:
        policy._itm = BLIP2ITMClient(port=12182)
        logging.info("Connected to BLIP2ITMClient on port 12182")
    except Exception as e:
        logging.error(f"Failed to connect to BLIP2ITMClient: {e}")
        raise
    first_show = True
    # === 最外層迴圈: 遍歷所有任務 ===
    for task_idx, task in enumerate(tasks):
        logging.info(f"========== Starting Task {task_idx} ==========")
        if task_idx < 0:
            logging.info(f"Skipping Task {task_idx} as per condition.")
            continue
        # --- 1. 為每個新任務重設 Agent 狀態 ---
        tf_habitat = np.array(task["tf_habitat"])
        agent.set_state(make_tf2agent_state(tf_habitat))

        # --- 2. 任務相關變數初始化 ---
        tf_global_to_episodic = np.linalg.inv(tf_habitat)
        finished_subgoal_ids = []
        goal_classes = [info["name"] for info in task["objects_info"]]
        num_targets = len(task["objects_info"])

        masks = torch.zeros(1, 1, device="cuda", dtype=torch.float)
        prev_actions = torch.zeros(1, 1, device="cuda", dtype=torch.long)

        # === 內層迴圈: 遍歷任務中的所有子目標 ===
        for i, object_info in enumerate(task["objects_info"]):
            target_object = object_info["name"]
            target_color_object = object_info["color_name"]
            object_id = variant_to_id.get(target_object, None)
            if object_id is None:
                object_id = -1
                logging.warning(
                    f"Target object '{target_object}' not in MP3D_ID_TO_NAME variants, setting object_id to -1."
                )

            logging.info(f"--- Navigating to Subgoal {i + 1}/{num_targets}: '{target_color_object}' ---")

            done, step = False, 0
            masks[0, 0] = 0
            rnn_hidden_states = (
                torch.zeros(
                    policy_cfg.habitat_baselines.policy.num_recurrent_layers,
                    1,
                    policy_cfg.habitat_baselines.policy.hidden_size,
                    device="cuda",
                ),
                torch.zeros(
                    policy_cfg.habitat_baselines.policy.num_recurrent_layers,
                    1,
                    policy_cfg.habitat_baselines.policy.hidden_size,
                    device="cuda",
                ),
            )
            while not done and step < 500:  # max_steps_per_target
                obs = sim.get_sensor_observations()
                # ... (感測器資料處理與座標變換，與原版相同) ...
                rgb = obs["color_sensor"][:, :, :3]
                depth = obs["depth_sensor"]
                depth_normalized = (np.clip(depth, 0.5, 5.0) - 0.5) / (5.0 - 0.5)
                rgb_tensor = torch.from_numpy(rgb).permute(0, 1, 2).unsqueeze(0).to("cuda", torch.uint8)
                depth_tensor = torch.from_numpy(depth_normalized).float().unsqueeze(0).unsqueeze(-1).to("cuda")
                state = sim.get_agent(0).state
                pose_tf = np.eye(4)
                pose_tf[:3, :3] = quaternion.as_rotation_matrix(
                    np.quaternion(state.rotation.w, state.rotation.x, state.rotation.y, state.rotation.z)
                )
                pose_tf[:3, 3] = state.position
                base_pose = tf_global_to_episodic @ pose_tf
                robot_xy = np.array([-base_pose[2, 3], base_pose[0, 3]], dtype=np.float32)
                heading_vector = base_pose[:3, :3] @ np.array([0, 0, -1])
                robot_heading = -np.arctan2(heading_vector[0], -heading_vector[2]).astype(np.float32)

                obs_vlfm = TensorDict(
                    {
                        "rgb": rgb_tensor,
                        "depth": depth_tensor,
                        "compass": torch.tensor([[robot_heading]], device="cuda"),
                        "gps": torch.from_numpy(robot_xy).float().to("cuda").unsqueeze(0),
                        "heading": torch.tensor([[0.0]], device="cuda"),
                        "object_map_rgbd": None,
                        "value_map_rgbd": None,
                        "robot_xy": torch.from_numpy(robot_xy).float().to("cuda").unsqueeze(0),
                        "robot_heading": torch.tensor([[robot_heading]], device="cuda"),
                        "objectgoal": torch.tensor([[object_id]], dtype=torch.int64, device="cuda"),
                        "objectgoal_name": target_object,
                        "object_name": target_object,
                    },
                    batch_size=[1],
                )

                policy_output = policy.act(
                    obs_vlfm, rnn_hidden_states, prev_actions=prev_actions, masks=masks, deterministic=True
                )
                masks[0, 0] = 1.0
                action_id = policy_output.actions.item()
                rnn_hidden_states = policy_output.rnn_hidden_states
                prev_actions[0, 0] = action_id

                if action_id == 0:
                    logging.info(f"Action STOP received for '{target_color_object}'.")
                    done = True
                else:
                    sim.step(ACTION_NAME_MAPPING[action_id])
                if visualize:
                    if first_show:
                        send_rgb_2(obs, policy._obstacle_map.visualize(), policy._value_map.visualize())
                        first_show = False
                    else:
                        send_rgb(obs, policy._obstacle_map.visualize(), policy._value_map.visualize())
                step += 1

            # --- 子目標結束，進行評估 ---
            final_pos = sim.get_agent(0).state.position
            target_instance_id = object_info["object_id"]
            _, closest_dist = finder.find_object_by_id(target_instance_id, final_pos)

            if closest_dist < 1.0:
                finished_subgoal_ids.append(i)
                logging.info(f"### SUCCESS: Subgoal {i + 1} reached! Distance: {closest_dist:.2f}m ###")
            else:
                logging.info(f"### FAILURE: Subgoal {i + 1} unreached! Distance: {closest_dist:.2f}m ###")

        # --- 任務結束，儲存結果 ---
        logging.info(f"Task {task_idx} finished. Generating result file...")
        subgoal_success_rate = len(finished_subgoal_ids) / num_targets if num_targets > 0 else 0.0

        result_data = {
            "task_id": task_idx,
            "scene": scene_name,
            "num_subgoals": num_targets,
            "subgoal_success_rate": subgoal_success_rate,
            "finished_subgoal_ids": finished_subgoal_ids,
            "goal_classes": goal_classes,
            "forward_dist": sim_setting["move_forward"],
            "turn_angle": sim_setting["turn_right"],
            "init_tf_hab": tf_habitat.tolist(),
        }

        output_dir = os.path.join(result_path, scene_name, "vlfm_result_temp")
        os.makedirs(output_dir, exist_ok=True)
        output_filename = os.path.join(output_dir, f"{task_idx:02d}.json")

        with open(output_filename, "w") as f:
            json.dump(result_data, f, indent=4)
        logging.info(f"Result for task {task_idx} saved to {output_filename}")

    # --- 所有任務結束 ---
    logging.info("All tasks have been attempted.")
    sim.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    scence_list = [
        "JmbYfDe2QKZ",
    ]
    for scene_id in scence_list:
        main(scene_id)
