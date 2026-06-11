# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import colorsys
import os
import uuid
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as F

from vlfm.vlm.detections import ObjectDetections

from .server_wrapper import ServerMixin, host_model, send_request, str_to_image

try:
    from groundingdino.util.inference import load_model, predict
except ModuleNotFoundError:
    print("Could not import groundingdino. This is OK if you are only using the client.")

GROUNDING_DINO_CONFIG = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_WEIGHTS = "data/groundingdino_swint_ogc.pth"
CLASSES = "chair . person . dog ."  # Default classes. Can be overridden at inference.


class GroundingDINO:
    def __init__(
        self,
        config_path: str = GROUNDING_DINO_CONFIG,
        weights_path: str = GROUNDING_DINO_WEIGHTS,
        caption: str = CLASSES,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        device: torch.device = torch.device("cuda:1"),
    ):
        self.model = load_model(model_config_path=config_path, model_checkpoint_path=weights_path).to(device)
        self.caption = caption
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def predict(self, image: np.ndarray, caption: Optional[str] = None) -> ObjectDetections:
        """
        This function makes predictions on an input image tensor or numpy array using a
        pretrained model.

        Arguments:
            image (np.ndarray): An image in the form of a numpy array.
            caption (Optional[str]): A string containing the possible classes
                separated by periods. If not provided, the default classes will be used.

        Returns:
            ObjectDetections: An instance of the ObjectDetections class containing the
                object detections.
        """
        # Convert image to tensor and normalize from 0-255 to 0-1
        image_tensor = F.to_tensor(image)
        image_transformed = F.normalize(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if caption is None:
            caption_to_use = self.caption
        else:
            caption_to_use = caption
        print("Caption:", caption_to_use)
        with torch.inference_mode():
            boxes, logits, phrases = predict(
                model=self.model,
                image=image_transformed,
                caption=caption_to_use,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
            )
        detections = ObjectDetections(boxes, logits, phrases, image_source=image)

        # Remove detections whose class names do not exactly match the provided classes
        classes = caption_to_use[: -len(" .")].split(" . ")
        detections.filter_by_class(classes)

        return detections


class GroundingDINOClient:
    def __init__(self, port: int = 12181):
        self.url = f"http://localhost:{port}/gdino"

    def predict(self, image_numpy: np.ndarray, caption: Optional[str] = "") -> ObjectDetections:
        response = send_request(self.url, image=image_numpy, caption=caption)
        detections = ObjectDetections.from_json(response, image_source=image_numpy)

        return detections


def visualize_detections(
    image: np.ndarray,
    detections: ObjectDetections,
    output_dir: str = "vis_results",
    font_scale: float = 0.5,
    box_thickness: int = 2,
    text_thickness: int = 1,
    show: bool = True,
) -> str:
    """
    在图像上绘制检测框和标签，并保存到指定目录。

    参数:
        image (np.ndarray): 原始图像（RGB格式）
        detections (ObjectDetections): 检测结果对象
        output_dir (str): 可视化图像保存目录
        font_scale (float): 标签字体大小
        box_thickness (int): 边界框线条厚度
        text_thickness (int): 标签文本线条厚度
        show (bool): 是否显示可视化图像

    返回:
        str: 保存的图像文件路径
    """
    print(
        f"检测结果: boxes={len(detections.boxes)}, phrases={detections.phrases}, scores/logits={getattr(detections, 'scores', getattr(detections, 'logits', None))}"
    )
    return
    # 验证输入图像
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("输入图像必须是 3 通道 RGB 图像")
    if image.dtype != np.uint8:
        raise ValueError("输入图像的数据类型必须是 np.uint8")

    # 创建输出目录
    try:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    except PermissionError:
        raise PermissionError(f"无法创建目录 {output_dir}：权限不足")

    # 生成唯一文件名
    filename = f"{uuid.uuid4()}.jpg"
    output_path = os.path.join(output_dir, filename)

    # 转换为 BGR 格式
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    vis_image = image_bgr.copy()

    # 如果没有检测结果，直接保存原图
    if not detections.phrases:
        print("没有检测到任何对象")
        if not cv2.imwrite(output_path, vis_image):
            raise IOError(f"无法保存图像到 {output_path}")
        if show:
            cv2.imshow("Detections", vis_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return output_path

    # 生成颜色（基于唯一类别）
    unique_phrases = list(dict.fromkeys(detections.phrases))
    hsv_colors = [(i / len(unique_phrases), 1, 1) for i in range(len(unique_phrases))]
    rgb_colors = [tuple((np.array(colorsys.hsv_to_rgb(*hsv)) * 255).astype(int)) for hsv in hsv_colors]
    phrase_to_color = {phrase: rgb_colors[i] for i, phrase in enumerate(unique_phrases)}

    # 检查 scores 或 logits 属性
    if hasattr(detections, "scores"):
        get_score = lambda i: detections.scores[i]
    elif hasattr(detections, "logits"):
        get_score = lambda i: detections.logits[i]
    else:
        raise AttributeError("ObjectDetections 对象缺少 'scores' 或 'logits' 属性")

    # 绘制边界框和标签
    h, w = image.shape[:2]
    for i, box in enumerate(detections.boxes):
        x1, y1, x2, y2 = map(int, box)
        # 验证边界框坐标
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue  # 跳过无效框

        label = detections.phrases[i]
        score = get_score(i)
        color = phrase_to_color[label]

        # 绘制边界框
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, box_thickness)

        # 准备标签文本
        text = f"{label} {score:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
        text_offset_x = x1
        text_offset_y = max(0, y1 - 5)

        # 绘制文本背景
        cv2.rectangle(
            vis_image, (text_offset_x, text_offset_y), (x1 + text_width, text_offset_y + text_height), color, -1
        )

        # 绘制文本
        cv2.putText(
            vis_image,
            text,
            (text_offset_x, text_offset_y + text_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            text_thickness,
        )

    # 保存图像
    if not cv2.imwrite(output_path, vis_image):
        raise IOError(f"无法保存图像到 {output_path}")

    # 显示图像（可选）
    if show:
        cv2.imshow("Detections", vis_image)
        cv2.waitKey()

    print(f"[可视化] 保存图像至: {output_path}")
    return output_path


class GroundingDINOServer(ServerMixin, GroundingDINO):
    def process_payload(self, payload: dict) -> dict:
        # 将 base64 字符串转换为图像
        image = str_to_image(payload["image"])
        # 执行预测
        detections = self.predict(image, caption=payload["caption"])
        output_dir = "/home/ws/code/vlfm/vis_results/"
        # 可视化检测结果
        visualize_detections(image=image, detections=detections, output_dir=output_dir)

        # 返回检测结果的 JSON 表示
        return detections.to_json()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=12181)
    args = parser.parse_args()

    print("Loading model...")

    gdino = GroundingDINOServer()
    print("Model loaded!")
    print(f"Hosting on port {args.port}...")
    host_model(gdino, name="gdino", port=args.port)
