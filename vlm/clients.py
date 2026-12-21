"""Lightweight model clients used by Habitat without importing torch or the model packages."""

import math
from typing import List, Optional

import numpy as np

from .detector.detections import ObjectDetections
from .server_wrapper import send_request, str_to_bool_arr


class YOLOv7Client:
    def __init__(self, port: int = 12184):
        self.url = f"http://127.0.0.1:{port}/yolov7"

    def predict(
        self,
        image_numpy: np.ndarray,
        agnostic_nms: bool = True,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ) -> ObjectDetections:
        response = send_request(
            self.url,
            image=image_numpy,
            agnostic_nms=agnostic_nms,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
        )
        detections = ObjectDetections.from_json(response, image_source=image_numpy)
        return detections


class GroundingDINOClient:
    def __init__(self, port: int = 12181):
        self.url = f"http://127.0.0.1:{port}/gdino"

    def predict(
        self,
        image_numpy: np.ndarray,
        caption: Optional[str] = "",
        box_threshold: Optional[float] = 0.35,
        text_threshold: Optional[float] = 0.25,
    ) -> ObjectDetections:
        response = send_request(
            self.url,
            image=image_numpy,
            caption=caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        detections = ObjectDetections.from_json(response, image_source=image_numpy)
        return detections


class MobileSAMClient:
    def __init__(self, port: int = 12183):
        self.url = f"http://127.0.0.1:{port}/mobile_sam"

    def segment_bbox(self, image: np.ndarray, bbox: List[int]) -> np.ndarray:
        if len(bbox) != 4:
            raise ValueError("Bounding box must contain four coordinates")
        response = send_request(self.url, image=image, bbox=[int(v) for v in bbox])
        cropped_mask_str = response["cropped_mask"]
        cropped_mask = str_to_bool_arr(cropped_mask_str, shape=tuple(image.shape[:2]))

        return cropped_mask.astype(np.uint8, copy=False)


class BLIP2ITMClient:
    def __init__(self, port: int = 12182):
        self.url = f"http://127.0.0.1:{port}/blip2itm"

    def cosine(self, image: np.ndarray, txt: str) -> float:
        value = float(send_request(self.url, image=image, txt=txt, head="cosine")["response"])
        if not math.isfinite(value) or abs(value) > 1.0001:
            raise ValueError("Invalid image-text cosine")
        return min(1.0, max(-1.0, value))

    def itm_score(self, image: np.ndarray, txt: str) -> float:
        return float(send_request(self.url, image=image, txt=txt, head="itm")["itm score"])

    def scores(self, image: np.ndarray, txt: str):
        result = send_request(self.url, image=image, txt=txt)
        return float(result["response"]), float(result["itm score"])
