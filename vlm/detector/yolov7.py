import sys
from typing import List, Optional

import cv2
import numpy as np
import torch

from vlm.coco_classes import COCO_CLASSES
from vlm.detector.detections import ObjectDetections

from ..clients import YOLOv7Client as YOLOv7Client
from ..server_wrapper import ServerMixin, host_model, str_to_image

sys.path.insert(0, "yolov7/")
try:
    from models.experimental import attempt_load  # noqa: E402
    from utils.datasets import letterbox  # noqa: E402
    from utils.general import (  # noqa: E402
        check_img_size,
        non_max_suppression,
        scale_coords,
    )
    from utils.torch_utils import TracedModel  # noqa: E402


except Exception:
    print("Could not import yolov7. This is OK if you are only using the client.")
sys.path.pop(0)


class YOLOv7:
    def __init__(
        self, weights: str, image_size: int = 640, half_precision: bool = True
    ):
        """Loads the model and saves it to a field."""
        self.device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.half_precision = self.device.type != "cpu" and half_precision
        self.model = attempt_load(weights, map_location=self.device)  # load FP32 model
        self.stride = int(self.model.stride.max())
        self.image_size = check_img_size(image_size, s=self.stride)  # check img_size
        self.model = TracedModel(self.model, self.device, self.image_size)
        if self.half_precision:
            self.model.half()  # to FP16

        # Warm-up
        if self.device.type != "cpu":
            dummy_img = torch.rand(
                1, 3, self.image_size, self.image_size
            ).to(self.device)
            if self.half_precision:
                dummy_img = dummy_img.half()
            with torch.inference_mode():
                for _ in range(3):
                    self.model(dummy_img)

    @torch.inference_mode()
    def predict(
        self,
        image: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        classes: Optional[List[str]] = None,
        agnostic_nms: bool = False,
    ) -> ObjectDetections:
        """
        Outputs bounding box and class prediction data for the given image.

        Args:
            image (np.ndarray): An RGB image represented as a numpy array.
            conf_thres (float): Confidence threshold for filtering detections.
            iou_thres (float): IOU threshold for filtering detections.
            classes (list): List of classes to filter by.
            agnostic_nms (bool): Whether to use agnostic NMS.
        """
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("YOLOv7 expects an HxWx3 image")
        orig_shape = image.shape
        # Habitat and ROS clients provide RGB images.  YOLOv7's model input is
        # RGB as well, so preserve channel order and let letterbox maintain the
        # original aspect ratio.
        # E6E downsamples by 64. A 480-pixel input padded for stride 32
        # fails when the feature pyramid concatenates the 7- and 8-cell maps.
        img = letterbox(image, new_shape=self.image_size, stride=self.stride)[0]
        img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img = torch.from_numpy(img).to(self.device)
        img = img.half() if self.half_precision else img.float()  # uint8 to fp16/32
        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Inference
        pred = self.model(img)[0]

        # Apply NMS
        pred = non_max_suppression(
            pred,
            conf_thres,
            iou_thres,
            classes=classes,
            agnostic=agnostic_nms,
        )[0]
        # Rescale boxes from img_size to im0 size
        pred[:, :4] = scale_coords(img.shape[2:], pred[:, :4], orig_shape).round()
        pred[:, 0] /= orig_shape[1]
        pred[:, 1] /= orig_shape[0]
        pred[:, 2] /= orig_shape[1]
        pred[:, 3] /= orig_shape[0]
        boxes = pred[:, :4]
        logits = pred[:, 4]
        phrases = [COCO_CLASSES[int(i)] for i in pred[:, 5]]
        detections = ObjectDetections(
            boxes, logits, phrases, image_source=image, fmt="xyxy"
        )
        return detections


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=12184)
    args = parser.parse_args()

    print("Loading model...")

    class YOLOv7Server(ServerMixin, YOLOv7):
        def process_payload(self, payload: dict) -> dict:
            agnostic_nms = payload["agnostic_nms"]
            conf_thres = payload["conf_thres"]
            iou_thres = payload["iou_thres"]
            image = str_to_image(payload["image"])
            return self.predict(
                image,
                agnostic_nms=agnostic_nms,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
            ).to_json()

    yolov7 = YOLOv7Server("data/yolov7-e6e.pt")
    print("Model loaded!")
    print(f"Hosting on port {args.port}...")
    host_model(yolov7, name="yolov7", port=args.port)
