import os
import threading
from typing import Any, List, Optional, Tuple

import numpy as np

from basic_utils.path_utils import resolve_existing_path
from vlm.detector.detections import ObjectDetections

from ..server_wrapper import (
    ServerMixin,
    bool_arr_to_str,
    host_model,
    send_request,
    str_to_bool_arr,
    str_to_image,
)

YOLOE_WEIGHTS = "data/yoloe-11l-seg.pt"


class YOLOEDetector:
    def __init__(
        self,
        weights: str = YOLOE_WEIGHTS,
        image_size: int = 640,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from ultralytics import YOLOE

        weights = resolve_existing_path(weights)
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.weights = weights
        self.image_size = image_size
        self.device = device
        self.model = YOLOE(weights).to(self.device)
        self._predict_lock = threading.Lock()
        self._cached_classes: Tuple[str, ...] = ()
        self._cached_text_pe: Optional[Any] = None

    def warmup(self) -> None:
        dummy_image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        self.predict(dummy_image, classes=["chair"])

    def predict(
        self,
        image: np.ndarray,
        classes: List[str],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        agnostic_nms: bool = True,
    ) -> ObjectDetections:
        import torch

        classes = self._normalize_classes(classes)

        if not classes:
            return self._empty_detections(image)

        with self._predict_lock:
            self._apply_classes(classes)
            with torch.inference_mode():
                result = self.model.predict(
                    # Habitat and CLIP use RGB. Ultralytics expects BGR NumPy inputs.
                    source=np.ascontiguousarray(image[:, :, ::-1]),
                    retina_masks=True,
                    conf=conf_thres,
                    iou=iou_thres,
                    agnostic_nms=agnostic_nms,
                    imgsz=self.image_size,
                    device=self.device,
                    verbose=False,
                )[0]

            if result.boxes is None or len(result.boxes) == 0:
                return self._empty_detections(image)

            boxes = result.boxes.xyxyn.detach().cpu().float()
            logits = result.boxes.conf.detach().cpu().float()
            class_ids = result.boxes.cls.detach().cpu().int().tolist()
            phrases = [result.names[int(class_id)] for class_id in class_ids]
            masks = self._extract_masks(result, image.shape[:2])

        return ObjectDetections(
            boxes=boxes,
            logits=logits,
            phrases=phrases,
            masks=masks,
            image_source=image,
            fmt="xyxy",
        )

    @staticmethod
    def _normalize_classes(classes: List[str]) -> Tuple[str, ...]:
        normalized = [label.strip() for label in classes if label and label.strip()]
        return tuple(dict.fromkeys(normalized))

    @staticmethod
    def _empty_detections(image: np.ndarray) -> ObjectDetections:
        return ObjectDetections(
            boxes=np.empty((0, 4), dtype=np.float32),
            logits=np.empty((0,), dtype=np.float32),
            phrases=[],
            masks=[],
            image_source=image,
            fmt="xyxy",
        )

    def _apply_classes(self, classes: Tuple[str, ...]) -> None:
        import torch

        # Text features belong to the ordered vocabulary. Keep the last one only.
        if classes != self._cached_classes:
            with torch.inference_mode():
                self._cached_text_pe = self.model.get_text_pe(list(classes))
            self._cached_classes = classes
        self.model.set_classes(list(classes), self._cached_text_pe)

    @staticmethod
    def _extract_masks(result, image_shape: Tuple[int, int]) -> List[np.ndarray]:
        # A direct resize from the letterboxed model input shifts projected points.
        # retina_masks=True already reverses padding and scaling at the source.
        if result.masks is None or result.masks.data is None:
            raise ValueError("YOLOE segmentation returned boxes without masks")
        masks = result.masks.data.detach().cpu().numpy()
        if masks.shape != (len(result.boxes), *image_shape):
            raise ValueError("YOLOE masks do not match the original image or detection count")
        return [mask > 0.5 for mask in masks]


class YOLOEClient:
    def __init__(self, port: int = 12184):
        self.url = f"http://localhost:{port}/yoloe"

    def predict(
        self,
        image_numpy: np.ndarray,
        classes: List[str],
        agnostic_nms: bool = True,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ) -> ObjectDetections:
        response = send_request(
            self.url,
            image=image_numpy,
            classes=classes,
            agnostic_nms=agnostic_nms,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
        )
        masks = response.get("masks")
        if not isinstance(masks, list) or len(masks) != len(response["phrases"]):
            raise ValueError("YOLOE response has an invalid mask count")
        decoded = [str_to_bool_arr(mask, image_numpy.shape[:2]) for mask in masks]
        return ObjectDetections.from_json({**response, "masks": decoded}, image_numpy)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=12184)
    parser.add_argument("--weights", type=str, default=os.environ.get("YOLOE_WEIGHTS", YOLOE_WEIGHTS))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    print("Loading YOLOE model...")

    class YOLOEServer(ServerMixin, YOLOEDetector):
        def process_payload(self, payload: dict) -> dict:
            image = str_to_image(payload["image"])
            detections = self.predict(
                image,
                classes=payload["classes"],
                agnostic_nms=payload["agnostic_nms"],
                conf_thres=payload["conf_thres"],
                iou_thres=payload["iou_thres"],
            )
            response = detections.to_json()
            response["masks"] = [
                bool_arr_to_str(mask)
                for mask in detections.masks
            ]
            return response

    # Ultralytics resolves the text encoder relative to the process directory.
    weights = resolve_existing_path(args.weights)
    encoder = os.path.join(os.path.dirname(weights), "mobileclip_blt.ts")
    if not os.path.isfile(encoder):
        parser.error(f"Missing {encoder}. Run python3 tools/model_assets.py")
    os.chdir(os.path.dirname(weights))
    yoloe = YOLOEServer(weights=weights, image_size=args.imgsz)
    print("Model loaded!")
    print("Warming up YOLOE model...")
    yoloe.warmup()
    print("YOLOE warmup complete!")
    print(f"Hosting on port {args.port}...")
    host_model(yoloe, name="yoloe", port=args.port)
