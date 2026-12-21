import os
from typing import Any, List, Optional

import numpy as np
import torch

from ..clients import MobileSAMClient as MobileSAMClient
from ..server_wrapper import (
    ServerMixin,
    bool_arr_to_str,
    host_model,
    str_to_image,
)

try:
    from mobile_sam import SamPredictor, sam_model_registry
except ModuleNotFoundError:
    print("Could not import mobile_sam. This is OK if you are only using the client.")


class MobileSAM:
    def __init__(
        self,
        sam_checkpoint: str,
        model_type: str = "vit_t",
        device: Optional[Any] = None,
    ) -> None:
        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
        self.device = device

        mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        mobile_sam.to(device=device)
        mobile_sam.eval()
        self.predictor = SamPredictor(mobile_sam)
        # The server is single-threaded. Multiple boxes often share one RGB frame.
        self._encoded_image = None

    def segment_bbox(self, image: np.ndarray, bbox: List[int]):
        """Return the full-image mask and IoU prediction, reusing only identical pixels."""
        with torch.inference_mode():
            if self._encoded_image is None or not np.array_equal(image, self._encoded_image):
                # Invalidate before encoding so a failed set_image cannot reuse stale features.
                self._encoded_image = None
                self.predictor.set_image(image)
                self._encoded_image = image.copy()
            masks, iou_predictions, _ = self.predictor.predict(
                box=np.array(bbox), multimask_output=False
            )
        return masks[0], iou_predictions


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=12183)
    args = parser.parse_args()

    print("Loading model...")

    class MobileSAMServer(ServerMixin, MobileSAM):
        def process_payload(self, payload: dict) -> dict:
            image = str_to_image(payload["image"])
            cropped_mask, _ = self.segment_bbox(image, payload["bbox"])
            cropped_mask_str = bool_arr_to_str(cropped_mask)
            return {"cropped_mask": cropped_mask_str}

    mobile_sam = MobileSAMServer(
        sam_checkpoint=os.environ.get("MOBILE_SAM_CHECKPOINT", "data/mobile_sam.pt")
    )
    print("Model loaded!")
    print(f"Hosting on port {args.port}...")
    host_model(mobile_sam, name="mobile_sam", port=args.port)
