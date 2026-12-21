import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from llm.answer_reader.answer_reader import read_answer
from llm.utils.only_answer import only_answer
from vlm.detector.detections import ObjectDetections
from vlm.server_wrapper import bool_arr_to_str, str_to_bool_arr, str_to_image, send_request
from vlm.utils import get_object_utils as objects


class PerceptionTests(unittest.TestCase):
    def test_offline_hm3d_answers(self):
        with TemporaryDirectory() as d:
            response = Path(d) / "should-not-exist.txt"
            cache = Path(d) / "answers.txt"
            contents = "chair: ['couch', 0.5, 'everywhere']"
            cache.write_text(contents)
            offline = SimpleNamespace(llm_client="cache_only")
            self.assertEqual(read_answer(cache, response, "chair", offline),
                             (["couch"], "everywhere", 0.5))
            with self.assertRaisesRegex(ValueError, "No cached answer"):
                read_answer(cache, response, "missing", offline)
            self.assertFalse(response.exists())
            self.assertEqual(cache.read_text(), contents)

    def test_coordinates_scores_and_labels_stay_together(self):
        pred = ObjectDetections([[0.5, 0.5, 0.6, 0.4], [0.8, 0.4, 0.2, 0.2]],
                                [0.4, 0.8], ["chair", "bed"], None)
        np.testing.assert_allclose(pred.boxes[0], [0.2, 0.3, 0.8, 0.7], atol=1e-6)
        obj = ObjectDetections.from_json(pred.to_json())
        obj.filter_by_conf(0.6)
        self.assertEqual(obj.phrases, ["bed"])
        np.testing.assert_allclose(obj.boxes[0], pred.boxes[1])
        obj.filter_by_class(["chair"])
        self.assertEqual(obj.boxes.shape, (0, 4))
        self.assertEqual(ObjectDetections.from_json(obj.to_json()).num_detections, 0)
        for logit in [math.nan, 1.1, -0.1]:
            with self.assertRaises(ValueError):
                ObjectDetections([[0, 0, 1, 1]], [logit], ["chair"], None)
        with self.assertRaises(ValueError):
            ObjectDetections([], [0.9], ["bed"], None)

    def test_multiple_aliases_and_four_alternatives(self):
        img = np.zeros((64, 64, 3), np.uint8)
        cfg = SimpleNamespace(yolo=SimpleNamespace(
            agnostic_nms=True, confidence_threshold_yolo=0.2, iou_threshold_yolo=0.5))
        labels = ["chair", "bed", "toilet", "couch", "sink", "bench", "tv"]
        pred = ObjectDetections([[0.2, 0.2, 0.8, 0.8]] * len(labels),
                                [0.7] * len(labels), labels, None, "xyxy")
        with patch.object(objects.yolov7_detector, "predict", return_value=pred), \
             patch.object(objects.sam_segmentor, "segment_bbox", return_value=np.ones((64, 64))):
            _, scores, masks, slots = objects.get_object(
                "chair|bed", img, cfg, ["bed", "toilet", "couch", "sink", "sink", "bench", "tv"])
        self.assertEqual(slots, [0, 0, 1, 2, 3, 4])
        self.assertEqual(len(masks), len(scores))
        self.assertEqual(img.max(), 0)

    def test_headless_detection_skips_drawing_without_changing_masks(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        mask = np.ones(image.shape[:2], dtype=np.uint8)
        cfg = SimpleNamespace(yolo=SimpleNamespace(
            agnostic_nms=True, confidence_threshold_yolo=0.2, iou_threshold_yolo=0.5))
        pred = ObjectDetections([[0.1, 0.2, 0.7, 0.8]], [0.9], ["chair"], None, "xyxy")
        with patch.object(objects.yolov7_detector, "predict", return_value=pred), \
             patch.object(objects.sam_segmentor, "segment_bbox", return_value=mask), \
             patch.object(objects.cv2, "findContours") as draw:
            frame, scores, masks, labels = objects.get_object("chair", image, cfg, [], annotate=False)
        draw.assert_not_called()
        self.assertIsNone(frame)
        self.assertEqual(labels, [0])
        self.assertAlmostEqual(scores[0], 0.9)
        np.testing.assert_array_equal(mask, masks[0])

    def test_mask_transport_and_bad_input(self):
        mask = np.array([[True, False], [False, True]])
        encoded = bool_arr_to_str(mask)
        np.testing.assert_array_equal(str_to_bool_arr(encoded, mask.shape), mask)
        with self.assertRaises(ValueError):
            str_to_bool_arr(encoded, (3, 3))
        with self.assertRaises(ValueError):
            str_to_bool_arr("invalid!", (2, 2))
        with self.assertRaises(ValueError):
            str_to_image("invalid!")

    def test_retry_is_bounded(self):
        with patch("vlm.server_wrapper._send_request", side_effect=TimeoutError) as request, \
             patch("vlm.server_wrapper.time.sleep"):
            with self.assertRaises(RuntimeError):
                send_request("http://127.0.0.1/test", retries=2)
        self.assertEqual(request.call_count, 2)

    def test_hints_are_data_and_malformed_answers_are_not_cached(self):
        self.assertEqual(only_answer("Answer: [chair, dining table, 0.4, kitchen]"),
                         ["chair", "dining table", 0.4, "kitchen"])
        with TemporaryDirectory() as d:
            cache = Path(d) / "answers"
            responses = Path(d) / "responses"
            cache.write_text("chair: [str(3), 0.4, 'room']\n")
            with self.assertRaises(ValueError):
                read_answer(cache, responses, "chair", "none")
            previous = cache.read_bytes()
            for bad in [True, math.nan, -1, 2]:
                with patch("llm.answer_reader.answer_reader.get_answer",
                           return_value=([bad, "room"], "answer")), self.assertRaises(ValueError):
                    read_answer(cache, responses, "bed", "none")
            self.assertEqual(read_answer(cache, responses, "bed", "none"), ([], "everywhere", 0.0))
            self.assertEqual(cache.read_bytes(), previous)
            self.assertFalse(responses.exists())


if __name__ == "__main__":
    unittest.main()
