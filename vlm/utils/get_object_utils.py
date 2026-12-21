import cv2
import numpy as np
import time

from vlm.detector.yoloe import YOLOEClient
from vlm.utils.get_itm_message import get_itm_message

yoloe_detector = YOLOEClient(port=12184)


def get_segmentation(segmented_img, idx, detections, img, label, score, color):
    # Segmentation is in unpadded image coordinates. A bounding box is not
    # valid object evidence, especially for background pixels at other depths.
    mask = detections.masks[idx]
    if mask is None or mask.shape != img.shape[:2]:
        raise ValueError("Missing or misaligned YOLOE instance mask")
    object_mask = np.asarray(mask, dtype=np.uint8)
    if segmented_img is None:
        return None, object_mask

    bbox_denorm = detections.boxes[idx] * np.array(
        [img.shape[1], img.shape[0], img.shape[1], img.shape[0]]
    )
    x1, y1, x2, y2 = [int(v) for v in bbox_denorm]
    x1 = max(x1, 0)
    y1 = max(y1, 0)
    x2 = min(x2, img.shape[1] - 1)
    y2 = min(y2, img.shape[0] - 1)

    contours, _ = cv2.findContours(
        object_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        cv2.drawContours(segmented_img, [contour], 0, color, 4)

    cv2.rectangle(
        segmented_img,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    label_text = f"{label} ({score:.2f})"
    (text_width, text_height), _ = cv2.getTextSize(
        label_text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2
    )
    label_x = x1
    label_y = y1 - text_height
    cv2.rectangle(
        segmented_img,
        (label_x, label_y - 30),
        (label_x + text_width, label_y + text_height),
        color,
        2,
    )
    cv2.putText(
        segmented_img,
        label_text,
        (label_x, label_y),
        cv2.FONT_HERSHEY_DUPLEX,
        0.7,
        (255, 255, 255),
        1,
    )

    return segmented_img, object_mask


def _get_yoloe_params(cfg):
    params = cfg.yoloe
    return params.confidence_threshold, params.iou_threshold, params.agnostic_nms


def _merge_labels(right_label, similar_answer):
    # All target aliases share slot zero. The map holds four alternative slots.
    targets = dict.fromkeys(v.strip() for v in right_label.split("|") if v.strip())
    if not targets:
        raise ValueError("A nonempty target label is required")
    alternatives = dict.fromkeys(v.strip() for v in similar_answer if v.strip())
    slots = dict.fromkeys(targets, 0)
    for name in alternatives:
        if name not in targets and len(slots) < len(targets) + 4:
            slots[name] = len(slots) - len(targets) + 1
    return slots


def get_object(right_label, img, cfg, similar_answer, return_stats=False, *, annotate=True):
    slots = _merge_labels(right_label, similar_answer)
    conf_thres, iou_thres, agnostic_nms = _get_yoloe_params(cfg)
    started = time.perf_counter()
    detections = yoloe_detector.predict(
        img, classes=list(slots), agnostic_nms=agnostic_nms,
        conf_thres=conf_thres, iou_thres=iou_thres,
    )
    latency = (time.perf_counter() - started) * 1000.0
    frame = img.copy() if annotate else None
    scores, masks, labels = [], [], []
    for idx, name in enumerate(detections.phrases):
        if name not in slots:
            raise ValueError(f"YOLOE returned an unrequested category: {name!r}")
        slot = slots[name]
        score = float(detections.logits[idx])
        frame, mask = get_segmentation(
            frame, idx, detections, img, name, score,
            color=(255, 0, 0) if slot == 0 else (0, 255, 0),
        )
        scores.append(score)
        masks.append(mask)
        labels.append(slot)
    if return_stats:
        return frame, scores, masks, labels, {"yoloe_latency_ms": latency}
    return frame, scores, masks, labels


def get_object_with_itm(label, img, cfg):
    score_list = []
    object_masks_list = []
    cosine_list = []
    itm_score_list = []
    segmented_img = img.copy()

    conf_thres, iou_thres, agnostic_nms = _get_yoloe_params(cfg)
    detections = yoloe_detector.predict(
        img,
        classes=[label],
        agnostic_nms=agnostic_nms,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
    )

    for idx in range(len(detections.logits)):
        label_detected = detections.phrases[idx]
        score = detections.logits[idx].item()
        if label_detected != label:
            continue

        segmented_img, object_mask = get_segmentation(
            segmented_img, idx, detections, img, label_detected, score, color=(255, 0, 0)
        )
        img_detected = crop_and_expand_box(img, detections, idx)
        cosine, itm_score = get_itm_message(img_detected, label)
        print(f"cosine: {cosine:.3f}, itm_score: {itm_score:.3f}")
        score_list.append(score)
        object_masks_list.append(object_mask)
        cosine_list.append(cosine)
        itm_score_list.append(itm_score)

    return segmented_img, score_list, object_masks_list, cosine_list, itm_score_list


def crop_and_expand_box(img, detections, idx, expand_pixels=0.4):
    x_min, y_min, x_max, y_max = detections.boxes[idx]
    x_min = int(x_min * img.shape[1])
    y_min = int(y_min * img.shape[0])
    x_max = int(x_max * img.shape[1])
    y_max = int(y_max * img.shape[0])

    x_min = max(int(x_min * (1 - expand_pixels)), 0)
    y_min = max(int(y_min * (1 - expand_pixels)), 0)
    x_max = min(int(x_max * (1 + expand_pixels)), img.shape[1] - 1)
    y_max = min(int(y_max * (1 + expand_pixels)), img.shape[0] - 1)

    img_detected = img[y_min : y_max + 1, x_min : x_max + 1]
    return img_detected
