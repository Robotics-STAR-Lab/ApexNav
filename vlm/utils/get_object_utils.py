import cv2
import numpy as np
from vlm.coco_classes import COCO_CLASSES
from vlm.clients import YOLOv7Client, MobileSAMClient, GroundingDINOClient
from vlm.utils.get_itm_message import get_itm_message

yolov7_detector = YOLOv7Client(port=12184)
sam_segmentor = MobileSAMClient(port=12183)
dino_detector = GroundingDINOClient(port=12181)


def get_segmentation(segmented_img, idx, detections, img, label, score, color):
    object_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    box = detections.boxes[idx]
    if hasattr(box, "detach"):
        box = box.detach().cpu().numpy()
    bbox_denorm = np.asarray(box, dtype=np.float32).reshape(-1)
    if bbox_denorm.size != 4 or not np.isfinite(bbox_denorm).all():
        return segmented_img, object_mask
    # Detector responses are normalized to [0, 1].  Clamp before converting to
    # pixels so malformed model output cannot index outside the image.
    bbox_denorm = bbox_denorm * np.array(
        [img.shape[1], img.shape[0], img.shape[1], img.shape[0]], dtype=np.float32
    )
    x1, y1, x2, y2 = bbox_denorm
    x1, x2 = sorted((int(round(x1)), int(round(x2))))
    y1, y2 = sorted((int(round(y1)), int(round(y2))))
    x1, x2 = max(0, x1), min(img.shape[1] - 1, x2)
    y1, y2 = max(0, y1), min(img.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return segmented_img, object_mask
    bbox_area = (x2 - x1) * (y2 - y1)
    img_area = img.shape[0] * img.shape[1]

    if bbox_area / img_area < 0.99:
        object_mask = sam_segmentor.segment_bbox(img, [x1, y1, x2, y2])
        object_mask = np.asarray(object_mask, dtype=np.uint8)
        if object_mask.shape != img.shape[:2]:
            raise ValueError(
                f"Segmentation mask shape {object_mask.shape} does not match image {img.shape[:2]}"
            )
        if segmented_img is None:
            return None, object_mask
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


def get_object(right_label, img, cfg, similar_answer, *, annotate=True):
    score_list = []
    object_masks_list = []
    segmented_img = img.copy() if annotate else None
    label_list = []
    coco_label = []
    dino_label = []
    right_label_list = [item for item in map(str.strip, str(right_label).split('|')) if item]
    similar_answer = similar_answer or []
    similar_answer = [str(item).strip() for item in similar_answer if str(item).strip()]
    target_labels = set(right_label_list)
    alternatives = [v for v in dict.fromkeys(similar_answer) if v not in target_labels][:4]
    all_answer = list(dict.fromkeys(right_label_list)) + alternatives
    label_to_index = {name: i for i, name in enumerate(alternatives, start=1)}
    for label in all_answer:
        if label in COCO_CLASSES:
            coco_label.append(label)
        else:
            dino_label.append(label)

    if any(item in dino_label for item in right_label_list):
        dino_label = all_answer
        coco_label = []
        for label in right_label_list:
            if label in COCO_CLASSES:
                coco_label.append(label)

    def collect(detections, allowed):
        for idx, label in enumerate(detections.phrases):
            if label not in allowed:
                continue
            slot = 0 if label in target_labels else label_to_index[label]
            score = float(detections.logits[idx])
            color = (255, 0, 0) if slot == 0 else (0, 255, 0)
            _, mask = get_segmentation(segmented_img, idx, detections, img, label, score, color)
            if mask.any():
                score_list.append(score)
                object_masks_list.append(mask)
                label_list.append(slot)

    if coco_label:
        collect(yolov7_detector.predict(
            img, agnostic_nms=cfg.yolo.agnostic_nms,
            conf_thres=cfg.yolo.confidence_threshold_yolo, iou_thres=cfg.yolo.iou_threshold_yolo,
        ), coco_label)
    if dino_label:
        collect(dino_detector.predict(
            img, caption=" ".join(f"{v}." for v in dino_label),
            box_threshold=cfg.groundingDINO.confidence_threshold_dino,
            text_threshold=cfg.groundingDINO.text_threshold,
        ), dino_label)

    return segmented_img, score_list, object_masks_list, label_list

def get_object_with_itm(label, img, cfg):
    score_list = []
    object_masks_list = []
    cosine_list = []
    itm_score_list = []
    segmented_img = img.copy()
    if label in COCO_CLASSES:
        detections = yolov7_detector.predict(img, agnostic_nms=cfg.yolo.agnostic_nms,
                                             conf_thres=cfg.yolo.confidence_threshold_yolo, iou_thres=cfg.yolo.iou_threshold_yolo)
        for idx in range(len(detections.logits)):
            label_detected = detections.phrases[idx]
            score = detections.logits[idx].item()
            if detections.phrases[idx] == label:
                segmented_img, object_mask = get_segmentation(
                    segmented_img, idx, detections, img, label_detected, score, color=(255, 0, 0)
                )
                img_detected = crop_and_expand_box(img, detections, idx)
                # cv2.imshow(f"img_detected{idx}", img_detected)
                cosine, itm_score = get_itm_message(img_detected, label)
                print(f"cosine: {cosine:.3f}, itm_score: {itm_score:.3f}")
                score_list.append(score)
                object_masks_list.append(object_mask)
                cosine_list.append(cosine)
                itm_score_list.append(itm_score)

    else:
        detections = dino_detector.predict(img, caption=label, 
                                           box_threshold=cfg.groundingDINO.confidence_threshold_dino, text_threshold=cfg.groundingDINO.text_threshold)
        for idx in range(len(detections.logits)):
            label_detected = detections.phrases[idx]
            score = detections.logits[idx].item()
            if score > cfg.groundingDINO.confidence_threshold_dino:
                segmented_img, object_mask = get_segmentation(
                    segmented_img, idx, detections, img, label_detected, score, color=(255, 0, 0)
                )
                score_list.append(score)
                object_masks_list.append(object_mask)
                img_detected = crop_and_expand_box(img, detections, idx)
                # cv2.imshow(f"img_detected{idx}", img_detected)
                cosine, itm_score = get_itm_message(img_detected, label)
                print(f"cosine: {cosine}, itm_score: {itm_score}")
                cosine_list.append(cosine)
                itm_score_list.append(itm_score)
    
    return segmented_img, score_list, object_masks_list, cosine_list, itm_score_list


def crop_and_expand_box(img, detections, idx, expand_pixels=0.4):
    # Get bounding box coordinates in [x_min, y_min, x_max, y_max] format
    box = detections.boxes[idx]
    if hasattr(box, "detach"):
        box = box.detach().cpu().numpy()
    coords = np.asarray(box, dtype=np.float32).reshape(-1)
    if coords.size != 4 or not np.isfinite(coords).all():
        raise ValueError("Detection bounding box must contain four finite values")
    x_min, y_min, x_max, y_max = coords
    x_min, x_max = np.clip((x_min, x_max), 0.0, 1.0)
    y_min, y_max = np.clip((y_min, y_max), 0.0, 1.0)
    x_min = int(x_min * img.shape[1])
    y_min = int(y_min * img.shape[0])
    x_max = int(x_max * img.shape[1])
    y_max = int(y_max * img.shape[0])

    # Expand around the box centre.  Multiplying each endpoint by a factor
    # expands relative to the image origin and badly shifts off-centre boxes.
    width = max(1, x_max - x_min)
    height = max(1, y_max - y_min)
    x_min = max(int(x_min - width * expand_pixels), 0)
    y_min = max(int(y_min - height * expand_pixels), 0)
    x_max = min(int(x_max + width * expand_pixels), img.shape[1] - 1)
    y_max = min(int(y_max + height * expand_pixels), img.shape[0] - 1)

    # Crop the image to keep only the box region
    img_detected = img[y_min:y_max+1, x_min:x_max+1]

    return img_detected

