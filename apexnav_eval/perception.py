"""Separate benchmark perception from the explicit semantic-sensor diagnostic."""

import numpy as np

from basic_utils.dataset_labels import load_category_aliases, normalize_category
from llm.answer_reader.answer_reader import read_answer


class Perception:
    def __init__(self, cfg, dataset, mode):
        self.cfg = cfg
        self.mode = mode
        self.aliases = {}
        if dataset == "mp3d":
            self.aliases = load_category_aliases(cfg.habitat.dataset.data_path.format(
                split=cfg.habitat.dataset.split))
        self.cfg_llm = cfg.llm

    def reset(self, episode):
        self.label = normalize_category(episode.object_category, self.aliases)
        if self.mode == "semantic":
            self.goal_ids = [int(goal.object_id) for goal in episode.goals]
            self.threshold = 0.5
        else:
            params = self.cfg_llm
            self.alternatives, self.room, self.threshold = read_answer(
                params.llm_answer_path, params.llm_response_path, self.label, params.llm_client
            )

    def process(self, obs):
        if self.mode == "semantic":
            semantic = obs["semantic"].squeeze(-1)
            visible = np.unique(semantic)
            masks = [(1.0, 0, semantic == i) for i in self.goal_ids if i in visible]
            return -1.0, masks, obs["rgb"]

        from vlm.utils.get_itm_message import get_itm_message_cosine
        from vlm.utils.get_object_utils import get_object

        rgb = obs["rgb"]
        score = get_itm_message_cosine(rgb, self.label, self.room)
        annotated, scores, masks, labels = get_object(
            self.label, rgb, self.cfg.detector, self.alternatives, annotate=self.cfg.need_video
        )
        if not len(scores) == len(masks) == len(labels):
            raise RuntimeError("Inconsistent detector output")
        detections = list(zip(scores, labels, masks))
        return float(score), detections, annotated
