"""Hydra and Habitat setup for a deterministic ObjectNav split."""

from pathlib import Path

import habitat
from habitat.config.default import patch_config
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig,
    HabitatConfigPlugin,
    HabitatSimSemanticSensorConfig,
    register_hydra_plugin,
)
from hydra import compose, initialize_config_dir


def load_config(dataset, scenes, overrides, semantic=False):
    register_hydra_plugin(HabitatConfigPlugin)
    directory = Path(__file__).resolve().parents[1] / "config"
    with initialize_config_dir(version_base=None, config_dir=str(directory)):
        cfg = compose(config_name="habitat_eval_" + dataset, overrides=overrides)
    cfg = patch_config(cfg)
    with habitat.config.read_write(cfg):
        if scenes:
            cfg.habitat.dataset.content_scenes = list(scenes)
        cfg.habitat.task.measurements["collisions"] = CollisionsMeasurementConfig()
        if semantic:
            sensors = cfg.habitat.simulator.agents.main_agent.sim_sensors
            depth = sensors.depth_sensor
            sensors["semantic_sensor"] = HabitatSimSemanticSensorConfig(
                width=depth.width, height=depth.height, hfov=depth.hfov,
                position=list(depth.position),
            )
    return cfg


def make_dataset(cfg):
    spec = cfg.habitat.dataset
    dataset = habitat.make_dataset(id_dataset=spec.type, config=spec)
    if not dataset.episodes:
        raise ValueError(f"No episodes for {list(spec.content_scenes)} in {spec.data_path}")
    scene_paths = {Path(ep.scene_id) for ep in dataset.episodes}
    missing = sorted(str(p) for p in scene_paths if not p.is_file() or not p.with_suffix(".navmesh").is_file())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(scene_paths)} scene or navmesh files missing, "
            f"including {missing[0]}. For the public HM3Dv2 example use --scene GLAQ4DNUx5U."
        )
    return dataset
