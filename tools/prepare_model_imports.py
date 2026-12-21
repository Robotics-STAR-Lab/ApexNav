"""Prepare local copies of the pinned model libraries without editing their checkouts.

LAVIS eagerly imports many unrelated models. Limit registration to the BLIP2
image-text matching model and the original image and text processors. GroundingDINO
ships a PyTorch attention implementation which also works on CUDA without nvcc.
"""

import argparse
from pathlib import Path
import shutil


def prepare(root):
    lib = root / "lib"
    lib.mkdir(exist_ok=True)
    lavis = lib / "lavis"
    dino = lib / "groundingdino"
    for source, target in [(root / "LAVIS/lavis", lavis), (root / "GroundingDINO/groundingdino", dino)]:
        shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))

    init = lavis / "__init__.py"
    source = init.read_text()
    init.write_text(source[:source.index("from lavis.datasets.builders")] + source[source.index("root_dir ="):])
    init = lavis / "models/__init__.py"
    source = init.read_text()
    init.write_text(
        source[:source.index("from lavis.models.albef_models")]
        + "from lavis.models.blip2_models.blip2_image_text_matching import Blip2ITM\n"
        + "from lavis.processors.base_processor import BaseProcessor\n"
        + "from lavis.processors import blip_processors\n\n"
        + source[source.index("def load_model("):source.index("class ModelZoo")]
    )
    init = lavis / "processors/__init__.py"
    source = init.read_text()
    init.write_text(source[:source.index("from lavis.processors.alpro_processors")])
    # Transformers moved the pruning helpers into pytorch_utils.
    qformer = lavis / "models/blip2_models/Qformer.py"
    source = qformer.read_text().replace(
        "from transformers.modeling_utils import (\n    PreTrainedModel,",
        "from transformers.modeling_utils import PreTrainedModel\nfrom transformers.pytorch_utils import (",
    )
    qformer.write_text(source)
    attention = dino / "models/GroundingDINO/ms_deform_attn.py"
    source = attention.read_text().replace(
        "if torch.cuda.is_available() and value.is_cuda:",
        'if torch.cuda.is_available() and value.is_cuda and "_C" in globals():',
    )
    source = source.replace(
        "Failed to load custom C++ ops. Running on CPU mode Only!",
        "Using GroundingDINO PyTorch attention without compiled CUDA ops.",
    )
    attention.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
