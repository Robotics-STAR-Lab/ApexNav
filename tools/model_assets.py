"""Pinned repositories and checkpoints for the four local model services."""

import os

from download import download
from prepare_model_imports import prepare


SOURCES = [
    ("LAVIS", "salesforce/LAVIS", "05cb670f47296522e24e7727e366b4a997d28582"),
    ("GroundingDINO", "IDEA-Research/GroundingDINO", "856dde20aee659246248e20734ef9ba5214f5e44"),
    ("MobileSAM", "ChaoningZhang/MobileSAM", "f706ad9c4eb7f219c00d9050e46328518ffb65d2"),
    ("yolov7", "WongKinYiu/yolov7", "a207844b1ce82d204ab36d87d496728d3d2348e7"),
]
WEIGHTS = [
    ("mobile_sam.pt", "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/",
     "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"),
    ("groundingdino_swint_ogc.pth",
     "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/",
     "3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799"),
    ("yolov7-e6e.pt", "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/",
     "b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb"),
]
BERT = {
    "config.json": "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
    "model.safetensors": "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
BLIP2 = {
    "blip2_pretrained.pth": "f31f96e4a97ce9ac7a140ea1961b8a871822ae1cd0a23f0f1122fbefd70db9f0",
    "eva_vit_g.pth": "99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f",
}


def install_models(root, checkout, offline):
    for folder, repo, commit in SOURCES:
        checkout(root / folder, repo, commit, offline)
    for name, url, sha256 in WEIGHTS:
        download(url + name, root / "data" / name, sha256, offline)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for name, sha256 in BERT.items():
        download(f"{endpoint}/bert-base-uncased/resolve/main/{name}",
                 root / "bert-base-uncased" / name, sha256, offline)
    for name, sha256 in BLIP2.items():
        download("https://sfr-vision-language-research.storage.googleapis.com/LAVIS/models/BLIP2/" + name,
                 root / "torch/hub/checkpoints" / name, sha256, offline)
    prepare(root)
    print("Model checkouts, weights and inference imports prepared.")
