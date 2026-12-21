"""Download and check Lite weights without starting ROS or importing torch."""

import argparse
from pathlib import Path

if __package__:
    from .download import download
else:
    from download import download


CLIP_REVISION = "7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
CLIP_HASH = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
ASSETS = {
    "yoloe-11l-seg.pt": (
        ULTRALYTICS + "yoloe-11l-seg.pt",
        "a993fb0fc7c8830939ae14e6434a925dd1179428158c2761482eb8a8d8a3699f",
    ),
    "mobileclip_blt.ts": (
        ULTRALYTICS + "mobileclip_blt.ts",
        "a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54",
    ),
    "ViT-B-32.pt": (
        f"https://openaipublic.blob.core.windows.net/clip/models/{CLIP_HASH}/ViT-B-32.pt",
        CLIP_HASH,
    ),
}


def install_weights(data, offline=False):
    for name, (url, sha256) in ASSETS.items():
        download(url, data / name, sha256, offline)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--offline", action="store_true", help="Only verify existing files")
    args = parser.parse_args()
    install_weights(args.data, args.offline)
