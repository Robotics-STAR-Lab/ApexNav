#!/usr/bin/env python3
"""Prepare the official HM3Dv2 ObjectNav val metadata and the public GLAQ4DNUx5U scene."""

import argparse
import gzip
import json
import re
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

if __package__:
    from .download import digest, download
else:
    from download import digest, download


OBJECTNAV = "https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/"
REPO = "matterport/habitat-matterport-3dresearch/main/example/"
LFS = "https://media.githubusercontent.com/media/" + REPO
RAW = "https://raw.githubusercontent.com/" + REPO
SCENE = "GLAQ4DNUx5U"
SCENE_DIR = f"00861-{SCENE}"
CONFIG = "hm3d_annotated_basis.scene_dataset_config.json"
ARCHIVES = (
    (LFS, "habitat", "bbafcfb13e84f404e95fb99022f0d6702571be795f3f711ad396d0bae5b33ef7",
     ("basis.glb", "basis.navmesh")),
    (LFS, "semantic-annots", "3d7a1bfeeba7da3757dfa46383af77fe497813de80d931d072cbba18a979a48c",
     ("semantic.txt", "semantic.glb")),
    (RAW, "semantic-configs", "7fb824cf53d39511165cebff9954573939da90e5a3119b78b546827f6f1f5b84", ()),
)


def install(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            shutil.copyfileobj(source, temp)
            temp.close()
            if dest.exists():
                if digest(pending) != digest(dest):
                    raise FileExistsError(f"Refusing to overwrite different data at {dest}")
            else:
                pending.replace(dest)
        finally:
            pending.unlink(missing_ok=True)


def inventory(data):
    """Build an allowlist from the official episode metadata, never from tar paths."""
    records = {}
    content = data / "datasets/objectnav/hm3d/v2/val/content"
    for path in sorted(content.glob("*.json.gz")):
        with gzip.open(path) as stream:
            episodes = json.load(stream)["episodes"]
        scene, = {e["scene_id"] for e in episodes}
        match = re.fullmatch(r"hm3d_v0\.2/val/(\d{5}-([a-zA-Z0-9]+))/\2\.basis\.glb", scene)
        if not match or path.name != match[2] + ".json.gz":
            raise ValueError(f"Inconsistent scene path in {path}")
        records[match[1]] = (match[2], len(episodes))
    if not records:
        raise FileNotFoundError(f"No validation episodes under {content}")
    return records


def required_files(records, extensions):
    if not extensions:
        return [CONFIG]
    return [f"{folder}/{scene}.{ext}" for folder, (scene, _) in records.items() for ext in extensions]


def import_archive(path, root, names):
    """Copy only regular files needed by ObjectNav. Never extract arbitrary tar entries."""
    pending = set(names)
    with tarfile.open(path, mode="r:*") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./").removeprefix("val/")
            if name not in pending:
                continue
            if not entry.isfile() or entry.size == 0:
                raise ValueError(f"Invalid member {entry.name} in {path}")
            with archive.extractfile(entry) as src:
                install(src, root / name)
            pending.remove(name)
            if not pending:
                break
    if pending:
        raise FileNotFoundError(f"{path} lacks {len(pending)} required files including {min(pending)}")


def check(data, require_all=False):
    records = inventory(data)
    root = data / "scene_datasets/hm3d_v0.2"
    if not (root / CONFIG).is_file():
        raise FileNotFoundError(root / CONFIG)
    extensions = [ext for _, _, _, exts in ARCHIVES for ext in exts]
    usable = {}
    for folder, item in records.items():
        paths = required_files({folder: item}, extensions)
        if all((root / "val" / p).is_file() and (root / "val" / p).stat().st_size for p in paths):
            usable[item[0]] = item[1]
    count = sum(usable.values())
    total = sum(n for _, n in records.values())
    print(f"Local assets cover {len(usable)}/{len(records)} scenes, {count}/{total} val episodes.")
    if not usable or (require_all and (len(usable), count) != (36, 1000)):
        raise FileNotFoundError("Missing validation scenes. Use the official licensed HM3D v0.2 archives.")
    return usable


def prepare(data, cache, offline, val_archives=None):
    metadata = data / "datasets/objectnav/hm3d/v2/val"
    scenes = data / "scene_datasets/hm3d_v0.2"
    zip_name = "objectnav_hm3d_v2.zip"
    path = download(OBJECTNAV + zip_name, cache / zip_name,
                    "f551a0d8560804dc385c52f9aedb646c70917da36c1902d848b4fbc1615515d0", offline)
    counts = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            match = re.fullmatch(r"objectnav_hm3d_v2/val/(val|content/([a-zA-Z0-9]+))\.json\.gz", name)
            if not match:
                continue
            dest = metadata / (match[1] + ".json.gz")
            with archive.open(name) as src:
                install(src, dest)
            if match[2]:
                with gzip.open(dest) as src:
                    counts[match[2]] = len(json.load(src)["episodes"])
    if (len(counts), sum(counts.values()), counts.get(SCENE)) != (36, 1000, 28):
        raise ValueError("Unexpected ObjectNav val split")

    records = inventory(data) if val_archives else {SCENE_DIR: (SCENE, counts[SCENE])}
    for base, kind, sha, extensions in ARCHIVES:
        if val_archives:
            path = val_archives / f"hm3d-val-{kind}-v0.2.tar"
        else:
            name = f"hm3d-example-{kind}-v0.2.tar"
            path = download(base + name, cache / name, sha, offline)
        import_archive(path, scenes / "val" if extensions else scenes, required_files(records, extensions))
    check(data, require_all=bool(val_archives))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/apexnav-dev")
    parser.add_argument("--offline", action="store_true", help="Only use local verified archives")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--val-archives", type=Path, help="Directory holding the three licensed HM3D v0.2 val tar archives")
    mode.add_argument("--check", action="store_true", help="Report local coverage without downloading anything")
    parser.add_argument("--require-all", action="store_true", help="Fail unless all 36 val scenes are present")
    args = parser.parse_args()
    if args.check:
        check(args.data, require_all=args.require_all)
    else:
        prepare(args.data, args.cache, args.offline, args.val_archives)
