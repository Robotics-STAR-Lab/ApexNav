"""Offline checks for the data import path with tiny synthetic archives."""

from contextlib import redirect_stdout
import gzip
from io import BytesIO, StringIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from tools.prepare_hm3dv2 import ARCHIVES, CONFIG, check, import_archive, inventory, required_files


class DatasetFiles(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        self.path = self.data / "datasets/objectnav/hm3d/v2/val/content/Mock.json.gz"
        self.path.parent.mkdir(parents=True)
        self.episodes("hm3d_v0.2/val/00000-Mock/Mock.basis.glb")

    def episodes(self, scene):
        with gzip.open(self.path, "wt") as f:
            json.dump({"episodes": [{"scene_id": scene}] * 2}, f)

    def archive(self, names, payload=b"asset"):
        path = self.data / "test.tar"
        with tarfile.open(path, "w") as archive:
            for name in names:
                entry = tarfile.TarInfo(name)
                entry.size = len(payload)
                archive.addfile(entry, BytesIO(payload))
        return path

    def test_allowed_members_and_coverage(self):
        records = inventory(self.data)
        self.assertEqual(records, {"00000-Mock": ("Mock", 2)})
        root = self.data / "scene_datasets/hm3d_v0.2"
        for _, _, _, extensions in ARCHIVES:
            names = required_files(records, extensions)
            prefix = "./val/" if extensions else ""
            path = self.archive([prefix + n for n in names] + ["../outside", "not-an-asset"])
            import_archive(path, root / "val" if extensions else root, names)
        self.assertTrue((root / CONFIG).is_file())
        self.assertFalse(list(self.data.rglob("outside")))
        self.assertFalse(list(self.data.rglob("not-an-asset")))
        with redirect_stdout(StringIO()):
            self.assertEqual(check(self.data), {"Mock": 2})
            with self.assertRaises(FileNotFoundError):
                check(self.data, require_all=True)

    def test_unexpected_or_missing_member_and_different_file(self):
        path = self.archive(["test"])
        with self.assertRaises(FileNotFoundError):
            import_archive(path, self.data, ["other"])
        (self.data / "test").write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            import_archive(path, self.data, ["test"])
        self.assertEqual((self.data / "test").read_bytes(), b"keep")

    def test_metadata_cannot_select_unrelated_paths(self):
        for scene in ("../Mock.basis.glb", "hm3d_v0.2/val/00000-Wrong/Mock.basis.glb"):
            self.episodes(scene)
            with self.assertRaises(ValueError):
                inventory(self.data)
