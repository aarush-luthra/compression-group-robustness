"""Original development and official test data for frozen journal checkpoints."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import requests

from .data import CelebA, Waterbirds, get_transform
from .journal_matched import file_hash, write_json
from .journal_spuco import ASSETS, Animals, download_archive, extract_development, manifest
from .prepare_celeba import download_kaggle_celeba, find_aligned_images, stage_kaggle_celeba
from .prepare_data import download_hf


def loader_factory(input_root, scratch, pins, allow_test):
    """Delay fetching and opening the held-out images until scoring is authorized."""
    scratch.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=None)
    def waterbirds(split):
        settings = pins["waterbirds_resnet18"]
        root = Path(download_hf(str(scratch / "waterbirds"), revision=settings["revision"], include_test=split == "test"))
        if split == "val":
            if file_hash(root / "metadata.csv") != settings["metadata_sha256"]:
                raise ValueError("Waterbirds development metadata differs from Study 06.")
            ds = Waterbirds(root,"val")
            for i, digest in settings["val_image_anchors"].items():
                if file_hash(root / ds.files[int(i)]) != digest:
                    raise ValueError("Waterbirds validation image anchor differs from Study 06.")
        else:
            ds = Waterbirds(root,"test")
            if len(ds) != 5794 or set(ds.group) != set(range(4)):
                raise ValueError("Unexpected official Waterbirds test partition.")
        return ds

    @lru_cache(maxsize=None)
    def celeba_root():
        origins = sorted(p.parent for p in input_root.rglob("list_attr_celeba.csv")
                         if (p.parent / "list_eval_partition.csv").is_file() and find_aligned_images(p.parent))
        if len(origins)>1:
            raise ValueError("Multiple mounted CelebA mirrors. Attach only the original v2 layout.")
        origin = origins[0] if origins else download_kaggle_celeba(scratch / "celeba_archive")
        root = stage_kaggle_celeba(origin,scratch / "celeba")
        for name, digest in pins["celeba_resnet18"]["metadata_sha256"].items():
            if file_hash(root / name) != digest:
                raise ValueError(f"CelebA metadata differs from Study 05: {name}")
        return root

    @lru_cache(maxsize=None)
    def celeba(split):
        data = CelebA(celeba_root(),split)
        if len(data) != (19867 if split == "val" else 19962) or set(data.group) != set(range(4)):
            raise ValueError(f"Unexpected official CelebA {split} partition.")
        return data

    @lru_cache(maxsize=None)
    def spuco_archives():
        assets = scratch / "spuco_archives"
        assets.mkdir(exist_ok=True)
        paths = {}
        for name,(url,size) in ASSETS.items():
            expected = pins["spuco_resnet18"]["archive_sha256"][name]
            matches = sorted(p for p in input_root.rglob(f"{name}*.tar.gz")
                             if p.is_file() and p.stat().st_size == size and file_hash(p) == expected)
            if matches:
                archive = matches[0]
            else:
                archive = assets / f"{name}_v1.tar.gz"
                download_archive(url,size,archive,requests.get)
            if file_hash(archive) != expected:
                raise ValueError(f"SpuCo archive differs from the audited Study 11 release: {name}")
            paths[name] = archive
        return paths

    @lru_cache(maxsize=None)
    def spuco(split):
        requested = ("train","val") if split == "val" else ("test",)
        root = scratch / f"spuco_{split}"
        root.mkdir(exist_ok=True)
        for name, archive in spuco_archives().items():
            receipt = root / f"{name}.json"
            expected = pins["spuco_resnet18"]["archive_sha256"][name]
            if not receipt.is_file() or json.loads(receipt.read_text(encoding="utf8")) != expected:
                extract_development(archive,root,name,splits=requested)
                write_json(receipt,expected)
        data = manifest(root,splits=requested)
        if split == "val":
            digest = hashlib.sha256(data.to_csv(index=False,lineterminator="\n").encode()).hexdigest()
            if digest != pins["spuco_resnet18"]["development_rows_sha256"]:
                raise ValueError("SpuCo development image manifest differs from Study 11.")
        rows = data.query("split == @split").reset_index(drop=True)
        if len(rows) != (2100 if split == "val" else 4000):
            raise ValueError(f"Unexpected official SpuCo {split} partition.")
        return Animals(root,rows,get_transform())

    def get(name, split):
        if split not in ("val","test") or (split == "test" and not allow_test):
            raise ValueError("This run has no permission to score the requested split.")
        if name.startswith("waterbirds_"):
            return waterbirds(split)
        if name == "celeba_resnet18":
            return celeba(split)
        if name == "spuco_resnet18":
            return spuco(split)
        raise ValueError(f"Unknown evaluation case: {name}")
    return get
