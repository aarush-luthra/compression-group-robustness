"""Stage the Kaggle CelebA mirror for the official text-layout loader."""

import hashlib
import http.client
import re
import shutil
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd


KAGGLE_SLUG = "jessicali9530/celeba-dataset"
KAGGLE_VERSION = 2
KAGGLE_ARCHIVE_BYTES = 1427750792
CELEBA_IMAGE_COUNT = 202599
# SHA-256 of sorted image, partition, Blond_Hair, Male rows from official
# metadata whose raw file checksums matched the published torchvision values.
PROTOCOL_SHA256 = "dbfe208e11d68d52b9ba9cd419f999ee5298ec5eecca87a47d83e19d9cbfd06e"


def download_kaggle_celeba(root):
    """Download the public v2 archive on Kaggle when no mounted input is available."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "celeba-v2.zip"
    if not archive_path.is_file() or archive_path.stat().st_size != KAGGLE_ARCHIVE_BYTES:
        url = (f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_SLUG}"
               f"?datasetVersionNumber={KAGGLE_VERSION}")
        partial = archive_path.with_suffix(".part")
        request = Request(url, headers={"User-Agent": "Waterbirds-CelebA-journal/1.0"})
        for attempt in range(2):
            try:
                print(f"Downloading the pinned Kaggle CelebA v2 ZIP (attempt {attempt + 1})", flush=True)
                with urlopen(request, timeout=90) as response, partial.open("wb") as file:
                    magic = response.read(4)
                    if response.status != 200 or magic != b"PK\x03\x04":
                        raise ValueError("The Kaggle endpoint did not return a complete dataset ZIP")
                    file.write(magic)
                    shutil.copyfileobj(response, file, length=1024 * 1024)
                if partial.stat().st_size != KAGGLE_ARCHIVE_BYTES:
                    raise ValueError("The direct download size differs from the pinned Kaggle archive")
                partial.replace(archive_path)
                break
            except (URLError, http.client.HTTPException, OSError, ValueError) as exc:
                if attempt == 1:
                    raise RuntimeError(
                        f"Could not download Kaggle CelebA v2: {exc}. Enable Internet or use Add Input "
                        f"to attach {KAGGLE_SLUG}."
                    ) from exc
            finally:
                partial.unlink(missing_ok=True)

    extracted = root / "dataset"
    metadata = {"list_attr_celeba.csv", "list_eval_partition.csv"}
    image_pattern = r"img_align_celeba/(?:img_align_celeba/)?([0-9]{6})[.]jpg"
    with ZipFile(archive_path) as archive:
        entries = {entry.filename: entry for entry in archive.infolist() if not entry.is_dir()}
        images = {name: match.group(1) for name in entries if (match := re.fullmatch(image_pattern, name))}
        if (not metadata.issubset(entries) or len(images) != CELEBA_IMAGE_COUNT
                or len(set(images.values())) != CELEBA_IMAGE_COUNT
                or len({name.rsplit('/', 1)[0] for name in images}) != 1):
            raise ValueError("The Kaggle archive does not contain the complete aligned image and CSV layout")
        for name in [*sorted(metadata), *images]:
            target = extracted / name
            if not target.is_file() or target.stat().st_size != entries[name].file_size:
                archive.extract(entries[name], extracted)
    return extracted


def find_aligned_images(root):
    """Resolve the single or double image directory used by the official and Kaggle layouts."""
    image_root = Path(root) / "img_align_celeba"
    nested = image_root / "img_align_celeba"
    for candidate in (image_root, nested):
        if (candidate / "000001.jpg").is_file():
            return candidate
    return None


def stage_kaggle_celeba(root, destination):
    """Check exact study labels and partitions, then stage metadata without copying images."""
    root, destination = Path(root), Path(destination)
    images = find_aligned_images(root)
    if images is None:
        raise FileNotFoundError(f"Aligned CelebA images missing under {root}")
    attributes = pd.read_csv(root / "list_attr_celeba.csv", index_col=0)
    partitions = pd.read_csv(root / "list_eval_partition.csv", index_col=0)
    if (not attributes.index.is_unique or not partitions.index.is_unique
            or len(attributes) != CELEBA_IMAGE_COUNT or len(partitions) != CELEBA_IMAGE_COUNT
            or not attributes.index.sort_values().equals(partitions.index.sort_values())):
        raise ValueError("The Kaggle metadata does not contain the full CelebA image list")
    metadata = partitions[["partition"]].join(attributes[["Blond_Hair", "Male"]]).sort_index()
    if (not metadata["partition"].isin((0, 1, 2)).all()
            or not metadata[["Blond_Hair", "Male"]].isin((-1, 1)).all().all()):
        raise ValueError("Invalid label or partition values in the Kaggle CelebA metadata")

    rows = [(name, int(part), int(hair), int(male))
            for name, part, hair, male in metadata.itertuples()]
    digest = hashlib.sha256()
    for name, part, hair, male in rows:
        digest.update(f"{name},{part},{hair},{male}\n".encode("ascii"))
    if digest.hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Kaggle filenames, partitions, or task labels differ from the official release")
    for name, *_ in rows:
        if not (images / name).is_file():
            raise FileNotFoundError(f"Missing CelebA image: {images / name}")

    destination.mkdir(parents=True, exist_ok=True)
    link = destination / "img_align_celeba"
    if link.is_symlink():
        if link.resolve() != images.resolve():
            raise ValueError("Staging directory already points to a different CelebA input")
    else:
        link.symlink_to(images.resolve(), target_is_directory=True)
    with (destination / "list_attr_celeba.txt").open("w", encoding="ascii") as attributes_file, \
            (destination / "list_eval_partition.txt").open("w", encoding="ascii") as partitions_file:
        attributes_file.write(f"{len(rows)}\nBlond_Hair Male\n")
        attributes_file.writelines(f"{name} {hair} {male}\n" for name, _, hair, male in rows)
        partitions_file.writelines(f"{name} {part}\n" for name, part, _, _ in rows)
    return destination
