"""Stage the Kaggle CelebA mirror for the official text-layout loader."""

import hashlib
from pathlib import Path

import pandas as pd


KAGGLE_SLUG = "jessicali9530/celeba-dataset"
# SHA-256 of sorted image, partition, Blond_Hair, Male rows from official
# metadata whose raw file checksums matched the published torchvision values.
PROTOCOL_SHA256 = "dbfe208e11d68d52b9ba9cd419f999ee5298ec5eecca87a47d83e19d9cbfd06e"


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
            or len(attributes) != 202599 or len(partitions) != 202599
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
