
import json
import zipfile
import random
import shutil
from pathlib import Path
from PIL import Image

# ================= PROJECT PATHS =================

ROOT = Path(__file__).resolve().parent.parent

JSON_PATH = ROOT / "dataset" / "c_ccm_annotations.json"
ZIP_PATH = ROOT / "dataset" / "c_ccm_rgb_000000_002999.zip"

OUTPUT_PATH = ROOT / "data" / "processed" / "split"
TEMP_PATH = ROOT / "data" / "temp_crops"

# ================= SETTINGS =================

IMAGE_SIZE = (128, 128)
RANDOM_SEED = 42

CLASS_NAMES = {
    0: "Empty_0",
    1: "Half_Filled_50",
    2: "Nearly_Full_90"
}

random.seed(RANDOM_SEED)


def get_numeric_filename(filename):
    """Return the numeric image filename ID."""
    try:
        return int(Path(filename).stem.strip())
    except ValueError:
        return None


def main():
    print("Loading annotations...")

    with open(JSON_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    images = data["images"]
    annotations = data["annotations"]

    print(f"Images in JSON: {len(images)}")
    print(f"Annotations in JSON: {len(annotations)}")

    # Match annotations to images using image_id
    image_dict = {
        image["image_id"]: image
        for image in images
    }

    annotation_dict = {}

    for annotation in annotations:
        annotation_dict[annotation["id"]] = annotation

    # Clean previous generated files
    print("Cleaning old generated dataset...")

    if TEMP_PATH.exists():
        shutil.rmtree(TEMP_PATH)

    if OUTPUT_PATH.exists():
        shutil.rmtree(OUTPUT_PATH)

    # Create temporary class folders
    for class_name in CLASS_NAMES.values():
        (TEMP_PATH / class_name).mkdir(parents=True, exist_ok=True)

    # ================= EXTRACT AND CROP =================

    print("Extracting and cropping images...")

    count = 0
    skipped = 0

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:

        archive_images = {}

        for filename in archive.namelist():
            if filename.lower().endswith(".png"):
                numeric_id = get_numeric_filename(filename)

                if numeric_id is not None:
                    archive_images[numeric_id] = filename

        for annotation_id, annotation in annotation_dict.items():

            image_info = image_dict.get(annotation_id)

            if image_info is None:
                skipped += 1
                continue

            image_id = image_info["image_id"]
            image_filename = image_info["filename"]

            # Find matching image in ZIP
            numeric_id = get_numeric_filename(image_filename)

            archive_filename = archive_images.get(numeric_id)

            if archive_filename is None:
                skipped += 1
                continue

            # Get filling level
            filling_level = annotation.get("filling_level")

            if filling_level not in CLASS_NAMES:
                skipped += 1
                continue

            class_name = CLASS_NAMES[filling_level]

            # COCO bounding box: [x, y, width, height]
            bbox = annotation.get("bbox")

            if not bbox or len(bbox) != 4:
                skipped += 1
                continue

            x, y, width, height = map(float, bbox)

            x1 = int(x)
            y1 = int(y)
            x2 = int(x + width)
            y2 = int(y + height)

            try:
                with archive.open(archive_filename) as image_data:
                    image = Image.open(image_data).convert("RGB")

                # Keep crop coordinates inside the image
                x1 = max(0, min(x1, image.width))
                y1 = max(0, min(y1, image.height))
                x2 = max(0, min(x2, image.width))
                y2 = max(0, min(y2, image.height))

                if x2 <= x1 or y2 <= y1:
                    skipped += 1
                    continue

                cropped_image = image.crop((x1, y1, x2, y2))
                cropped_image = cropped_image.resize(IMAGE_SIZE)

                output_file = (
                    TEMP_PATH
                    / class_name
                    / f"image_{image_id:05d}.jpg"
                )

                cropped_image.save(output_file, quality=95)

                count += 1

            except Exception as error:
                print(f"Skipping {archive_filename}: {error}")
                skipped += 1

    print(f"Total cropped images: {count}")
    print(f"Skipped images: {skipped}")

    # ================= TRAIN / VAL / TEST SPLIT =================

    print("Creating train, validation, and test datasets...")

    for class_name in CLASS_NAMES.values():

        class_folder = TEMP_PATH / class_name

        image_list = list(class_folder.glob("*.jpg"))
        random.shuffle(image_list)

        total = len(image_list)

        train_count = int(total * 0.70)
        val_count = int(total * 0.15)

        train_images = image_list[:train_count]

        val_images = image_list[
            train_count:train_count + val_count
        ]

        test_images = image_list[
            train_count + val_count:
        ]

        split_data = {
            "train": train_images,
            "val": val_images,
            "test": test_images
        }

        for split_name, split_images in split_data.items():

            destination = OUTPUT_PATH / split_name / class_name
            destination.mkdir(parents=True, exist_ok=True)

            for image_path in split_images:
                shutil.copy2(
                    image_path,
                    destination / image_path.name
                )

        print(
            f"{class_name}: "
            f"Train={len(train_images)}, "
            f"Val={len(val_images)}, "
            f"Test={len(test_images)}"
        )

    print("\nDataset preparation completed successfully!")


if __name__ == "__main__":
    main()
