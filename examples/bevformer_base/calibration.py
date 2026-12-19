"""Load Base backbone calibration images from the existing train selection."""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def image_groups(selection, raw):
    raw = Path(raw)
    manifest = json.loads(Path(selection).read_text())
    tokens = [frame["sample_token"] for scene in manifest["segments"]
              for frame in scene["target_samples"]]
    if manifest["split"] != "train" or len(tokens) != 400 or len(set(tokens)) != 400:
        raise ValueError("Expected 400 distinct training samples")
    wanted = set(tokens)
    groups = defaultdict(dict)
    with (raw / "v1.0-trainval/sample_data.json").open() as stream:
        for record in json.load(stream):
            token = record["sample_token"]
            if token not in wanted or not record["is_key_frame"]:
                continue
            file = Path(record["filename"])
            camera = file.parent.name
            if camera in CAMERAS:
                if camera in groups[token]:
                    raise ValueError(f"Duplicate {camera} for {token}")
                groups[token][camera] = raw / file
    return [(token, [groups[token][camera] for camera in CAMERAS]) for token in tokens]


def base_image(path):
    """Base test pipeline: BGR FP32, subtract means, bottom/right pad to 32."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (900, 1600, 3):
        raise ValueError(f"Invalid nuScenes image: {path}")
    padded = np.zeros((928, 1600, 3), dtype=np.float32)
    padded[:900] = image.astype(np.float32) - np.array(
        [103.530, 116.280, 123.675], dtype=np.float32)
    return np.ascontiguousarray(padded.transpose(2, 0, 1))
