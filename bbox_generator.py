import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pickle
import numpy as np
import uuid
import torch
from joblib import Parallel, delayed
from tqdm import tqdm
from PIL import Image
from paths import get_view_paths
from utils import (
    load_events,
    load_timestamps,
    events2Tore3C,
    normalize_to_image,
    DETECTION_MODEL_PATH,
    DEVICE
)

from ultralytics import YOLO

def generate_bboxes(view_path):
    """
    Generate bounding boxes for a single view using YOLO model
    Args:
        view_path: Path to view directory containing event data
    """
    try:
        # Load data
        events = load_events(view_path)
        ts_list = load_timestamps(view_path)
        x, y, t, p = events[:, 0], events[:, 1], events[:, 2], events[:, 3]

        bboxes = []  # (x_center, y_center, width, height)
        indices = []  # Corresponding frame indices

        # Load YOLO model
        model = YOLO(DETECTION_MODEL_PATH)
        model.to(DEVICE)

        # Process each frame interval
        for frame_idx in range(len(ts_list) - 1):
            # Filter events in current timestamp interval
            in_interval = (t >= ts_list[frame_idx, 0]) & (t < ts_list[frame_idx + 1, 0])
            if not np.any(in_interval):
                continue

            # Prepare event image
            x_, y_, t_, p_ = x[in_interval], y[in_interval], t[in_interval], p[in_interval]
            pts = {
                'x': x_,
                'y': y_,
                'ts': t_ - np.min(t_),
                'p': p_
            }
            max_time = np.max(pts['ts'])
            event_image = events2Tore3C(pts['x'], pts['y'], pts['ts'], [max_time], 3, [260, 346])
            norm_image = normalize_to_image(event_image)
            img = Image.fromarray(norm_image, 'RGB')

            # Temporary image for YOLO
            temp_path = f"./tmp_{uuid.uuid4()}.jpg"
            img.save(temp_path)

            # YOLO detection
            try:
                res = model.predict(temp_path, save=False, conf=0.6, verbose=False)[0].boxes
                if res.data.shape[0] > 0:
                    confidences = res.data[:, 4]
                    max_conf_index = torch.argmax(confidences)
                    bbox = res.xywh[max_conf_index].cpu().numpy()
                    x_center, y_center, width, height = bbox
                    bbox = np.array([x_center, y_center, width, height])
                    bboxes.append(bbox)
                    indices.append(frame_idx)

            finally:
                # Remove the temporary image file after prediction
                os.remove(temp_path)

        # Save results
        output = {
            "index": torch.from_numpy(np.array(indices)).cpu(),
            "bboxes": torch.from_numpy(np.array(bboxes)).cpu()
        }
        with open(os.path.join(view_path, 'bboxes.pkl'), 'wb') as f:
            pickle.dump(output, f)
        print(f"Processed: {view_path}-{len(indices)}")

    except Exception as e:
        print(f"Error processing {view_path}: {str(e)}")


def batch_generate_bboxes(root_dir="../db/HNU-Gait", n_jobs=4):
    """
    Batch generate bounding boxes for all views
    Args:
        root_dir: Root directory of HNU-Gait dataset
        n_jobs: Number of parallel processes
    """

    view_paths = get_view_paths(root_dir, ['outdoor'])
    print(f"Found {len(view_paths)} view directories. Starting bbox generation...")

    Parallel(n_jobs=n_jobs)(
        delayed(generate_bboxes)(path) for path in tqdm(view_paths, desc="Generating bboxes")
    )


if __name__ == '__main__':
    batch_generate_bboxes(n_jobs=8)
    print("Bounding box generation completed.")