import os
import sys
import glob
import pickle
import uuid
import numpy as np
import torch
import cv2
from PIL import Image
from joblib import Parallel, delayed
from tqdm import tqdm
from ultralytics import YOLO

# Add current directory to system path for module imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from utils import (
    load_events,
    load_timestamps,
    events2Tore3C,
    events2ToreFeature,
    normalize_to_image,
    create_voxel_encoding,
    to_spar,
    create_event_frames,
    event_formatting,
    SENSOR_SIZE,
    DEVICE,
    DETECTION_MODEL_PATH,
    RECONSTRUCTION_MODEL_PATH
)
from paths import get_view_paths
from unet import E2VID  # E2VID model definition
from crop_utils import get_single_image_crop_demo  # Crop utility function


def load_detection_model():
    """Load YOLO model for bounding box detection"""
    model = YOLO(DETECTION_MODEL_PATH)
    model.to(DEVICE)
    return model


def load_reconstruction_model():
    """Load E2VID model for event reconstruction"""
    unet_params = {'name': 'E2VID', 'base_num_channels': 32, 'kernel_size': 5}
    model = E2VID(unet_params, num_bins=5)
    model_ckpt = torch.load(RECONSTRUCTION_MODEL_PATH, map_location=DEVICE)
    if "state_dict" in model_ckpt:
        model_ckpt = model_ckpt["state_dict"]
    model.load_state_dict(model_ckpt)
    model.to(DEVICE)
    model.eval()
    return model


def preprocess_frame_based(view_path, recon_model):
    """
    Preprocess frame-synchronized data using bounding boxes from bbox_generator
    Args:
        view_path: Path to the view directory
        recon_model: Loaded E2VID reconstruction model
    """
    try:
        # Load data
        images = sorted(glob.glob(os.path.join(view_path, '*.jpg')))  # Grayscale frames
        events = load_events(view_path)  # Event data
        ts_list = load_timestamps(view_path)  # Frame timestamps

        # Load pre-generated bounding boxes
        bbox_path = os.path.join(view_path, 'bboxes.pkl')
        if not os.path.exists(bbox_path):
            print(f"Skipping {view_path}: bboxes.pkl not found")
            return
        with open(bbox_path, 'rb') as f:
            bboxes_data = pickle.load(f)
        frames_idx = bboxes_data['index']  # Frame indices with valid bboxes
        bboxes = bboxes_data['bboxes']  # Corresponding bounding boxes

        x, y, t, p = events[:, 0], events[:, 1], events[:, 2], events[:, 3]
        filter_bboxes = []  # Filtered bboxes (remove small/invalid ones)
        valid_indices = []  # Corresponding valid frame indices
        features = {
            'gray': [],  # Cropped grayscale frame features
            'xtore': [],  # Cropped Tore event features
            'rec': []  # Cropped reconstructed image features
        }
        th = 0.
        # Process each frame with valid bbox
        for i, frame_idx in enumerate(frames_idx):
            # Define timestamp interval for current frame
            ts_start = ts_list[frame_idx, 0]
            ts_end = ts_list[frame_idx + 1, 0] if (frame_idx + 1) < len(ts_list) else ts_list[-1, 0]
            in_interval = (t >= ts_start) & (t < ts_end)
            if not np.any(in_interval):
                continue  # Skip if no events in this interval

            # Extract events and bbox for current frame
            x_, y_, t_, p_ = x[in_interval], y[in_interval], t[in_interval], p[in_interval]
            bbox = bboxes[i].numpy()

            # Filter small bboxes (area < 6% of sensor area)
            bbox_area_ratio = (bbox[2] * bbox[3]) / (SENSOR_SIZE[0] * SENSOR_SIZE[1])
            if bbox_area_ratio < th:
                continue

            # Save valid bbox and index
            filter_bboxes.append(bbox)
            valid_indices.append(frame_idx.numpy())

            # Process grayscale frames
            if frame_idx < len(images):
                # gray_img = cv2.imread(images[frame_idx], cv2.IMREAD_GRAYSCALE)
                with Image.open(images[frame_idx]) as gray_img:
                    gray_img = gray_img.convert('L')
                    gray_img = np.array(gray_img)

                    gray_img = gray_img[..., np.newaxis]
                    crop_gray, _, _ = get_single_image_crop_demo(gray_img, bbox, kp_2d=None,
                    scale=1,
                    crop_size=64,
                    norm=False)
                    features['gray'].append(crop_gray)

            # Process Tore event features
            pts_ts = t_ - np.min(t_)  # Normalize timestamps
            max_time = np.max(pts_ts)
            xtore = events2ToreFeature(x_, y_, pts_ts, p_, [max_time], 4, SENSOR_SIZE)
            crop_xtore, _, _ = get_single_image_crop_demo(xtore[...,0], bbox, kp_2d=None,
                scale=1,
                crop_size=64,
                norm=False)
            features['xtore'].append(crop_xtore)

            # Process reconstructed images
            xs, ys, ts_norm, ps = event_formatting(x_, y_, t_, p_)
            inp_voxel = create_voxel_encoding(xs, ys, ts_norm, ps)
            with torch.no_grad():  # Disable gradient computation for efficiency
                rec_out = recon_model(inp_voxel.unsqueeze(0).to(DEVICE))
            rec_img = rec_out['image'].squeeze(0).permute(1, 2, 0).cpu().numpy()
            crop_rec, _, _ = get_single_image_crop_demo(rec_img, bbox, kp_2d=None,
                scale=1,
                crop_size=64,
                norm=False)
            features['rec'].append(crop_rec)

        # Save filtered bboxes
        with open(os.path.join(view_path, 'filter_bboxes.pkl'), 'wb') as f:
            pickle.dump({
                "index": torch.from_numpy(np.array(valid_indices)),
                "bboxes": torch.from_numpy(np.array(filter_bboxes))
            }, f)

        # Save features as sparse matrices
        to_spar(features['gray'], view_path, 'gray.npz')
        to_spar(features['xtore'], view_path, 'xtore.npz')
        to_spar(features['rec'], view_path, 'rec.npz')
        print(f"Frame-based preprocess done: {view_path}")

    except Exception as e:
        print(f"Error in frame-based preprocess {view_path}: {str(e)}")


def preprocess_continuous(view_path, detection_model, recon_model, chunk_len_ms=10):
    """
    Preprocess data using continuous time windows (preprocess_rec logic)
    Args:
        view_path: Path to the view directory
        detection_model: Loaded YOLO detection model
        recon_model: Loaded E2VID reconstruction model
        chunk_len_ms: Length of each time window in milliseconds
    """
    try:
        # Load and sort events by timestamp
        events = load_events(view_path)
        sorted_indices = np.argsort(events[:, 2])  # Sort events by timestamp
        events = events[sorted_indices]
        events[:, 2] -= events[0, 2]  # Normalize timestamps to start from 0

        # Split events into continuous time chunks
        chunk_len_us = chunk_len_ms * 1000  # Convert ms to microseconds
        event_frames = create_event_frames(events, chunk_len_us)
        if not event_frames:
            print(f"Skipping {view_path}: No event chunks")
            return

        # Process each time window
        th = 0.06  # Bbox area ratio threshold (6% of sensor area)
        bboxes = []  # Valid bounding boxes
        indices = []  # Chunk indices with valid bboxes
        xtore_list = []  # Tore event features
        rec_list = []  # Reconstructed image features

        for chunk_idx, frame in enumerate(event_frames):
            x_, y_, t_, p_ = frame[:, 0], frame[:, 1], frame[:, 2], frame[:, 3]
            pts_ts = t_ - np.min(t_)  # Normalize timestamps within chunk
            max_time = np.max(pts_ts) if len(pts_ts) > 0 else 0

            # Generate event image for bbox detection
            event_image = events2Tore3C(x_, y_, pts_ts, [max_time], 3, SENSOR_SIZE)
            norm_img = normalize_to_image(event_image)
            img = Image.fromarray(norm_img, 'RGB')
            temp_path = f"./tmp_{uuid.uuid4()}.jpg"
            img.save(temp_path)

            try:
                # Detect bounding boxes
                results = detection_model.predict(temp_path, save=False, conf=0.6, verbose=False)[0].boxes
                if results.data.shape[0] > 0:
                    # Select bbox with highest confidence
                    max_conf_idx = torch.argmax(results.data[:, 4])
                    bbox = results.xywh[max_conf_idx].cpu().numpy()

                    # Filter by area ratio
                    if (bbox[2] * bbox[3]) / (SENSOR_SIZE[0] * SENSOR_SIZE[1]) > th:
                        bboxes.append(bbox)
                        indices.append(chunk_idx)

                        # Extract Tore feature
                        xtore = events2ToreFeature(x_, y_, pts_ts, p_, [max_time], 4, SENSOR_SIZE)
                        crop_xtore, _, _ = get_single_image_crop_demo(xtore[...,0], bbox, kp_2d=None,
                        scale=1,
                        crop_size=64,
                        norm=False)
                        xtore_list.append(crop_xtore)

                        # Reconstruct image and extract feature
                        xs, ys, ts_norm, ps = event_formatting(x_, y_, t_, p_)
                        inp_voxel = create_voxel_encoding(xs, ys, ts_norm, ps)
                        with torch.no_grad():
                            rec_out = recon_model(inp_voxel.unsqueeze(0).to(DEVICE))
                        rec_img = rec_out['image'].squeeze(0).permute(1, 2, 0).cpu().numpy()
                        crop_rec, _, _ = get_single_image_crop_demo(rec_img, bbox, kp_2d=None,
                        scale=1,
                        crop_size=64,
                        norm=False)
                        rec_list.append(crop_rec)

            finally:
                os.remove(temp_path)  # Ensure temporary file is cleaned up

        # Save results
        # ind = 5
        # vis(np.array(xtore_list), ind, f'./Xtores_{ind}.jpg')
        # vis(np.array(rec_list), ind, f'./rec_{ind}.jpg')

        with open(os.path.join(view_path, f'{chunk_len_ms}_conti_bboxes.pkl'), 'wb') as f:
            pickle.dump({
                "index": torch.from_numpy(np.array(indices)),
                "bboxes": torch.from_numpy(np.array(bboxes))
            }, f)

        # Save sparse features
        to_spar(xtore_list, view_path, f'{chunk_len_ms}_conti_xtore.npz')
        to_spar(rec_list, view_path, f'{chunk_len_ms}_conti_rec.npz')
        print(f"Continuous preprocess done: {view_path} (window={chunk_len_ms}ms)")

    except Exception as e:
        print(f"Error in continuous preprocess {view_path}: {str(e)}")


def batch_preprocess(root_dir="./db/DAVIS346-Gait-RGE", n_jobs=8, chunk_len_ms=10):
    """
    Batch preprocess all views (both frame-based and continuous)
    Args:
        root_dir: Root directory of the HNU-Gait dataset
        n_jobs: Number of parallel processes
        chunk_len_ms: Time window length for continuous preprocessing
    """
    view_paths = get_view_paths(root_dir,['outdoor'])
    print(f"Found {len(view_paths)} views. Starting full preprocessing...")

    # Load models once (shared across processes)
    detection_model = load_detection_model()
    recon_model = load_reconstruction_model()

    # 1. Frame-based preprocessing

    print("Starting frame-based preprocessing...")
    Parallel(n_jobs=n_jobs)(
        delayed(preprocess_frame_based)(path, recon_model)
        for path in tqdm(view_paths, desc="Frame-based")
    )

    # 2. Continuous time window preprocessing

    print("\nStarting continuous preprocessing...")
    Parallel(n_jobs=n_jobs)(
        delayed(preprocess_continuous)(
            path, detection_model, recon_model, chunk_len_ms
        ) for path in tqdm(view_paths, desc="Continuous")
    )

if __name__ == '__main__':
    # Run full preprocessing pipeline (frame-based + 10ms continuous windows)
    batch_preprocess(n_jobs=7, chunk_len_ms=10)
    print("All preprocessing completed.")