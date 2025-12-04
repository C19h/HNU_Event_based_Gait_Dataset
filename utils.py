import glob
import os
import pickle
import uuid
import numpy as np
import torch
import cv2
from PIL import Image
from scipy.sparse import csr_matrix, save_npz


# Configuration
SENSOR_SIZE = [260, 346]  # HNU-Gait sensor dimensions (height x width)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DETECTION_MODEL_PATH = '../pretrained/best.pt'  # YOLO model path
RECONSTRUCTION_MODEL_PATH = '../pretrained/E2VID.pt'  # E2VID model path


def load_events(view_path):
    """
    Load event data from event.txt in view directory
    Args:
        view_path: Path to view directory
    Returns:
        Numpy array of events with shape (N, 4) [x, y, t, p]
    """
    event_file = glob.glob(os.path.join(view_path, 'event.txt'))[0]
    events = []
    with open(event_file, 'r') as f:
        for line in f:
            events.append([int(val) for val in line.split()])
    return np.array(events)


def load_timestamps(view_path):
    """
    Load frame timestamps from frames_timestamp.txt
    Args:
        view_path: Path to view directory
    Returns:
        Numpy array of timestamps with shape (M, 1)
    """
    ts_file = glob.glob(os.path.join(view_path, 'frames_timestamp.txt'))[0]
    timestamps = []
    with open(ts_file, 'r') as f:
        for line in f:
            timestamps.append([int(val) for val in line.split()])
    return np.array(timestamps)


def events2Tore3C(x, y, ts, sampleTimes, k, frameSize):
    toreFeature = np.inf * np.ones((frameSize[0], frameSize[1], k))
    Xtore = np.zeros((frameSize[0], frameSize[1], k, len(sampleTimes)), dtype=np.single)

    priorSampleTime = -np.inf

    for sampleLoop, currentSampleTime in enumerate(sampleTimes):
        addEventIdx = (ts >= priorSampleTime) & (ts < currentSampleTime)

        newTore = np.full((frameSize[0], frameSize[1], k), np.inf)
        for i, j, t in zip(x[addEventIdx], y[addEventIdx], ts[addEventIdx]):
            newTore[j, i] = np.sort(np.partition(np.append(newTore[j, i], currentSampleTime - t), k)[:k])

        toreFeature += (currentSampleTime - priorSampleTime)
        toreFeature = np.sort(np.concatenate((toreFeature, newTore), axis=2), axis=2)[:, :, :k]

        Xtore[:, :, :, sampleLoop] = toreFeature.astype(np.single)

        priorSampleTime = currentSampleTime

    # Scale the Tore surface
    minTime = 150
    maxTime = 5e6

    Xtore[np.isnan(Xtore)] = maxTime
    Xtore[Xtore > maxTime] = maxTime

    Xtore = np.log(Xtore + 1)
    Xtore = Xtore - np.log(minTime + 1)
    Xtore[Xtore < 0] = 0
    # max = np.max(Xtore)
    # Xtore = 1 - (Xtore / max)
    return Xtore


def events2ToreFeature(x, y, ts, pol, sampleTimes, k, frameSize):
    oldPosTore, oldNegTore = np.inf * np.ones((frameSize[0], frameSize[1], 2 * k)), np.inf * np.ones(
        (frameSize[0], frameSize[1], 2 * k))
    Xtore = np.zeros((frameSize[0], frameSize[1], 2 * k, len(sampleTimes)), dtype=np.single)

    priorSampleTime = -np.inf

    for sampleLoop, currentSampleTime in enumerate(sampleTimes):
        addEventIdx = (ts >= priorSampleTime) & (ts < currentSampleTime)

        p = addEventIdx & (pol > 0)
        newPosTore = np.full((frameSize[0], frameSize[1], k), np.inf)
        for i, j, t in zip(x[p], y[p], ts[p]):
            newPosTore[j, i] = np.sort(np.partition(np.append(newPosTore[j, i], currentSampleTime - t), k)[:k])

        p = addEventIdx & (pol <= 0)
        newNegTore = np.full((frameSize[0], frameSize[1], k), np.inf)
        for i, j, t in zip(x[p], y[p], ts[p]):
            newNegTore[j, i] = np.sort(np.partition(np.append(newNegTore[j, i], currentSampleTime - t), k)[:k])

        oldPosTore += (currentSampleTime - priorSampleTime)
        oldNegTore += (currentSampleTime - priorSampleTime)

        oldPosTore = np.sort(np.concatenate((oldPosTore, newPosTore), axis=2), axis=2)[:, :, :k]
        oldNegTore = np.sort(np.concatenate((oldNegTore, newNegTore), axis=2), axis=2)[:, :, :k]

        Xtore[:, :, :, sampleLoop] = np.concatenate((oldPosTore, oldNegTore), axis=2).astype(np.single)

        priorSampleTime = currentSampleTime

    # Scale the Tore surface
    minTime = 150
    maxTime = 5e6

    Xtore[np.isnan(Xtore)] = maxTime
    Xtore[Xtore > maxTime] = maxTime

    Xtore = np.log(Xtore + 1)
    Xtore = Xtore - np.log(minTime + 1)
    Xtore[Xtore < 0] = 0
    max = np.max(Xtore)
    Xtore = 1 - (Xtore / max)
    return Xtore


def normalize_to_image(array):
    array = np.squeeze(array)

    min_val = np.min(array)
    max_val = np.max(array)
    normalized = (array - min_val) / (max_val - min_val) * 255

    image = normalized.astype(np.uint8)

    return image


def create_voxel_encoding(xs, ys, ts, ps, voxel_bins=5, sensor_size=[260, 346]):
    """
    Creates a spatiotemporal voxel grid tensor representation with a certain number of bins,
    as described in Section 3.1 of the paper 'Unsupervised Event-based Learning of Optical Flow,
    Depth, and Egomotion', Zhu et al., CVPR'19..
    Events are distributed to the spatiotemporal closest bins through bilinear interpolation.
    Positive events are added as +1, while negative as -1.
    :param xs: [N] tensor with event x location
    :param ys: [N] tensor with event y location
    :param ts: [N] tensor with normalized event timestamp
    :param ps: [N] tensor with event polarity ([-1, 1])
    :return [B x H x W] event representation
    """

    return events_to_voxel(
        xs,
        ys,
        ts,
        ps,
        voxel_bins,
        sensor_size,
    )


def to_spar(input, view_path, c):
    input_array = np.array(input)
    input_array = input_array.reshape(-1, 1)
    input_array_spar = csr_matrix(input_array)
    save_npz(os.path.join(view_path, c), input_array_spar)

def create_event_frames(events, window_size):
    event_frames = []
    start_idx = 0
    t0 = events[0, 2]  # 事件流的起始时间

    while start_idx < len(events):
        # 计算当前窗口的结束时间
        t_end = t0 + window_size
        # 找到当前窗口的结束索引
        end_idx = np.searchsorted(events[:, 2], t_end, side='right')

        # 若窗口内事件数量不足，则丢弃
        if end_idx - start_idx > 0:
            event_frames.append(events[start_idx:end_idx])

        # 更新下一个窗口的起始索引和时间
        start_idx = end_idx
        if start_idx < len(events):
            t0 = events[start_idx, 2]

    return event_frames

def event_formatting(xs, ys, ts, ps):
    """
    Reset sequence-specific variables.
    :param xs: [N] numpy array with event x location
    :param ys: [N] numpy array with event y location
    :param ts: [N] numpy array with event timestamp
    :param ps: [N] numpy array with event polarity ([-1, 1])
    :return xs: [N] tensor with event x location
    :return ys: [N] tensor with event y location
    :return ts: [N] tensor with normalized event timestamp
    :return ps: [N] tensor with event polarity ([-1, 1])
    """

    xs = torch.from_numpy(xs)
    ys = torch.from_numpy(ys)
    ts = torch.from_numpy(ts)
    ps = torch.from_numpy(ps) * 2 - 1
    ts = (ts - ts[0]) / (ts[-1] - ts[0])
    return xs.type(torch.float32), ys.type(torch.float32), ts.type(torch.float32), ps.type(torch.float32)


def events_to_image(xs, ys, ps, sensor_size=SENSOR_SIZE):
    """
    Accumulate events into an image.
    """

    device = xs.device
    img_size = list(sensor_size)
    img = torch.zeros(img_size).to(device)

    if xs.dtype is not torch.long:
        xs = xs.long().to(device)
    if ys.dtype is not torch.long:
        ys = ys.long().to(device)
    img.index_put_((ys, xs), ps, accumulate=True)

    return img

def events_to_channels(xs, ys, ps, sensor_size=SENSOR_SIZE):
    """
    Generate a two-channel event image containing event counters.
    """

    assert len(xs) == len(ys) and len(ys) == len(ps)

    mask_pos = ps.clone()
    mask_neg = ps.clone()
    mask_pos[ps < 0] = 0
    mask_neg[ps > 0] = 0

    pos_cnt = events_to_image(xs, ys, ps * mask_pos, sensor_size=sensor_size)
    neg_cnt = events_to_image(xs, ys, ps * mask_neg, sensor_size=sensor_size)

    return torch.stack([pos_cnt, neg_cnt])

def events_to_voxel(xs, ys, ts, ps, num_bins, sensor_size=SENSOR_SIZE):
    """
    Generate a voxel grid from input events using temporal bilinear interpolation.
    """

    assert len(xs) == len(ys) and len(ys) == len(ts) and len(ts) == len(ps)

    voxel = []
    ts = ts * (num_bins - 1)
    zeros = torch.zeros(ts.size())
    for b_idx in range(num_bins):
        weights = torch.max(zeros, 1.0 - torch.abs(ts - b_idx))
        voxel_bin = events_to_image(xs, ys, ps * weights, sensor_size=sensor_size)
        voxel.append(voxel_bin)

    return torch.stack(voxel)