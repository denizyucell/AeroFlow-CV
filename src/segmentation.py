import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

import config

_model = None


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO

        _model = YOLO(config.CNN_MODEL)
    return _model


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resize_keep_ratio(img, size, pad_value=0):
    tw, th = size
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh))
    if img.ndim == 2:
        canvas = np.full((th, tw), pad_value, dtype=np.uint8)
    else:
        canvas = np.full((th, tw, 3), pad_value, dtype=np.uint8)
    x = (tw - nw) // 2
    y = (th - nh) // 2
    canvas[y : y + nh, x : x + nw] = resized
    return canvas


def contrast_stretch(gray):
    f = gray.astype(np.float32)
    mn, mx = f.min(), f.max()
    if mx - mn < 1e-6:
        return gray.copy()
    return ((f - mn) / (mx - mn) * 255).astype(np.uint8)


def gamma_correct(gray, gamma=config.GAMMA):
    return (255 * (gray / 255.0) ** gamma).astype(np.uint8)


def largest_component(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def segment_vehicle_cnn(img):
    results = _get_model()(img, classes=config.VEHICLE_CLASSES, verbose=False, retina_masks=True)
    if results[0].masks is None:
        return None
    masks = results[0].masks.data.cpu().numpy()
    best = masks[np.argmax([m.sum() for m in masks])]
    best = cv2.resize(best, (img.shape[1], img.shape[0]))
    return (best > 0.5).astype(np.uint8) * 255


def classical_threshold(gray, is_drawing=False):
    enh = gamma_correct(contrast_stretch(gray))
    blur = cv2.GaussianBlur(enh, config.GAUSS_KERNEL, 0)
    if is_drawing:
        th = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            config.ADAPTIVE_BLOCK,
            config.ADAPTIVE_C,
        )
    else:
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        border = np.concatenate([th[0], th[-1], th[:, 0], th[:, -1]])
        if (border > 0).mean() > 0.5:
            th = cv2.bitwise_not(th)
    return enh, blur, th


def refine_mask(raw_mask):
    filtered = cv2.medianBlur(raw_mask, config.MEDIAN_KERNEL)
    k = config.MORPH_KERNEL_SIZE
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(filtered, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    single = largest_component(closed)
    filled = binary_fill_holes(single > 0).astype(np.uint8) * 255
    return opened, closed, filled


def extract_mask(image_path, is_drawing=False, use_cnn=True, return_steps=False):
    raw_img = read_image(image_path)
    if raw_img is None:
        return (None, None, None) if return_steps else (None, None)

    pad_val = 255 if is_drawing else 0
    img = resize_keep_ratio(raw_img, config.IMAGE_SIZE, pad_val)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    enh, blur, otsu_th = classical_threshold(gray, is_drawing=is_drawing)

    if is_drawing or not use_cnn:
        raw_mask = otsu_th
    else:
        cnn_raw = segment_vehicle_cnn(raw_img)
        if cnn_raw is not None:
            raw_mask = resize_keep_ratio(cnn_raw, config.IMAGE_SIZE, 0)
            raw_mask = (raw_mask >= 128).astype(np.uint8) * 255
        else:
            raw_mask = otsu_th

    opened, closed, filled = refine_mask(raw_mask)

    if return_steps:
        steps = {
            "Kontrast + Gamma": enh,
            "Klasik Eşikleme": otsu_th,
            "Ham Bölütleme": raw_mask,
            "Morfoloji (Açma+Kapama)": closed,
            "Nihai Engel Maskesi": filled,
        }
        return img, filled, steps
    return img, filled
