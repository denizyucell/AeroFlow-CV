"""Maskeden dış sınır, kenar ve yüzey eğim analizi."""

import cv2
import numpy as np


def morph_boundary(mask):
    """Sınır = A - (A aşındırma B)"""
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.subtract(mask, cv2.erode(mask, se))


def canny_edges(img, mask):
    """Araç üzerindeki detay kenarları (kapı, cam, far çizgileri)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    inside = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    return cv2.bitwise_and(edges, inside)


def sobel_gradients(mask):
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (7, 7), 0)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy


def orient_nose_left(img, mask):
    """Rüzgar soldan eser; aracın burnu sola bakmalı.
    Kaput tarafı genelde bagaj/arka taraftan daha alçaktır."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return img, mask, False
    x0, x1 = xs.min(), xs.max()
    L = x1 - x0 + 1
    top = np.argmax(mask[:, x0 : x1 + 1] > 0, axis=0)
    left = top[: L // 4].mean()
    right = top[-L // 4 :].mean()
    if left < right:  # sol uç daha yüksek -> arka solda -> çevir
        return cv2.flip(img, 1), cv2.flip(mask, 1), True
    return img, mask, False


def _top_points(mask):
    """Her sütunda aracın üst yüzey pikseli."""
    has = mask.max(axis=0) > 0
    xs = np.nonzero(has)[0]
    ys = np.argmax(mask[:, xs] > 0, axis=0)
    return xs, ys


def surface_angles(mask):
    """Üst yüzey boyunca Sobel gradyan yönünden eğim açısı.
    Yüzey eğimi = atan2(Gx, Gy)  (yukarı doğru yükselen yüzey pozitif)."""
    gx, gy = sobel_gradients(mask)
    xs, ys = _top_points(mask)
    ang = np.degrees(np.arctan2(gx[ys, xs], gy[ys, xs] + 1e-6))
    return xs, ys, ang


def analyze(mask):
    """Burun solda varsayılır. Kaput, ön cam ve arka eğim açıları (derece)."""
    xs, ys, ang = surface_angles(mask)
    if len(xs) < 20:
        return {}
    L = xs[-1] - xs[0] + 1
    rel = (xs - xs[0]) / L

    def med(a, b):
        sel = (rel >= a) & (rel < b)
        return float(np.median(ang[sel])) if sel.any() else 0.0

    hood = med(0.08, 0.25)

    # ön cam: %20-%60 arasında en dik yükselen pencere
    win = 0.08
    best = -90.0
    for a in np.arange(0.20, 0.60 - win, 0.01):
        if med(a, a + win) > best:
            best, start = med(a, a + win), float(a)
    windshield = best

    rear = -med(0.80, 0.97)
    rows = np.nonzero(mask.max(axis=1))[0]
    full_h = int(rows.max() - rows.min() + 1)
    return {
        "uzunluk_px": int(L),
        "yukseklik_px": full_h,
        "boy_orani": float(L / max(full_h, 1)),
        "cam_baslangic": start,
        "kaput_deg": hood,
        "on_cam_deg": windshield,
        "arka_deg": rear,
    }


def draw(img, mask, info):
    """Sınır (yeşil), Canny kenarları (sarı) ve açı bilgisi."""
    out = img.copy()
    out[canny_edges(img, mask) > 0] = (0, 255, 255)
    out[cv2.dilate(morph_boundary(mask), np.ones((2, 2), np.uint8)) > 0] = (0, 255, 0)
    lines = [
        f"Kaput : {info.get('kaput_deg', 0):5.1f} deg",
        f"On cam: {info.get('on_cam_deg', 0):5.1f} deg",
        f"Arka  : {info.get('arka_deg', 0):5.1f} deg",
    ]
    for i, t in enumerate(lines):
        cv2.putText(out, t, (6, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(out, t, (6, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out
