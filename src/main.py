"""Canlı sanal rüzgar tüneli.

Kullanım (proje kök klasöründen):
  python src/main.py                    data/ içindeki tüm araçlar
  python src/main.py data/1.jpg         tek görsel
  python src/main.py --cam              kameradan kağıt çizimi (c: yakala)

Tuşlar: n sonraki araç | f aynala | m renk modu | + / - rüzgar hızı | s ekran görüntüsü | q çıkış
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import config
from segmentation import extract_mask, refine_mask
from geometry import orient_nose_left, analyze
from wind_tunnel import WindTunnel, place_car, render

VALID_EXT = (".jpg", ".jpeg", ".png", ".webp")
MODES = ["hiz", "girdap"]
OUT_DIR = "outputs/canli"


def mask_from_camera(cam=0):
    """Kağıda çizilmiş araç silüetini kameradan yakalar (c: yakala, q: vazgeç)."""
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Kamera açılamadı. Windows kamera izinlerini ve başka uygulamaları kontrol edin.")
    mask = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        th = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            config.ADAPTIVE_BLOCK,
            config.ADAPTIVE_C,
        )
        _, _, filled = refine_mask(th)
        view = frame.copy()
        view[filled > 0] = (0.5 * view[filled > 0] + (0, 127, 0)).astype(np.uint8)
        cv2.putText(
            view, "c: yakala   q: cik", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )
        cv2.imshow("Kagit cizimi", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("c"):
            mask = filled
            break
        if k == ord("q"):
            break
    cap.release()
    try:
        cv2.destroyWindow("Kagit cizimi")
    except cv2.error:
        pass
    return mask


def hud(frame, name, info, tunnel, fps, cd, mode):
    lines = [
        f"{name}    |    {mode}    |    U = {tunnel.u_in:.3f}    |    {fps:.1f} fps",
        f"2B surukleme katsayisi (Cd): {cd:.3f}    |    Kaput {info['kaput_deg']:.1f}    On cam {info['on_cam_deg']:.1f} derece",
        "N arac    F ayna    M renk    +/- hiz    S kaydet    Q cikis",
    ]
    for j, line in enumerate(lines):
        cv2.putText(frame, line, (14, 25 + 26 * j), 0, 0.57, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--cam", action="store_true")
    args = ap.parse_args()
    if args.image:
        args.image = str(Path(args.image).expanduser().resolve())
        if not Path(args.image).is_file():
            ap.error("Fotoğraf bulunamadı: " + args.image)
    os.chdir(Path(__file__).resolve().parents[1])
    if hasattr(cv2, "currentUIFramework") and not cv2.currentUIFramework():
        raise RuntimeError("OpenCV masaüstü penceresi kullanılamıyor. BASLAT.bat dosyasını açın.")

    sources = []
    if args.cam:
        m = mask_from_camera()
        if m is None:
            return
        sources = [("kagit_cizimi", m)]
    else:
        paths = (
            [args.image]
            if args.image
            else sorted(
                os.path.join(config.DATA_DIR, f)
                for f in os.listdir(config.DATA_DIR)
                if f.lower().endswith(VALID_EXT)
            )
        )
        sources = [(p, None) for p in paths]

    if not sources:
        raise RuntimeError("data klasöründe fotoğraf bulunamadı.")
    os.makedirs(OUT_DIR, exist_ok=True)
    idx, flip, mode_i = 0, False, 0
    while True:
        src, mask = sources[idx]
        if mask is None:
            import hashlib, json
            from simulate import inputs

            manifest = Path(config.OUTPUT_DIR) / "girdiler.json"
            cache = json.loads(manifest.read_text()) if manifest.exists() else {}
            if cache.get(Path(src).stem) == hashlib.sha256(Path(src).read_bytes()).hexdigest():
                img, mask, _ = inputs(Path(src).stem)
            else:
                img, mask = extract_mask(src, is_drawing="cizim" in src.lower())
            if mask is None:
                idx = (idx + 1) % len(sources)
                continue
            img, mask, _ = orient_nose_left(img, mask)
        if flip:
            mask = cv2.flip(mask, 1)
        info = analyze(mask)
        if not info:
            raise ValueError("Maske çok küçük veya boş.")
        tunnel = WindTunnel(place_car(mask))
        name = os.path.basename(src)
        cd = 0.0
        fps, t_prev, k = 0.0, time.time(), 0
        action = None
        while action is None:
            tunnel.step(config.STEPS_PER_FRAME)
            k += 1
            a = 0.3 if k < 30 else 0.02
            cd = (1 - a) * cd + a * tunnel.drag_coefficient()

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            frame = render(tunnel, MODES[mode_i])
            frame = cv2.copyMakeBorder(
                frame, 90, 0, 0, 0, cv2.BORDER_CONSTANT, value=(55, 39, 19)
            )
            hud(frame, name, info, tunnel, fps, cd, MODES[mode_i])
            cv2.imshow("AeroFlow-CV Sanal Ruzgar Tuneli", frame)
            key = cv2.waitKey(1) & 0xFF
            try:
                if cv2.getWindowProperty("AeroFlow-CV Sanal Ruzgar Tuneli", cv2.WND_PROP_VISIBLE) < 1:
                    action = "quit"
            except cv2.error:
                action = "quit"
            if key in (ord("q"), 27) or action == "quit":
                action = "quit"
            elif key == ord("n"):
                action = "next"
            elif key == ord("f"):
                action = "flip"
            elif key == ord("m"):
                mode_i = (mode_i + 1) % len(MODES)
            elif key in (ord("+"), ord("=")):
                tunnel.u_in = min(0.08, tunnel.u_in + 0.01)
            elif key == ord("-"):
                tunnel.u_in = max(0.03, tunnel.u_in - 0.01)
            elif key == ord("s"):
                p = os.path.join(OUT_DIR, f"canli_{os.path.splitext(name)[0]}.png")
                ok, data = cv2.imencode(".png", frame)
                if ok:
                    data.tofile(p)
                    print("Kaydedildi:", p)
        if action == "quit":
            break
        if action == "next":
            idx, flip = (idx + 1) % len(sources), False
        if action == "flip":
            flip = not flip
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ImportError, cv2.error, OSError, ValueError) as exc:
        print(f"\nCanlı tünel başlatılamadı: {exc}", file=sys.stderr)
        print("Kurulumsuz gösterim: BASLAT.bat", file=sys.stderr)
        sys.exit(1)
