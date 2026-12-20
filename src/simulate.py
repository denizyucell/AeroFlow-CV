"""Üretici verileri bu modüle girmez. Proje kökünden çalıştırılır."""

from pathlib import Path
import numpy as np
import cv2
import config
from geometry import analyze, orient_nose_left
from wind_tunnel import WindTunnel, place_car
from segmentation import read_image, resize_keep_ratio

RAW = Path("outputs/11_Ham_Sayisal_Veriler")


def inputs(key):
    img = resize_keep_ratio(read_image(f"data/{key}.jpg"), config.IMAGE_SIZE)
    mask = cv2.imread(f"outputs/hafta1/{key}_maske.png", 0)
    if mask is None or not mask.any() or mask.shape != img.shape[:2]:
        raise ValueError(key + " maskesini kontrol edin")
    return orient_nose_left(img, mask)


def simulate(key):
    img, mask, flip = inputs(key)
    t = WindTunnel(place_car(mask))
    frames = []
    series = []
    for step in range(1, config.WARMUP_STEPS + config.AVG_STEPS + 1):
        t.step()
        if step % 25 == 0:
            frames.append((t.speed() / t.u_in).astype(np.float16))
        series.append(t.drag_coefficient())
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RAW / (key + ".npz"),
        ux=t.ux,
        uy=t.uy,
        solid=t.obst,
        car=t.car,
        cd=series,
        frames=frames,
        mask=mask,
        flip=flip,
    )
    print(
        key,
        flip,
        t.car_h,
        np.mean(series[-2000:-1000]),
        np.mean(series[-1000:]),
        t.rho.min(),
        t.rho.max(),
        flush=True,
    )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as pool:
        list(pool.map(simulate, [p.stem for p in sorted(Path("data").glob("*.jpg"))]))
