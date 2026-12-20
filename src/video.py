from refs import *
import cv2, numpy as np, imageio_ffmpeg as ff
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

cv2.setNumThreads(1)


def video(i):
    d = np.load(dirs[10] / (keys[i] + ".npz"))
    solid = d["solid"]
    frame = Image.new("RGB", (1920, 1080), "#102539")
    draw = ImageDraw.Draw(frame)

    def label(x, y, t, z, c="white"):
        draw.text(
            (x, y), t, font=ImageFont.truetype(font_manager.findfont("DejaVu Sans"), z), fill=c
        )

    label(52, 32, names[i] + "    /    2B hız alanı", 46)
    label(52, 995, "Giriş soldan    •    Hız oranı  |u| / U₀", 34)
    label(1020, 995, "0", 32)
    label(1760, 995, "≥ 2", 32)
    base = np.array(frame)
    base[995:1036, 1065:1735] = cv2.applyColorMap(
        np.linspace(0, 255, 670, dtype="uint8")[None], cv2.COLORMAP_TURBO
    )[:, :, ::-1]
    writer = ff.write_frames(
        str(dirs[6] / (keys[i] + ".mp4")),
        (1920, 1080),
        fps=25,
        codec="libx264",
        macro_block_size=1,
        output_params=["-threads", "2", "-preset", "veryfast", "-crf", "19"],
        quality=None,
    )
    writer.send(None)
    mask = cv2.resize(solid.astype("uint8"), (1820, 840), interpolation=0).astype(bool)
    for j, a in enumerate(d["frames"]):
        b = base.copy()
        v = cv2.resize(np.clip(a.astype("float32") * 127.5, 0, 255).astype("uint8"), (1820, 840))
        rgb = cv2.applyColorMap(v, cv2.COLORMAP_TURBO)[:, :, ::-1]
        rgb[mask] = (16, 37, 57)
        b[126:966, 50:1870] = rgb
        cv2.putText(
            b, f"Adim   {(j+1)*25:04d} / 6500", (1430, 80), 0, 1.15, (240, 250, 255), 2, 16
        )
        writer.send(b)
    writer.close()


if __name__ == "__main__":
    for i in range(5):
        video(i)
