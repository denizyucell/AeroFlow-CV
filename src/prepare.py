from pathlib import Path
import cv2
import numpy as np
from segmentation import extract_mask
from hashlib import sha256
import json

if __name__ == "__main__":
    folder = Path("outputs/hafta1")
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for p in sorted(Path("data").glob("*.jpg")):
        img, m, s = extract_mask(str(p), return_steps=True)
        old = folder / (p.stem + "_maske.png")
        print(p.stem, (cv2.imread(str(old), 0) != m).sum() if old.exists() else "-", flush=True)
        cv2.imwrite(str(folder / (p.stem + "_ham.png")), s["Ham Bölütleme"])
        cv2.imwrite(str(old), m)
        hashes[p.stem] = sha256(p.read_bytes()).hexdigest()
    (folder / "girdiler.json").write_text(json.dumps(hashes, indent=2))
