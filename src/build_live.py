"""Kayıtlı beş maske ve mevcut D2Q9 ile çevrimdışı tarayıcı gösterimi."""
import json
import os
from pathlib import Path
from simulate import inputs
from wind_tunnel import place_car
from geometry import analyze
from refs import keys, names
import cv2
import numpy as np
import config

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

def main():
    vehicles = []
    for i, key in enumerate(keys):
        _, mask, mirrored = inputs(key)
        car = place_car(mask)
        bits = car.ravel().astype("int8")
        boundaries = np.flatnonzero(np.diff(np.r_[0, bits, 0])).tolist()
        vehicles.append({
            "key": key, "name": names[i], "runs": boundaries,
            "photo": "../data/" + key + ".jpg",
            "mirrored": mirrored,
            "geometry": analyze(mask),
        })
    pal = {}
    a = np.arange(256,dtype="uint8")[:,None]
    for name, color in [("speed",cv2.COLORMAP_TURBO),("vorticity",cv2.COLORMAP_JET)]:
        pal[name]=cv2.applyColorMap(a,color)[:,0,::-1].tolist()
    data={"vehicles":vehicles,"palette":pal,"nx":config.TUNNEL_NX,"ny":config.TUNNEL_NY,
          "u":config.WIND_SPEED,"tau":config.TAU,"ground":config.GROUND_ROWS}
    html=(ROOT/"web/live_template.html").read_text(encoding="utf8")
    script=(ROOT/"web/lbm.js").read_text(encoding="utf8")
    html=html.replace("/*__LBM__*/",script).replace("/*__DATA__*/",json.dumps(data,ensure_ascii=False,separators=(",",":")))
    (ROOT/"web/canli_tunel.html").write_text(html,encoding="utf8")
    (ROOT/"web/live_data.json").write_text(json.dumps(data),encoding="utf8")

if __name__=="__main__": main()
