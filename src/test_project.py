import sys
import cv2, numpy as np
from compare import results, score, keys, RAW, inputs
from wind_tunnel import WindTunnel, place_car, render
from geometry import analyze
from main import hud
from segmentation import extract_mask


def test_all():
    rows, models = results()
    assert len(rows) == 5 and len(models) == 4 and models[0]["adet"] == 2
    assert np.allclose(score([0.27, 0.33]), [100, 81.8181818])
    for i, k in enumerate(keys):
        z = np.load(RAW / (k + ".npz"))
        a, m, flip = inputs(k)
        if "--cnn" in sys.argv:
            _, mask = extract_mask("data/" + k + ".jpg")
            print(k, (mask != (m[:, ::-1] if flip else m)).sum(), flush=True)
            assert np.array_equal(mask, m[:, ::-1] if flip else m)
        assert set(np.unique(m)) == {0, 255}
        t = WindTunnel(place_car(m))
        assert np.array_equal(t.car, z["car"])
        t.step(25)
        assert np.allclose(z["frames"][0], t.speed() / t.u_in, atol=0.002)
        assert np.isfinite(z["cd"]).all() and len(z["frames"]) == 260
        for mode in ("hiz", "girdap"):
            frame = render(t, mode)
            hud(frame, k, analyze(m), t, 30, t.drag_coefficient(), mode)
    print("Kontroller tamamlandı.")


if __name__ == "__main__":
    test_all()
