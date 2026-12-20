"""2B simülasyon sonrasında model bazında göreli puan karşılaştırması."""

from refs import *
from simulate import inputs, RAW
from geometry import analyze
import config
import numpy as np
import json, csv, hashlib


def score(values):
    a = np.asarray(values, float)
    if not np.isfinite(a).all() or min(a) <= 0:
        raise ValueError("Pozitif ve sonlu Cd gerekli.")
    return 100 * min(a) / a


def save(name, rows):
    (RAW / (name + ".json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8"
    )
    with (RAW / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)


def results():
    rows = []
    hashes = json.loads((out / "hafta1/girdiler.json").read_text())
    for i, k in enumerate(keys):
        if hashlib.sha256(Path("data/" + k + ".jpg").read_bytes()).hexdigest() != hashes[k]:
            raise ValueError("Fotoğraf değişmiş. Önce prepare.py ve simulate.py çalıştırın.")
        img, m, flip = inputs(k)
        z = np.load(RAW / (k + ".npz"))
        assert np.array_equal(z["mask"], m)
        series = z["cd"]
        assert len(series) == config.WARMUP_STEPS + config.AVG_STEPS
        a, b = np.split(series[config.WARMUP_STEPS :], 2)
        h = int(z["car"].any(axis=1).sum())
        u = config.WIND_SPEED
        cd = float(series[config.WARMUP_STEPS :].mean())
        x = np.nonzero(z["car"])[1].max() + 1
        y = np.nonzero(z["car"])[0].min()
        region = np.s_[y : y + h, x : x + h]
        vx, vy = z["ux"], z["uy"]
        v = np.hypot(vx, vy) / u
        assert np.isfinite(v).all() and not v[z["solid"]].any()
        rows.append(
            dict(
                dosya=k,
                model=models[group[i]],
                ayna=flip,
                **analyze(m),
                h=h,
                cd2=cd,
                ilk=float(a.mean()),
                son=float(b.mean()),
                degisim=float(100 * abs(b.mean() - a.mean()) / abs(a.mean())),
                fx=cd * 0.5 * u * u * h,
                iz=float(vx[region].mean() / u),
                ters=int((vx[region] < 0).sum()),
                tepe=float(v.max()),
                Re=u * h / ((config.TAU - 0.5) / 3),
                Ma=u * 3**0.5
            )
        )
    avg = [
        float(np.mean([r["cd2"] for j, r in enumerate(rows) if group[j] == g])) for g in range(4)
    ]
    calc, base = score(avg), score(refs)
    summary = [
        dict(
            model=models[g],
            adet=group.count(g),
            cd2=avg[g],
            cd3_ref=refs[g],
            sim_puan=float(calc[g]),
            ref_puan=float(base[g]),
            puan_farki=float(calc[g] - base[g]),
            ornek=notes[g],
            kaynak=sources[g][3],
        )
        for g in range(4)
    ]
    save("fotograflar", rows)
    save("modeller", summary)
    return rows, summary


if __name__ == "__main__":
    from pages import build

    build(*results())
