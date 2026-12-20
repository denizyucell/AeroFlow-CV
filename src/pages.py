"""Sunum sayfaları ve araç inceleme föyleri."""

from refs import *
from simulate import inputs, RAW
from geometry import morph_boundary, canny_edges, sobel_gradients, surface_angles
from segmentation import classical_threshold, refine_mask, read_image
import cv2, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc
from matplotlib.colors import ListedColormap
from PIL import Image
import config

ink = "#102b42"
teal = "#007973"
gray = "#435c70"
pale = "#eef4f6"
red = "#ae4421"


def fmt(a, n=2):
    return f"{a:.{n}f}".replace(".", ",")


def txt(x, y, s, z=16, c=ink, b=False, align="left"):
    fig.text(
        x, y, s, ha=align, va="center", fontsize=z, color=c, weight="bold" if b else "normal"
    )


def rect(x, y, w, h, c):
    fig.add_artist(Rectangle((x, y), w, h, facecolor=c, transform=fig.transFigure, zorder=-1))


def page(tag, title, note):
    global fig
    fig = plt.figure(figsize=(16, 9), dpi=120)
    rect(0.043, 0.922, 0.023, 0.012, teal)
    txt(0.077, 0.928, "AEROFLOW   /   YZM209", 13, teal, True)
    txt(0.957, 0.928, tag, 14, gray, True, "right")
    txt(0.043, 0.836, title, 28, ink, True)
    rect(0.043, 0.105, 0.914, 0.002, "#cbd7de")
    txt(0.043, 0.058, note, 14, gray)


def save(i, k):
    p = dirs[i] / (k + ".png")
    fig.canvas.draw()
    for t in fig.texts:
        a = t.get_window_extent()
        if a.x0 < 0 or a.x1 > 1920:
            raise ValueError(t.get_text())
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def pic(box, img, cm="gray", **kwargs):
    a = fig.add_axes(box)
    a.imshow(img, cmap=cm, **kwargs)
    a.axis("off")
    return a


def grid(items):
    for j, (title, im, desc) in enumerate(items):
        x = 0.043 + 0.465 * (j % 2)
        y = 0.455 - 0.335 * (j // 2)
        rect(x, y, 0.45, 0.295, pale)
        pic([x + 0.008, y + 0.016, 0.249, 0.263], im)
        txt(x + 0.266, y + 0.204, title, 13, ink, True)
        txt(x + 0.266, y + 0.115, desc, 12, gray)


def table(headers, rows, cols, z=15):
    h = 0.62 / (len(rows) + 1)
    for j, row in enumerate([headers] + rows):
        y = 0.752 - (j + 1) * h
        rect(0.043, y, 0.914, h - 0.004, ink if j == 0 else pale if j % 2 else "#f8fafb")
        for k, s in enumerate(row):
            txt(
                cols[k],
                y + h * 0.5,
                s,
                z,
                "white" if not j else teal if k == 1 else ink,
                k == 0 or not j,
            )


def field(i, box, kind="speed", lines=False, region=False):
    d = np.load(RAW / (keys[i] + ".npz"))
    u, v = d["ux"], d["uy"]
    s = d["solid"]
    if kind == "speed":
        a = np.hypot(u, v) / config.WIND_SPEED
        cm = "turbo"
        lo, hi = 0, 2
    else:
        a = (np.gradient(v, axis=1) - np.gradient(u, axis=0)) / config.WIND_SPEED
        cm = "RdBu_r"
        lo, hi = -0.25, 0.25
    ax = pic(box, np.ma.array(a, mask=s), cm, vmin=lo, vmax=hi, interpolation="nearest")
    if lines:
        ax.streamplot(
            np.arange(s.shape[1]),
            np.arange(s.shape[0]),
            np.ma.array(u, mask=s),
            np.ma.array(v, mask=s),
            color="white",
            density=1.5,
            linewidth=0.73,
            arrowsize=0.8,
        )
    ax.imshow(
        np.ma.masked_where(~s, s), cmap=ListedColormap([ink]), interpolation="nearest", zorder=6
    )
    ax.contour(d["car"].astype(float), [0.5], colors=["white"], linewidths=0.9, zorder=8)
    if region:
        yy, xx = np.nonzero(d["car"])
        h = yy.max() - yy.min() + 1
        ax.add_patch(
            Rectangle(
                (xx.max() + 0.5, yy.min() - 0.5),
                h,
                h,
                fill=False,
                edgecolor="white",
                lw=2,
                ls="--",
                zorder=9,
            )
        )
    ax.set(xlim=(-0.5, s.shape[1] - 0.5), ylim=(s.shape[0] - 0.5, -0.5))
    return ax.images[0]


def bar(im, box, label):
    cb = fig.colorbar(im, cax=fig.add_axes(box), orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=11, length=0, pad=5)
    txt(box[0], box[1] + 0.055, label, 13, gray, True)


def car(i, r, summary):
    k = keys[i]
    g = group[i]
    tag = names[i]
    img, m, f = inputs(k)
    orig = read_image("data/" + k + ".jpg")
    raw = cv2.imread(str(out / "hafta1" / (k + "_ham.png")), 0)
    if f:
        raw = raw[:, ::-1].copy()
    op, cl, final = refine_mask(raw)
    assert np.array_equal(final, m)
    gray_im = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    enh, blur, otsu = classical_threshold(gray_im)
    rgb = img[:, :, ::-1].copy()
    overlay = rgb.copy()
    overlay[morph_boundary(m) > 0] = (0, 255, 170)
    page(
        "01    /    GİRDİ",
        tag,
        "Fotoğraftan motor ve donanım kesinleşmiyor. Referans, karşılaştırma için seçilen sürüme ait.",
    )
    pic([0.043, 0.15, 0.55, 0.59], orig[:, :, ::-1])
    txt(0.625, 0.675, "Üretici sürükleme katsayısı   [" + str(g + 1) + "]", 16, teal, True)
    txt(0.625, 0.564, "Cd   " + fmt(refs[g]), 33, ink, True)
    txt(0.625, 0.466, notes[g], 14, gray)
    txt(0.625, 0.337, f"{orig.shape[1]} × {orig.shape[0]} px   /   Yan görünüş", 15, ink, True)
    txt(
        0.625,
        0.235,
        [
            "Ağaçlar ve gölgeler tampon\nsınırını belirsizleştiriyor.",
            "Ön tampon kadrajın kenarında.\nAnaliz için görüntü aynalandı.",
            "Arka kanat maskede kısmen\ngövdeyle birleşiyor.",
            "Dikey kadrajda araç küçük.\nKenarlar piksel kaybına duyarlı.",
            "Ön tekerlek çevresinde gölge var.\nAnaliz için görüntü aynalandı.",
        ][i],
        15,
        gray,
    )
    save(i, "01_Arac")
    page(
        tag + "    /    H1",
        "Gri tonlardan eşiklemeye",
        "Bu dal, klasik eşikleme sonucunu gösterir. YOLOv8n-seg doğrudan orijinal renkli fotoğrafı kullanır.",
    )
    grid(
        [
            ("Düzenleme", rgb, "400 × 200 px\nOran korundu.\nBurun solda."),
            ("Gri tonlar", gray_im, "Renk kanalları tek\nparlaklık değerine\nindirildi."),
            ("Gauss filtresi", blur, "Yumuşatma 5 × 5\nKontrast germe\nGamma = 1 (etkisiz)"),
            ("Otsu eşikleme", otsu, "Tek eşik ile ayrılan\nbeyaz bölgeleri\nmaskeyle kıyasla."),
        ]
    )
    save(i, "02a_On_isleme")
    page(
        tag + "    /    H1",
        "Fotoğraftan tek parça araç maskesine",
        "Yeşil çizgi, son maskenin sınırını gösterir. Elle çizilmiş doğrulama maskesi bulunmadığı için kontrol görseldir.",
    )
    grid(
        [
            ("Ham maske", raw, "YOLOv8n-seg\nAraç bölütleme\nEn büyük maske."),
            ("Açma", op, "5 × 5 medyan filtre\nve 7 × 7 elips ile\nküçük izler silindi."),
            ("Kapama", cl, "Aynı elipsle dar\nboşluklar kapatıldı."),
            ("Sınır kontrolü", overlay, "En büyük bileşenin\niç boşlukları\ndolduruldu."),
        ]
    )
    save(i, "02b_Maske")
    gx, gy = sobel_gradients(m)
    page(
        tag + "    /    H2",
        "Hangi kenardan eğim ölçüldü?",
        "Canny iç ayrıntıları da gösterir. Eğim için maskenin her sütunundaki ilk beyaz piksel ve o noktadaki Sobel bileşenleri kullanıldı.",
    )
    grid(
        [
            ("Dış sınır", morph_boundary(m), "Maskeden 3 × 3\naşınmış hali\nçıkarıldı."),
            ("Canny kenar", canny_edges(img, m), "Kenar algılama\nAlt eşik 50\nÜst eşik 150"),
            ("Sobel Gx (yatay)", gx, "Yatay parlaklık\ndeğişimi. Gri alan\nsıfıra yakın."),
            ("Sobel Gy (düşey)", gy, "Düşey parlaklık\ndeğişimi. İşaret\nyönü gösterir."),
        ]
    )
    save(i, "02c_Kenar")
    page(
        tag + "    /    H2",
        "Üst konturun yatayla yaptığı açılar",
        "Renkli çizgiler ölçüm aralıklarını, yaylar ortanca eğimi gösterir. Ön cam bölgesi, en dik yükselen %8’lik penceredir.",
    )
    xs, ys, ang = surface_angles(m)
    a = pic([0.05, 0.29, 0.90, 0.46], rgb)
    L = len(xs)
    a.set(
        xlim=(xs.min() - 0.06 * L, xs.max() + 0.06 * L),
        ylim=(np.nonzero(m)[0].max() + 0.02 * L, ys.min() - 0.085 * L),
    )
    a.contour(m, [127], colors=["#c4ecff"], linewidths=0.8)
    for j, (x, y, v, c, t) in enumerate(
        [
            (0.08, 0.25, r["kaput_deg"], "#ffb639", "Kaput"),
            (r["cam_baslangic"], r["cam_baslangic"] + 0.08, r["on_cam_deg"], "#00ecd2", "Ön cam"),
            (0.8, 0.97, -r["arka_deg"], "#ff7a94", "Arka"),
        ]
    ):
        sel = ((xs - xs[0]) / L >= x) & ((xs - xs[0]) / L < y)
        a.plot(xs[sel], ys[sel], lw=4, color=c)
        xx = xs[sel][0]
        yy = ys[sel][0]
        theta = np.linspace(0, np.deg2rad(v), 50)
        a.plot([xx, xx + 0.15 * L], [yy, yy], color="white", lw=1.6)
        a.plot(
            [xx, xx + 0.15 * L * np.cos(theta[-1])],
            [yy, yy - 0.15 * L * np.sin(theta[-1])],
            color=c,
            lw=1.7,
        )
        a.plot(xx + 0.069 * L * np.cos(theta), yy - 0.069 * L * np.sin(theta), color=c, lw=2)
        rect(0.07 + j * 0.30, 0.188, 0.018, 0.035, c)
        txt(0.1 + j * 0.30, 0.205, t + "    " + fmt(abs(v), 1) + "°", 18, ink, True)
    save(i, "03_Geometri")
    page(
        tag + "    /    H3",
        "Hava soldan sağa akıyor",
        "Beyaz çizgiler son adımdaki akış yönünü gösterir. Koyu gövde ve zemin katıdır. Renk, yerel hızın giriş hızına oranıdır.",
    )
    im = field(i, [0.04, 0.128, 0.748, 0.646], lines=True)
    txt(0.807, 0.64, "En yüksek oran", 14, gray)
    txt(0.807, 0.558, fmt(r["tepe"]) + " ×", 29, teal, True)
    bar(im, [0.807, 0.35, 0.15, 0.024], "Hız  |u| / U₀")
    save(i, "04_Tunel")
    page(
        tag + "    /    H3",
        "Aracın arkasında akış nasıl değişiyor?",
        "Kesikli kare, araç arkasındaki 24 × 24 hücreyi gösterir. Vortisite yerel dönmeyi anlatır. Görüntüde düşey eksen aşağı yönlüdür.",
    )
    for j, kind in enumerate(["speed", "vort"]):
        x = 0.043 + 0.465 * j
        im = field(i, [x, 0.36, 0.448, 0.37], kind, region=True)
        bar(
            im,
            [x, 0.245, 0.44, 0.022],
            ["Hız oranı   |u| / U₀", "Yerel dönme (vortisite)   ω Δx / U₀"][j],
        )
    save(i, "05_Akis")
    page(
        tag + "    /    H3",
        "Son 2.000 adımın ortalaması",
        "Katsayı, yatay kuvvetin 0,5 × ρ × U₀² × H değerine bölümüdür. Birim derinlik ve ρ = 1 kullanıldı.",
    )
    table(
        ["Büyüklük", "Değer", "Yorum"],
        [
            [
                "Maske",
                f"{r['uzunluk_px']} × {r['yukseklik_px']} px",
                "Uzunluk / yükseklik = " + fmt(r["boy_orani"]),
            ],
            ["Tünel", "260 × 120 hücre", "Araç yüksekliği 24 hücre. Zemin sabit."],
            ["Giriş hızı", "0,065 hücre/adım", "Reynolds (Re) = 78, Mach ≈ 0,113"],
            ["Ortalama kuvvet", fmt(r["fx"], 5), "Izgara biriminde yatay momentum değişimi"],
            ["2B Cd (sürükleme)", fmt(r["cd2"], 4), "4.501–6.500 arasındaki tüm adımlar"],
            [
                "İki yarı",
                fmt(r["ilk"], 4) + "  /  " + fmt(r["son"], 4),
                "Ortalamalar arasındaki değişim %" + fmt(r["degisim"]),
            ],
        ],
        [0.06, 0.32, 0.58],
        14,
    )
    save(i, "06_Sonuc")
    page(
        tag + "    /    H4",
        "Sürükleme zaman içinde sabit mi?",
        "Gölge, ortalamaya giren son 2.000 adımı gösterir. İki yarının yakın olması tek başına tam yakınsamayı kanıtlamaz.",
    )
    a = fig.add_axes([0.095, 0.245, 0.54, 0.45])
    cd = np.load(RAW / (k + ".npz"))["cd"]
    a.plot(np.arange(501, 6501), cd[500:], color=teal, lw=1.1)
    a.axvspan(4501, 6500, color=teal, alpha=0.12)
    a.set(xlabel="Adım  (ilk 500 hariç)", ylabel="2B sürükleme katsayısı (Cd)", xlim=(501, 6500))
    a.grid(alpha=0.18)
    a.tick_params(labelsize=12)
    txt(0.68, 0.643, "Son karede arka iz", 17, teal, True)
    txt(0.68, 0.52, f"{r['ters']} / 576 hücrede yatay hız\ngirişin ters yönünde.", 15)
    txt(0.68, 0.375, "Ortalama yatay hız / U₀\n" + fmt(r["iz"], 3), 15)
    txt(0.68, 0.234, "Bu fotoğrafta 2B Cd   " + fmt(r["cd2"], 3), 15, ink, True)
    save(i, "07_Degerlendirme")


def overview(rows, summary):
    page(
        "DENİZ YÜCEL UZUNAY",
        "Yan profilden sanal rüzgâr tüneline",
        "YZM209   Sayısal Görüntü İşleme                                      Deniz Yücel Uzunay",
    )
    field(0, [0.04, 0.185, 0.585, 0.54], lines=True)
    txt(0.66, 0.644, "Bir fotoğraftan ne ölçebiliriz?", 17, teal, True)
    txt(
        0.66,
        0.48,
        "Araç sınırını çıkardım. Üst kenarın\neğimini ölçtüm ve silüeti iki boyutlu\nakışta katı engel olarak kullandım.",
        15,
    )
    txt(0.66, 0.285, "5 fotoğraf     /     4 model", 19, ink, True)
    save(9, "00_Kapak")
    page(
        "KARŞILAŞTIRMA    /    01",
        "Dört model, beş fotoğraf",
        "BMW’nin beyaz ve mavi fotoğraflarını ayrı ayrı işledim. Model puanında iki sonucun ortalamasını kullandım.",
    )
    grid(
        [
            (
                models[g]
                .replace("Volkswagen", "VW")
                .replace("Porsche 911 Turbo S", "911 Turbo S"),
                inputs(keys[i])[0][:, :, ::-1],
                [
                    "Sedan\nİki fotoğraf",
                    "Coupé\nBir fotoğraf",
                    "Hatchback\nBir fotoğraf",
                    "SUV\nBir fotoğraf",
                ][g],
            )
            for g, i in enumerate([0, 2, 3, 4])
        ]
    )
    save(5, "01_Araclar")
    page(
        "KARŞILAŞTIRMA    /    02",
        "Maskede ölçülen boyutlar ve eğimler",
        "Ölçümler 400 × 200 piksellik düzlemde yapıldı. Golf’ün kısa konturunda birkaç pikselin bile açıya etkisi olabilir.",
    )
    table(
        ["Fotoğraf", "Boy × yükseklik", "Oran", "Kaput", "Ön cam", "Arka"],
        [
            [names[i], f"{r['uzunluk_px']} × {r['yukseklik_px']} px", fmt(r["boy_orani"])]
            + [fmt(r[k + "_deg"], 1) + "°" for k in ("kaput", "on_cam", "arka")]
            for i, r in enumerate(rows)
        ],
        [0.055, 0.325, 0.52, 0.615, 0.74, 0.875],
    )
    save(5, "02_Geometri")
    page(
        "KARŞILAŞTIRMA    /    03",
        "Aynı giriş hızında dört silüet",
        "Renk skalası |u| / U₀ oranını gösterir. Her araç 24 hücre yüksekliğinde. Görüntüler 6.500. adıma aittir.",
    )
    for j, i in enumerate([0, 2, 3, 4]):
        x = 0.043 + (j % 2) * 0.464
        y = 0.47 - 0.335 * (j // 2)
        im = field(i, [x, y, 0.29, 0.29])
        txt(
            x + 0.302,
            y + 0.207,
            ["BMW · Beyaz", "911 Turbo S", "Golf VII", "Mokka B"][j],
            14,
            ink,
            True,
        )
        txt(x + 0.302, y + 0.139, "Cd 2B " + fmt(rows[i]["cd2"], 3), 14, teal)
    bar(im, [0.819, 0.159, 0.126, 0.016], "")
    save(5, "03_Tuneller")
    page(
        "KARŞILAŞTIRMA    /    04",
        "Sürükleme katsayısı (Cd) ve puanlar",
        "Her dizide en düşük sürükleme katsayısı 100 puan alır. Üretici Cd değerleri üzerinden referans puanı hesaplandı.",
    )
    table(
        ["Model", "2B Cd", "Üretici Cd", "2B puan", "Ref. puan", "Fark"],
        [
            [
                r["model"],
                fmt(r["cd2"], 4),
                fmt(r["cd3_ref"]) + f"   [{j+1}]",
                fmt(r["sim_puan"], 1),
                fmt(r["ref_puan"], 1),
                ("+" if r["puan_farki"] > 0 else "") + fmt(r["puan_farki"], 1),
            ]
            for j, r in enumerate(summary)
        ],
        [0.054, 0.315, 0.445, 0.602, 0.73, 0.875],
    )
    save(5, "04_Puanlar")
    page(
        "KARŞILAŞTIRMA    /    05",
        "Puanlar nerede ayrışıyor?",
        "Fark = 2B puan − referans puanı. Referanslar seçilen sürümlere ait. Puan farkı, 3B tahmin hatası veya doğruluk yüzdesi değildir.",
    )
    for j, r in enumerate(summary):
        y = 0.64 - 0.137 * j
        txt(0.043, y, models[j], 15, ink, True)
        for t, key, c in [(0, "sim_puan", teal), (1, "ref_puan", ink)]:
            x = 0.32 + 0.49 * r[key] / 100
            rect(0.32, y + 0.014 - 0.053 * t, x - 0.32, 0.031, c)
            txt(x + 0.01, y + 0.029 - 0.053 * t, fmt(r[key], 1), 13, c, True)
        txt(
            0.949,
            y,
            ("+" if r["puan_farki"] > 0 else "") + fmt(r["puan_farki"], 1),
            15,
            red,
            True,
            "right",
        )
    txt(0.32, 0.742, "2B simülasyon", 14, teal, True)
    txt(0.51, 0.742, "Üretici Cd üzerinden", 14, ink, True)
    txt(0.945, 0.742, "Fark (puan)", 14, red, True, "right")
    save(5, "05_Fark")
    page(
        "KARŞILAŞTIRMA    /    06",
        "BMW örneğinde puanın hesabı",
        "Puanlar yalnız bu dört model içinde geçerlidir. Listeye daha düşük Cd değerli bir model eklenirse puanlar değişir.",
    )
    a, b = rows[0]["cd2"], rows[1]["cd2"]
    for j, (head, eq, note) in enumerate(
        [
            (
                "İki fotoğraf",
                f"({fmt(a,4)} + {fmt(b,4)}) / 2 ≈ {fmt((a+b)/2,4)}",
                "Önce aynı modelin iki simülasyonunu birleştirdim.",
            ),
            (
                "2B puan",
                f"100 × {fmt(min(t['cd2'] for t in summary),4)} / {fmt((a+b)/2,4)} ≈ {fmt(summary[0]['sim_puan'],1)}",
                "Payda BMW’ye, paydaki en küçük 2B Cd ise Porsche’ye ait.",
            ),
            (
                "Referans puanı",
                "100 × 0,27 / 0,27 = 100",
                "BMW 320d ile Golf BlueMotion en düşük referans Cd değerini paylaşıyor.",
            ),
        ]
    ):
        y = 0.666 - 0.21 * j
        txt(0.05, y, head, 17, teal, True)
        txt(0.29, y, eq, 21, ink, True)
        txt(0.29, y - 0.073, note, 14, gray)
    save(5, "06_Hesap")
    p = summary[1]
    page(
        "KARŞILAŞTIRMA    /    07",
        "Yan silüet, 3B sıralamayı açıklamaya yetmedi",
        "Hesaplanan farkın ne kadarının maskeden, modelden veya donanımdan geldiğini bu deneyle ayırmak mümkün değil.",
    )
    pic([0.04, 0.235, 0.45, 0.43], inputs(keys[2])[0][:, :, ::-1])
    txt(0.525, 0.672, "Porsche 911 Turbo S", 20, ink, True)
    txt(
        0.525,
        0.57,
        "2B   " + fmt(p["sim_puan"], 1) + "      /      Referans   " + fmt(p["ref_puan"], 1),
        21,
        teal,
        True,
    )
    txt(
        0.525,
        0.43,
        "Yan görünüşte en düşük 2B Cd bu araca ait.\nÜreticinin minimum Cd değeri ise listedeki\ndiğer üç referanstan yüksek.",
        16,
    )
    txt(
        0.525,
        0.24,
        "Tünel, gövdenin yanından geçen havayı ve\naktif parçaların ayarını temsil etmiyor.",
        16,
        gray,
    )
    save(5, "07_Bulgular")
    page("YÖNTEM / 01", "Kullanılan görüntü işleme terimleri", "Ayrıntılı Türkçe açıklamalar ve formüller sunum rehberinde yer alır.")
    table(["Terim", "Türkçesi ve amacı"], [
        ["Grayscale / Otsu", "Gri tonlama / otomatik eşikleme"],
        ["Segmentation / mask", "Bölütleme / ikili araç maskesi"],
        ["Gaussian / Median", "Gauss yumuşatma / ortanca filtre"],
        ["Opening / Closing", "Morfolojik açma / kapama"],
        ["Canny / Sobel", "Kenar algılama / parlaklık değişimi"],
        ["YOLOv8n-seg", "Hazır nesne bölütleme modeli"]
    ], [.06, .47], 15)
    save(5, "07a_Terimler_Goruntu")
    page("YÖNTEM / 02", "Akış hesabında geçen terimler", "2B akış sonuçları gerçek 3B rüzgâr tüneli ölçümü olarak yorumlanamaz.")
    table(["Terim", "Türkçesi ve amacı"], [
        ["Lattice-Boltzmann / D2Q9", "Kafes Boltzmann / iki boyut, dokuz hız yönü"],
        ["Streaming / Collision", "Yayılım / çarpışma (dengeye yaklaşma)"],
        ["Bounce-back / Wake", "Geri yansıtma / araç arkasındaki iz"],
        ["Drag coefficient (Cd)", "Sürükleme katsayısı (boyutsuz direnç)"],
        ["Vorticity / Streamline", "Yerel dönme / akım çizgisi"],
        ["Reynolds / Mach", "Atalet-viskoz etki oranı / ses hızına oran"]
    ], [.06, .47], 15)
    save(5, "07b_Terimler_Akis")
    page(
        "KAYNAKLAR    /    01–04",
        "Üretici belgelerinde hangi sürüm yer alıyor?",
        "PDF’de kaynak satırlarına tıklayarak belgelere ulaşabilirsin. Fotoğraflardaki sürüm ve model yılı bağımsız olarak doğrulanmadı.",
    )
    for j, (org, title, detail, url) in enumerate(sources[:4]):
        y = 0.694 - 0.15 * j
        txt(0.05, y, f"[{j+1}]  " + org, 16, teal, True)
        txt(0.265, y, title, 13, ink, True)
        txt(0.265, y - 0.055, detail, 13, gray)
    save(5, "08_Kaynaklar")
    md = "# Kaynaklar\n\n"
    for j, (org, title, detail, url) in enumerate(sources):
        md += f"[{j+1}] {org}, [{title}]({url}). {detail}. Erişim 20.12.2026.\n\n"
    md += "Fotoğraflar proje sahibinin data klasöründen alınmıştır. İlk yayın adresleri ve donanım bilgileri arşivde yer almıyor. Kaynak 1–4 fotoğraflara değil Cd verilerine aittir.\n"
    (dirs[8] / "Kaynakca.md").write_text(md, encoding="utf8")


def slidepdf():
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import ImageReader
    from io import BytesIO

    seq = (
        [dirs[9] / "00_Kapak.png"]
        + sorted(dirs[5].glob("01*"))
        + sorted(dirs[0].glob("0[2-7]*"))
        + sorted(dirs[5].glob("0[2-8]*"))
    )
    c = Canvas(str(dirs[9] / "AeroFlow_Sunum.pdf"), pagesize=(1152, 648))
    c.setTitle("AeroFlow | Yan profilden sanal rüzgâr tüneline")
    c.setAuthor("Deniz Yücel Uzunay")
    for p in seq:
        b = BytesIO()
        Image.open(p).convert("RGB").save(b, "JPEG", quality=89, subsampling=0)
        b.seek(0)
        c.drawImage(ImageReader(b), 0, 0, 1152, 648)
        if p.name.startswith("08"):
            for j, s in enumerate(sources[:4]):
                y = (0.694 - 0.15 * j) * 648
                c.linkURL(s[3], (45, y - 53, 1110, y + 20), relative=0)
        c.showPage()
    c.save()


def build(rows, summary):
    for i, r in enumerate(rows):
        car(i, r, summary)
    overview(rows, summary)
    slidepdf()
