from pathlib import Path

keys = [
    "bmw_3_serisi_beyaz",
    "bmw_3_serisi_mavi",
    "porsche_911_turbo_s",
    "vw_golf_7",
    "opel_mokka",
]
names = [
    "BMW 3 Serisi · Beyaz",
    "BMW 3 Serisi · Mavi",
    "Porsche 911 Turbo S",
    "Volkswagen Golf VII",
    "Opel Mokka B",
]
models = ["BMW 3 Serisi", "Porsche 911 Turbo S", "Volkswagen Golf VII", "Opel Mokka B"]
group = [0, 0, 1, 2, 3]
notes = [
    "F30 sedan · 320d örneği",
    "992 Coupé (spor otomobil) · en düşük sürükleme ayarı",
    "Hatchback (kısa arka kasa) · TDI / TGI BlueMotion örneği",
    "B serisi · üretici verisi",
]
refs = [0.27, 0.33, 0.27, 0.32]
sources = [
    (
        "BMW Group",
        "The new BMW 3 Series Sedan",
        "11/2011 · s. 62 · 320d 0,27 / EfficientDynamics Edition 0,26",
        "https://www.press.bmwgroup.com/netherlands/article/attachment/T0123422NL/180619#page=62",
    ),
    (
        "Porsche",
        "New 911 Turbo S: the ideal aerodynamic setup for every driving situation",
        "15.04.2020 · s. 2 · Kapaklar kapalı, spoylerler geri çekili, minimum 0,33",
        "https://download.newsroom.porsche.com/dam/jcr%3A89589f6f-2867-470f-a25d-a8113dc38607/PI20200415e_New%20911%20Turbo%20S%20the%20ideal%20aerodynamic%20setup%20for%20every%20driving%20situation.pdf#page=2",
    ),
    (
        "Volkswagen",
        "40 years of Golf",
        "Golf VII · PDF s. 31 · TDI ve TGI BlueMotion 0,27",
        "https://www.volkswagen-newsroom.com/en/40-years-of-golf-2666/download#page=31",
    ),
    (
        "Opel",
        "New Opel Mokka: Top Aero for Higher Efficiency and Lower Emissions",
        "13.01.2021 · İlk paragraf · Yeni Mokka 0,32",
        "https://www.media.stellantis.com/em-en/opel/press/new-opel-mokka-top-aero-for-higher-efficiency-and-lower-emissions",
    ),
    (
        "OpenCV",
        "Canny Edge Detector",
        "Kenar algılama",
        "https://docs.opencv.org/4.0.0-rc/da/d5c/tutorial_canny_detector.html",
    ),
    (
        "Journal of the Brazilian Society of Mechanical Sciences and Engineering",
        "A lattice Boltzmann study of 2D steady and unsteady flows around a confined cylinder",
        "2020 · §2.1 · D2Q9 yöntem temeli, araç doğrulaması değildir",
        "https://doi.org/10.1007/s40430-020-2176-y",
    ),
    (
        "NASA Glenn",
        "Effects of Shape on Drag",
        "Sürükleme katsayısı ve karşılaştırma koşulları",
        "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/effects-of-shape-on-drag/",
    ),
    (
        "Ultralytics",
        "YOLOv8",
        "Önceden eğitilmiş bölütleme modeli",
        "https://docs.ultralytics.com/models/yolov8/",
    ),

]
out = Path("outputs")
dirs = [out / (f"{i+1:02d}_" + k) for i, k in enumerate(keys)] + [
    out / k
    for k in [
        "06_Karsilastirmalar",
        "07_Animasyonlar",
        "08_Teknik_Raporlar",
        "09_Kaynakca",
        "10_Sunum",
        "11_Ham_Sayisal_Veriler",
    ]
]
for d in dirs:
    d.mkdir(exist_ok=True, parents=True)
