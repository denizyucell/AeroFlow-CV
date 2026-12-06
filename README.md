# AeroFlow-CV

**Sayısal Görüntü İşleme Tabanlı Sanal Rüzgar Tüneli ve Araç Aerodinamik Analiz Sistemi**  
YZM209 – 2026-2027 Güz · Deniz Yücel Uzunay (251478081)

Araç yan profil fotoğraflarından veya kağıt çizimlerinden ikili engel maskesi çıkarıp 2B Lattice-Boltzmann (D2Q9) sanal rüzgar tünelinde aerodinamik analiz yapan Python/OpenCV projesi.

## Proje Planı
- **H1 (Tamamlandı):** Ön işleme, hibrit bölütleme ve morfolojik iyileştirme ile tek parça araç engel maskesi çıkarımı.
- **H2 (Planlandı):** Morfolojik sınır çıkarımı, Canny ve Sobel gradyanlarıyla kaput/ön cam eğim açılarının hesabı.
- **H3 (Planlandı):** Saf NumPy ile 2B D2Q9 Lattice-Boltzmann akış simülasyonu.
- **H4 (Planlandı):** Renk haritası (Colormap) görselleştirme, aerodinamik verimlilik skoru ve MediaPipe el kontrolü.

## Hafta 1 – Maskeleme Hattı
1. En-boy oranını koruyarak yeniden boyutlandırma ve gri tonlama
2. Doğrusal kontrast germe, Gamma düzeltmesi ve Gauss gürültü giderme
3. Kağıt çizimlerinde adaptif Gauss eşikleme; gerçek fotoğraflarda karmaşık arka planları (ağaç, bina, perde vb.) ayırmak için önceden eğitilmiş hafif CNN segmentasyon desteği (araç tespit edilemezse otomatik Otsu eşikleme)
4. Medyan filtre, eliptik yapısal elemanla morfolojik açma-kapama, en büyük bağlı bileşen seçimi ve delik doldurma (`binary_fill_holes`)

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
python src/run_week1.py
```

Çıktılar `outputs/hafta1/` klasörüne kaydedilir. Kağıt çizimi test etmek için dosya adına `cizim` eklenmesi yeterlidir.

## Klasör Yapısı
```text
AeroFlow-CV/
├── data/            # Araç profil fotoğrafları
├── src/             # Kaynak kod (config.py, segmentation.py, run_week1.py)
├── outputs/hafta1/  # Ara adım ve maske çıktıları
├── requirements.txt
└── README.md
```
