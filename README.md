# AeroFlow-CV · YZM209
Deniz Yücel Uzunay

## Çalıştırma

ZIP dosyasını yeni bir klasöre çıkar ve **BASLAT.bat** dosyasına çift tıkla. Chrome veya Edge üzerinde canlı tünel açılır. Beş hazır araçla internet ve Python kurulumu gerekmeksizin çalışır. Hızı değiştirebilir, duraklatabilir, sıfırlayabilir ve görüntüyü kaydedebilirsin. Hız haritası ile vortisite (akışın yerel dönmesi) arasında geçiş yapılabilir.

Tarayıcıdaki Lattice-Boltzmann (kafes Boltzmann) hesabı Python ile aynı D2Q9 (iki boyut, dokuz hız yönü) yöntemini kullanır. Canlı Cd (sürükleme katsayısı) geçici değerdir. Puan karşılaştırması, 6.500 adımlık sabit koşulların sonucu olarak saklanır.

## Çıktılar

- [Sunum PDF](outputs/10_Sunum/AeroFlow_Sunum.pdf)
- [Puan karşılaştırması](outputs/06_Karsilastirmalar/04_Puanlar.png)
- [Konu anlatımı ve 40 soru](outputs/08_Teknik_Raporlar/AeroFlow_Savunma.pdf)
- [Animasyonlar](outputs/07_Animasyonlar)
- [Kaynakça](outputs/09_Kaynakca/Kaynakca.md)
- [Terimler sözlüğü](docs/TERIMLER.md)

01–05 klasörlerinde her fotoğrafın inceleme sayfaları, 11_Ham_Sayisal_Veriler klasöründe CSV, JSON ve NPZ (NumPy sıkıştırılmış veri arşivi) bulunur.

## Yeni fotoğraf analizi

64 bit Python 3.12 veya 3.11 ile proje kökünde paketleri kur ve yan profil fotoğrafını işle.

    python -m pip install -r requirements-full.txt
    python src/main.py "C:/fotograflar/arac.jpg"

Hazır fotoğrafların dışındaki girdiler için daha önce kullanılan YOLOv8n-seg ağırlığı ilk çalıştırmada Ultralytics üzerinden indirilebilir. Kayıtlı maskelerle sunum için model dosyası veya internet gerekmez.

Canlı tarayıcı tünelindeki beş fotoğraf ve üretici karşılaştırmaları sabit veri setine özeldir.

## Sonuçları yeniden üretmek

Özgün veri ve ayarlar için sıra aşağıda. Var olan çıktılar aynı isimlerle yeniden yazılır. Hazır maskeler kullanılacaksa ilk satırı atla. İlk satır ve son satırdaki --cnn seçeneği tam kurulum gerektirir. Denetimi temel kurulumda --cnn olmadan da çalıştırabilirsin.

    python src/prepare.py
    python src/simulate.py
    python src/compare.py
    python src/video.py
    python src/guide.py
    python src/test_project.py --cnn
    python src/build_live.py

prepare.py ve segmentasyon kodu YOLO ağırlığını yerel dosyadan okur. simulate.py gerçek araç Cd bilgisine başvurmaz. compare.py katsayıları önce fotoğraf, sonra model bazında toplar. Kaynaklar src/refs.py içindedir. Sunum ve yazılı örnekler bu koşulara göre hazırlandı. Ayarlar veya görüntüler değişirse sabit açıklamaları da gözden geçir.

Fotoğrafların asıl yayın adresleri arşivde yok. Üretici belgeleri sürüm örneklerini destekler.
