# Konu Kartı — DDIL · DDIL ve Sensör Bozulması Koşullarında Taktik Veri Kumaşı Destekli, Güvenilirlik Ağırlıklı Çok Modlu (EO/IR) Derin Sensör Füzyonu

*Kaynak: konu-katalogu.json (yz5), oluşturulma: 2026-11-23*

| Alan | Değer |
|---|---|
| Kategori | OZ — Bilgisayarlı Görü — Çok Modlu (EO/IR) Nesne Tespiti (katalog dışı, öğrenci önerisi) |
| Konu kodu / id | DDIL / ddil-eoir |
| İngilizce başlık | Data-Fabric-Assisted Reliability-Weighted EO/IR Deep Sensor Fusion under DDIL and Sensor Degradation |
| Zorluk | 3 · orkestra uyumu: Orta (veri+iki rakip+tespit eğitimi ağır) |
| Süre tahmini | 3–5 hafta |
| Yayın hedefi | SCI-E dergi (savunma/uzaktan algılama/sensör) — K6'da netleşir |

## Veri seti
- **Ad:** M3FD (ana; eğitim+eleme) · LLVIP ve FLIR-aligned (yalnız sıfır-atış OOD testi)
- **Detay:** M3FD: 4.200 hizalı RGB-IR çifti, 6 sınıf (People, Car, Bus, Motorcycle, Lamp, Truck), 1024×768; resmî tespit bölmesi yok; literatürde hem rastgele 8:2 (sızıntılı) hem sahne bölmeleri (DAMSDet, EME) var — ANA: DAMSDet sahne bölmesi (R1). LLVIP: 15.488 çift, yalnız person. FLIR-aligned: ~5.142 çift, person/car/bicycle. Bozulma (DDIL) protokolü sentetik enjeksiyon: kanal kararması, %30–50 paket kaybı, gürültü/bulanıklık/sis.
- **URL:** https://github.com/JinyuanLiu-CV/TarDAL

## Rakip (otoriter yöntem / baseline)
- **Ad:** (1) Dual-Stream YOLOv8 orta-füzyon (kanal birleştirme) · (2) CFT — Cross-Modality Fusion Transformer (Fang vd. 2021)
- **Kod / protokol:** CFT resmî kodu: github.com/DocF/multispectral-object-detection (YOLOv5 tabanlı); dual-stream YOLOv8 için resmî repo K1.5'te belirlenecek
- **Literatürdeki sonuç (replikasyon çıpası):** K1.5'te literatürden çekilecek (M3FD mAP50/mAP50:95; CFT'nin kendi makalesi FLIR/LLVIP/VEDAI raporlar)

## Hedef ve metrik
- **Hedef:** Temiz M3FD'de rakiple eşit (±tolerans) kalıp DDIL/bozulma senaryolarında mAP50 ve yanlış-pozitif oranında rakibi anlamlı geçmek; kazanımın LLVIP/FLIR sıfır-atış testinde korunması; çıkarım < 500 ms
- **Ana metrik:** mAP@50 (ana), mAP@50:95, FP oranı / FPPI, bozulma-ortalaması mAP (mCE benzeri), çıkarım gecikmesi (ms)

## Katalogdaki iyileştirme stratejisi (manipülasyon adayları — ön-kayıt için ham liste)
1. V1 — Aktif metaveri ile güvenilirlik kapılı füzyon: akış başına SNR+entropi → α_EO, α_IR ∈ [0,1], F = α_EO·F_EO + α_IR·F_IR
2. V2 — Çapraz kanal öznitelik onarımı: kayıp kanalın öznitelik haritasını sağlam kanaldan hafif evrişimli oto-kodlayıcıyla tahmin
3. V3 — Hibrit (V1+V2), gecikme < 500 ms
4. (Ön çalışma bulgularına göre ilave varyasyonlar — ör. modalite-dropout eğitimi, öğrenilmiş güvenilirlik başlığı)

## Donanım / sistem
- **GPU:** GPU zorunlu (tespit eğitimi; CFT ağır)
- **Sistem:** Python 3.10–3.11 · PyTorch · Ultralytics/YOLOv5 tabanı

## Kullanıcı notları / kısıtlar
- **Kaynak:** öğrenci proje önerisi `notlar/proje-onerisi.pdf` (Küçükay & Abbaszadi, OSTİM Teknik Üniv.).
- **Hesaplama hedefi (KULLANICI KARARI 2026-11-23):** D — Colab Pro, sabit donanım sınıfı **L4**; tüm tam koşumlar
  (rakip replikasyonu, varyantlar, test) L4'te. Yerel GTX 1650 4 GB yalnız duman testi. Köprü: Google Drive
  (`<DRIVE_KOK>` ↔ `<DRIVE_KOK>`); şef defteri yazar, kullanıcı "Tümünü çalıştır" der.
- **Bütçe (KULLANICI KARARI 2026-11-29: ARTIRILDI → 40 L4-saat;** gerekçe: danışman yayın hedefi koydu, K3 ≈21–25 L4-sa
  K4+K5'e yer bırakmıyordu. Eski: 2026-11-23 "Ekonomik" ≈ 25 L4-saat ≈ 120 CU.) K4 tur üst sınırı (≤4) değişmedi.
  - Rakip 1 — dual-stream YOLOv8 orta-füzyon: 3 seed {0,1,2}, tam eğitim (literatür protokolü).
  - Rakip 2 — CFT: 3 seed tam replikasyon + bozulma senaryolarında DEĞERLENDİRME (bozulma artırmalı yeniden eğitim YOK).
  - K4: **≤ 4 tur**, tur başına ≤ 3 kart; eleme = 1 seed, 50 epoch (validation); yalnız TUT adayları 3 seed / tam epoch.
  - Varyant tabanı: dual-stream YOLOv8 (ucuz). CFT varyantlanmaz.
  - **Durma kuralı:** ardışık 2 turda bozulma-ortalaması val mAP50'de ebeveyne göre < +1,0 puan → K5.
  - Seed: ≥3 ({0,1,2}); K5 kazanan + rakipler aynı seed kümesi.
  - Bütçe aşılırsa döngü kapanır; uzatma kullanıcı kararıdır.
- **Protokol ön-notları (şef):** test kümesi kilitli (seçim validation'da); OOD (LLVIP/FLIR) yalnız K5'te bir kez,
  sıfır-atış, ortak sınıflar üzerinden. Adil karşılaştırma: varyantların gördüğü bozulma artırması rakip YOLOv8'e de
  ayrı bir kol olarak verilir (deney-sozlesmesi ilke 4).
- **Kapsam dışı:** gerçek ağ/DDIL donanımı ve gerçek "veri kumaşı" yazılım altyapısı (bozulma sentetik enjeksiyondur;
  "veri kumaşı" = uç düğümde kalite metaverisi üreten ön-işleme katmanı olarak modellenir); gerçek uç cihaz ölçümü
  (gecikme L4 ve yerel GTX 1650'de raporlanır).
