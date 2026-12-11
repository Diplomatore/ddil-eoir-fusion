# Orkestrasyon Durumu — DDIL · EO/IR Güvenilirlik Ağırlıklı Füzyon (M3FD → LLVIP/FLIR OOD)

Şef: Opus 5.5 · Başlangıç: 2026-11-23 · Workspace: `deney_workspace/DDIL-eoir-guvenilirlik-fuzyon`
Kaynak öneri: `notlar/proje-onerisi.pdf` (Küçükay & Abbaszadi, ders projesi önerisi; orijinal klasör
`deney_workspace/DDIL_ve_Sensor_Bozulması_.../` DOKUNULMADI)

## Fazlar
- [x] K0 Konu seçimi — katalog dışı (öğrenci önerisi); geçici katalogla `konu_sec.py init DDIL --slug eoir-guvenilirlik-fuzyon`
- [x] K1 Ortam + Bütçe — KULLANICI: hedef D Colab Pro L4 (yerel yalnız duman); bütçe Ekonomik ≈25 L4-sa, K4 ≤4 tur (konu.md)
- [x] K1.5 Literatür çıpası — notlar/literatur-cipa.md (41 künye doğrulandı); CFT çıpası 68.2 mAP50 sahne bölmesi
- [x] K2 Veri — M3FD (6,1 GB, sha256 sabit, VOC XML→YOLO+COCO); sahne 2.948/420/831 (diskte doğrulandı); pHash yakın-kopya test: sahne %3,25 vs rastgele %41,7; LLVIP/FLIR lisans bekliyor
- [ ] K3 Rakip + replikasyon ← ŞU AN BURADA (rakip-kurucu arka planda)
- [ ] K3.5 Hata analizi
- [ ] K4 Manipülasyon döngüsü
- [ ] K5 Başarım kararı
- [ ] K6 Devir

## Kararlar (gerekçeli — otonom sınırlar: teknikte Önerilen)
- K0 şef teknik kararı: workspace ASCII adla açıldı (`DDIL-eoir-guvenilirlik-fuzyon`). Gerekçe: kullanıcının
  açtığı klasör adı ~130 karakter + Türkçe karakter içeriyor; Windows'ta `cv2.imread` ASCII-dışı yolu okuyamaz
  (CFT/YOLOv5 veri yükleyicisi doğrudan kullanır) ve MAX_PATH (260) derin `runs/` yollarında aşılır.
  Öneri PDF'i `notlar/proje-onerisi.pdf`'e kopyalandı.
- K1 yazım araçları (`yazim_araclari.py denetle` rc=60): LaTeX derleyici + PyMuPDF EKSİK, Antigravity kurulu →
  K6 devrine (makale-uret Faz 0) bırakıldı; deney fazlarını bloklamaz.
- Protokol ön-notu (şef, deney-sozlesmesi ilke 4 — adil karşılaştırma): bozulma/DDIL senaryolarında rakipler
  hem "temiz eğitim" hem "aynı bozulma artırmasıyla eğitim" kollarıyla raporlanacak; aksi hâlde kazanç
  modülden değil eğitim verisinden gelir (saman adam). Modalite-dropout eğitimi güçlü rakip-kolu olarak K4'e girer.

- **KULLANICI YETKİSİ (2026-11-23):** öneri belgesi büyük ölçüde sezgiseldir, bağlayıcı değildir. K1.5/K2/K3.5 raporları
  başarılı bir çalışma için farklı bir istikamet gösterirse şef rotayı (rakip, veri, varyant aileleri, OOD kurgusu,
  tez) yeniden kurabilir. Koşul: değişiklik gerekçesiyle burada "Rota kararları" altında yazılır; K4 ilk kart onayı,
  K5 çıkış seçimi, lisans kabulü ve bütçe artışı yine kullanıcıya sorulur.

## Rota kararları (şef; kullanıcı yetkisi 2026-11-23 — gerekçeli)
- **R1 Bölme (K1.5'ten):** ANA = DAMSDet sahne bölmesi (3.368 train / 831 test, yayımlı liste, Apache-2.0);
  VAL = train'den ardışık blok ~%10 (seed 0). Rastgele 8:2 REDDEDİLDİ: aynı YOLOv5'i ~20 mAP50 puan şişiriyor
  (EME Tablo III: 81.9 vs 60.2), listesi yayımlanmamış. Literatürdeki 85–92 mAP50 değerleri bu nedenle kıyas dışı;
  makalede açıkça yazılır. Yedek: EME zxSplit.
- **R2 Rakip seti:** (a) CFT (DocF@fb591c9) — replikasyon kapısı sahne bölmesinde `--lit 68.2 --tolerans 2.0`
  (mAP50), `--lit 42.5 --tolerans 2.5` (mAP50:95), kaynak DAMSDet T1; (b) dual-stream YOLOv8 orta-füzyon
  (YOLOv11-RGBT@9cc2e208, AGPL-3.0) — sahne bölmesinde literatür değeri YOK → uygulama doğrulaması rastgele-8:2
  üzerinde YOLOv8n tek kalibrasyon koşumu (`--lit 79.7 --lit-ust 81.16 --tol 1.6`, Ning 2025 T3/6), ana kapı
  SARI-gerekçeli; (c) **tek-modalite RGB-only ve IR-only YOLOv8 tabanları ZORUNLU** — M3FD sahne bölmesinde
  füzyon kazancı ≤0 olabilir (CFT 68.2 < YOLOv7 RGB 69.0); beklenti tavan kuralı 1 bunlara bağlı.
- **R3 Model ölçeği:** varyant tabanı dual-stream **YOLOv8n** (kalibrasyon çıpası n'de; bütçe 25 L4-sa'e sığması
  için). CFT 3 seed ≈ 13 L4-sa bütçenin yarısı — K3 ön-uçuşunda gerçek epoch süresi ölçülür, aşarsa kullanıcıya.
- **R4 Konumlandırma (yenilik riski):** TriNetra (arXiv 2611.09725) M3FD'de entropi tabanlı termal güvenilirlik
  kapısıyla +5.1 mAP50 bildiriyor → V1 tek başına yeni değil. Katkı ekseni: simetrik (iki modalite) güvenilirlik,
  DDIL'e özgü kanal kararması + paket kaybı senaryoları, **modalite-dropout eğitimli güçlü taban** karşısında
  ölçüm, V2 onarım (literatürde sayısal sonuç yok → keşifsel), çok seed + sızıntısız bölme + sıfır-atış OOD.
  Tavan kuralları literatur-cipa.md §6 (beklenti.json'a aynen).
- Lisans notu: M3FD için açık lisans beyanı yok (README atıf istiyor); CFT ve YOLOv11-RGBT AGPL-3.0 (araştırma
  kullanımı sorun değil; kod dağıtılırsa AGPL yükümlülüğü) — kullanıcıya bildirildi, kabul gerektiren form yok.

- **R5 Test raporlaması (K2 ölçümünden):** DAMSDet testinin 375/831 karesi train ile ortak 10 video segmentinde →
  makalede "sahne bölmesi" denir, "segment-ayrık" denmez. K5'te ana test sayısına EK olarak segment-ayrık alt küme
  (456 kare) ayrıca raporlanır (ek eğitim yok). Bozuk çift 01300 dışlandı (RGB/IR başka karelerin kopyası).
- **R6 Val:** mevcut 10 segmentlik val (420 kare; Bus/Motorcycle/Truck ≈ 37–38 nesne) DEĞİŞTİRİLMEZ — rakip kurulumu
  buna göre başladı; seçim metriği tüm-sınıf mAP50 (+ bozulma ortalaması), nadir-sınıf AP'leri yalnız tanı amaçlı.

- **R7 Veri akışı (kullanıcı önerisi 2026-11-23):** Colab verisi PC'den yüklenmez; Drive içinde kalıcı kopya
  (`MyDrive/yz/DDIL-eoir-guvenilirlik-fuzyon/data/raw/`) → her oturumda /content'e. LLVIP yerel gdown denemesi
  Drive kotasına takıldı (rc=1, "Too many users") → kullanıcı tarayıcıda "Kopyasını oluştur" ile kendi Drive'ına alır.
  Yerel M3FD kopyası yalnız duman/denetim için.

- **R8 Dış rakip (2026-12-07, şef; notlar/dis-rakip-taramasi-2026-12-07.md):** K5'e **DAMSDet** (ECCV'24) eklenir — yayımlı m3fd_best_model (sahne bölmesi train'inde eğitilmiş,
  Apache-2.0), EĞİTİMSİZ, yalnız TEST'te bir kez, tüm bozulma koşulları; temiz kontrol aralığı 80.2±2.0. Ağırlık bizim val'i gördüğü için val'de KULLANILMAZ; checkpoint'i
  DAMSDet kendi val'inde (= bizim test) seçtiği için iyimser olabilir → makalede beyan. Önce yerel Paddle çıkarım denemesi (50 kare), olmazsa Colab (~0,5–1 L4-sa).
  Rastgele 8:2 ağırlıkları (IRDFusion, MS2Fusion, DEYOLO, YOLOv11-RGBT M3FD) YASAK (~%80 test sızıntısı). İkinci dış rakip eğitilmez; Scarf-DETR T1 literatür değeri olarak.
  **Yenilik daraltması:** Scarf-DETR (arXiv 2025-11) ve Admoab-DETR (arXiv 2026-11) M3FD'de eksik modaliteyi çalışmış → katkı vurgusu: paket (dilim) kaybı, fotometrik bozulma,
  güvenilirlik kapısı, çoklu seed + blok istatistiği, sıfır-atış OOD. literatur-cipa §7 boşluk ifadesi daraltılmalı (K6 öncesi).

## Ortam notları
- Sistem Python 3.13 BOZUK; orkestra betikleri uv Python 3.11 (`<PYTHON311>`) + `PYTHONIOENCODING=utf-8`.
- Yerel ölçüm: `env/ortam-yerel.md` (GTX 1650 4 GB, sürücü 555.97, torch 2.5.1+cu121 [1.8 venv'inde], RAM 15,9 GB, disk boş 118 GB).
- Deney venv'i (yerel duman): `env/.venv` HAZIR, cuda True (torch 2.5.1+cu121, ultralytics 8.3.40) — env/KURULUM.md

## Açık kapı kararları
- **(ÇÖZÜLDÜ 2026-12-07 — KULLANICI KARARI)** Genellik testi EKLENDİ: modalite-dropout CFT'ye ince ayarla (3 CFT modeli × 20 ep, Kol A dropout / Kol B kontrol; ≈6 L4-sa) → kart H04 (hipotez-tasarimcisi yazıyor, CFT sonuçları görülmeden). **BÜTÇE 45 → ~50 L4-sa**, H03 korunur. L4 sırası (tek L4): k3-cft-v2 → k4-h02 → H04 → H03 → K5.
- **(ÇÖZÜLDÜ 2026-12-07 — KULLANICI KARARI)** k3-cft aşama 2 bütçe kapısında durdu (epoch 157.1/156.3 s > 156; ön-uçuş 6 ep val 21.0/20.8, öğreniyor).
  Kullanıcı: "hakeme bulgu vermeyecek seçenek, bütçe gerekirse artar, yeter ki sonuç hatalı olmasın" → şef: **3 seed × 100 ep** (YOLO kollarıyla eşit epoch, repo varsayılanı; 50 ep
  rakibi eksik eğitme itirazı doğururdu). **BÜTÇE 40 → 45 L4-sa** (harcanan ≈17 + CFT 13,6 + K4 9,3 + K5/5-seed payı 2–4). Kuyruk k3-cft-v2 (3 satır, kurallar k3-cft aşama 3 aynen) YAZILDI.
  Paket: H01 uygulaması (deney-yurutucu) bitince defter_uret'te k3_cft AD → k3-cft-v2, paket yeniden üretilir.
- **(ÇÖZÜLDÜ 2026-12-07 — KULLANICI KARARLARI)** K4 ilk kart **H01 modalite-dropout ONAYLANDI** (sonraki kartlar bütçe içinde otomatik: H02 uzamsal kapı, H03 küresel kapı; hipotezler/ONCELIK.md).
  Ölçekleme kuralı: ayrı 50-ep eleme YOK → s0'ın 100 ep tam koşumu ön-uçuş kapısı; geçemezse s1/s2 koşmaz (konu.md'deki "1 seed 50 ep" kuralının yerine).
  Uygulama deney-yurutucu'da (varyant, yerel duman, kuyruk k4-h01 + beklenti, defter k4_h01.ipynb, paket).
- **(ÇÖZÜLDÜ 2026-12-07 — KULLANICI KARARLARI, teşhis sonuclar/teshis-sahne-val-2026-12-07.md)**
  1. **Val protokolü = (a)+(d)(+c ikincil):** sahne val DEĞİŞMEZ; k3-yolo-v3 aşama 2 İHLAL'i "kaynak-dağılım uyumsuz" gerekçesiyle KAPANDI (9 koşum geçerli taban).
     K4 ön-kayıtlı karar korkulukları: birincil karar metriği bozulma ortalaması (mPC/DDIL; R6); TUT için (i) seed-eşli p<0.05 ya da tutarlı yön + pratik marj,
     (ii) blok tutarlılığı ≥7/10 blokta aynı yön YA DA blok-bootstrap %95 GA 0'ı dışlar, (iii) Lamp/nadir sınıflar yalnız tanı; (c) yaygın-sınıf mAP ikincil rapor.
     Val'de literatür karşılaştırması yok; mutlak karşılaştırma K5'te testte bir kez. Val farkı ≳5 puan altında "val'e özgü olabilir" diye yazılır.
  2. **k3-cft beklentisi düzeltildi (koşumdan önce):** aşama 3 test-türevli [66.2,70.2] + mAP50-95 [40,45] kaldırıldı → [5, 80.2] patoloji+tavan; CFT replikasyonu (68.2±2) K5'te testte.
  3. **Taban ön-eğitimsiz YOLOv8n KALIR** (Wan T11 protokolü, kalibrasyonla doğrulandı); CFT COCO ön-eğitimli güçlü rakip; makalede açık beyan; K4 kazançları göreli + geç-füzyon/modalite-dropout güçlü kollarına karşı raporlanır.
- **(ÇÖZÜLDÜ 2026-12-06 — KULLANICI KARARI)** Sahne tam koşumlarında `close_mosaic=0` ("bilimsel olarak uygunsa 0"). Gerekçe: replike edilen literatür değerini
  üreten ayar (Wan checkpoint train_args), kalibrasyonla aynı protokol; tüm kollar (RGB/IR/dual) ve K4 varyantları aynı ayarı kullanır → karşılaştırma adil.
  Ultralytics varsayılanı (10) ile farkı makalede protokol satırı olarak beyan edilir. Kuyruk **k3-yolo-v3** (12 satır: 3 duman + 9 sahne tam, cache=False, close_mosaic=0)
  ve beklenti.json YAZILDI, BAŞLATILMADI — yalnız kalibrasyon v2 replikasyon kapısı YEŞİL (ya da onaylı SARI) olursa pakete girer.
- **(ÇÖZÜLDÜ 2026-11-29 — KULLANICI KARARI)** Bütçe 25 → **40 L4-saat** (danışman yayın istedi). K3 ≈21–25, K4+K5 ≈15–19 L4-sa.
  M3FD zip'i şef yerelden Drive for desktop ile `<DRIVE_KOK>\DDIL-eoir-guvenilirlik-fuzyon\data\raw\` altına kopyaladı
  (kullanıcı isteği; R7'deki "PC'den yüklenmez" ilkesinin istisnası, defter sha256 doğrular).
- **(ÇÖZÜLDÜ 2026-11-26 — KULLANICI KARARI: seçenek (a))** Sahne bölmesi tam YOLO koşumlarında epoch 300→100 (protokol farkı makalede beyan edilir); kalibrasyon koşumu (lit8020) 300 ep KALIR; RGB-only/IR-only tabanları 3 seed korunur; CFT protokolü değişmez; L4 epoch süresi ön-uçuşta ölçülünce bütçe kesinleşir.
- (eski) **BÜTÇE:** rakip-kurucu literatür protokolüyle K3'ü ≈32–34 L4-sa hesapladı
  (k3-yolo 17 koşum ≈19–21 sa [YOLO 300 ep], k3-cft 6 koşum ≈13 sa) → 25 L4-sa bütçeyi tek başına aşıyor, K4'e pay yok.
  Seçenekler: (a) YOLO epoch 300→100 (sapma beyan edilir; kalibrasyon kapısı bunu sınar), (b) bütçe artışı,
  (c) tek-modalite tabanları 1 seed. Şef önerisi: (a) + tek-modalite 3 seed korunur; ön-uçuşta L4 epoch süresi ölçülünce kesinleşir.
- (çözüldü) KULLANICI KARARI 2026-11-23: LLVIP + FLIR-aligned lisans koşulları KABUL (akademik, yalnız test bölmesi, OOD). İndirme: `veri_hazirla.py --adim ood --lisans-kabul llvip,flir`; YOLO/COCO dönüşümü açık iş (K5 öncesi).

## Açık koşumlar
| kuyruk | başlatma | Kanal 1 task id | Kanal 2 task id | koşum sayısı | beklenen süre | ne bekleniyor |
|---|---|---|---|---|---|---|

## Durum (2026-12-07 15:00): H04 UYGULANDI (duman A/B rc=0, birim 8/8, kuru 20/20; paket **5ce9a3f0599a**, k4_h04.ipynb Drive'da). Varyant adları kart üst tablosuyla: cft_ft20_md (A) / cft_ft20 (B) — şef kabul etti.
- s0 kapısı A−B eşli: aşama-3 satırları eğitimden önce on_kapi.py ile sınar (ihlalde rc=3, 0 L4). Dropout oranı kuralı eklendi (cudnn belirsizliği yüzünden 'kollar farklı' yetmez).
- ŞEF ADIMI (CFT bitince, H04 öncesi): kuyruk/uret_k4_h04_beklenti.py → paket_hazirla.py (yeni sürüm). Drive'da ≈6,6 GB boş yer gerekli (last+best.pt kopyaları).
- Sıra: k3-cft-v2 → k4-h02 (paket 38271381e205'ten itibaren mevcut) → k4-h04 → H03.
## Durum (2026-12-07 13:00): H04 kartı YAZILDI (hipotezler/H04.md; CFT sonuçları görülmeden) → uygulama deney-yurutucu'da (k4-h04, beklenti CFT bitince uret_k4_h04_beklenti.py ile ŞEF üretir, H04 başlamadan).
- H04 özü: CFT best.pt × 20 ep ince ayar, Kol A dropout p_d .30 / Kol B kontrol; karar A−B seed-eşli; son-epoch ağırlık birincil. s0 kapısı A−B karartma ≥ +2, temiz ≥ −2; geçerlilik temiz(B_s0) ≥ CFT s0 − 3. Bütçe plan 6,6 / tavan 7,0.
- 50 L4-sa planı: 19,9 + CFT 13,6 + H02 3,2 + H04 7,0 + H03 3,1 = 46,8; K5 yedeği 3,2. Not: ileride dilim-modu dropout adayı açılırsa adı H05.
## Sıradaki adım (2026-12-07 12:10): TEK L4 (iki L4 aynı anda yok) → öneri: CFT k3-cft-v2 bitsin (~01:30), sonra k4_h02.ipynb (kuyruk **k4-h02**, ≈3,1 L4-sa) — paket **38271381e205**; CFT k3-cft-v2 ilk sekmede sürüyor
- H02 uygulandı: varyantlar/h02_uzamsal_kapi/, duman rc=0 (20261207-111226_yolov8_dual_kapi_duman_yerel_s0; 111219 rc=97 araç hatası, geçersiz), birim test 7/7
  (w≡1'de H01 ile bit-aynı çıktı+gradyan; dropout H01 ile bayt-aynı; sentetik yön testi). Param +129.174 (+%2,96). Kuru doğrulama 18/18 (Δ̄ kuralları özel kapıda).
- Not: H02 best.pt yüklemek için varyantlar.h02_uzamsal_kapi.moduller içe aktarılmalı (degerlendir.py sarmalayıcısı).
## Durum (2026-12-07 11:30): K4 tur 1 KARAR **H01 TUT** (sonuclar/tahlil-tur1.md) → tur 2 H02 uygulaması deney-yurutucu'da (k4-h02, ebeveyn H01). CFT k3-cft-v2 Colab'da (kullanıcı başlattı).
- H01: DDIL +9.02 (p=0.0026, 3/3), blok 9/10, blok-bootstrap GA [+6.36, +15.17]; yan bedel yok. **GF-ALTI** (δ DDIL −3.46, blok 2/10) → H01 katkı değil, güçlü taban kolu. ρ DDIL 0.73 / karartma 0.87 / paket 0.53.
- Aşama 3 İHLAL (s1 temiz +3.85 kendi tabanına göre) teşhis edildi: değerlendirme/sızıntı/kanal dışlandı (train420'de H01 −3.14); kök neden Truck varyansı (37 nesne). Kart tanımı Δ̄ +2.37 ≤ 3 → kapandı. Temiz kazanç makalede İDDİA EDİLMEZ ("korundu").
- Usul notları: geç-füzyon satırı bu tahlilde donduruldu (sonuclar/gec_fuzyon_tabani.json; M1 sapması, girdiler K3, ayarsız). leaderboard.py scipy'siz p yanlış (df=2: 0.082 vs 0.0026) → p'ler env/.venv ile üretilir; orkestra betiği düzeltilmeli.
- Rota: H02 öncelikli (GF açığının ~2/3'ü dilim kaybında); H03 = uzamsal/küresel ayrışma kolu. Rota kuralı H02 sonrası uygulanır.
## Durum (2026-12-07 10:50): K4 tur 1 — k4-h01 4/4 BİTTİ (10454 s ≈ 2,9 L4-sa); tahlil deney-tahlilci'de (blok + geç-füzyon). Kullanıcı şimdi k3_cft (k3-cft-v2) başlatıyor.
- Seed-eşli (n=3) H01 − taban: DDIL **+9.02** (p=0.0027), karartma ort +12.40, IR karartma +13.27 (9.11→22.38), RGB karartma +11.52, p50 +7.15, mPC +5.84, foto +2.66, temiz +2.37 (p=0.094).
- Aşama 2 (s0 kapısı) GEÇTİ. Aşama 3 İHLAL: tek kural, s1 temiz 36.27 > 35.67 (kart tavanı (e) seed-ortalaması farkı olarak tanımlı, Δ̄ temiz +2.37 ≤ 3 → özel kapı OK) → uygulama farkı mı, bayrak mı: tahlilci değerlendiriyor.
- Harcanan ≈17 + 2,9 ≈ **19,9 / 45 L4-sa**.
## Sıradaki adım (2026-12-07 07:30): kullanıcı İKİ sekmede çalıştıracak — k3_cft.ipynb (kuyruk **k3-cft-v2**, 3×100 ep ≈13,6 L4-sa) + k4_h01.ipynb (kuyruk **k4-h01**, ≈3 L4-sa) — paket **f63165d6ce5f**
- H01 uygulandı (deney-yurutucu): varyantlar/h01_modalite_dropout/, yerel duman rc=0 (20261207-065937_yolov8_dual_md_duman_yerel_s0), birim testler 4/4 (oran .151/.150/0; kanal sırası; validator'da dropout yok).
  rakip_kos.py yeni kol yolov8_dual_md; mevcut kollar bayt-aynı. Yeni alanlar (val_map50_karartma_ort/paket_ort/gorulmemis_ort) yalnız yeni kolda → taban için tahlilci elle hesaplar.
  k4-h01 beklenti: aşama 2 s0 kapısı sabit sınırlar (karartma ort ≥16.47, temiz ∈[31.26,36.26], tavanlar a–e), aşama 3 tavan+mekanik. Kuru doğrulama 11/11.
- Harcanan ≈17 / 45 L4-sa.
## Durum (2026-12-07): K4a başladı — hipotez-tasarimcisi kartları yazıyor (arka plan; CFT'yi beklemeden, taban YOLOv8n dual). Kullanıcı k3_cft'yi (paket e479a964e2d5) çalıştıracak.
- İlk kart kullanıcı onayı ister; onaylanırsa CFT ile paralel ikinci Colab oturumunda koşabilir.
## Durum (2026-12-07 00:00): teşhis + K3.5 TAMAM (deney-tahlilci) → kullanıcı kararları bekleniyor (val protokolü, CFT beklentisi, taban ön-eğitimi)
- sonuclar/teshis-sahne-val-2026-12-07.md: İHLAL kod/veri hatası DEĞİL (~%90). Aynı dual s0: train420 (görülmüş sahne) 77.87 vs val 33.26; kalib v2 ağırlığı val'de 83.0
  (görülmemiş 87 karede 79.9) → val/etiket/değerlendirici doğru. Beklenti kaynağı (test, segment-ortak) val'e (0/10 ortak segment) uymuyor. Lamp: 85 nesne 3 blokta, 2,4× küçük.
- sonuclar/hata-analizi.md: boşluklar — (1) modalite kaybı: IR karartma dual 9.1 vs RGB-only 25.9; eğitimsiz geç-füzyon 25.4 (K4'te zorunlu kol);
  (2) kısmi paket kaybı p50 dual 13.4 < IR-only 18.1 (~16 puan boşluk, DDIL'e en özgü); (3) asimetrik fotometrik (sis −2.8, IR kontrast −3.9). Temizde kâhin payı yok (32.4 vs 32.3).
- Önerilen: val olduğu gibi + ön-kayıtlı korkuluklar (birincil = bozulma ortalaması, seed-eşli + ≥7/10 blok ya da blok-bootstrap GA), 0 L4. MDE mPC 1.2.
- ACİL: k3-cft.beklenti.json aşama 3 [66.2, 70.2] test değeri → val'e uygulanıyor; başlatmadan önce düzeltilmeli (kullanıcı kararı).
## Durum (2026-12-06 23:40): k3-yolo-v3 12/12 BİTTİ (24549 s ≈ 6,8 L4-sa) → aşama 2 beklenti İHLAL (alt sınırlar) — teşhis + K3.5 deney-tahlilci'de (arka plan)
- Sahne val mAP50 (n=3): dual 32.67±0.52, IR 31.83±0.89, RGB 25.88±1.75 (sonuclar/leaderboard.md). Dual−IR +0.83 p=0.41; dual−RGB +6.8 p=0.10.
- Özel kapı GEÇTİ (mekanik: RGB-only IR karartmada tutma=1, IR-only RGB karartmada tutma=1; IR karartmada dual 9.1 ≪ RGB-only 25.9 → güvenilirlik boşluğu büyük).
- Harcanan L4 ≈ 7,9 + 6,8 = **≈14,7 / 40** (+ duman/kurulum payı ≈16). k3-cft hâlâ başlatılmadı.
- Bekleyen: sonuclar/teshis-sahne-val-2026-12-07.md + sonuclar/hata-analizi.md → kullanıcıya val/beklenti protokol kararı.
## Durum (2026-12-06 19:10): k3-yolo-v3 KOŞUYOR (kalp atışı taze), aşama 1 GEÇTİ, aşama 2: 3/9 bitti, 4. koşum (rgb s1) ep 59/100. k3-cft BAŞLATILMAMIŞ (BILDIRIM'de olay yok).
- ERKEN UYARI (kapı aşama sonunda koşar): sahne val mAP50 RGB 23.9 / IR 30.9 / dual 33.3 → ön-kayıtlı alt sınırların (40/35/45) ALTINDA → aşama 2 sonunda İHLAL bekleniyor.
  Sınıf kırılımı (dual): People 62.4, Car 76.7, Bus 18.9, Motorcycle 17.3, Lamp 2.3, Truck 22.1 — düşüş nadir sınıflardan (val'de Bus 38 / Moto 38 / Truck 37 / Lamp 85 nesne,
  10 segment; data_manifest §açık konu 1 önceden uyarmıştı). Kalibrasyonda aynı kod 82.5 → kod hatası olasılığı düşük; sahne-ayrık genelleme + küçük val. Kuyruk DURDURULMADI
  (9 koşumun hepsi her durumda gerekli). Kuyruk bitince: deney-tahlilci ile teşhis (Lamp çöküşü, val bileşimi) → beklenti kaynakla mı düzeltilecek, val seçimi mi değişecek (protokol = kullanıcı kararı).
## Sıradaki adım (2026-12-06 15:45): kullanıcı Colab'da k3_baseline (kuyruk **k3-yolo-v3**, ≈8–9 L4-sa) + ikinci sekmede k3_cft (≈11–14,5 L4-sa) — paket 6b5fb31fbc48
- k3-teshis-v1 4/4 BİTTİ (zip Drive'dan alındı, runs/ altına işlendi). Kalibrasyon v2 val_map50 **82.50** / 55.15 → replikasyon_kapisi.py **YEŞİL** rc=0 (sonuclar/replikasyon.md).
  Not: 82.50 kabul aralığının üst ucuna yakın (82.76); Wan 81.16'dan +1.3 — rastgele bölmede yakın-kopya oranları benzer (%41,7 vs %43,1), tavan ihlali yok. n=1 (kalibrasyon tek koşum, sözleşmede öyle).
- Harcanan L4: ≈4,1 + 3,8 (teşhis) ≈ **7,9 / 40**. Plan: v3 ≈8,5 + CFT ≈13 → K3 ≈29–30; K4+K5'e ≈10.
- Bekleyen: k3-yolo-v3 + k3-cft sonuç zip'leri → leaderboard + sahne iç tutarlılık + CFT replikasyon kapısı (DAMSDet 68.2 ±2.0) → K3.5 hata analizi.
## Durum (2026-12-06 13:42): k3-teshis-v1 Colab'da KOŞUYOR (kullanıcı bağlantısı düştü ama çalışma zamanı canlı; Drive kalp atışı taze)
- Aşama 1 duman GEÇTİ (rc=0). Aşama 2 A/B GEÇTİ: cache=ram 47.54 vs cache=False **62.93** (+15.4 ≥ ön-kayıtlı +3) → H-e1 nedensel olarak DOĞRULANDI.
- Aşama 3 kalibrasyon v2 (20261206-092116_yolov8_dual_kalib_v2_s0): ep 130/300'de iç val mAP50 79.13 (~37 s/epoch) → bitiş ≈15:25 yerel + değerlendirme.
## Sıradaki adım (2026-12-06 08:35): kullanıcı Colab'da k3_baseline (kuyruk **k3-teshis-v1**, ≈5 L4-sa) [+ isterse paralel k3_cft] çalıştıracak — paket 86c1bccd4620
- TEŞHİS (rakip-kurucu, rakip/TESHIS-kalib-2026-12-06.md): kök neden `cache=ram` + çatal mozaik tamponu donması (PR #20474 çatalda yok), güven ~%85–90.
  Kanıt: Wan checkpoint meta 0.81155 = T11, train_args cache=False/close_mosaic=0; Wan ağırlığı bizim hattımızda 80.90; ortak 165 karede Wan 82.24 vs biz 74.22;
  mozaik eş sayımı ram=127 sabit / False=623. H-a ön-eğitim, H-b kanal, H-d seed DIŞLANDI. Rakip deposu temiz (@9cc2e208).
- Şef denetimi: rapor + kuyruk + beklenti.json (koşumdan önce, kurallar beklenti_kontrol ile uyumlu) açıldı. KURULUM P10 düzeltildi, P12 eklendi.
- GEÇERSİZ: runs/20261205-215217_yolov8_dual_kalib_s0 (baseline değil); cache=ram ön-uçuşları yalnız kod yolu kanıtı. CFT etkilenmez.
- Kalibrasyon v2 YEŞİL olursa: sahne tam kuyruğu k3-yolo-v3 (cache=False/disk). AÇIK KARAR: sahne close_mosaic 0 mı 10 mu (öneri 0).
- Bütçe: K3 toplamı ≈31–35 L4-sa'e çıkabilir → K4+K5'e ≈5–9 kalır (cache=disk farkın çoğunu geri alır).
## (eski) Sıradaki adım (2026-12-06): K3 kalibrasyon KIRMIZI → teşhis (rakip-kurucu, arka planda) → WS/rakip/TESHIS-kalib-2026-12-06.md → kullanıcıya karar
- Gelen: sonuclar/k3-yolo-v2_sonuc.zip (kullanıcı indirdi) → açıldı: sonuclar/_gelen/k3-yolo-v2/, koşumlar runs/ altına alındı.
- k3-yolo-v2 (12-02): duman 3/3 geçti, ön-uçuş dual s0 bitti (24.07), dual s1 sırasında Colab oturumu öldü (20261202-210332 ÖLDÜ, damgasız).
- k3-yolo-v2-devam1 (12-05, Colab'da üretilmiş devam kuyruğu, 14 satır, aşama 2-3-4): ön-uçuş 4/4 GEÇTİ (dual 22.65/22.69, RGB 14.66, IR 22.25; 20 ep, sahne/val);
  aşama 3 kalibrasyon (lit8020, 300 ep, 2,9 sa) val_map50 **73.85** / 48.24 (iç 74.44) → beklenti İHLAL [78.1, 82.76] → KUYRUK-DURDU; aşama 4 (sahne tam koşumları, 9 koşum) BAŞLAMADI.
- replikasyon_kapisi.py (min-seed 1): **KIRMIZI** rc=2 → sonuclar/replikasyon.md. Manipülasyon kapalı.
- Şef dışladı: RGB–IR eşleşmesi/etiket (görsel), değerlendirici (iç–ortak farkı 0.6), yakınsama (plato, en iyi ep 285).
- Harcanan L4 (yaklaşık): 12-02 ≈0,3 sa + 12-05/06 ≈3,8 sa → **≈4,1 / 40 L4-sa**. k3-cft hâlâ koşulmadı.
## (eski) Sıradaki adım (2026-12-02): kullanıcı Colab'da k3_baseline (kuyruk k3-yolo-v2) + k3_cft defterlerini ÇALIŞTIRACAK — paket ba8676cd2f5c
## (eski) DURAKLATILDI (2026-11-23)
Durum (2026-11-26 güncel): K3 kurulumu TAMAM — KURULUM.md, OKU-BENI.md, CFT damgalı duman rc=0 (runs/20261126-143449_cft_duman_yerel_s0, 266 s), paket d7fb4826eb10 + 2 defter Drive'da (zip şef tarafından kopyalandı, sha256 eşleşti). Kuyruklar BAŞLATILMADI; kullanıcı Colab'da iki defteri çalıştıracak. YENİ BÜTÇE SORUNU: K3 ≈21–26 L4-sa → K4+K5 için 0–4 sa kalıyor (gereken ≥6–12): kullanıcı kararı. Eski durum: pinler (CFT@fb591c9, YOLOv11-RGBT@9cc2e208), rakip_kos/bozulma/değerlendirici yazıldı; YOLO dual/RGB/IR damgalı dumanlar rc=0; kuyruklar k3-yolo (17) + k3-cft (6) ve beklenti.json YAZILDI, BAŞLATILMADI. Eksik: rakip/KURULUM.md, colab/OKU-BENI.md, paket üretimi, damgalı CFT dumanı. Ayrıntı `rakip/DEVAM-NOTU.md`.
Hiçbir uzun koşum/kuyruk başlatılmadı; Colab'da çalışan iş yok.
Devam sırası:
1. `rakip/DEVAM-NOTU.md` + `rakip/KURULUM.md` oku; rakip-kurucu'yu (yeni ajan) DEVAM-NOTU'ndan sürdür:
   pinler, M3FD yaml'ları, `scripts/rakip_kos.py`, `scripts/bozulma.py`, duman (yerel), kuyruk k3-* + beklenti.json,
   Colab paketi (R7 veri akışı: Drive içi kopya, PC yüklemesi yok).
2. Şef: beklenti.json koşumdan önce mi yazılmış denetle → kullanıcıya Colab "Tümünü çalıştır" adımları.
3. Kullanıcı bekleyen adım: LLVIP (id 1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv) ve FLIR (id 1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y)
   için Drive'da "Kopyasını oluştur" → `yz/DDIL-eoir-guvenilirlik-fuzyon/data/raw/` (K5'e kadar gerekli).

## Arıza kaydı
- 2026-11-29 · k3_baseline hücre 3: Colab çekirdeği Python 3.13'e geçmiş → torchvision 0.20.1 cu121 tekerleği yok, pin assert'i düştü
  (torch 2.14.1+cu130 göründü). Kök neden: ortam, kod değil. Düzeltme: defter_uret.py hücre 3 → `/content/venv311` (uv, Python 3.11,
  yerel env/.venv ile aynı sınıf), tüm `python` çağrıları PATH üzerinden venv'e; pin assert'ine python 3.11 eklendi; çekirdeğe paket kurulmaz.
  `uv pip compile` (manylinux, py3.11) çözümü doğrulandı. Defterler yeniden üretildi, Drive'a kopyalandı. Pinler değişmedi → protokol farkı yok.
- 2026-12-01 · **k3-yolo aşama 1 (duman) DURDU — 0/17 başarılı, 29,8 s.** 3 duman koşumu da rc=1, metrik yok. Kök neden: Colab çekirdeği
  `MPLBACKEND=module://matplotlib_inline.backend_inline` ayarlıyor; bu değişken `/content/venv311` alt süreçlerine sızıyor, venv'de
  matplotlib_inline yok → `import ultralytics` → `matplotlib.pyplot` ValueError. CFT (utils/metrics.py matplotlib) da aynı hataya düşecekti.
  Yerel dumanlar bu değişken olmadığı için geçmişti. Yerelde yeniden üretildi. Düzeltme (rakip koduna dokunmadan): `rakip_kos.akit` alt süreç
  ortamında `MPLBACKEND=Agg` + defter hücre 1'de `MPLBACKEND=Agg`. Doğrulama: bozuk MPLBACKEND ile yerel yolov8_dual duman rc=0, metrics.json yazıldı.
  Kuyruk kuralı gereği aynı ad tekrar koşulmaz → **k3-yolo-v2** (jsonl + beklenti.json k3-yolo'nun bayt-bayt kopyası; ön-kayıt değişmedi).
  Defterler yeniden üretildi, paket ba8676cd2f5c Drive'a kopyalandı. 2026-12-02 20:01'deki tekrar açılış yeni koşum yapmadı (damga vardı), yalnız zip üretti.
  CFT kuyruğu (k3-cft) hiç başlatılmadı. Harcanan L4: ≈0.
- 2026-12-06 · **k3-yolo-v2-devam1 aşama 3 İHLAL — kalibrasyon 73.85 < 78.1.** Replikasyon KIRMIZI. Kod hatası belirtisi yok (rc=0, eğri plato,
  eşleşme doğru). Teşhis rakip-kurucu'da (H-a Wan T11 ön-eğitim/hiperparametre, H-b çatal veri yükleyici kanal/IR, H-c Ning bölmesi, H-d seed varyansı).

## Durum (2026-12-07 18:05) — KULLANICI KARARI: GPU sırası değişti → CFT → **H04 (gece)** → H02 → H03 → K5
- Gerekçe: H04 (~6.8 sa) gece boyunca koşsun. Sorun: H04 beklentisi CFT'nin 3 seed sonucuna bağlı, şef 00:30'da yok.
- Çözüm: `colab/defter_uret.py` H04_ON_KOSUL → beklenti yoksa defter `kuyruk/uret_k4_h04_beklenti.py --kok .`'u Drive'daki CFT koşumları
  üzerinde KENDİSİ koşar (formül kartta sabit; üretici k4-h04 koşumu varsa / 3 CFT seed rc=0 değilse rc 2 → kuyruk başlamaz, L4 harcanmaz).
  Ön-kayıt korunur: dosya, k4-h04'ün hiçbir koşumu yokken mekanik olarak yazılır. Yedek: colab/defter_uret.ONCEKI-2026-12-07-h04oto.py.
- Test: Drive'da (CFT s1/s2 eksik) → DUR rc 2, dosya yazılmadı ✔; sahte 3-seed ağacında → yazıldı rc 0 ✔; defter hücreleri ast ✔;
  diğer 4 defter bayt-aynı ✔. Paket **afe1b0ad9c97**, k4_h04.ipynb Drive'da güncel.
- ŞEF YAPACAK (sabah): Drive kuyruk/k4-h04.beklenti.json'u aç, taban run_id'leri = k3-cft-v2 s0/s1/s2 ve σ/MDE/temiz_s0 doğru mu denetle.
- Tahmini: CFT s1 ~20:00, s2 ~00:15–00:30 → H04 ~00:30–07:30 → H02 ~08:00–11:15 → H03 ~11:30–14:45 → K5.

## Durum (2026-12-08 ~00:40) — k3-cft-v2 KUYRUK-BİTTİ 3/3 rc=0 (47686 s ≈ 13.2 L4-sa)
- val: temiz 41.51 / 43.03 / 40.58 · DDIL 20.92 / 21.67 / 21.40 (σ 0.378) · RGB karartma ~9–10, IR karartma ~31–34, gürültü 2.5–4.2.
- ŞEF k4-h04.beklenti.json'u üretti ve denetledi (Drive + yerel): taban = 3 CFT run, MDE 1.30 (3.04σ = 1.15 < 1.3), geçerlilik ≥ 38.51; 3 best.pt Drive'da ✔.
- H04 tasarımı DEĞİŞMEDİ (ön-kayıt; taban-bağımlı tüm eşikler formülle). Kullanıcı k4_h04.ipynb'yi başlatıyor.
- Yapılacak: k3-cft-v2_sonuc.zip yerel entegrasyon + leaderboard (venv scipy) sabah.
## Durum (2026-12-08 08:30): H04 KARAR **TUT** (sonuclar/tahlil-H04.md; şef denetledi)
- Δ̄(A−B) DDIL +7.88 (p 0.0071, 3/3 seed, blok 10/10, GA [+5.90, +13.86]); karartma +11.07; mPC +4.45; temiz +1.11. c_kar 0.567 (H01 0.676). GF-EŞİT (+0.97; kapasite farkı notuyla).
- Mekanizma: kazanç baskın modalitenin kaybında en büyük (CFT=RGB +15.7, YOLOv8n=IR +13.3) → makalede genellik bulgusu.
- Açık (K5 öncesi): D5 best.pt ikincil satırı (ağırlıklar Drive'da, yerelde değerlendirilmedi); ince ayar rejiminin temiz bedeli −2.37 (Truck) makalede yazılır.
- Bütçe ≈39.1/50 L4-sa. Sıra: **k4-h02 (kullanıcı Colab'da başlatıyor)** → H03 → K5.
## Not (2026-12-08): baskın-modalite yenilik taraması → (b) kısmen bilinen (notlar/literatur-baskin-modalite.md, 26 künye baskin-modalite.bib)
- Şef çapraz kontrolü: CFT'de de açığa oranlanınca yön tersine (RGB kar. Δ+15.7/açık≈29.3 → 0.54; IR kar. Δ+6.4/açık≈9.7 → 0.66). Mutlak kazanç baskınlığı izliyor, oranlı kapanma iki mimaride de zayıf modalitede büyük → "baskın modalite mekanizması" tezi KURULMAZ; tavan payı (headroom) yorumu + iki-mimari eşleşme olarak yazılır.
- Yakın rakip: Jiang vd. arXiv 2612.01770 (2026-12-01) M3FD'de dropout Tablo 3 → K6 ilgili çalışmalara zorunlu; farkımız DDIL senaryoları + çok seed + kontrol kolu + kapı (H02/H03).
## Durum (2026-12-08 11:00): H02 s0 kapısında DURDU → ÖLDÜR (n=1, erken durdurma; kart kuralı)
- s0 (H02 − H01): DDIL −2.12, paket ort −4.11 (p30 −3.42, p50 −4.80), temiz −0.27; mekanizma oranı 0.988 (≥0.5) → kapı kayıp dilimleri ayırt etmiyor. Harcanan ≈1.1 L4-sa → toplam ≈40.2/50.
- §2.4 rota kuralı tetiklenmedi (H01 ρ DDIL 0.73 ≥ 0.5) → yeni füzyon kartı açılabilir. ONCELIK satır ~207 önceden yazılı dal: dilim-modu dropout → **H05** (hipotez-tasarimcisi yazıyor; ebeveyn H01, kapısız).
- H03 uygulanmadı; rolü H02 ayrışma kolu → kartın H03 önerisi beklenecek (şef eğilimi: H03 düşer, payı K5'e).
- Arka planda: deney-tahlilci H02 tahlili; hipotez-tasarimcisi H05 kartı. Sonra deney-yurutucu H05 uygulama + paket → kullanıcı Colab.
## Durum (2026-12-08 ~11:15): H05 kartı yazıldı (10:56, koşumdan önce) → deney-yurutucu uyguluyor (k4-h05, paket + k4_h05.ipynb)
- H05: ebeveyn H01, kapısız; tam-sıfırlama bütçesinin yarısı blok-ızgara kaybına (c 32/48/64, q~U(.2,.6)); toplam bozma 0.30 korunur. Ana metrik paket ort (MDE 2.15); DDIL korkuluk. s0: paket ≥ +0.8, karartma ≥ −3, temiz ≥ −2. Plan 3.1 L4-sa.
- **ŞEF ROTA KARARI: H03 KOŞULMAZ** (tahlilci + tasarımcı aynı öneri: ayrışma rolü H02 ile düştü, foto açığı H01'le kapandı ρ 0.91; ONCELIK tur-2 (d) kuralından gerekçeli sapma). Payı K5'e.
- Durma sayacı 1/2 (H02 mPC −1.04): H05 mPC < +1.0 → K4 kapanır, K5.
- Aktarım tanısı (yeni değerlendirme senaryosu) uygulanmadı — kullanıcı onayı gerektirir.
## KULLANICI KARARI (2026-12-08 11:05): BÜTÇE SINIRI KALKTI — öncelik KEŞİF
- "Bütçe artık önemli değil, kendini sınırlama, önemli olan keşif." → 50 L4-sa tavanı ve durma kuralı (2 tur mPC<+1) keşif kartlarına uygulanmaz. Ön-kayıt, tek değişken, test kilidi (1 kez), ≥3 seed, adil karşılaştırma AYNEN.
- hipotez-tasarimcisi keşif portföyü yazıyor (H06+; H05 sonucunu görmeden): baskınlık nedensel testi (aynı mimari, tek değişkenle baskınlığı çevir), H05+kapı, CFT'ye blok-dropout, adil GF kolu, doz-yanıt, H02 ters-paket yerel testi.
- Bekleyen kullanıcı adımı (L4 boşken yapılabilir): LLVIP/FLIR Drive kopyası → data/raw (OOD, K5).
## Durum (2026-12-08 ~11:45): H05 UYGULANDI — paket eef690140d51, k4_h05.ipynb Drive'da (sha eşleşti) → KULLANICI başlatacak
- Duman yerel rc=0, birim 11/11, p_blok=0 ↔ H01 bit-eşit. Beklenti kartın eşikleriyle (epoch 38.425). Arıza (ajan): beklenti_ozel.py uyum testi 7 beklenti-ozel-*.md'nin üzerine yazdı → içerik yedekten geri yüklendi (mtime dakika hassasiyetinde).
- Paralel: DAMSDet K5 kurulumu (rakip-kurucu), OOD LLVIP/FLIR test dönüşümü (veri-hazirlayici; zip'ler indirildi + Drive data/raw), keşif portföyü H06+ (hipotez-tasarimcisi).
## KULLANICI KARARLARI (2026-12-08 ~12:00)
- **H07 ONAYLI** (baskınlık nedensel testi; yalnız bu kartın kolu RGB dalı COCO ön-eğitimli, taban ön-eğitimsiz kalır).
- **OOD kapsamı:** LLVIP/FLIR test'te 9 senaryonun tamamı (karartma dahil).
- Keşif portföyü H06–H10 yazıldı (ONCELIK "Tur 3+"). L4 sırası: H05 (koşuyor) → H02b (s1/s2 tamamlama) → H07 → [H05 tamamlama] → H06 → [H08 koşullu H05 TUT] → [adil GF] → H10 → K5. Tur sınırı ≤4 kaldırıldı (bütçe kararıyla). Özet iddialarında Holm düzeltmesi + blok-bootstrap.
- deney-yurutucu: H09 (yerel 0 L4) + H02b + H06 + H07 uygulama/paket.
## Durum (2026-12-08 ~13:00): DAMSDet K5 HAZIR (yerel GPU, Paddle 2.5.2 env/.venv-paddle; 0 L4)
- Pin faeed361, Apache-2.0, ağırlık sha e1a37c64…, 1191/1191 eşleşme; duman val 50×9 geçti (resmî okuyucuyla fark 0); sınıf sırası birebir; test ≈40 dk yerel.
- kuyruk/k5-damsdet (+beklenti: temiz 80.2±2.0 / 52.9±2.5) yazıldı, BAŞLATILMADI (test kilidi; K5'te DDIL_TEST_KILIDI=ACIK).
- Şef düzeltme isteği: bozulma özgün ölçekte (YOLO/CFT ile aynı nokta) uygulansın — D6 beyanı yerine eşitleme.
| 2026-12-08 ~12:00 | k4_h05 Colab: "kuyruk dosyası yok" (rc=1, 0 koşum, 0 L4 eğitim) | Colab Drive senkronu bitmeden eski k3-paket.zip (afe1b0ad9c97) gördü → "paket zaten açık" | Drive'daki zip şimdi eef690140d51 (sha eşleşti) | Kullanıcı defteri baştan çalıştırır; defter_uret'e paket-sürümü + kuyruk varlık koruması (deney-yurutucu) |
## Durum (2026-12-08 ~13:30): OOD TEST SETLERİ HAZIR (model çıkarımı yok)
- LLVIP test 3.463 çift (People 8.302), FLIR align_validation 1.013 çift (People 4.107 / Car 4.124); DAMSDet json'larıyla kutu birebir. Sızıntı: M3FD↔OOD yakın kopya 0. Drive data/ood/ (sha eşleşti).
- K5 ÖNCESİ YAPILACAK: (1) fp_say/FPPI OOD'de ortak-olmayan sınıf + yok-sayma bölgelerini sayıyor → deney-yurutucu uyarlar; (2) LLVIP'te %62 benzer video kareleri → OOD GA blok-bootstrap; (3) literatur-cipa.md LLVIP çözünürlüğü yanlış (1280×1024) → K6'da düzelt; (4) p30 OOD'de gerçek oran 0.3125.
- veri_hazirla.py değişti (OOD manifest korunuyor; M3FD çıktısı aynı) → sonraki pakete girer.
## Durum (2026-12-08 ~13:05): k4b-paket 545b129aeffd Drive'da; defterler k4_h02b/k4_h07/k4_h06 (+k4_h05 korumalı) hazır. Kullanıcı k4_h05'i ~12:57 başlattı.
- AÇIK KOŞUM: k4-h09 YEREL (GTX 1650, ~25 dk) — şef başlattı: bg Bash by9xeuxbl + Monitor bkk8da0os.
- L4 sırası: H05 → H02b (~2.1) → H07 (~7.8; kayma yoksa ~4.9) → H06 (~3.3; beklentisi H05 bitince defter üretir).
## Durum (2026-12-08 ~14:30): H09 (n=1) belirsiz; H09b: (i) AY — tam karartmada kapı ayakta kalanı yükseltiyor, (ii) GENEL — kâhin-0 kazancı H02'ye özgü değil (H01 de +6.6)
- YAN BULGU: bozulma.py kayıp şeritleri tam 0 doldurur, temiz karelerde sıfır şerit yok → kayıp girdiden çıkarılabilir (protokol sömürüsü itirazı).
- **KULLANICI ONAYI:** paket kaybına gri dolgu + önceki-satır kopyası duyarlılık senaryoları (eğitim değişmez; sıfır dolgu ana kalır; val yerel; K5 testinde de). Kart H11 yazılıyor.
## Durum (2026-12-08 ~14:45): H05 s0 → kuyruk DURDU (tavan (b) İHLAL: Δ paket +8.15 > +8) → KIRMIZI BAYRAK, İNCELE (TUT yok)
- s0 (H05−H01): paket +8.15 (p30 +7.82, p50 +8.48; p50 tutma 0.87), DDIL +3.61, karartma −0.93, temiz −1.01, görülmemiş +2.44.
- Şef teşhis hipotezi: sıfır-imza sömürüsü (eğitim blokları ve değerlendirme şeritleri ikisi de tam 0; H05 p50 29.8 > H01+kâhin-0 27.9). Belirleyici test H11 (gri/önceki-satır dolgu) — kart yazılıyor, H05 s0 önce.
- L4 boş → kullanıcı k4_h02b başlatır (bağımsız). H07 H02b'den sonra.
| 2026-12-08 ~15:00 | k4-h11-d1 aşama 2 DURDU: H11 tavan (a) H05 s0 p50 yerel↔Colab fark 0.0184 > 0.01 (p30 0.0012; H01 0.0011/0.0051) | Teşhis (şef, preds karşılaştırma): skor>0.1 kutu sayıları birebir (p50 5180/5180, p30 5382/5382); skor>0.25 kutuların %98'i ortak, maks skor farkı 0.0015; fark yalnız ~0.001 eşiği yakınında 6 kutu + alt-piksel yuvarlama → L4↔GTX1650 sayısal fark, hata değil | İNCELE kapandı: zararsız donanım farkı | Şef sapma kararı: H11 R oranları YEREL sıfır-dolgu referansına göre (eşli, aynı donanım) hesaplanır; Colab değeri yalnız tanı. k4-h11-d1-v2 = yalnız aşama-3 satırları (refler 145331/145450 kullanılır) |
## Durum (2026-12-08 ~15:30) — DEVAM NOKTASI (token limiti)
- H11 d1 (n=1): H05 kazancı SIFIR-İMZA — gri/önceki-satır dolguda H05−H01 p30 −0.45/+0.02, p50 −1.99/−1.17 (sıfırda +7.8/+8.5). H01 gerçekçi dolguda sıfırdan iyi (p50 21.3→23.4/25.7).
- deney-tahlilci H11-d1 + H05 kararı + H06/H08 dalı: güvenli noktada durdurulması istendi → devam notu sonuclar/tahlil-H11-d1.DEVAM.md (varsa).
- Colab: kullanıcı k4_h02b koşuyor (~2 sa). Sonra H07 (gece). H06 H05'e bağlı — tahlil sonucuna göre (muhtemelen gri-dolgulu yeni kart) KOŞMADAN önce karar.
- Açık: H11 d2 (yerel 24 satır), d4 (CFT), dalga 3; K5 (DAMSDet hazır, OOD hazır, FPPI OOD düzeltmesi).
- **ŞEF KARARI (~15:40): H05 ÖLDÜR (vi), n=1, erken durdurma** (tahlil-H11-d1.md: H11 d1 ÇÖKTÜ, R gri −0.15 / satır −0.07). Önceden yazılı dallara göre: H05 s1/s2 koşar (negatif bulgunun n=3'ü), H08 ve GF-blok KOŞMAZ, H06 yeni H12 kartından (gri/gerçekçi dolgulu blok eğitimi — yazılacak) SONRA. Kalan tahlil işleri: sonuclar/tahlil-H11-d1.DEVAM.md (kart Sonuç bölümleri + günlük satırları).
- L4 sırası: H02b (koşuyor) → H07 (gece) → H05 s1/s2 → [H12] → H06 → H10 → K5.
## KULLANICI KARARI (2026-12-08 ~15:30): BUDAMA — ilke olarak kabul, uygulaması bu gece
- Makale ekseni: protokol bulgusu (paket kaybı dolgu biçimi sonucu çevirir) + H07 (baskınlık nedensel) + H01/H04 genellik + K5 (test, OOD, DAMSDet).
- Koşulacak: H02b (koşuyor), H07 (gece), H11 genişletme (d2 + CFT d4 + DAMSDet), K5. Bırakılacak aday: H06, H10, H12, H05 s1/s2.
- ŞART (kullanıcı): her bırakılan kartın gerekçesi hakeme açıklanabilir olmalı → "Başarısız/koşulmayan denemeler" bölümü için gerekçe tablosu gece yazılır. Şu an yeni kart YAZILMAZ.
- Açık soru (kullanıcı): bozulma oranını tahmin edip modaliteleri ona göre ağırlıklandırma — literatürdeki karşılığı gece/ileride taranacak.
## GECE İŞ LİSTESİ (kullanıcı onaylı, 2026-12-08) — sırayla, kullanıcıyla birlikte
1. H02b zip → tahlil (H02 n=3; H09/H09b etiketlerini n=3 ile kesinleştir) → kullanıcı H07'yi (k4_h07.ipynb) başlatır.
2. BUDAMA uygulaması: bırakılan kartlar (H06, H10, H12, H05 s1/s2) için hakeme açıklanabilir gerekçe tablosu (ONCELIK + makale "Başarısız/koşulmayan denemeler").
3. LİTERATÜR TARAMASI: gizlenmiş (gri/önceki-satır) kayıpta bozulma oranı/konumu tahmini + modalite ağırlıklandırma — mevcut mu? (yöntem ayağı adayı)
4. Kalan tahlil: sonuclar/tahlil-H11-d1.DEVAM.md (H05/H11 Sonuç bölümleri + günlük).
5. Yerel: H11 d2 (24 satır) + d4 (CFT) + DAMSDet dolgu ekleri; K5 hazırlığı (OOD FPPI düzeltmesi).
## Durum (2026-12-08 akşam) — GECE İŞ LİSTESİ YÜRÜTÜLÜYOR (kullanıcı: "planladığımız şekilde devam")
- H02b zip entegre: runs/ ← 20261208-121144_yolov8_dual_kapi_s1, 20261208-131106_..._s2 (+duman). KUYRUK-BİTTİ 3/3 rc=0 (7356 s ≈ 2.0 L4-sa).
  H02 DDIL s0/s1/s2 = 22.34 / 25.60 / 23.60 (ort ≈ 23.85) vs H01 24.17. Tahlil deney-tahlilci'de.
- AÇIK KOŞUM (yerel GTX 1650): k4-h11-d2 → k4-h11-d4 sıralı, `--kademeli`. Kanal 1 bg Bash **bi3nwkpw5**, Kanal 2 Monitor **bxfy22z4r**.
- Paralel ajanlar: deney-tahlilci (H02b tahlili + H09/H09b n=3 etiketleri + DEVAM.md kalanları), literatur-arastirmacisi (gizlenmiş kayıpta bozulma tahmini + güvenilirlik ağırlıklandırma), hipotez-tasarimcisi (budama gerekçe tablosu; lit. sonrası entegre hipotez değerlendirmesi).
| 2026-12-08 23:08 | k4-h11-d2 aşama 2: 12/12 rc=97 "GPU yok", 0 değerlendirme | kuyruk.py şef tarafından uv Python 3.11 (torch yok) ile başlatıldı; kosum --gpu-zorunlu torch'u o yorumlayıcıda arıyor | GPU var (nvidia-smi GTX 1650) → ortam hatası | k4-h11-d2-v2 (jsonl + beklenti bayt-aynı) env/.venv python ile; d4 aynı yorumlayıcıyla |
- AÇIK KOŞUM (güncel): k4-h11-d2-v2 → k4-h11-d4 (env/.venv python). Kanal 1 bg Bash **bv8tsa4xs**, Kanal 2 Monitor **bls3wtbdw**. (bi3nwkpw5/bxfy22z4r kapandı: rc=97 arızası.)
## Durum (2026-12-08 gece): H02 n=3 KARAR **ÖLDÜR** teyit (sonuclar/tahlil-H02b.md; şef okudu)
- H02−H01 n=3: DDIL −0.32 (p .81; seed −2.12/+1.88/−0.73), paket −0.87, mPC −0.06, temiz +0.56; blok 3/10, GA [−1.30, +1.35]; GF-ALTI δ −3.91. Kapı TERS değil ETKİSİZ (n=1 "dayanıklılığın %73'ünü siliyor" cümlesi geri çekildi).
- H05 ÖLDÜR (vi) şef kararı 15:40'ta verilmişti → kart Sonuç bölümü dolduruldu. BUDAMA.md yazıldı, ONCELIK.md'ye ek satırı (şef) eklendi.
- Sırada YEREL: k4-h09-n3 (28 satır, ~1 sa; beklenti önceden yazıldı) → H11 d2-v2/d4 bitince ŞEF başlatır. Not: R_p50 paydası küçüldü (~+1.2) → H09 R kararsız; H09b soruları etkilenmez.
| 2026-12-08 23:24 | k4-h11-d2-v2 aşama 2 DURDU: tavan (a) seed başına ref farkı 3/36 hücrede > 0.01 (rgb s1 p30 −0.050, ir s2 p30 −0.034, dual s2 p50 −0.038); seed-ort aralıkları 5/5 OK, eşleşme/TP tutarlılığı 0 ihlal | d1'de preds testiyle teşhis edilen L4↔GTX1650 sayısal fark (eşik yakını kutular) ile aynı desen | İNCELE kapandı: zararsız donanım farkı (d1 emsali, 14:57 şef kararı: R oranları YEREL sıfır-dolgu referansına göre) | k4-h11-d2-v3 = yalnız aşama-3 satırları (12), refler bu kuyruktaki yerel ref koşumları; beklenti v2 ile bayt-aynı. Sonra d4, sonra k4-h09-n3 |
| 2026-12-08 23:30 | İki d4 kuyruğu çakıştı: ilk (hatalı, uv Python) zincirden k4-h11-d4 23:09'da başlamış (aşama 1 Drive ağırlık kopyası), ikinci zincir "zaten koşuyor" ile reddedildi | Şef d2 rc=97 sonrası zincirin d4 adımını durdurmadı | uv Python ile koşan d4 GPU satırlarında rc=97 verecekti | pid 20004 ağacı öldürüldü, yetim damgalandı; d4-v2 (bayt-aynı) venv ile. Ders: zincirli bg komutta ilk adım arızalanırsa zinciri hemen durdur; kuyruk.py'yi daima env/.venv + PYTHONUTF8=1 ile koş |
- AÇIK KOŞUM (güncel): k4-h11-d2-v3 → k4-h11-d4-v2 → k4-h09-n3 (yerel). Kanal 1 bg **bslou9fdk**, Kanal 2 Monitor **b11usz4bn**. Önceki kanallar kapalı.
- Literatür taraması TAMAM (notlar/literatur-bozulma-tahmini.md): genel fikir bilinen (PG-FM 2610.41204, VG-SAF 2608.24366); dar boşluk = gerçekçi gizlemede kayıp maskesi (iletim yan bilgisi, kâhin) ↔ kör kestirici ayrıştırması. → H13 (kâhin maske, 0 L4, yerel) + H14 (kör kestirici, L4, H13'e bağlı dal) kartları hipotez-tasarimcisi'nde.
- ŞEF SIRA KARARI (2026-12-08 23:50; kullanıcı H13'ü ve makalenin ham hâlini H14 kararından önce görmek istiyor): yerel sıra d2-v3 → h09-n3 → **H13** → d4-v2 (CFT, 4–6 sa, sona). Uygulama: kuyruk/k4-h11-d4-v2.jsonl → .ERTELENDI (zincirdeki d4 adımı "kuyruk yok" ile hızlı düşer, h09-n3 sürer); H13 kuyruğu hazır olunca şef başlatır, ardından d4-v2 adı geri alınıp başlatılır.
- H13 UYGULANDI (deney-yurutucu): scripts/analiz/h13_kahin_dolgu.py, varyantlar/h13_kahin_maske/; CPU birim 32/32, özet kuru 12/12; kuyruk k4-h13 (23 satır ≈ 80 dk) + beklenti koşumdan önce. Şef kabulü: K0-kay katman 23 hücre oranı farkı yalnız betimleyici (tavan (f) şerit/piksel/katman 21–22 tam eşitlikle). Başlatma: bslou9fdk zinciri (h09-n3) bitince ŞEF → k4-h13 → d4-v2.
## KULLANICI (2026-12-09 ~00:30): H07 Colab'da BAŞLATILDI (k4_h07.ipynb). Kullanıcı yatıyor: "yetki sende, plana sadık kalarak devam". H14 kararı kullanıcıda — makalenin ham hâlini görüp verecek (H14 koşulmaz, yalnız hazırlık).
- Gece planı (şef): h09-n3 → H13 → d4-v2 (yerel); H11 d2 tahlili; H13 tahlili; H07 sonucu Drive'dan alınır + tahlil; sabaha ham makale taslağı (val sayıları, test yerleri boş — test kilidi K5'te).
## Durum (2026-12-09 ~01:00): H11 d2 TAHLİL (sonuclar/tahlil-H11-d2.md; şef okudu)
- Tavan (f) KAPANDI = gerçek etki (bayt denetimi 0 ihlal; sıfır şerit ilk katmanda dağılım-dışı, kenar basamağı ≈25×; tek-modalite 13/14'te aynı yön). Tavan (a) KAPANDI (özet zaten yerel ref kullanıyor).
- H01|dual n=3 **ARA**: Δ sıfır +5.65 → gri +3.43 / satır +2.94 (3/3 pozitif; R_G 0.608, R_S 0.522). → **Makale iddiası DARALDI:** "dolgu biçimi sonucu ÇEVİRİR" n=3'te yok (yalnız H05, n=1). n=3'te duran: "sıfır dolgu kısmi kaybı abartır ve kazanç büyüklüğünü değiştirir; dropout kazancının ~%52–61'i gerçekçi dolguda korunur".
- BUDAMA §2 geri dönüş koşulu d2 ayağında TETİKLENDİ; nihai karar d4 (CFT Kol A|B) sonrası. Tetiklenirse (önceden yazılı dal): H05 s1/s2 (~1.9 L4-sa) L4'te H07'den sonra — şef uygular, kullanıcıya bildirir.
- Ham taslak YAZILDI: taslak/ham-taslak.md (438 satır, val sayıları, yer tutucular H07/H13/H09-n3/H11-d4/TEST). Şef denetimi: katkı satırındaki yön hatası düzeltildi ("dayanıklılığı abarttı" → "kayıp etkisini abarttı"). H13/H07 sonrası güncellenecek.
- 00:41 k4-h09-n3 BİTTİ 28/28 → tahlil deney-tahlilci'de. AÇIK KOŞUM: k4-h13 → k4-h11-d4-v2 (yerel). Kanal 1 bg **b3p74gath**, Kanal 2 Monitor **bdoz9zh6b**.
| 2026-12-09 00:43 | k4-h13 aşama 1 DURDU: h13_duman_K0kay h13_kay_f_ihlal=15 (stdout 'f ihlal 0' ile çelişiyor); k21 hücre oranı farkı 0.000235 | teşhis deney-yurutucu'da (k21 stride hizası / sayım) | — | düzeltme → k4-h13-v2; GPU şimdi d4-v2'de (Monitor bgt04gx6t) |
- H09/H09b n=3 TAHLİL (sonuclar/tahlil-H09-n3.md): H09 HİÇBİRİ; H09b (i) AY [ayakta −4.55 / ölü −0.19], (ii) GENEL [kâhin H01 +6.17, H02 +5.92]. s0'a özgü okumalar (H01−H02 +4.1, %22–29) n=3'te tekrarlanmadı → taslaktan çıkarıldı; taslak §5.4 'Neden' paragrafı şef tarafından n=3 ile güncellendi.
- 00:49 H13 teşhis: f ihlali duman alt kümesindeki 16'ya bölünmeyen 2 karenin yarım şeridinden (val'de 840 kare-senaryoda 0) → kod hatası değil; v2 duman yüksekliği 16'nın katı 62 kare, beklenti bayt-aynı. AÇIK KOŞUMLAR: k4-h13-v2 (bg **bk4kr0obg**, Monitor **b4lehrkfn**) + k4-h11-d4-v2 aşama 1 Drive kopyası (bg b3p74gath, Monitor bgt04gx6t) eşzamanlı — şef kararı: d4 aşama 1 GPU kullanmıyor; d4 aşama 2'de bellek çakışırsa kapı durdurur.
| 2026-12-09 01:21 | k4-h11-d4-v2 aşama 2 DURDU: CFT ref yeniden-değerlendirme farkı seed başına |0.013–0.134| mAP (YOLO'da ≤0.05); seed-ort aralığı da (±0.01) dışı | d1/d2 ile aynı desen, CFT (206 M) daha büyük model → L4↔GTX1650 sayısal fark büyüyor; etkiler birkaç puan düzeyinde, fark ≤0.13 | İNCELE kapandı: zararsız donanım farkı (d1/d2 emsali; R/D YEREL ref'e göre — özet kodu doğrulandı, tahlil-H11-d2) | k4-h11-d4-v3 = yalnız aşama-3 satırları, beklenti bayt-aynı; H13-v2 ile eşzamanlı (bellek sorunu görülmedi) |
## Durum (2026-12-09 02:20): k4-h11-d4-v3 BİTTİ 9/9 → CFT KolA|KolB n=3: Δ sıfır +4.73 / gri +2.49 / satır +2.26 (R .53/.48) — d2 ile aynı desen, çevirme YOK.
- **BUDAMA §2 geri dönüş koşulu KESİN TETİKLENDİ (önceden yazılı dal):** H05 s1/s2 tamamlama (k4-h05b, ~1.9 L4-sa) H07'den sonra L4'te. Paket deney-yurutucu'da; tavan (b) teşhisi kapalı olduğundan uyarı seviyesine (gerekçe beklenti _degisiklik_gunlugu'nda, koşumdan önce).
- d4 tahlili deney-tahlilci'de. H13-v2 aşama 3 sürüyor (24 BİTTİ satırı; Monitor bddy04lru).
## Durum (2026-12-09 03:30): H13 k4-h13-v2 BİTTİ 23/23 → betik etiketi **DOLGUDAN BAĞIMSIZ** (gri, birincil) / ARA (satır, ikincil); kırmızı bayrak 0
- Kâhin K0 Δ paket: sıfır +5.61 / gri +3.82 / satır +2.19 (3/3 seed, GA 0 dışı); Kp (yalnız oran) +4.01/+3.03/+1.51 (öngörü ≈0'dı → tahlilde). H14 dal koşulu (1) SAĞLANDI; (2) kullanıcı onayı BEKLİYOR; (3) yerel aşama 0 koşulmadı. H14 başlatılmaz (kullanıcı kararı).
- Rate limit 02:2x–03:20 arası iki ajan durdu (d4 tahlili, H05b paketi) → 03:2x SendMessage ile devam ettirildi. H13 tahlili deney-tahlilci'de.
- 03:40 H05b paketi HAZIR: k4c-paket 72931433f4c9, zip sha 0deeb061… — **ŞEF Drive'da doğruladı (G: sha eşleşti)**; defter k4_h05b.ipynb Drive'da. ~2.2 L4-sa; H07 bitince KULLANICI başlatır. Yerel H11 ek dolgusu taslağı k4-h11-h05t.jsonl (Colab sonucu gelince).
- H07 Drive durumu (UTC): Kol N s0/s1/s2 BİTTİ (temiz 39.03/36.55/39.09); **Kol D koşmadı** (manipülasyon kapısı dalı — tahlilde) ; tanı kolu rgb_coco s0 bitti, s1 koşuyor → bitiş ≈ 05:00 TR.
- 03:55 H13 TAHLİL (sonuclar/tahlil-H13.md; şef okudu): DOLGUDAN BAĞIMSIZ (gri, R 0.681, GA [0.33,0.97] → Özet'te "yaklaşık üçte ikisi korunur") / ARA (satır). Kp (yalnız akış+oran) K0 kazancının %69–79'u (öngörü ≈0 → sapma, İNCELE alt bulgu); konumun ek payı +1.61/+0.79/+0.68. Dual'de kâhin gerçekçi dolguda zayıf (I_do 3/3 pozitif). → **H13b** kartı (Kp-ters/Kp-ikisi, yerel ~21 dk) hipotez-tasarimcisi'nde; H14 tasarımını etkiler.
- 04:3x H11 d4 TAHLİL (sonuclar/tahlil-H11-d4.md): KolA|KolB **ARA** (n=3; R .526/.478; bootstrap ARA .82). Tavan (a) kapandı: GTX1650 = CPU-FP32 bit-eşit, sapan Colab L4 (olası TF32). Tavan (f) CFT'de de gerçek etki. İki mimaride dropout paket kazancının %48–61'i gerçekçi dolguda korunur; 12/12 hücre pozitif; sıralama dönmez. BUDAMA §2 KESİN; ek: H11 dalga 3 (H05 s1/s2 ağırlıkları gelince, yerel ~15 dk; + H02 s1/s2 isteğe bağlı +15 dk).
- 03:52 H13b UYGULANDI (birim 40/40, kuru 22/22; beklenti kart sonrası, koşumdan önce) → AÇIK KOŞUM k4-h13b yerel (bg **bf7hjpg32**, Monitor **b0v02pq9z**), ~24 dk.
| 2026-12-09 04:00 | k4-h13b aşama 2 DURDU: tavan (e) Kp-ikisi s0 tespit oranı 0.086 < 0.30 | Şef teşhisi: mekanizma etkisi, hata değil — iki akış × (1−p̂) (p50'de 0.5) füzyon özniteliklerini yarılayıp güveni eşik altına itiyor; Kp-ters de p50'de çöküyor (5.79 mAP; ayakta kalanı küçültmek yıkıcı) → akış-kimliği bilgisinin önemiyle tutarlı; rgb/ir_düştü kırılımı tutarlı | Bayrak Kp-ikisi için ÖZETTE KALIR (eşik gevşetilmedi, alt-not etiketi bayraklı); birincil etiket Kp-ters'ten, Kp-ters kapıyı geçti | k4-h13b-v2 = yalnız aşama-3 (s1/s2), beklenti bayt-aynı |
- 04:5x H13b TAHLİL (sonuclar/tahlil-H13b.md): **ETİKETSİZ, betimleyici** — tavan (e) gerçek etki (hata yok; birim 120/120, bağımsız kanca birebir). **Şef 04:00 notu DÜZELTİLDİ:** Kp-ters de s1 p50 sıfırda (e)'yi deldi → "etiketi Kp-ters'ten ver" yolu karta aykırıydı, uygulanmadı. Betimleyici: kısma düşen akışa +3.03 (gri), ayakta kalana −8.35, ikisine −8.23 → makale yalnız "ölçek müdahalesinin işareti hangi akışa uygulandığına bağlı" der. H14'e girdi YOK (kart gereği); H13c önerilmedi.

| 2026-12-09 05:58 | k4-h07 Colab oturumu KOPTU: Kol D (rgbcoco_md) s1 epoch 30/100'de kalp atışı durdu (UTC 02:58) | Colab bağlantı kopması (hata değil) | Kol N s0–s2 ✔, tanı kolu s0–s2 ✔, Kol D s0 ✔ (val mAP50 36.67) — 03:55 notundaki "Kol D koşmadı" YANLIŞTI | Defterin hücre 5b DEVAM'ı yetimi damgalar, k4-h07-devam1 = Kol D s1+s2 (~2 L4-sa) → kullanıcı defteri baştan çalıştırır. Sonra k4_h05b |

## KULLANICI KARARLARI (2026-12-09 ~08:40)
- **H14 ONAYLI** (kör kestirici; kart hipotezler/H14.md koşumdan önce yazılı). L4 sırası: H07-devam1 (Kol D s2 koşuyor, ~09:37 bitiş) → H05b → H14.
- **GERÇEK KODEK TESTİ ONAYLI** (dış eleştiri taslak/eleştiri.docx §3.1): FFmpeg H.264 dilim tabanlı kodlama + paket/NAL kaybı + kod çözücünün kendi hata gizlemesi; mevcut ağırlıklarla YALNIZ değerlendirme (eğitim yok), val'de; K5 testinde de koşulacak. Ön-kayıtlı kart (H15) koşumdan önce yazılır. Yerel, 0 L4.
- Kayıt: kullanıcı sorusu "maskeyi söylemek hile mi" → makalede H13 = iletim katmanı yan bilgisi koşulu (rakiplerle ayrı satır, yalnız paket kaybında meşru); H14 = kör, uygulanabilir koşul.
- Dış eleştiri (taslak/eleştiri.docx) K6 yazımında işlenecek: proje kodları → anlamlı adlar, koşulmayan kartlar Ek'e, sıfır-dolgu kenar basamağı ana teşhis figürü, iki dal COCO kontrol kolu H07 sonrası değerlendirilir.
## Durum (2026-12-09 09:35): H14 AÇILMADI — ön-kayıtlı aşama 0 kapısı (kart satır 51) tutmadı; ŞEF DOĞRULADI (sonuclar/analiz/h14_asama0.json)
- Zamansal kopya gizlemesi (T, tutulmuş): Δ̄_kâhin(T) = −0.51 (sd 0.79; s +0.19/−0.34/−1.37) < MDE 2.15 → eğitim yok, paket/defter yok, 0 L4. Kâhin kazancı dolgu gerçekçileştikçe kapanıyor: sıfır +5.61 / gri +3.82 / satır +2.19 / zaman −0.51.
- Makale cümlesi: iletim yan bilgisinin değeri gizleme türüne bağlı. Kör kestirici yöntem ayağı bu protokolde YOK.
- H14b olasılığı (kart DEĞİL, şef notu): H15 gerçek kodek (uzamsal gizleme) çıktısında kâhin kazancı ≥ 2.15 çıkarsa, kodek-gizlemeli H14b ayrı kartla düşünülebilir — kullanıcı kararı.
- Yerel kod: bozulma.py/rakip_degerlendir.py'ye paket_kaybi_p{30,50}_zaman eklendi (420 kare × 13 senaryo bayt-aynı; Colab paketi k4b sürümüne pinli, etkilenmez).
- L4 sırası: H07-devam1 → H05b → (boş) → K5.
## Durum (2026-12-09 ~09:50): H14-a0 TAHLİL (sonuclar/tahlil-H14-a0.md; şef okudu)
- AÇILMADI teyit; GA [−2.48, +1.46] MDE'yi dışlıyor. GF ∪+NMS T 28.36; H01−GF dolguya göre: sıfır −4.90 / gri −4.24 / satır −0.61 / zaman +2.55 (3/3 +, p≈.14) → taslak katkı (ii) cümlesine kapsam eki ŞART (I-2).
- ŞEF KARARI: Holm m = 3 korunur (H14 p≡1; sıkılaştırır). Makale cümlesi "konumu bilmek" değil "K0 kancası" diye kurulur (I-1).
- Yapılacak (yerel, betimleyici, ön-kayıtsız): taban dual × T s0–s2 (~10 dk) — GPU H15'ten boşalınca şef.
- 09:35 k4-h07-devam1 KUYRUK-BİTTİ 2/2 → H07 tahlili deney-tahlilci'de. Kullanıcıdan istenen: k4_h05b başlatma.

- 09:54 AÇIK KOŞUM (yerel): k4-h15-v2 (33 satır, ~3.3 sa; (c)/(e) İNCELE şef kapattı, v2 beklentisi model görülmeden). Kanal 1 bg **bf4u4ha9s**, Kanal 2 Monitor **bjt93z5u5**.
## Durum (2026-12-09 ~10:30): H07 TAHLİL (sonuclar/tahlil-H07.md; şef okudu) — **DESTEKLENDİ (keşifsel)**
- Baskınlık IR→RGB 3/3 seed döndü (ΔD −0.535, p .016, GA [−0.73,−0.41]); ΔK −0.321 (Welch p .070, etiket ön-kayıtlı sıralama koşulundan, GA 0 dışı). Holm m=3 düzeltilmiş p .209 → Özet/Giriş'te "bulduk" YOK, keşifsel bulgu olarak yazılır.
- Yorum bayrakları 6 (c_tavan kayması yok → baskınlık ile RGB dal kalitesi ayrışmıyor; K̄ sıfırlandı, ters dönmedi; Kol N s1 aykırı).
- İki dal COCO itirazı 0 L4 kontrolle sınandı: GF'nin RGB'si de COCO → Kol D GF'nin −4.61 altında (sıfırdan −3.46) → açık büyüdü; ek kol zorunlu değil.
- ŞEF ÖNERİSİ (kullanıcıya soruldu): s3/s4 ek seed EKLENMEZ (p görüldükten sonra seed eklemek isteğe bağlı durdurma itirazı doğurur); iki-dal-COCO kartı (~4.8 L4-sa) opsiyonel.
## KULLANICI KARARI (2026-12-09 ~10:35): H07 s3/s4 KOŞULMAZ, iki-dal-COCO kartı KOŞULMAZ → K5'e geç (H05b + H15 bitince test kilidi açılır).
- K5 hazırlığı başladı (deney-yurutucu): finalist listesi dondurma, OOD FPPI düzeltmesi, M3FD test kuyruğu (yerel), OOD kuyruğu (Colab L4 paketi), DAMSDet özgün ölçek bozulması, H11/H15 test satırları. Test kilidi KAPALI kalır.

## Durum (2026-12-09 13:25): 5 saatlik kullanım limiti (~10:40–13:20) → K5 hazırlık ajanı yarıda kaldı, SendMessage ile devam ettirildi. k4-h05b KUYRUK-BİTTİ 3/3 (12:08 TR) → tahlil deney-tahlilci'de. k4-h15-v2 30/33 bitti (h05/cft satırları), Monitor **bpjqxgyqo**. Colab L4 boş — k5_ood paketi hazır olunca kullanıcı başlatır.
## Durum (2026-12-09 13:35): H05b TAHLİL (sonuclar/tahlil-H05b.md; şef okudu) — ÖLDÜR (vi) n=3'te teyit
- Sıfır dolguda H05−H01 paket +9.37 (p .004, 3/3, blok 10/10) ama tavan (b) her seed'de aşıldı (kırmızı bayrak sürüyor); FPPI p50 1.5→2.8. Holm H05 p≡1 (şef: ham p sonradan aileye sokulmaz).
- ŞEF KARARI: H11 dalga 3 (k4-h11-h05t) emsal yoluyla koşulur — tavan (a) gevşetilmez; tetiklenirse yalnız aşama-3 -v2. Özet komutu ozet --dalga 4 (dalga 3 d4'ü ezer!). Başlatma: k4-h15-v2 bitince GPU boşalınca.
## Durum (2026-12-09 ~14:30): k4-h15-v2 KUYRUK-BİTTİ 33/33 (13974 s) → tahlil deney-tahlilci'de. K5 hazırlığı TAMAM (sonuclar/k5-finalistler.md; paket k5-paket.zip 7e9475ce7204 + k5_ood.ipynb Drive'da).
- K5 değerlendirici kuruldu (scripts/k5/uygula.py GEÇTİ: M3FD val 30.240 karşılaştırma fark 0; sha 881ec9cb…).
- ŞEF KARARLARI: segment-ayrık birincil = ön-kayıtlı 456 kare, sıkı 340 duyarlılık satırı; teste yalnız last.pt (best.pt yalnız val duyarlılığı k5-d5-val).
- KULLANICIYA SORULDU: OOD katman B kapsamı (önerilen: A tam + B yalnız FLIR, ~26 L4-sa).
- AÇIK KOŞUM: k4-h11-h05t (yerel). Kanal 1 bg **bb08imxbk**, Kanal 2 Monitor **bwp31lqgi**. Sonra: kilit belirteci + k5-m3fd-test (~19 sa) → k5-damsdet-v2 → k5-d5-val.
| 2026-12-09 13:52 | k4-h11-h05t aşama 2 DURDU: tavan (a) H05 s1 p30 ref farkı 0.0196 > 0.01 (s2 0.0029; p50 ≤0.0025; eşleşme/TP tutarsızlığı 0) | d1/d2/d4 emsali L4↔GTX1650 sayısal fark (tahlilci önceden öngördü) | İNCELE kapandı: zararsız donanım farkı; R oranları yerel ref'e göre | k4-h11-h05t-v2 = yalnız aşama-3 satırları, beklenti bayt-aynı; özet `ozet --dalga 4` |
## Durum (2026-12-09 ~15:00): H11 dalga 3+4 özet (ozet --dalga 4): **H05|H01 n=3 ÇÖKTÜ** — Δ sıfır +9.37 → gri +0.90 / satır +0.25 (R .096/.027); kart etiketi ÇÖKTÜ, betik etiketi "KIRMIZI BAYRAK tavan a,f" (a = bilinen L4↔GTX farkı, f = gerçek etki d2 tahlili) → makalede n=3 ile: sıfır dolgu yöntem sıralamasını yanıltır (H05 sıfırda GF'yi +5.2 geçiyor, gerçekçi dolguda geçemiyor).
- KULLANICI: K5 süresi çok uzun ("sonsuza kadar sürmesin"). ŞEF: OOD katman B çıkarıldı, d5-val düşüyor, paralel değerlendirme + M3FD testinin L4/yerel bölüşümü; hedef tüm K5 yarın ~08:00. Yeniden plan K5 ajanında.
## Durum (2026-12-09 ~15:20): H15 TAHLİL (sonuclar/tahlil-H15.md; şef okudu) — TUT (analiz bulgusu)
- H01|dual gerçek kodek (U) Δ̄ +2.43 (3/3, GA [1.29,4.93]) = sıfırdakinin %43'ü → ARA / GERÇEKÇİ-BENZERİ; CFT R_U .407 aynı sınıf. Sıra her modelde sıfır < gri < satır < U < Z (merdiven r −0.993).
- Kâhin K0 U'da +0.42 (DOLGUYA BAĞLI); kodekten türetilen maske H13 maskesiyle hash-eşit (6/6) ama K0 kancasıyla değersiz → **H14b ÖNERİLMEZ** (okuma kuralı; kullanıcıya bildirildi).
- H05 (n=1) kodekte −1.43 → sıfır imzası gerçek kodekte de çöküyor. H01−GF: sıfır −4.90 → U +1.11 / Z +1.77 (anlamsız) → taslak "GF altında" cümlesine dolgu kapsamı ŞART.
- Yapılacak K5 testinden ÖNCE (yerel ~20 dk): H05 s1/s2 kodek satırları + dual × T. Süreç notu: kademeli kuyrukta son aşama kapı raporu yazılmıyor (beklenti-k4-h15-v2-asama3.md yok; tahlilci elle taradı, 0 ihlal) → kuyruk.py incelenecek.
## Durum (2026-12-09 ~15:45): **K5 TEST KİLİDİ AÇILDI** (scripts/k5/k5_kilit.py ac --acan sef; belirteç sha 309E731EA61E yerel = Drive kuyruk/). Bölüşüm (K5 ajanı, ölçülmüş hızlar): L4 = M3FD test model satırları + H13 kâhin + OOD katman A (k5-l4, 94 satır, --paralel 4, ~13.7 sa); yerel = H15 kodek tablosu + DAMSDet + CFT. Katman B kapsam dışı; D5 yalnız s0 val.
- AÇIK KOŞUMLAR (yerel, DDIL_TEST_KILIDI=ACIK): k5-yerel-yolo (--paralel 3) → zincirli k5-damsdet-v2: bg **by8ms1aps**; k5-yerel-cft: bg **b4xzlzslq**; Monitor (ikisi) **b8z8gu41d**. Bekleyen: kullanıcı k5_l4.ipynb (paket 2a38c4a31f68).
- Bekleyen yerel val işleri (K5 sonrası, ~20 dk): H05 s1/s2 kodek + dual × T.
## KULLANICI KARARLARI (2026-12-09 ~14:40)
- Ek deney listesinden yalnız (1) val tamamlamaları (H05 s1/s2 kodek + dual × T) ve (2) hero teşhis figürü (eğitimsiz) → deney-yurutucu hazırlıyor (kuyruk k4-ek-son, GPU'ya K5 yerel CFT bitince şef). QP ekseni, gerçekçi-dolgulu eğitim, doz-yanıt, YOLO11n, LLVIP P-kare KOŞULMAZ.
- İKİNCİ HAM TASLAK (taslak/taslak-2.md), hakem turu YOK: Öz zorunlu 4 soru — sorun ne idi, çözüm ne olabilir, önerdiğimiz yöntem var mı (dürüst: yeni mimari yok; öneri = değerlendirme protokolü + doğrulanmış reçete), gerçek hayatta ne işe yarar. akademik-yazar yazıyor; test hücreleri [TEST] yer tutucu.

## Durum (2026-12-09 ~15:30): KULLANICI isteğiyle deney-yurutucu güvenli noktada DURDU (sonuclar/EK-SON.DEVAM.md). k4-ek-son (6 satır, ~22 dk GPU) yazılı + beklenti; k5-yerel-cft bitince ŞEF başlatır (--kademeli). Hero figürü kodu yazılı, hiç çalışmadı (sec → cikar --cihaz cpu → ciz). taslak/taslak-2.md hazır; test sonrası değerlendirme kullanıcıyla.
| 2026-12-09 ~15:20 | k5-yerel-yolo + k5-yerel-cft SÜREÇLERİ ÖLDÜ: oturum düşük bellek nedeniyle arka plan kabuklarını sonlandırdı (yerel paralel 3 YOLO + CFT) | sistem RAM baskısı (15.9 GB; sonrasında 7.1 GB boş) | YOLO kodek test: dual/h01/rgb/ir s0–s2 BİTTİ rc=0 (12); h05 s0, kâhin K0 s0/s1 yetim; CFT: kodek_hazirla_cft rc=1 + kolA s0 yetim | yetimler damgalandı (rc=96). Yeniden başlatma KULLANICI onayıyla; paralel 3 → 2 düşürülmeli |
| 2026-12-09 14:21 | k5_kodek_hazirla_cft-test rc=1: AssertionError bgr_i420 (345, 640) — CFT ölçeğinde test karesi yüksekliği tek (640×345); H.264 yuv420p çift boyut ister | tahlil-H15 §10 uyarısı (640×346 yarım dilim) test geometrisinde tetiklendi | CFT kodek test satırları koşamaz | DÜZELTME GEREKİR (çift boyuta kenar dolgusu + kırpma, val'de bayt-aynılık testi) — yeniden başlatmadan önce |

## Durum (2026-12-09 ~20:30): KULLANICI yerel kuyruğa onay verdi; token tasarrufu istendi (ajan başlatma yok). Zincir bg **baiicwogh** + Monitor **bdiq3rize**: k5-yerel-yolo-devam1 (4 satır: h05 s0 + kâhin K0 s0–s2, --paralel 2) → k5-damsdet-v2 (~6.5 sa) → k4-ek-son (~22 dk). CFT kodek test satırları (k5-yerel-cft) ERTELENDİ: 640×345 tek yükseklik düzeltmesi (I420 + yarım dilim eşlemesi) ajan işi, sabah. Colab k5-l4: M3FD + FLIR bitti, LLVIP 20:15'te başladı → ~01–02.

## KULLANICI (2026-12-09 ~21:00): şef Opus 5.5 high kalır; ajanlar token dostu (şef seçimi). Değişiklik (geri alma için eski değerler):
- deney-tahlilci : model: opus effort: high -> model: opus effort: medium
- akademik-yazar : model: opus effort: high -> model: opus effort: medium
- sonuc-degerlendirme-yazari : model: opus effort: high -> model: opus effort: medium
- birikim-denetcisi : model: opus effort: high -> model: sonnet effort: high
- kanit-cikarici : model: opus effort: high -> model: sonnet effort: high
- atif-dogrulayici : model: opus effort: high -> model: sonnet effort: medium
- literatur-arastirmacisi : model: inherit effort: high -> model: sonnet effort: medium
- uzunluk-editoru : model: inherit effort: high -> model: sonnet effort: medium
- bas-editor : model: inherit effort: high -> model: sonnet effort: medium
- yazilim-analisti : model: inherit effort: high -> model: sonnet effort: medium
- DEĞİŞMEYEN (opus/high, kod/kalite-kritik): deney-yurutucu, hakem, deney-gelistirici, rakip-kurucu, veri-hazirlayici, hipotez-tasarimcisi.

| 2026-12-09 23:29 | yerel zincir yine bellek baskısıyla sonlandırıldı (arka plan süreç temizleyici; boş RAM 3.5 GB, mc-fw-host 3.6 GB) | DAMSDet: resmi/ortak/FLIR test BİTTİ rc=0; kodek-test rc=1; LLVIP test yetim (damgalandı) | k4-ek-son başlamadı | yeniden başlatma kullanıcı onayıyla |

| 2026-12-10 | damsdet kodek-test rc=1 | betik sonu print KeyError (kodek senaryolarında test_map50 anahtarı yok) | metrics.json + test_kilitli.json + eval_ozet.json TAM yazılmıştı (7 senaryo; kodek_temiz 79.03) → sonuç GEÇERLİ, yeniden koşulmaz (test bir kez) | print .get ile düzeltildi |
## Durum (2026-12-10): Colab k5-l4 KUYRUK-BİTTİ 94/94 (UTC 20:25). Yerel zincir yeniden başlatıldı (paralel 1, RAM 7.9 GB boş): k5-damsdet-v2-devam2 (yalnız LLVIP OOD satırı, beklenti bayt-aynı) → k4-ek-son --kademeli. bg **b1tfue1kg**, Monitor **b2r74yaow** (devam1 rc=97: kuyruk torch’suz uv Python ile başlatıldı → devam2 env/.venv ile; kuyruk.py her zaman env/.venv ile). Kalan: k5-yerel-cft (640×345 düzeltmesi bekliyor).
## KULLANICI (2026-12-10 ~00:05): haftalık limit %6 → token tasarrufu; deneyler bitince PC kapanır; taslak düzeltmesi yarın.
- ŞEF KARARI: CFT kodek TEST satırları (k5-yerel-cft kodek 7 satır) KOŞULMAZ — 640×345 düzeltmesi + bayt-aynılık testi ajan işi, limit yetmez. Makalede kodek tablosu testte YOLO ailesi + DAMSDet; CFT kodek yalnız val (H15). Kapsam notu yazımda.
- D5 satırları ayrıldı → kuyruk k5-d5 (2 satır, beklenti k5-yerel-cft ile bayt-aynı).
- Zincir: k5-damsdet-v2-devam2 → k4-ek-son (bg b1tfue1kg) → k5-d5 → shutdown /s /t 300 (bg bi1x1ejdr, scripts/gece_kapat.sh). İptal: `shutdown /a`.
- Yarın: BILDIRIM.log + kuyruk.py liste ile 3 kuyruğu doğrula → K5 tahlil/karar → taslak.
## Durum (2026-12-10 sabah, şef doğruladı): gece zinciri TAM — k5-damsdet-v2-devam2 1/1, k4-ek-son 6/6 (aşama kapıları geçti), k5-d5 2/2 (kolA best 40.92 / kolB best 39.66 val), PC kapandı. **GPU deneyi KALMADI.** Kalan: (1) h15_kodek.py ozet + h14_gf_T.py (CPU, dk), (2) hero figürü sec→cikar --cihaz cpu→ciz (hiç koşmadı, ~5 dk), (3) K5 tahlil + karar taslağı (deney-tahlilci) → kullanıcı çıkış seçimi, (4) K6 taslak düzeltme + eleştiri.docx.
## 2026-12-10 ~11:05: hero figürü + h14_gf_T + h15 ozet TAMAM (hero_figur.py %-kaçış düzeltmesi, yedek varyantlar/k4_ek_son/yedek/). Yerel LaTeX = Tectonic (<EV>/.tectonic-bin), hero_ana.tex derlendi. Hedef biçim IEEEtran (kullanıcı). K5 tahlil ajanı başladı → sonuclar/tahlil-K5.md + karar.md.
## 2026-12-10: KULLANICI — limit bitiyor; K5 tahlilcisi güvenli noktada durduruldu → devam: sonuclar/tahlil-K5.DEVAM.md (deney-tahlilci K5 karar modu, aynı brief ile sürdür). K5 kararı kullanıcıda bekliyor.
## 2026-12-10: K5 tahlil DURDU (güvenli). Ön test: H01−dual DDIL +13.34±0.35 p .0002 (segment-ayrık +9.0 = val); KolA−B +11.38; H07 ΔK testte tekrarlanmadı; H05 sıfır-dolgu yanıltması testte de var; OOD 4/4 p<.03. Bayrak: CFT test 61.1 < [66.2,70.2] (DAMSDet 80.2 → değerlendirici değil); kâhin kodek testte +2.3 (val +0.4). Arka planda k5_tahlil.py --bootstrap 2000 (CPU) → sonuclar/analiz/k5_tahlil.json; devam: sonuclar/tahlil-K5.DEVAM.md.
## 2026-12-10: k5_tahlil bootstrap rc=0 (sonuclar/analiz/k5_tahlil.json). Holm T1 3/4 (H01 .0009, KolA−B .0024, H07 ΔD .011; H11 D_G p .28 ✗), T2 OOD 4/4. H01 DDIL GF'nin 1.7 altında; paket farkı dolguyla işaret değiştiriyor (sıfır −3.5 / zaman +4.7). Kalan: tahlil-K5.md + karar.md → kullanıcı çıkış seçimi.
## 2026-12-10: taslak/taslak-3.md yazıldı (K5 test sayıları, §6.6 Tablo 10a-c, hero Şekil 1). Dipnot: Spearman/CFT plato/LLVIP kontrol kaynağı tahlil-K5.DEVAM.md → tahlil-K5.md yazılınca çevrilecek. Sırada: tahlil-K5.md + karar.md → kullanıcı K5 çıkışı.

## 2026-12-10 (yeni oturum): limit açıldı → K5 tahlil/karar deney-tahlilci ile sürdürülüyor (tahlil-K5.md + karar.md). Sonra kullanıcı K5 çıkışı → K6 (IEEEtran İngilizce, eleştiri.docx).

## KULLANICI K5 KARARI (2026-12-10): A/B karması, GEÇTİ ayağı önde (tabanı geçiş + nedeni; gerçekçi gizlemede GF eşit/üstü) + protokol bulgusu; Öz segment-ayrık sayılar; CFT replikasyonu sınırlılık. Sırada K6 brief → /makale-uret (IEEEtran İngilizce; taslak-3 + eleştiri.docx + tahlilci düzeltmeleri).

## 2026-12-10: K6 DEVİR — makale_workspace/ddil-eoir-fuzyon/notes/brief.md + taslak.md (taslak-3 kopyası). Sırada /makale-uret Faz 1.

## 2026-12-10: DANIŞMAN SUNUMU (6 sayfa). Görseller gerçek M3FD val kareleri; örnek tespit scripts/sunum/ornek_tespit.py (val, kurala göre seçim; ir_karartma 40 kare: dual 15/466, H01 220/466). Yazarlar: Küçükay*, Abbaszadi. Sunum sonrası /makale-uret.

## 2026-12-10 — H16 (K5 sonrası, KEŞİFSEL, yalnız val) — kullanıcı onaylı
Kullanıcı sorusu: "siyah dolgu daha başarılıysa alıcı bozuk bloğu siyah kabul etsin". Disiplin: ön-kayıt `hipotezler/H16.md`, test kilidi AÇILMAZ, Holm dışı.
İlk iki kalem: (1) kart + beklenti `kuyruk/k4-h16.beklenti.json`; (2) H05 s0–s2 × zamansal kopya T (`scripts/analiz/h16_kasitli_siyah.py`).
k4-h16 BİTTİ 3/3 (20:41) → H16 ÖLDÜ (Δ_K −0.60, 1/3). Kalem 3 (kodek-kapalı siyah) koşulmaz. Makaleye: Ek A satırı + Tartışma cümlesi.
2026-12-10 KULLANICI: H16 Ek A'ya eklendi. Yeni keşifsel test YOK (kodek QP duyarlılığı, bayat kopya eşiği rafta); hakem/danışman isterse açılır. Sunum sonrası bakılacak.

## 2026-12-11: SUNUM REVİZYONU (taslak/sunum eleştirisi.txt) — artifact sürüm 1796937774-552a
Tüm M3FD sayıları tek alt kümeye (tam test 831, mAP50) çekildi: genelleme M3FD sütunu 17.4→26.4 yerine 23.3→36.6 (+13.3), CFT 33.5→44.9 (+11.4); seg456 (+9.0/+8.3) alt not. Farklar ekrandaki yuvarlanmış değerlerden (LLVIP +9.9, FLIR CFT +13.9). Kayıpsız bedel fikir slaytına (47.9→51.1; CFT 61.0→61.5). Test grafiği çubuk grafiğe döndü + gerçek çözücü (H05 40.6 / H01 42.0, s0). 40 kare kuralı kapak+sonuç'ta açık; tek kare "en büyük fark" olarak etiketlendi. Geç füzyon +4.7 fayda slaytında kart. CFT replikasyon nedeni + sınıf eşleme konuşmacı notlarında. Kâhin maske slaytlardan çıkarıldı (notlarda).
