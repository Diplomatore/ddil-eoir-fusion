# K5 Finalist Listesi — DONDURULDU (test kümesinde BİR KEZ değerlendirilecek model × seed)

*deney-yürütücü · 2026-12-09 · sürüm `k5-finalist-v1`. Makine okunur eşi: `scripts/k5/k5_modeller.py` (aynı içerik; köprü
`scripts/k5/k5_degerlendir.py` yalnız oradaki anahtarları kabul eder).*
*Körlük: test kümesinde (M3FD sahne/test 831, LLVIP test 3.463, FLIR align_validation 1.013) hiçbir model çıkarımı, metrik ya da
etiket incelemesi yapılmadı. Bu liste val etiketlerine (kart tahlilleri) ve ön-kayıtlı K5 planına (ONCELIK K.8, BUDAMA, kullanıcı kararları
2026-12-08/09) göre yazıldı. Test kimlik listeleri (segment-ayrık, test komşu) yalnız kare kimliği + EME segment numarasından üretildi.*

## 0. Kurallar (bağlayıcı)
1. **Listede olmayan model / seed / senaryo teste giremez**; sonradan ekleme YOK. Değişiklik ancak kilit açılmadan önce, yeni sürüm +
   gerekçe ile (aşağıda "Değişiklik günlüğü"); kilit belirteci (`queues/K5_TEST_KILIDI.json`) bu dosyanın, `k5-finalistler.json`'un (ağırlık sha256'ları) ve `k5_modeller.py`'nin
   sha256'sını taşır → dosya değişirse köprü testi AÇMAZ.
2. Test bir kez (D1): aynı model × bölüm × senaryo için ikinci test koşumu yok. Arıza (rc≠0) durumunda yalnız aynı komutun tekrarı,
   arıza tablosuna yazılarak.
3. **Kararlar val'de verildi ve değişmez** (TUT/ÖLDÜR/DESTEKLENDİ etiketleri). Testteki p ve GA'lar ayrı raporlanır; val Holm ailesi
   ({H05, H07, H14}) testte yeniden hesaplanmaz (ONCELIK K.8 madde 6). Testte aşağıdaki §5 aileleri geçerli.
4. Seed kümesi bütün eğitilmiş modellerde {0, 1, 2} (M5). DAMSDet ve GF eğitimsiz (deterministik, n = 1 satır; GF n = 3, uzman seed'leri
   eşli).
5. Cihaz (v2, 2026-12-09 ~14:30 şef/kullanıcı süre kararı): **M3FD test model satırları + H13 kâhin + OOD → Colab L4** (FP32, hepsi aynı L4,
   `--paralel N` eşzamanlı çıkarım; sonuç-nötr: yerel ölçümde N=1/2/3 eşzamanlı aynı mAP); **H15 kodek tablosunun tamamı (+ DAMSDet kodek) ve
   DAMSDet (Paddle) → yerel GTX 1650** (kodek: pinli FFmpeg ikilisi yalnız yerelde; kodek tablosu kendi içinde karşılaştırılır). Bir tablodaki
   satırlar tek cihazda; tablolar arası (ör. kodek ↔ model) yalnız betimleyici. Cihazlar arası fark ≤ 0.13 mAP (H11 d1/d2/d4).
6. Bozulma seed'i 0, `scripts/bozulma.py` (bozulma-v1 + ek-dolgu-v2) bütün modellerde aynı; bozulma model-girdi ölçeğinde.

## 1. Finalist tablosu (36 eğitilmiş model + GF + DAMSDet)

| grup | anahtar (seed 0/1/2) | koşum kimlikleri | ağırlık | val özeti (n=3; temiz / mPC / DDIL) | neden finalist | M3FD test senaryoları | OOD |
|---|---|---|---|---|---|---|---|
| Taban dual (YOLOv8n orta-füzyon) | `dual_s{0,1,2}` | 20261206-145017 / -170559 / -192142 | best.pt | 32.67 / 15.28 / 15.16 | K3 tabanı; bütün Δ'ların referansı | tam (15) | ✔ |
| RGB-only | `rgb_s*` | 20261206-133058 / -154644 / -180202 | best.pt | 25.88 / 12.98 / 12.96 | R2(c) zorunlu taban; GF uzmanı | tam (15) | ✔ |
| IR-only | `ir_s*` | 20261206-141059 / -162645 / -184217 | best.pt | 31.83 / 15.40 / 17.36 | R2(c) zorunlu taban; GF uzmanı | tam (15) | ✔ |
| GF (eğitimsiz geç-füzyon) | rgb_s*+ir_s* eşli | — (preds'ten) | — | `gec_fuzyon_tabani.json` | K4 güçlü kol (H01 GF-ALTI kararı) | tam (15) — rgb/ir preds'ten | ✔ |
| H01 modalite-dropout (TUT) | `h01_s*` | 20261207-044840 / -054530 / -064208 | best.pt | 35.03 / 21.12 / 24.17 | K4 tur 1 TUT; makalenin ana dayanıklılık sonucu | tam (15) | ✔ |
| H02 uzamsal kapı (ÖLDÜR, negatif) | `h02_s*` | 20261208-051836 / -121144 / -131106 | best.pt (+ `h02_spatial_gate.moduller`) | 35.59 / 21.06 / 23.85 | negatif bulgunun testte görünmesi (n=3 var) | dolgu (13) | ✗ kapsam dışı |
| H05 dilim dropout (ÖLDÜR (vi), negatif) | `h05_s0` + `h05_s{1,2}` | 20261208-100019 + **k4-h05b'den kural ile** | best.pt | s0: 34.28 / 22.97 / 28.07 | sıfır-imza örnek olayı; BUDAMA §2 geri dönüşüyle n=3 | dolgu (13) | ✗ kapsam dışı |
| H07 Kol N (RGB dalı COCO, dropout yok) | `h07N_s*` | 20261208-210145 / -215730 / -225228 | best.pt | 38.22 / 19.05 / 18.30 | H07 2×2 hücresi (DESTEKLENDİ, keşifsel) | ana (9) | ✗ kapsam dışı |
| H07 Kol D (RGB COCO + dropout) | `h07D_s*` | 20261209-014541 / -043907 / -053808 | best.pt | 38.20 / 24.33 / 28.48 | H07 2×2 hücresi | ana (9) | ✗ kapsam dışı |
| H07 tanı kolu (RGB-only COCO) | `h07tani_s*` | 20261208-234737 / 20261209-002655 / -010612 | best.pt | 35.33 / 18.82 / 19.30 | H07 baskınlık tanısı + COCO itirazı kontrolü | ana (9) | ✗ kapsam dışı |
| H07 sıfırdan hücreleri | = `dual_s*`, `h01_s*` | (yukarıda) | | | 2×2'nin diğer iki hücresi | | |
| CFT taban | `cft_s*` | 20261207-081613 / -124014 / -170535 | best.pt | 41.70 / 21.10 / 21.33 | R2 rakip 2; replikasyon çıpası testte (68.2 ± 2) | ana (9) | ✔ |
| H04 Kol A (CFT + dropout, TUT) | `kolA_s*` | 20261207-220321 / 20261208-000219 / -020110 | **last.pt** (kart birincil) | 40.45 / 24.84 / 28.57 | genellik (ikinci mimari) | dolgu (13) | ✔ |
| H04 Kol B (CFT ince ayar, kontrol) | `kolB_s*` | 20261207-230312 / 20261208-010208 / -030047 | **last.pt** | 39.34 / 20.39 / 20.69 | H04 karar ebeveyni | dolgu (13) | ✔ |
| DAMSDet (dış rakip, yayımlı ağırlık) | — | — | m3fd_best_model.pdparams (sha e1a37c64…) | val'de KULLANILMAZ (ağırlık gördü) | R8 dış rakip, eğitimsiz | tam (15) ortak geometri + resmî geometri temiz | ✔ (yerel) |

H05 s1/s2 kimlik kuralı (önceden): `config.json` varyant `yolov8_dual_md_dilim`, seed 1/2, kuyruk adı `k4-h05b*`, `.done` rc = 0,
**tek eşleşme**. k4-h05b zip'i yerele işlenmeden H05 satırları koşmaz (`bul` DUR). k4-h05b aşama kapısında durursa H05 testte n = 1
kalır ve "n=1, tanısal" diye yazılır (yeni seed eklenmez).

**OOD kapsamı (şef kararı 2026-12-09 ~14:30):** OOD yalnız katman A (dual, RGB, IR, GF, H01, CFT, Kol A, Kol B; + DAMSDet). H02/H05/H07 OOD'de **kapsam dışı** — gerekçe: negatif (H02, H05) ve keşifsel (H07) kartlar; bu kartların OOD iddiası yok, T2 ailesinde yer almıyorlar. M3FD testinde üçü de değerlendirilir.

**Çıkarılanlar (gerekçe):** H03/H06/H08/H10/H12/GF-blok koşulmadı (BUDAMA.md). H09/H09b/H13b/H14 eğitimsiz analiz kartları (H14 aşama 0'da
AÇILMADI; H13b ETİKETSİZ) → yeni model yok; H13'ün test karşılığı aşağıdaki kâhin satırı. Kalibrasyon/teşhis/duman koşumları finalist
değildir. H07 s3/s4 ve iki-dal-COCO kartı koşulmadı (kullanıcı 2026-12-09 ~10:35).

## 2. Ek satırlar (aynı finalistler, ayrı koşumlar)

| satır | modeller × seed | senaryolar | amaç | not |
|---|---|---|---|---|
| **H11 dolgu** | dual, rgb, ir, H01, H02, H05, Kol A, Kol B (×3) | p30/p50 × {gri, satır} (4) | protokol bulgusu (sıfır dolgu kazancı abartır) testte | `dolgu`/`tam` kümesinin parçası |
| **H14 T (zamansal kopya)** | dual, rgb, ir, H01 (×3) | p30/p50 × zaman (2) | kâhin kazancının gizleme türüne bağlılığı (val'de −0.51) | test komşu eşlemesi `data/splits/m3fd_sahne_test_komsu.json` (val kuralı birebir, donduruldu) |
| **H13 kâhin K0 (yan bilgi)** | H01 ve dual × {noop, K0} × 3 | p30/p50 × {sıfır, gri, satır} (6) | iletim yan bilgisi satırı (rakiplerle AYRI satır, yalnız paket kaybında meşru) | `k5_degerlendir.py kahin` (h13_kahin_dolgu aynen) |
| **H15 gerçek kodek** | dual, H01, rgb, ir, Kol A, Kol B (×3) + H05 s0 | kodek_temiz, p30/p50 × {U, Z(=Z-a), sıfır(kS)} (7) | gerçek H.264 dilim kaybı + FFmpeg gizlemesi testte | test önbelleği `data/kodek_onbellek_test/<boru>` (Kol Z = Z-a, val kararı); CFT taban kodekte YOK (süre; val satırı tanıydı) |
| **H15 × kâhin** | H01 K0 × 3 | kodek U/Z/sıfır × p30/p50 (6) | kodek gizlemesinde yan bilginin değeri | |
| **R5 segment-ayrık** | bütün M3FD test satırları | aynı | ek raporlama | aynı tespit listesinden: `segayrik_train` (456, R5 ön-kayıt, birincil) + `segayrik_trainval` (340, sıkı) |
| **OOD ek** | bütün OOD satırları | 9 ana | sıfır-atış | ana `coco.json` (ortak olmayan GT = yok-sayma) + `coco_cikar.json` (çıkarılmış) ikinci mAP; FLIR'de Bus/Truck→Car duyarlılık satırı |
| **DAMSDet ek** | DAMSDet | ortak geometri × kodek (7) · OOD FLIR/LLVIP (9 ana, ortak geometri, yerel) | H15/OOD satırlarının dış rakip karşılığı | kuyruk `k5-damsdet-v2` |
| **DAMSDet resmî geometri** | DAMSDet | 9 ana | literatür replikasyonu (80.2 ± 2, resmî EvalReader aynen) | ana karşılaştırma = ortak geometri (§6) |

## 3. Metrikler (her satır)
`test_map50` (temiz, ana), `test_map5095`, `test_map50__<senaryo>`, `test_map5095__<senaryo>`, `test_fppi__<senaryo>` (güven ≥ 0.25,
IoU ≥ 0.5; OOD'de ortak sınıf + yok-sayma düzeltmesi), `test_duyarlilik_c25__<senaryo>`, `test_tutma__<senaryo>`,
`test_map50_bozulma_ort` (mPC, 8 bozulma), `test_map50_ddil_ort`, `test_map50_foto_ort`, `test_rpc`, `test_map50_karartma_ort`,
`test_map50_paket_ort` (+ `__gri`, `__satir`, `__zaman`), `test_baskinlik_D` (dual mimariler), sınıf AP50 (`alt_grup`), segment-ayrık ve
`cikar` ekleri, `gecikme_ms` (yalnız bilgi; gecikme iddiası L4 K4 ölçümlerinden), `param_sayisi`, `cihaz`.
**Birincil karar ölçüsü = bozulma ortalaması (mPC) ve DDIL ortalaması** (topic.md korkulukları); temiz mAP50 ikincil ("korundu" iddiası).

## 4. İstatistik
- **Seed-eşli fark** (n = 3, aynı seed): Δ̄ ± sd, eşleştirilmiş t (df = 2, scipy ile env/.venv), işaret tutarlılığı (k/3).
- **Blok-bootstrap %95 GA** (2.000 örnek, yüzdelik): her örnekte blokları yeniden örnekle, üç seed'in Δ'sını ortala.
  - M3FD test: blok = **EME video segmenti** (24 segment; `m3fd_sahne_test_komsu.json` 'segment'). Alt-küme analizi aynı bloklarla.
  - **LLVIP: blok = ardışık kimlik koşusu** (dosya adı sayısal sırasında kimlik boşluğu > 1 yeni blok başlatır; koşu > 50 kare ise 50'lik
    parçalara bölünür). Gerekçe: test karelerinin ≈ %62'si video komşusu (veri-hazırlayıcı); kare-düzeyi bootstrap GA'yı daraltır.
  - FLIR: aynı kural (L = 25; FLIR ADAS ardışık sürüş kareleri). Kimlik sayımı (yalnız adlar): LLVIP 13 koşu → 75 blok; FLIR 111 koşu → 121 blok.
  - Duyarlılık (önceden): LLVIP'te sahne düzeyi (13 koşu) blok-bootstrap ayrıca raporlanır; iki GA çelişirse geniş olan yazılır.
- **Etki büyüklüğü raporu**: GA'nın 0'ı dışlaması + p; MDE (val: DDIL 2.15, mPC 1.2) altında kalan farklar "testte ayırt edilemedi" diye yazılır.
- Val ↔ test karışmaz: val p'leri ve test p'leri ayrı tablolarda.

## 5. Holm aileleri (test; tek yönlü değil, iki yönlü p)
| aile | m | hipotezler (birincil ölçü) | Özet/Giriş'te "testte doğrulandı" koşulu |
|---|---|---|---|
| **T1 — M3FD test ana** | 4 | (1) H01 − dual, DDIL ort · (2) Kol A − Kol B, DDIL ort · (3) H07: ΔD = D(Kol D) − D(Kol N) (baskınlık dönmesi; val'de −0.535) · (4) H11: D_G = Δ_sıfır − Δ_gri, Δ = H01 − dual paket ort. (sıfır dolgu kazancı abartır; val +2.22) | Holm-düzeltilmiş p < 0.05 **ve** blok-bootstrap GA 0'ı dışlar |
| **T2 — OOD korunma** | 4 | H01 − dual DDIL (LLVIP, FLIR) · Kol A − Kol B DDIL (LLVIP, FLIR) | aynı |
| **T3 — yan bilgi / gerçekçi gizleme (betimleyici)** | — | kâhin K0 − noop (paket, gri), H14 T Δ, H15 R_U (H01−dual kodek / sıfır) | Holm yok; yalnız Δ̄ ± GA (val kartlarında olduğu gibi betimleyici) |
| GF karşılaştırmaları (H01 − GF, Kol A − GF) | — | DDIL / paket | betimleyici (asimetri beyanı; GF artırımsız) |
H02/H05 (negatif) ve DAMSDet satırları aile dışı (rakip tablosu / başarısız denemeler).

## 6. DAMSDet bozulma geometrisi (şef isteği "özgün ölçekte, YOLO/CFT ile aynı nokta")
**Ana (karşılaştırma) satırı = ortak geometri**: özgün kare → YOLO borusunun kendi yeniden boyutlaması (uzun kenar 640, 640×480, INTER_LINEAR)
→ `bozulma.boz` (YOLO'nun gördüğü bozuk görüntüyle **piksel düzeyinde aynı** dizi) → DAMSDet'in kendi Multi_Resize'ı (640×640, kübik) →
normalize → model. Kutular özgün piksele `scale_factor` = 640/özgün ile döner. Temiz senaryo da aynı yoldan geçer (bütün senaryolar tek
geometri). **Resmî geometri** (Multi_Resize sonrası 640×640'ta bozulma; D6) temizde literatür replikasyonu (80.2 ± 2) için ayrı satır.
Fark (çift yeniden örnekleme) temiz satırların farkı olarak raporlanır. Uygulama: `damsdet_degerlendir.py --geometri ortak|resmi`.

## 7. D5 açık maddesinin çözümü (H04 best.pt ikincil satırı)
**Öneri ve uygulanan: D5 = YALNIZ VAL duyarlılık satırı, testte yalnız `last.pt`.** v2 (süre kararı): yalnız **s0**, Kol A ve Kol B best.pt, val 420 × 5 senaryo (temiz + DDIL dörtlüsü), kuyruk `k5-yerel-cft` sonu (≈ 15 dk). n=1 → yalnız işaret denetimi, istatistik yok.
Gerekçe: (i) H04 kartı ikincil satırı "seçim kuralı duyarlılığı, karar vermez" diye val üzerinde tanımlıyor (kart 'Ağırlık seçim kuralı'
madde 5; tahlil-H04 §3.4); (ii) testte iki checkpoint değerlendirmek, test görüldükten sonra checkpoint seçimine kapı açar (D1 çatallanması);
(iii) best.pt'ler repo-fitness ile temiz val'de seçildi → val satırı zaten iyimser yönde, D5'in sorusu ("işaret döner mi?") val'de yanıtlanır.
İşaret dönerse kartın kuralı: iki satır da (val) raporlanır, birincil (last.pt) değişmez. Ağırlıklar Drive'dan `runs/<koşum>/egitim/weights_ikincil/best.pt`.

## 8. Şefin vermesi gereken kararlar (bu dosyayı değiştirmez)
1. R5 segment-ayrık tanımı: ön-kayıtlı 456 (yalnız train) — ama 116 kare val segmentleriyle ortak (val model seçiminde ve DAMSDet eğitiminde
   kullanıldı). İkisi de raporlanıyor; Özet'te hangisi? Öneri: 340 (train∪val) sıkı satır birincil, 456 ön-kayıtla uyum için yanında.
2. (v2 çözüldü) Bölüşüm ve süre: Colab L4 `k5-l4` (94 satır, ≈ 11–13 sa, --paralel 3–4) ∥ yerel `k5-yerel-yolo` (17, --paralel 3) +
   `k5-yerel-cft` (9) eşzamanlı ≈ 2.5 sa, ardından `k5-damsdet-v2` (8) ≈ 6.2 sa. Hedef: 10 Aralık 08:00'den önce.
3. (v2 çözüldü) OOD katman B kapsam dışı (yukarıda).

## Değişiklik günlüğü
- 2026-12-09 (deney-yürütücü): k5-finalist-v1, test kilidi KAPALIYKEN yazıldı.
- 2026-12-09 ~14:30 (deney-yürütücü, şef/kullanıcı süre kararı; kilit KAPALI, hiçbir test koşulmadan): OOD katman B kapsam dışı; D5 yalnız s0 (5 senaryo); cihaz bölüşümü v2 (M3FD model + kâhin + OOD → L4; kodek + DAMSDet → yerel). Model × seed listesi DEĞİŞMEDİ.
