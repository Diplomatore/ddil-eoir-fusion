# DDIL / Sensör Bozulması Protokolü (`scripts/bozulma.py`, sürüm `bozulma-v1`)

*Yazan: rakip-kurucu (K3) · 2026-11-23 · Bu belge K3 koşumlarından ÖNCE yazıldı; senaryo/şiddet değişikliği = yeni sürüm
adı + yeni kuyruk (eski koşumlarla karıştırılmaz).*

## 1. İlke
- **Bozulma yalnız değerlendirmede.** Rakipler (CFT, YOLOv8 dual/RGB/IR) TEMİZ veriyle, resmî protokolle eğitilir.
  "Aynı bozulma artırmasıyla eğitilmiş rakip kolu" (orkestrasyon notu, deney-sozlesmesi ilke 4) K4'te ayrı koldur.
- **Tek fonksiyon.** `bozulma.boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)` hem CFT hem YOLOv8 hem K4 varyantlarının
  değerlendirmesinde çağrılır (`scripts/rakip_degerlendir.py`). Başka bozulma kodu yoktur.
- **Deterministik ve modelden bağımsız.** RNG = `SeedSequence([bozulma_seed, senaryo_kodu, goruntu_id])`;
  `bozulma_seed` eğitim seed'inden BAĞIMSIZDIR (varsayılan 0) → her model ve her eğitim seed'i, her görüntüde
  **bit-bit aynı** bozulmuş girdiyi görür (eşleştirilmiş karşılaştırma). Öz-test: `python scripts/bozulma.py --oztest`.
- **Uygulama noktası = model girdi ölçeği.** Görüntü önce rakibin kendi doğrulama yeniden-boyutlamasıyla uzun kenarı
  `imgsz` (640) olacak şekilde küçültülür, SONRA bozulur, sonra letterbox dolgusu eklenir. Böylece piksel ölçekli
  parametreler (σ, şerit yüksekliği) Michaelis vd. (2019) COCO-C'deki ~640 px girdiye göre tanımlıdır; 1024×768
  M3FD karelerine doğrudan uygulansaydı küçültme gürültüyü ~1,6× sönümleyip şiddeti düşürürdü.

## 2. Senaryolar ve şiddet gerekçesi

| # | senaryo | modalite | uygulama | şiddet | gerekçe / kaynak |
|---|---|---|---|---|---|
| 0 | `temiz` | — | — | — | referans |
| i | `rgb_karartma` | RGB | tüm pikseller 0 | tam | DDIL: EO bağlantısı/sensörü düştü. §6 kanal kararması (FlexibleFusion p_d=1: CFT FLIR 78.7→35.0, [zhao_2026_flexiblefusion] T3) |
| i | `ir_karartma` | IR | tüm pikseller 0 | tam | DDIL: IR bağlantısı düştü; tavan kuralı 1'in uygulandığı senaryo |
| ii | `paket_kaybi_p30` | RGB **veya** IR (görüntü başına seed'li yazı-tura) | 16 satırlık yatay dilimlerin tam %30'u (rastgele seçilmiş) 0 | p=0.30 | Konu kartı "%30–50 paket kaybı". 16 satır = H.264/JPEG makroblok/MCU satırı; bir RTP paketi tipik olarak bir veya birkaç dilim taşır, kayıp dilim çözücüde boş/siyah kalır (hata gizleme yok = en kötü durum) |
| ii | `paket_kaybi_p50` | RGB veya IR | dilimlerin %50'si 0 | p=0.50 | aynı; tavan kuralı 2 (tutma >%95 şüpheli) bu senaryoda |
| iii | `gurultu` | RGB **ve** IR (bağımsız) | Gauss, [0,1] ölçekte σ=0.18 | COCO-C şiddet 3/5 | `imagecorruptions.gaussian_noise` c=[.08,.12,**.18**,.26,.38]; [michaelis_2019_robustdet], [hendrycks_2019_imagenetc]. Elektronik/düşük ışık gürültüsü iki algılayıcıda da olur |
| iii | `bulaniklik` | RGB ve IR | Gauss bulanıklığı σ=3 px | COCO-C 3/5 | `gaussian_blur` c=[1,2,**3**,4,6]; platform titreşimi/odak kaybı iki algılayıcıyı birlikte etkiler |
| iii | `sis` | **yalnız RGB** | Hendrycks sis (plazma fraktalı, seed'li) c=(2.5, 1.7) | COCO-C 3/5 | `fog` c[2]; LWIR sis/pus içinden görece iyi geçer → IR temiz bırakılır (simetrik olmayan bozulma; güvenilirlik ağırlıklandırmasının test edildiği tür) |
| iii | `ir_kontrast_kaybi` | **yalnız IR** | (x−ort)·0.2+ort | COCO-C 3/5 | `contrast` c=[.4,.3,**.2**,.1,.05]; IR'da kontrast bozulması en etkili tür [medeiros_2026_wiseod]; termal geçiş (thermal crossover) benzetimi |

**Neden tek şiddet (3/5)?** Michaelis vd. 5 şiddetin ortalamasını alır; bütçe (25 L4-sa) 9 senaryo × 5 şiddet × 13 koşum
değerlendirmesine izin verse de raporlanacak tablo boyutu ve K4 eleme maliyeti için orta şiddet seçildi. Orta şiddet,
"standart dedektörler bozulmada temiz performansın %30–60'ına düşer" [michaelis_2019_robustdet] bandını üreten
kademedir. Şiddet taraması (1–5) gerekirse K3.5'te kayıtlı ağırlıklarla yeniden-değerlendirme olarak yapılabilir
(`rakip_kos.py --sadece-degerlendir`), yeni eğitim gerekmez.

**Neden paket kaybında hangi modalitenin düştüğü rastgele?** DDIL bağlantısında iki akış ayrı kanallardan gelir;
hangisinin paket kaybettiği önceden bilinmez. Model hangi modalitenin bozulduğunu girdiden çıkarmak zorundadır —
"güvenilirlik ağırlıklı füzyon" tezinin sınandığı durum budur. Görüntü başına düşen modalite `preds_*.json.gz`
meta bilgisinde değil, `eval_ozet.json → senaryo.<s>.dusen_modalite` sayaçlarında kaydedilir; görüntü-bazlı
liste `boz(...)` yeniden çağrılarak (deterministik) birebir üretilebilir.

## 3. Bozulma-ortalaması metrikler (mCE benzeri)
`bozulma.ozet_metrikleri` (metrics.json'a yazılır; tüm mAP'ler yüzde):

- **mPC** `val_map50_bozulma_ort` = (1/8) Σ_{c∈8 bozulma} mAP50_c — Michaelis vd. (2019) "mean performance under
  corruption"ın tek-şiddet hâli. **Konu kartındaki "bozulma-ortalaması mAP50" ve K4 durma kuralı bu sayıdır.**
- **rPC** `val_rpc` = mPC / mAP50_temiz — göreli dayanıklılık.
- Alt ortalamalar: `val_map50_ddil_ort` (karartma ×2 + paket kaybı ×2) ve `val_map50_foto_ort` (gürültü, bulanıklık,
  sis, IR kontrast).
- Senaryo başına `val_tutma__<s>` = mAP50_s / mAP50_temiz (tavan kuralı 2'nin metriği).
- **mCE (Hendrycks & Dietterich 2019 uyarlaması)** koşum içinde değil, karşılaştırmada hesaplanır (referans gerekir):
  CE_c(f) = (100 − mAP50_c(f)) / (100 − mAP50_c(ref)), mCE(f) = (1/8) Σ_c CE_c(f), **ref = dual-stream YOLOv8n,
  temiz eğitim, aynı seed kümesi ortalaması** (AlexNet'in yerini alır). mCE < 1 → referanstan dayanıklı.
  Hesap: K3.5/K4 tahlilinde leaderboard üzerinden (`val_map50__<s>` anahtarlarından).

## 4. Sabit güven eşiğinde yanlış-pozitif
`val_fp_sayisi`, `val_fppi` (= FP / görüntü), `val_duyarlilik_c25`: güven ≥ 0.25 (Ultralytics predict varsayılanı),
IoU ≥ 0.5, sınıf-duyarlı açgözlü eşleme; her senaryo için `val_fppi__<s>`. M3FD için standart FPPI protokolü yok
(literatur-cipa.md §5) → eşik bu belgede ön-kayıtlıdır.

## 5. Değişmezlik denetimi
`bozulma.py --oztest`: aynı id → aynı çıktı; farklı id → farklı çıktı (rastgele senaryolarda); karartmada hedef kanal
tamamen 0 ve diğer kanal aynen; paket kaybında satır oranı hedef ±0.02 ve RGB/IR seçim oranı 0.4–0.6; `temiz` girdiyi
değiştirmez. Görsel örnek: `python scripts/bozulma.py --ornek <rgb.png> <ir.png> --cikti <klasör>`.

## Ek senaryolar — dolgu duyarlılığı (H11, 2026-12-08; kullanıcı onaylı protokol eki)

`EK_SURUM = "bozulma-ek-dolgu-v1 (2026-12-08)"`. `EK_SENARYOLAR`: `paket_kaybi_p30_gri`, `paket_kaybi_p50_gri`, `paket_kaybi_p30_satir`,
`paket_kaybi_p50_satir`. **`SENARYOLAR`'a girmez.** mPC, DDIL ve paket ort. tanımları ile sıfır dolgulu ana senaryolar değişmez
(eski↔yeni bayt-aynılık testi: `scripts/analysis/h11_bayt_ayni.py`). Ek senaryo, ana senaryonun RNG'sini (`_rng(seed, ana, id)`) ve aynı çekiliş
sırasını kullanır, yalnız kayıp şeridin dolgusu değişir. **Gri:** bütün kayıp pikseller 128. **Satır:** kayıp şeridin her satırı, üstündeki son
sağlam satırın kopyası. En üstteki kayıp şerit(ler)de altındaki ilk sağlam satır kullanılır. Değerlendiricide seçmeli:
`rakip_degerlendir.py --ek-senaryolar hepsi` (ya da adlarıyla `--senaryolar` içinde). Ek değerler eğitim koşumlarının `metrics.json`'ına ve
leaderboard'a yazılmaz. Gerekçe ve kapsam: `hypotheses/H11.md`.

## Ek senaryo — zamansal kopya (H14, 2026-12-09; kullanıcı onaylı protokol eki)

`EK_SURUM = "bozulma-ek-dolgu-v2 (2026-12-09; v1 gri/satir bayt-aynı + H14 zaman)"`. `EK_SENARYOLAR`'a `paket_kaybi_p30_zaman`,
`paket_kaybi_p50_zaman` eklendi. **`SENARYOLAR`'a girmez**; mPC/DDIL/paket tanımları değişmez. v1'in 4 senaryosu ve 9 ana senaryo val'in 420
karesinde eski↔yeni bayt-aynı (`scripts/analysis/h14_asama0.py bayt`, koşum `runs/20261209-085818_h14a0_bayt_s0`). **Zaman:** kayıp şeridin
pikselleri, aynı modalitede komşu karenin (aynı EME video segmentinde M3FD kimliği bir önceki val karesi; segmentin ilk karesinde bir
sonraki) model ölçeğindeki konumdaş pikselleri. Eşleme `data/splits/m3fd_sahne_val_komsu.json` (yalnız kimlik + segment; DONDURULDU, sha256
`1d9a620e…`). Komşu temiz alınır (basitleştirme). Komşu görüntüyü değerlendirici sağlar (`bozulma.zaman_kaynagi_ayarla`;
`rakip_degerlendir.py --komsu-esleme`); kaynak yoksa `RuntimeError`. `--ek-senaryolar hepsi` H11'in 4 senaryosu olarak kalır (`EK_H11`);
zaman yalnız adıyla istenir. Colab paketi bu dosyanın k4b sürümüne pinlidir (değişmedi). Gerekçe: `hypotheses/H14.md`.
