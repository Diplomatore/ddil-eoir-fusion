# TEŞHİS — k3-yolo-v3 aşama 2 beklenti İHLALİ (sahne/val mAP50, alt sınırın altında)

*deney-tahlilci, Mod 1b (aşama teşhisi) · 2026-12-07 · girdi: `results/beklenti-k3-yolo-v3-asama2.md`, 9 koşum `runs/20261206-1*_yolov8_{rgb,ir,dual}_s{0,1,2}`,
`queues/k3-yolo-v3.beklenti.json`, `data/data_manifest.md`, `notes/literatur-cipa.md` §2, §4.2, §6, `baselines/DIAGNOSIS-calib-2026-12-06.md`.
**Test kümesine (sahne/test, 831) bakılmadı, değerlendirme yapılmadı.** Uzun koşum başlatılmadı. Yerel GTX 1650'de yalnız 4 kısa değerlendirme yapıldı
(420'şer kare, temiz; toplam ≈2 dk). Betikler `scripts/analysis/`, sayılar `results/analysis/kirilim_ozet.json` ve `results/hata-kirilim.csv`.*

## 0. Sonuç kutusu

| | |
|---|---|
| **Kök neden** | **Kod ya da veri hatası değil.** İki etken birlikte: (1) **gerçek bir sahneler-arası genelleme açığı.** Aynı dual model, eğitimde gördüğü sahnelerden 420 karede **77.87** mAP50 alıyor, görmediği val sahnelerinde **33.26**. Fark ≈45 puan. (2) **Beklentinin kaynağı val'e uymuyor (P2).** Alt sınırlar test bölmesindeki literatür değerlerinden türetilmişti: DAMSDet "val" (bizim kilitli testimiz; karelerin 375/831'i eğitimle ortak segmentte) ve zxSplit (73/73 segment ortak). Bizim val'imiz ise **segment düzeyinde tamamen ayrık** (0/10 segment). Val'in bileşimi de bu açığı mAP'te büyütüyor: nesnelerin %4,4'ünü oluşturan 4 nadir sınıf, sınıf-ortalamalı mAP'in ağırlığının %67'sini taşıyor. |
| **Güven** | **Yüksek, ~%90.** Kod hatası dört bağımsız pozitif kontrolle dışlandı (§2). (a) Aynı kod rastgele bölmede literatürü yeniden üretiyor (82.50, YEŞİL). (b) Rastgele bölmede eğitilmiş ağırlık aynı val karelerinde **83.0** alıyor, eğitimde hiç görmediği 87 val karesinde de **79.9**. Demek ki val görüntüleri, etiketleri ve değerlendirici doğru. (c) Lamp sınıfı sahne görülmüşse öğrenilebiliyor (53.4). (d) Mekanik kurallar birebir tutuyor. Kalan belirsizlik: açığın ne kadarının ölçekten (n, ön-eğitimsiz) ve ne kadarının bölmeden geldiği ayrıştırılmadı. Ayrıştırmak ek eğitim ister ve teşhis için gerekmiyor. |
| **"Beklenti yanlış" sonucu** | Sonuç kısmen doğru, ama sınır **sayısal olarak düzeltilemez**. Tamamen segment-ayrık M3FD val'i için **literatür referansı yok** (cipa §2 ve §4.2: sahne bölmesinde YOLOv8 değeri BULUNAMADI; var olan bütün değerler segment paylaşan test kümelerinde). Eşik gevşetilmesini önermiyorum. Önerim §5'te: val aşamasındaki mutlak aralık kuralı "kaynak-dağılım uyumsuz" diye kayda geçsin; val kapıları mekanik ya da ölçülmüş-taban kurallarına dönsün; literatürle karşılaştırma K5'e, test kümesine kalsın. |
| **Yeniden koşum** | **Gerekmiyor.** 9 koşum geçerli taban olarak kullanılabilir. Kayıt kapanışı kullanıcı onayı ister (protokol). |
| **ACİL yan bulgu** | **`queues/k3-cft.beklenti.json` aşama 3 aralığı [66.2, 70.2] val_map50 üzerine yazılmış.** Kaynak DAMSDet test değeri 68.2 ve val'e uygulanıyor. Bu teşhise göre CFT val'de bu aralığın çok altında kalacak, yani aynı İHLAL ≈11–14,5 L4-sa harcandıktan sonra çıkacak. **k3-cft başlatılmadan önce** beklenti dosyası düzeltilmeli (koşumdan önce, kaynaklı; gevşetme sayılmaz, çünkü sonuç henüz yok). Replikasyon kapısı (68.2) yalnız test bölmesinde anlamlı. Bu bir kullanıcı kararı (§5.3). |

## 1. Belirti

| kol | n | val mAP50 (seed'ler) | ort ± std | ön-kayıt alt sınır | train420 (s0, görülmüş sahne) |
|---|---|---|---|---|---|
| RGB-only | 3 | 23.92 / 26.45 / 27.28 | 25.88 ± 1.75 | 40 | 71.35 |
| IR-only | 3 | 30.92 / 32.71 / 31.87 | 31.83 ± 0.89 | 35 | 65.50 |
| dual (orta-füzyon) | 3 | 33.26 / 32.42 / 32.33 | 32.67 ± 0.52 | 45 | **77.87** |

Ek bilgi: en iyi epoch 67–100. Val kaybı ep20→100 arasında 0.36–0.63 düşüyor (artmıyor). Çatal içi mAP ep50'den sonra ~33'te yatay (bkz. §3, H6).

## 2. Hata hipotezleri → ölçülebilir test → sonuç

| # | hipotez (beklenti-ihlali §4) | test (bu teşhiste yapıldı) | sonuç |
|---|---|---|---|
| H1 | **Kurulum/sürüm** (cache=ram hatası geri döndü, yanlış pin, close_mosaic) | `kosum_ayar.json`: cache "False", close_mosaic 0, repo_commit 9cc2e208, torch 2.5.1. Aynı köprü + çatal + değerlendirici rastgele bölmede 82.50 verdi (kalib v2, YEŞİL) | **Dışlandı** |
| H2 | **Veri yolu / split / etiket** (val etiketi kayık, RGB–IR eşleşmesi bozuk, yanlış klasör) | **Pozitif kontrol:** kalib v2 ağırlığı (rastgele 8:2'de eğitilmiş) `data/m3fd/sahne/val` üzerinde aynı değerlendiriciyle: **83.01** (`cache/analysis/eval/sahneval_kalib_v2`). Kalib v2'nin eğitiminde hiç olmayan 87 val karesinde **79.94**. Bloklar: B10 **100.0** (sahne modelinde 0.7), B03 96.8 (43.9), B08 88.2 (35.2). K2'de kutu düzeyinde DAMSDet eşleşmesi 27.324/27.324 | **Dışlandı.** Val görüntüleri, etiketleri ve değerlendirici doğru |
| H3 | **Seed bağlanmamış** | Seed'ler farklı ve tutarlı (std 0.52–1.75). `farkli_seedler_farkli` OK | **Dışlandı** |
| H4 | **Metrik hesabı** | preds_*.json.gz'den bağımsız yeniden hesap (COCO eşleşmesi + 101 nokta, `hata_kirilim.py: Eslesme`): 9 koşumda metrics.json'dan 0.26–0.52 düşük. Fark, kayıttaki güven≥0.01 kesiminden geliyor ve beklenen yönde. Çatal içi mAP 34.0 / pycocotools 33.3. Mekanik kurallar: RGB-only `tutma__ir_karartma` = 1.000, IR-only `tutma__rgb_karartma` = 1.000 | **Dışlandı** |
| H5 | **Normalizasyon/istatistik sızıntısı** | Girdi /255, eğitimden istatistik alınmıyor. Sızıntı skoru yükseltirdi, düşürmezdi | **Uygulanamaz** |
| H6 | **Rakip bozulmuş / eğitilmemiş** (yakınsama yok, 100 ep yetmiyor) | train420 (ön-kayıtlı seçim: `random.Random(0).sample(train, 420)`; `scripts/analysis/alt_kume_kur.py`): dual **77.87**, RGB 71.35, IR 65.50. Eğri: val kaybı monoton azalıyor, en düşük ep 55–97. mAP ep50'de 31–34, ep100'de 32–33 (yatay). Kalib v2 aynı kodla ep100'de 76.88, ep300'de 83.05 (rastgele bölme). Sahne val eğrisi ise ep50'den sonra kazanç göstermiyor → 300 ep val açığını kapatmazdı | **Dışlandı** (model öğreniyor, eğitim tamamlanmış). *Tasarım notu:* YOLOv8n ön-eğitimsiz zayıf bir taban. Bu bir hata değil, R3 kararının sonucu (§6) |
| H7 | **Beklenti yanlış-kaynaklı** | Alt sınırların kaynağı: YOLOv7-RGB 69.0 / IR 60.5 (DAMSDet T1, DAMSDet "val" = **bizim kilitli testimiz**, 375/831 karesi eğitimle ortak segmentte). YOLOv5 60.2 / 57.2 (EME T3, zxSplit = her segmentin %70'i train, 73/73 segment ortak). Bizim val: **0/10 segment ortak**, pHash ≤4 oranı %0 (test %3,25) (data_manifest §V5). Bu yapıda literatürde değer **yok** | **Doğrulandı (P2).** Sınır yanlış dağılımdan taşınmış. Ama yerine konacak kaynaklı val değeri yok |
| H8 | **Val bileşimi** (yeni) | Sınıf/boyut/blok kırılımı, §3 | **Doğrulandı** (açığı mAP'te büyütüyor) |

## 3. Kanıt: açık nereden geliyor?

### 3.1 Sahne-genelleme açığı (ana etken)
- **Aynı karelerde, sahneyi görmüş ve görmemiş model** (dual s0, preds düzeyi): kalib v2 83.0, sahne modeli 33.0. Fark 50 puan.
  Görülmüş sahneden rastgele kareler (train420) 77.9 veriyor, görülmemiş sahneler 33.3. Kalibrasyondaki 82.50 ile sahnedeki 32.67 arasındaki fark
  "kod aynı, bölme farklı" farkıdır.
- **Literatürle yön tutarlı:** rastgele ile segment-paylaşımlı bölme arasında aynı YOLOv5'te ~22 puan şişme var (81.9 → 60.2, [zhang_2025_eme] T3).
  Bizim bölmemiz bir adım daha katı (segment paylaşımı hiç yok). Model de daha küçük ve ön-eğitimsiz. Bu yüzden açığın daha büyük olması beklenen yönde.
  **Büyüklük için literatür kaynağı yok.** 45 puan bu çalışmanın ölçümüdür.
- **Modaliteye göre genelleme oranı** (val / train420, s0): RGB 23.9/71.3 = **0.34**, IR 30.9/65.5 = **0.47**, dual 33.3/77.9 = 0.43.
  Görülmüş sahnede RGB > IR (literatürle aynı yön: Wan T11 77.36 > 73.23). Görülmemiş sahnede IR > RGB. Bunun yorumu (hipotez, kanıtlanmadı):
  termal görünüm sahneler arasında daha değişmez, RGB ise sahne dokusunu/rengini ezberliyor. RGB-only kolunun bozuk olmadığını
  train420 = 71.35 gösteriyor.
- **Blok düzeyi** (10 segment; dual seed ort ± std · RGB · IR · kalib v2):

| blok | kare | baskın içerik | dual | RGB | IR | kalib v2 (görülmüş sahne) |
|---|---|---|---|---|---|---|
| B01 00342–385 | 44 | People 44 | 100.0 ± 0 | 58.2 | 100.0 | 100.0 |
| B02 00537–642 | 106 | People 523, Car 666, %42 gece | 79.2 ± 1.3 | 47.9 | 75.7 | 98.2 |
| B03 00655–708 | 54 | Car 348, loş (parlaklık medyanı 78) | 42.0 ± 1.7 | 17.9 | 44.1 | 96.8 |
| B04 01912–934 | 23 | People 46, 400×280 | 55.4 ± 6.2 | 69.3 | 51.1 | 100.0 |
| B05 01935–975 | 41 | People 1.618 (kalabalık) | 57.3 ± 2.4 | 36.4 | 48.9 | 75.9 |
| B06 02553–555 | 3 | Truck 9 | 54.7 ± 7.0 | 42.2 | 60.0 | 75.2 |
| B07 02716–727 | 12 | karışık + Lamp 11 | 19.1 ± 2.4 | 21.4 | 28.4 | 61.7 |
| B08 02970–3048 | 79 | Car 492, Lamp 52 | 33.8 ± 2.5 | 28.7 | 29.8 | 88.2 |
| B09 03313–350 | 38 | Car 258, Lamp 22 | 48.3 ± 2.3 | 35.5 | 45.3 | 50.5 |
| B10 03721–740 | 20 | People 35, Motorcycle 20 (üç tekerlekli) | **0.8 ± 0.3** | 2.1 | 1.3 | **100.0** |

B10, sahne-yeniliğini en temiz gösteren blok. Görsel kontrol (`cache/analysis/gorsel/03730_rgb_ir.jpg`): yakın plan, iki sürücülü bir üç tekerlekli araç.
GT'de sürücüler **yalnız gövde üstü** kutularıyla, araç ise sürücüyü de içeren tam kutuyla etiketli. Model sürücü+aracı kapsayan tek bir People kutusu üretiyor
(IoU < 0.5) ve Motorcycle tahmin etmiyor. Train'de büyük boyutlu motosiklet nesnelerin oranı %4,5, B10'da %66 (§3.2).
Aynı segmentin komşu karelerini görmüş kalib modeli bu blokta 100 alıyor. Yani etiket tutarlı, sahne ve etiket kuralı modele yeni.

### 3.2 Val bileşimi ve boyut kayması (mAP'i büyüten etken)
- **Ağırlık dengesizliği:** val'de People 2.427 + Car 1.827 = 4.254 nesne, yani %95,6. Bus 38 + Motorcycle 38 + Lamp 85 + Truck 37 = 198 nesne (%4,4).
  Bu 4 sınıf mAP'in 4/6'sını (%67) taşıyor. Dual: yaygın iki sınıfın ortalaması **69.6**, nadir dört sınıfın ortalaması **13.6** → 6 sınıf mAP 32.3.
- **Boyut kayması (val ↔ train, nesne oranı):**

| sınıf | val küçük/orta/büyük | train küçük/orta/büyük | kayma |
|---|---|---|---|
| Lamp | 83/2/0 (%97,6 küçük), alan medyanı **112 px²** (h16×w7) | %85 küçük, alan medyanı **270 px²** (h24×w12) | val lambaları 2,4× küçük. 640 girdide ≈4×8 px |
| Motorcycle | büyük **%66** (25/38) | büyük **%4,5** (17/377) | ters yönde: val'de yakın plan üç tekerlekliler (B10) |
| Bus | büyük %11 (4/38) | büyük %56 (291/518) | val otobüsleri uzak |
| Truck | büyük %11 | büyük %24 | — |
| People | küçük %60 | küçük %51 | B05 kalabalığı |

- **Lamp ≈ 1.7 neden?** (`kirilim_ozet.json → lamp`)
  - Val'deki 85 lambanın tamamı 3 blokta (B07 11, B08 52, B09 22) ve hepsi gündüz. Train'de lambalar 13 segmentte, ilk 5 segmentte 982/1.569.
  - Val lamba karelerinin en yakın train karesine RGB pHash medyanı 16, lambalı train karelerine 20. Yakın kopya yok, sahne yeni.
  - Tahminler: 9 koşumda lambaların **%64–93'ünün** yakınında (IoU ≥ 0.1) hiçbir Lamp tahmini yok (güven ≥ 0.01'de bile). IoU ≥ 0.5 eşleşmelerin güven medyanı 0.02–0.03
    (bir koşumda 0.23). Lambalar başka sınıfla da karışmıyor (%0–2). Model bu nesneler için **hiç ateşlemiyor**. TIDE: kaçırma %98.
  - Görsel (`cache/analysis/gorsel/lamp_karsilastir.jpg`): val'deki örnek, uzak ve **yanmayan** bir lamba başlığı (7×13 px). IR'de iz bırakmıyor.
    Train örneği yanan, daha büyük (8×24 px) bir trafik lambası.
  - Sahne görülünce öğrenilebiliyor: train420'de dual Lamp **69.7**, kalib modeli val'de **53.4**.
  - **Sonuç:** Lamp ≈ 2 bir kod hatası değil. Küçük boyut + boyut kayması + IR'de imza yokluğu + yeni sahne bir arada.
    Val, Lamp iyileştirmelerini **göremez** (AP 1.7 ± 1.1, gürültü tabanında).
- **Gündüz/gece etken değil:** val'deki 44 gece karesi (%10,5) tamamen B02'de ve kolay (dual 79.8). Gündüz kareleri 29.5. Train'de gece oranı %8,1.
- **Truck → Car karışıklığı:** dual'de Truck GT'lerinin %52'si Car olarak tahmin ediliyor (ince-taneli sınıf karışıklığı).

### 3.3 Val kaybı eğrisi
Val kaybı (box+cls+dfl) ep20 → ep100 arasında dual 4.29 → 3.90, IR 4.57 → 4.22, RGB 5.26 → 4.79. Monoton yavaş düşüş, **aşırı öğrenme imzası yok**.
Eğitim kaybı ise 3.34 → 2.41. Kalib v2'de ep100'de val ≈ eğitim (2.56 / 2.57), çünkü test kareleri yakın kopya.
Sahnede val–eğitim kaybı farkı ~1.5 ve kapanmıyor. Bu, kalıcı bir dağılım farkının imzası. "Ep20'den sonra yatay" gözlemi mAP için doğru (ep50'den sonra tamamen yatay),
kayıp için yarı doğru (yavaşça düşüyor).

## 4. Soru 2 — Beklenti alt sınırları kaynakla düzeltilebilir mi?

**Hayır, sayısal düzeltme için kaynak yok. Val'de literatür referansı bulunmuyor.**
- Cipa §4.2 ve DAMSDet T1 (arXiv 2403.00326v3, erişim 2026-12-07): sahne bölmesindeki bütün değerler DAMSDet'in 831 karelik kümesinde, yani **bizim kilitli testimizde**.
  Tablo sınıf başına AP vermiyor. Taban ayarları (ön-eğitim, epoch) yazılı değil. Yazarlar M3FD DAMSDet'i COCO ön-eğitimiyle, 50 epoch'ta eğitiyor.
- zxSplit değerleri segment paylaşımlı. Tamamen segment-ayrık M3FD değerlendirmesi literatürde yok (cipa §2 tablosu).
- Val için meşru tek "mekanik/kaynaklı" referanslar, mutlak sayı vermeyen kurallar: tavan kuralları (§6 kural 1 GEÇTİ: dual IR-karartma 9.11 ≤ RGB 25.88+2;
  RGB-karartma 19.53 ≤ IR 31.83+2), mekanik tutma = 1.000 kuralları (GEÇTİ), seed/kol farklılığı (GEÇTİ). Bunların hepsi zaten geçti.
- **Gevşetme YOK:** 45/40/35 değerleri 33/26/32'ye çekilmez. Bu tam olarak çıpa ilkesinin yasakladığı "sonucu geçirmek için eşik oynatma" olurdu.

**Öneri (kullanıcı onayı gerekir, protokol):**
1. `beklenti-k3-yolo-v3-asama2.md` İHLAL kaydı silinmez. Günlüğe "P2: test-dağılımı literatür değerinin segment-ayrık val'e uygulanması; kod/veri hatası dört pozitif kontrolle dışlandı" diye kapanış satırı yazılır (§7).
2. Bundan sonraki **val** kuyruklarında (K4 varyantları) mutlak literatür aralığı kullanılmaz. Yerine **ölçülmüş-taban ve mekanik kurallar** gelir.
   Örnek: "varyant temiz val_map50 ∈ [baseline ort − 3·σ_seed − pratik pay, DAMSDet 80.2]", tavan kuralları, "görülmemiş kadar iyi" eşiği.
   Bunlar literatür referansı değildir ve öyle etiketlenir. Bu 9 koşuma geriye dönük uygulanmaz.
3. Literatürle mutlak karşılaştırma (YOLOv7 69.0/60.5, CFT 68.2) yalnız **K5'te test kümesinde, bir kez** yapılır. O zaman da ölçek, ön-eğitim ve epoch farkı beyanıyla yapılır.
   **Risk notu:** testte de dual YOLOv8n ön-eğitimsiz 100 ep 45'in altında kalabilir. Testin 375 karesi segment paylaştığı için val'den yüksek çıkması beklenir, ama büyüklüğü bilinmiyor.
   Bu durum K5'te protokol farkı olarak açıklanır. Eşik yine değiştirilmez.

## 5. Soru 3 — Val, model seçimi/K4 için yeterli mi?

### 5.1 Ölçülen gürültü
| metrik (dual) | seed ort ± std (n=3) | %80 güçle saptanabilir en küçük etki (n=3'e 3, α=0.05, ≈3.04·σ) |
|---|---|---|
| temiz val_map50 | 32.67 ± 0.52 | **1.6** |
| bozulma ort. (mPC) | 15.28 ± 0.39 | **1.2** |
| DDIL ort. | 15.16 ± 0.44 | 1.3 |
| IR karartma | 9.11 ± 0.33 | 1.0 |
| RGB karartma | 19.53 ± 1.20 | 3.6 |
| paket kaybı p50 | 13.39 ± 1.21 | 3.7 |
| sis / IR kontrast | 29.02 ± 1.15 / 21.98 ± 1.27 | 3.5 / 3.9 |
| Truck AP / Lamp AP | 18.33 ± 4.58 / 1.66 ± 1.05 | 13.9 / (gürültü tabanı) |

- **Eğitim-seed gürültüsü açısından:** K4'te beklenen etkiler (bozulmada +3…+8, cipa §6 V1; dropout/kapı için tek-modalite kaybında +10…+30) **mPC, DDIL ortalaması ve karartma
  senaryolarında rahatça ayırt edilir.** Tek senaryolarda (σ≈1.2–1.4) +3 sınırda, +5 ve üstü güvenli. Temizde ±1 etkiler ayırt edilemez. V1 için zaten temizde fark beklenmiyor.
- **Sahne-örnekleme gürültüsü açısından** (sonuç başka sahnelere genellenir mi; 1.000 bootstrap, dual − IR eşli fark): görüntü-bootstrap SD **≈1.1**,
  **blok (sahne) bootstrap SD ≈2.6** (1.8–3.6). Dual mAP'in kendi blok-bootstrap SD'si ≈7. Yani val'deki farkın 10 sahnenin ötesine genellenmesi
  ancak ≳5 puanlık etkilerde güvenilir. Küçük farklar val'e özgü kalabilir. Son söz K5 testinde (24 segment, 831 kare + R5 segment-ayrık 456 kare).

### 5.2 Seçenekler
| seçenek | bilimsel geçerlilik | hakem riski | L4 maliyeti | kalan bütçeye etkisi (≈23,7 sa; CFT ≈11–14,5) |
|---|---|---|---|---|
| **(a) val olduğu gibi** (R6) | Seed gürültüsü düşük, DDIL metriklerinde yeterli. Val People ağırlıklı ve testten farklı dağılımda. Lamp'ı göremez, nadir sınıflarda kör | Orta. Val raporlanmaz, seçim gerekçesi yazılır. Asıl iddialar testte | 0 | K4+K5'e ≈9–12,7 sa kalır |
| **(b) önceden yazılmış ölçütle sınıf-dengeli/büyük val yeniden seçimi** (yalnız train havuzu) | Nadir sınıf sayısını artırır. Ama lambalar 13 segmentte yoğunlaştığı için (ilk 5'inde 982/1.569) dengeli bir val, **train'den nadir sınıf verisini çeker**. Sahne-genelleme açığı sürer, val mAP muhtemelen yine düşük kalır. İHLAL'i çözmez. Sonuç görüldükten sonra val değiştirmek çatallanan-yollar riski taşır (beyan zorunlu) | Orta-yüksek ("taban sonuçlarından sonra val değişti") | 9 taban yeniden eğitimi ≈ 3×(0,94+0,67+0,65) = **≈6,8** + kurulum/duman ≈0,3 → **≈7,1** (CFT henüz koşmadığından ona ek maliyet yok) | K4+K5'e **≈2,1–5,6 sa** kalır, yani **en fazla 1 K4 kartı** (dual 3 seed ≈2,8 sa). Pratikte K4'ü öldürür |
| (b′) yalnız dual yeniden | Geçersiz. R2 tek-modalite tabanlarını aynı bölmede ister | Yüksek | ≈2,8 | — |
| **(c) seçim metriğini desteklemek** | Gürültü kazancı küçük: dual 5 sınıf (Lamp'sız) std 0.67, People+Car std 0.50, 6 sınıf 0.63 (preds düzeyi). Asıl kazanç **yorumlanabilirlik**: Lamp'ın val'de kör olduğu açıkça yazılır. Birincil metriği şimdi değiştirmek protokol değişikliği olur | Düşük (ikincil olarak eklenirse) | 0 | — |
| **(d) val + ön-kayıtlı karar korkulukları** | K4 kartlarında birincil karar metriği R6'daki "bozulma ortalaması" (mPC/DDIL) olur. TUT için şunlar gerekir: (i) seed-eşli p<0.05 ya da tutarlı yön + pratik marj, (ii) **blok tutarlılığı** (≥7/10 blokta aynı yön ya da blok-bootstrap %95 GA 0'ı dışlar), (iii) Lamp ve nadir sınıflar yalnız tanı amaçlı. Finalistler K5'te 5 seed'e çıkarılabilir (+≈1,9 sa/çift, MDE ×0,77) | Düşük | 0 (5 seed seçeneği ≈+1,9) | — |

### 5.3 Önerim
**(a) + (d), (c) ikincil raporla.** Val değişmez ve yeniden eğitim yapılmaz. K4 kararları mPC/DDIL metrikleri, karartma ve paket kaybı üzerinden verilir.
Bu metriklerde seed gürültüsü düşük (σ 0.3–1.2), §6'da ölçülen boşluklar da büyük (12–17 puan).
(b) bütçeyi tüketiyor ve İHLAL'i çözmüyor. Önermiyorum.
**k3-cft için (kullanıcı kararı, başlatmadan önce):** aşama 3'teki [66.2, 70.2] val aralığı val'de kaynaksız kalıyor. Seçenekler:
(i) Aralık val'den kaldırılır, val aşaması mekanik kurallarla (sonlu, seed'ler farklı, tavan kuralları, epoch süresi) geçer, CFT replikasyonu (68.2 ± 2.0)
**K5'te test kümesinde** tabanların test değerlendirmesiyle birlikte bir kez okunur. Ya da (ii) replikasyon kapısı için test kilidi yalnız CFT tabanına erken açılır
(model seçimi yapılmadığından sızıntı yok, ama M4 "test bir kez" ilkesinden sapma, kullanıcı kararı).
Şef tavsiyem (i). Bu değişiklik koşumdan önce yapıldığı için gevşetme değil, kaynak-dağılım düzeltmesi sayılır.

## 6. Tasarım riski (bilgi; karar değil)
Dual YOLOv8n ön-eğitimsiz bir taban ve görülmemiş sahnelerde 32.7 alıyor. CFT ise COCO ön-eğitimli yolov5l. Val'de CFT, dual'den belirgin yüksek çıkabilir.
Hakem "zayıf tabana kazanç" itirazı (saman adam) yapabilir. K4 kazançlarının **göreli** (bozulma altında, aynı tabana karşı) ve
modalite-dropout + geç-füzyon gibi güçlü kollara karşı raporlanması bu riski azaltır (hata-analizi.md §8). Tabanı ön-eğitimli yapmak R3/bütçe kararıdır.

## 7. Günlük arıza tablosuna satır önerisi
| Tarih | Belirti | Hipotez | Teşhis yöntemi | Kök neden | Düzeltme | Etkilenen koşumlar (geçersiz sayılan) |
|---|---|---|---|---|---|---|
| 2026-12-07 | k3-yolo-v3 aşama 2 İHLAL: val mAP50 dual 32.67 / IR 31.83 / RGB 25.88 < 45/35/40 | H1 kurulum, H2 veri/etiket, H3 seed, H4 metrik, H6 eğitilmemiş rakip, H7 beklenti kaynağı, H8 val bileşimi | Pozitif kontroller: kalib v2 ağırlığı sahne val'de 83.0 (görülmemiş 87 karede 79.9); dual s0 train420'de 77.9; preds'ten bağımsız AP yeniden hesabı (Δ ≤ 0.52); mekanik tutma kuralları 1.000; sınıf/boyut/blok kırılımı | Kod/veri hatası yok. Sahneler-arası genelleme açığı (~45 puan) + test-dağılımı literatür değerinin segment-ayrık val'e taşınması (P2) + val bileşimi (nadir 4 sınıf = nesnelerin %4,4'ü, mAP ağırlığının %67'si; Lamp boyut kayması) | Eşik değişmez. İHLAL "kaynak-dağılım uyumsuz" diye kapanır (kullanıcı onayı). K4 val kapıları ölçülmüş-taban ve mekanik kurallarla yazılır. k3-cft aşama 3 aralığı başlatmadan önce düzeltilir | **Yok.** 9 koşum geçerli taban |

## 8. Tekrar üretim
```
PY=env/.venv/Scripts/python.exe ; export PYTHONIOENCODING=utf-8
$PY -I scripts/analysis/alt_kume_kur.py --ws . --n 420 --seed 0 --cikti cache/analysis/train420   # ezber alt kümesi (yalnız train)
bash scripts/analysis/kos_ezber.sh                      # train420 × {dual,rgb,ir} s0 + kalib v2 × sahne/val (temiz; GTX 1650 ≈2 dk; best.pt Drive'dan cache/analysis/agirlik/)
$PY -I scripts/analysis/hata_kirilim.py --ws .          # → results/hata-kirilim.csv, results/analysis/{kirilim_ozet.json, goruntu_meta.csv}
$PY -I scripts/analysis/blok_kalib_ve_gorsel.py --ws . --kareler 3730,3000,3330   # blok × kalib v2, görseller
$PY -I scripts/analysis/iou_duyarlilik.py --ws .        # AP@0.3/0.5/0.7
```
