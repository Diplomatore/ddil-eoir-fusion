# OKU-BENİ — K3 rakip koşumları Colab Pro'da (L4) nasıl çalıştırılır

*DDIL EO/IR güvenilirlik füzyonu · rakip-kurucu · 2026-11-26.* Bu dosya senin (kullanıcının) yapacağın adımları
sırasıyla anlatır. Kodda ya da defterde hiçbir şeyi değiştirmen gerekmez.

## 0. Drive'da ne olmalı

Bilgisayardaki Drive for desktop klasörü ile Colab'ın gördüğü yol aynı klasördür:

| Bilgisayarda | Colab'da |
|---|---|
| `<DRIVE_KOK>\DDIL-eoir-guvenilirlik-fuzyon\` | `<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/` |

Şef bu klasöre aşağıdaki dosyaları (ve bu OKU-BENI.md'yi) kopyaladı. Senin bir şey yapman gerekmiyor, yalnızca
eşitlemenin bittiğini kontrol et (Drive simgesinde "güncel" yazmalı):

- `k3-paket.zip`: kod paketi (~140 MB, içinde CFT ön-eğitim ağırlığı da var). Defter ilk hücrede açar.
- `k3_baseline.ipynb`: 1. defter, kuyruk `k3-yolo` (çift-akış YOLOv8n + yalnız-RGB + yalnız-IR).
- `k3_cft.ipynb`: 2. defter, kuyruk `k3-cft` (CFT).

**Boş yer:** Drive'ında en az **~10 GB** boş yer olsun (M3FD 6,1 GB + koşum çıktıları ve `best.pt` ağırlıkları
~2 GB). LLVIP/FLIR'ı da alacaksan (adım 4) onların boyutu kadar daha gerekir.

## 1. (Önerilir) M3FD'yi Drive'ına bir kez kopyala

Defter M3FD'yi önce kendisi `gdown` ile Drive'ına indirmeye çalışır. Google bu paylaşılan dosyada sık sık
"Too many users have viewed or downloaded this file" kotası verir; LLVIP'te yerelde bu oldu. Uğraşmamak için
elle kopyalamak daha güvenli:

1. Tarayıcıda M3FD klasörünü aç: <https://drive.google.com/drive/folders/1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6>
2. `M3FD_Detection.zip` dosyasına sağ tıkla → **Kopyasını oluştur**. Kopya, Drive'ım'ın köküne
   "`M3FD_Detection.zip` kopyası" (ya da "Copy of ...") adıyla gelir.
3. Kopyayı **Drive'ım > yz > DDIL-eoir-guvenilirlik-fuzyon > data > raw** klasörüne taşı (klasör yoksa oluştur)
   ve adını tam olarak **`M3FD_Detection.zip`** yap.
4. Boyutu 6.117.900.029 bayt (≈5,7 GiB) olmalı. Defter SHA256'yı ayrıca doğrular, tutmazsa durur.

Bu adımı atlarsan defter `gdown` ile dener; kotaya takılırsa ekrana aynı talimatı yazıp durur. Talimatı uygulayıp
defteri baştan çalıştırman yeterli.

## 2. İki defteri iki ayrı sekmede başlat

Colab Pro aynı anda 2 oturuma izin veriyor; iki kuyruk birbirinden bağımsız, aynı anda koşabilir.

Her iki defter için:

1. Drive'da defter dosyasına çift tıkla → "Birlikte aç: Google Colaboratory".
2. **Çalışma zamanı > Çalışma zamanı türünü değiştir > Donanım hızlandırıcı: L4 GPU** → Kaydet.
   (Defter L4 değilse kendiliğinden durur. Başka GPU'da ölçüm yapılmaz, çünkü bütün koşumlar aynı donanım
   sınıfında olmalı.)
3. **Çalışma zamanı > Tümünü çalıştır**.
4. İlk hücrede Drive izni sorulur → hesabını seç, izin ver.
5. **Sekmeyi açık tut.** Colab Pro'da arka planda yürütme yok; tarayıcı/bilgisayar uykuya geçerse oturum
   kopabilir. Bilgisayarın uyku ayarını koşum boyunca kapat.

Tahmini süreler (L4; kesin değer ön-uçuş aşamasında ölçülür):

| defter | kuyruk | koşum | tahmini L4 süresi |
|---|---|---|---|
| `k3_baseline.ipynb` | `k3-yolo` | 17 (3 duman, 4 ön-uçuş, 1 kalibrasyon 300 ep, 9 tam 100 ep) | ≈ 9–12 saat |
| `k3_cft.ipynb` | `k3-cft` | 6 (1 duman, 2 ön-uçuş, 3 tam 100 ep) | ≈ 11–14 saat |

İkisi paralel koşarsa duvar saati ≈ 12–14 saat sürer, harcanan L4 saati ise ikisinin toplamıdır (≈ 21–25).

## 3. Ne zaman ne yapmalı

- **Normal bitiş:** son hücre (6) bir sonuç zip'i yazar: `k3-yolo_sonuc.zip` / `k3-cft_sonuc.zip`, Drive'da
  `yz/DDIL-eoir-guvenilirlik-fuzyon/` altında. Tarayıcı indirmeyi de dener. Bu zip'leri bilgisayarda
  `deney_workspace\DDIL-eoir-guvenilirlik-fuzyon\colab\gelen\` altına koy (**açma**, şef açar) ve şefe haber ver.
- **Oturum koptu / sekme kapandı:** defteri yeniden aç, yine **Tümünü çalıştır**. Hücre 5 "kuyruk önceden
  başlamış" der ve kendini atlar; hücre 5b yalnız bitmemiş koşumları yeni bir devam kuyruğunda sürdürür.
  Bitmiş koşumlar tekrar koşmaz.
- **"AŞAMA k kapısı GEÇEMEDİ" / "rc=3":** bu bir arıza değil, ön-kayıtlı güvenlik kapısıdır (örneğin CFT'nin
  bir epoch'u 156 saniyeyi aşarsa bütçe gereği tam koşum başlamaz). Hücre 6 zip'i yine de yazar; zip'i şefe
  getir. Defteri yeniden çalıştırma.
- **Kırmızı hata (assert / Traceback):** ekranın görüntüsünü al ya da hücre çıktısını kopyala, şefe getir.
  Kodu düzeltmeye çalışma (rakip kodu değişmez kuralı var).

## 4. LLVIP ve FLIR (K5'e kadar gerekli; şu anki K3 koşumlarını bloklamaz)

Bu iki veri seti yalnız en sondaki sıfır-atış (OOD) testi içindir. Lisans koşullarını 2026-11-23'te kabul ettin
(akademik kullanım, yalnız test bölmesi). Yerelde `gdown` Drive kotasına takıldığı için tarayıcıdan almak gerekiyor:

1. LLVIP: <https://drive.google.com/file/d/1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv/view> → sağ üstteki **⋮** menüsü →
   **Kopyasını oluştur**.
2. FLIR-aligned: <https://drive.google.com/file/d/1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y/view> → **Kopyasını oluştur**.
3. İki kopyayı da **Drive'ım > yz > DDIL-eoir-guvenilirlik-fuzyon > data > raw** altına taşı ve adlarını
   **`LLVIP.zip`** ve **`FLIR_aligned.zip`** yap.

"Kopyasını oluştur" seçeneği görünmüyorsa ya da dosya açılmıyorsa (paylaşım kaldırılmış olabilir) şefe söyle;
uydurma bir alternatif kullanılmaz, kaynak yeniden aranır.

## 5. Yapmaman gerekenler

- Defter hücrelerini değiştirme ya da tek tek, sırasız çalıştırma (her zaman **Tümünü çalıştır**).
- Aynı defteri iki sekmede açıp ikisini birden çalıştırma: aynı kuyruk iki kez koşar.
- L4 dışında bir GPU seçme.
- `runs/` klasöründen dosya silme. Kopan oturumun devamı oradaki damgalara bakar.
