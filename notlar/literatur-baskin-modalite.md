# Hedefli yenilik taraması: baskın modalite ve modalite-dropout

*Hazırlayan: literatür-araştırmacısı. Tarih: 2026-12-08. Tüm URL'lere erişim tarihi 2026-12-08.*
*Yeni künyeler `notlar/baskin-modalite.bib` dosyasında. Köşeli parantezli anahtarlar o dosyaya, `cekirdek:` önekli olanlar `references-cekirdek.bib` dosyasına ait. `literatur-cipa.md` değiştirilmedi.*
*Bu notta kaynaklı her sayı tablo numarasıyla verildi. "Proje içi" etiketli sayılar bu projenin kendi `sonuclar/` dosyalarından alındı ve bu notta yeniden hesaplandı.*

## 0. Sınanan gözlem ve karar

**Gözlem (val, 2 mimari, 3 seed):** RGB-IR tespitte modalite-dropout eğitiminin dayanıklılık kazancı, modelin baskın modalitesi kaybolduğunda yoğunlaşıyor. Yön, baskın modalitesi zıt olan iki mimaride aynı. CFT (COCO ön-eğitimli, RGB'ye yaslanıyor, 20 ep ince ayar): RGB karartmada tutma 0.25 → 0.64 (+15.7 mAP50). YOLOv8n dual-stream (sıfırdan, IR'ye yaslanıyor): IR karartmada +13.3.

**Karar: (b) kısmen bilinen.**
- **Bilinen kısım 1.** Ortak eğitilen çok-modaliteli ağın tek modaliteye yaslandığı çok kez gösterilmiş (§1).
- **Bilinen kısım 2.** Modalite-dropout'un bu yaslanmaya karşı ilaç olarak kullanıldığı da çok kez gösterilmiş (§1).
- **Bilinen kısım 3.** Dropout kazancının **baskın modalite eksikken daha büyük** olduğu, tek mimari (ya da aynı baskınlığa sahip birkaç mimari) içinde, tablo düzeyinde raporlanmış. Örnekler: kamera-LiDAR'da [wang_2024_unibev], RGB-IR'da (FLIR) [yang_2025_scarfdetr], M3FD'de [jiang_2026_contamination] (yazarlar yorumlamıyor), RGB-D'de [maheshwari_2024_m3l] (§2).
- **Bulunamayan kısım (farkımız).** Aynı veri setinde **baskın modalitesi zıt** iki mimariye aynı dropout'u uygulayıp kazancın yönünün modalitenin kimliğini değil **modelin baskınlığını** izlediğini gösteren bir çalışma bulunamadı (§3). Yakınsamış, ön-eğitimli bir RGB-T dedektörüne sonradan (20 ep) dropout ince ayarı için de sayısal sonuç bulunamadı (H04 kartındaki 2026-12-07 taramasıyla tutarlı).
- **Kritik uyarı.** Gözlem yalnız **mutlak** mAP kazancında geçerli. Kazanç açığa bölünürse (açık kapanma oranı), YOLOv8n'de yön **tersine dönüyor** (§4). Makalede "yoğunlaşır" ifadesi mutlak kazanç diye açıkça tanımlanmalı.

---

## 1. Soru 1a: Baskınlık ve dengesizlik daha önce yazılmış mı? (Evet, genel olarak)

| Kaynak | Ne diyor (birincil sayfadan) | Bizim gözlemle ilişkisi |
|---|---|---|
| [wang_2020_gradblend] CVPR 2020 (Gradient Blending; OGM değil) | Özet: "the best single-modal network always outperforms the multi-modal network"; "different modalities overfit and generalize at different rates" | Modaliteler eşit öğrenilmiyor. Dropout ya da eksik modalite yok |
| [peng_2022_ogmge] CVPR 2022 (OGM-GE) | Özet: tek ortak hedef "could remain under-optimized uni-modal representations, caused by another dominated modality". Çözüm baskın modalitenin gradyanını kısmak | "Baskın modalite" teriminin standart kaynağı. Sınıflandırma (ses-görüntü) |
| [wei_2024_opm] TPAMI (OGM'nin genişletilmişi) | Özet: "OPM weakens the influence of the dominant modality by dropping its feature with dynamical probability" | **Baskın modaliteyi seçerek düşürmek** açıkça önerilmiş. Ancak amaç dengeli öğrenme. Eksik-modalite testi özette yok |
| [huang_2022_competition] ICML 2022 | Özet: "The encoder networks will learn only a subset of modalities"; "We refer to this phenomenon as modality competition" | Kuramsal (geç füzyon, ReLU). Hangi modalitenin kazandığını mimariye bağlamıyor |
| [wu_2022_greedy] ICML 2022 | Özet: "these models tend to rely on just one modality while under-fitting the other modalities" | "Açgözlü öğrenme" kaynağı |
| [du_2021_umt]; [du_2023_unimodal] ICML 2023 | "Modality Failure" (2021). 2023 özeti: "still suffer from insufficient learning of uni-modal features on each modality". "Modality laziness" terimi gövde metinde geçiyor (ikincil özetten; özette yok) | Tek-modalite özniteliklerinin az öğrenilmesi. Baskın modalite kaybında çöküşü açıklar |
| [zhang_2024_unimodalbias] ICML 2024 | Özet: "the deeper the layer at which fusion occurs, the longer the unimodal phase"; erken füzyonda tek-modalite yanlılığı yok, ara ve geç füzyonda var | **Mimarinin (füzyon derinliği) hangi modaliteye ne kadar yaslanıldığını belirlediğine** kuramsal dayanak (doğrusal ağlar) |
| [nizam_2026_shapko] arXiv 2026 | Özet: eğitim "over-relies on a highly predictive modality". Baskın modalite için knockout olasılığını artırıyor | Baskınlığa göre uyarlanan dropout (tıbbi veri). Tespit değil |
| [wei_2026_pdmp] arXiv 2026 | Özet: "balanced learning is not the optimal setting". Performansta baskın olan modalitenin önceliklendirilmesini savunuyor | **Karşı görüş:** baskın modaliteyi zayıflatmak her zaman iyi değil. Temiz bedeli tartışmasında anılabilir |

**Modalite-dropout'un kökenleri ve "baskınlığa karşı" gerekçesi:**
- [neverova_2016_moddrop] ModDrop: eksik kanallara dayanıklılık için rastgele modalite düşürmenin öncüsü (jest tanıma).
- [hussenabdelaziz_2020_moddropout]: Özet: "The probability of dropping a modality allows control over the degree to which the model exploits audio and visual". Video baskın. Dropout sesin kullanımını artırıyor. Öznel testte AV tercihi %51'den %74'e çıkıyor (arXiv 2005.13616 özeti).
- [maheshwari_2024_m3l] §1: dropout "as a regularization to not let the dominant modality drive the prediction".
- [deblois_2020_inputdropout] (KAIST): dropout önceden ön-eğitimli omurgayla çalışıyor. Ancak yakınsamış füzyon modelinin ince ayarı değil (H04 kartında zaten işlenmiş).

**Eksik modalite (genel):**
- [ma_2022_missingtransformer] özeti: "Transformer models are sensitive to missing modalities" ve "the optimal fusion strategy is dataset dependent". Kırılganlığın veri setine ve füzyona bağlı olduğunu söylüyor, ama baskınlık–dropout analizi yok.
- [wang_2023_shaspec] ShaSpec: paylaşılan/özgü öznitelikle eksik modalite. Baskınlık analizi yok (künye doğrulandı, içerik bu soru için incelenmedi).
- [mckinzie_2023_mismatch]: modalite alt kümeleri üzerinden ortalama alıyor. Modalite başına analiz yok. Ek C'de "randomly sampling student modalities each batch" kayda değer bir iyileşme getirmemiş. **İlgisiz sayılabilir.**
- [li_2023_robustmissing]: özette baskınlık ya da dropout yok.
- [ramazanova_2025_midl] (arXiv v1, Tablo 5): baskın modalite düşünce taban hızla çöküyor (Epic-Kitchens 100% eksikte 29.5). Baskın olmayan düşünce düşüş küçük (Epic-Kitchens ses düşük: 63.9 → 52.1). Baskın modalite **veri setine göre** değişiyor (Epic-Kitchens'ta video, Epic-Sounds'ta ses). Dropout eğitimi yok.

---

## 2. Soru 1b: "Dropout kazancı baskın modalitenin kaybında yoğunlaşır" daha önce görülmüş mü? (Evet, tek mimaride ve tablo düzeyinde)

| Kaynak | Alan / mimari | Baskın modalite | Dropout etkisi (modalite başına) | Yazar yorumu |
|---|---|---|---|---|
| **[wang_2024_unibev]** Tablo III, IV-C2 | Kamera-LiDAR 3B tespit, nuScenes val, UniBEV | LiDAR. §IV-C2: "fusion mostly relies on the more informative sensor, in this case LiDAR" | Yalnız-kamera eğitim payı 0 iken yalnız-kamera (LiDAR yok) testi **3.0** mAP. Pay 1 iken **36.0** (+33). Yalnız-LiDAR (kamera yok) testi, yalnız-LiDAR payı 0 iken bile 45.5. En iyi pay ile 58.3 (+12.8) | **Açık:** kamera "as the weaker modality strictly relies on MD". Kazancın baskın modalite kaybında yoğunlaştığına en net birincil kaynak. Tek mimari |
| **[yang_2025_scarfdetr]** Tablo 6, §4.4 | RGB-IR, FLIR, Scarf-Align-DETR, mAP | IR. Tablo 6, %0 satırı: VIS 18.5 / IR 42.2. Yazar: VIS düşüşü "the inherent information limitation of the VIS modality itself" | Yalın dropout %20 / %40: yalnız-VIS (IR yok) **+11.5 / +13.6**. Yalnız-IR (VIS yok) **+5.1 / +5.2**. Temiz +0.3 / −0.5 | Asimetriyi tabloda gösteriyor, ama "baskınlığı izler" diye genellemiyor. Tek mimari. Bu sayılar H01/H04 kartlarında zaten çıpa olarak kullanılıyor |
| **[jiang_2026_contamination]** Tablo 3 | RGB-IR, **M3FD**, kendi çift-akış dedektörü (mimari ve ön-eğitim makalede adlandırılmamış), mAP50, p = 0.3 | RGB'ye yaslanan taban (dropout'suz): yalnız-RGB 46.8 > yalnız-IR 35.6 | Dropout: yalnız-IR (RGB yok) **+23.3**, yalnız-RGB (IR yok) **+18.9**, ortak −1.2 | Metin: "introducing modality dropout substantially improves RGB-only and IR-only mAP50 by 18.9 and 23.3 points". **Asimetriyi yorumlamıyor.** Bizimle aynı veri seti ve aynı yön (RGB baskın → RGB kaybında büyük kazanç). Bölme "official splits" diye geçiyor, sahne-bölmesi olup olmadığı belirsiz. 2026-12-01 ön-baskısı |
| **[maheshwari_2024_m3l]** Tablo 5 | RGB-D segmentasyon, Stanford Indoor, **3 mimari** (TF, URN, LF), mIoU | Üçünde de RGB (tek-modalite tabanları RGB > derinlik) | %1 etiket: yalnız-derinlik (RGB yok) TF +14.4 / URN +10.8 / LF +21.2. Yalnız-RGB (derinlik yok) TF +7.1 / URN +9.7 / LF +13.6. Dropout ortak RGBD'yi her mimaride hafifçe düşürüyor | Yön üç mimaride tutarlı, ama **baskınlık hepsinde aynı** (RGB). Yazarlar asimetriyi yorumlamıyor |
| [nezakati_2024_mmp] Tablo 1 | RGB-T segmentasyon, FMB, CMNeXt | Tabanda belirgin değil (yalnız-RGB 22.20, yalnız-T 23.35) | Dropout: yalnız-RGB +26.1, yalnız-T +16.3, ortak **−8.6** | Taban dengeli olduğu için test edici değil. Temiz bedeli örneği |
| [karacaoglan_2026_visibledeg] Tablo III–IV (tümleyici kanıt) | RGB-T yaya, LLVIP, TFDet (YOLOv5) | Termal ("main robustness anchor") | Görünür-kararma-farkında eğitim (RGB-T): kararma mAP0.5 0.972 → 0.972 (Δ −0.0003) | Özet: "provides only marginal gains for RGB-T fusion because the thermal modality already acts as a strong robustness anchor". **Baskın olmayan modalite kaybında kazanç ≈0.** Bu, gözlemin öbür yarısıyla tutarlı |
| [yu_2022_lidarcamrobust] Tablo 9 (tümleyici kanıt) | Kamera-LiDAR, MVX-Net | LiDAR ("the LiDAR modality is the main modality and the camera modality is auxiliary") | Yalnız kamera bozulmasıyla ince ayar: kamera arızası R 0.73 → 0.83. LiDAR arızası 0.43 → 0.41 | Eğitimde LiDAR bozulması kullanılmamış. Yani dropout'un baskın modalite kaybına etkisi burada **sınanmamış**. Yalnız "füzyon LiDAR'a yaslanır" kanıtı olarak kullanılmalı |

**Sentez:** "Dropout'un en çok, modelin yaslandığı modalite düştüğünde kazandırdığı" örüntüsü literatürde **sayısal olarak mevcut**. En açık söyleyen kaynak [wang_2024_unibev]. RGB-IR tespitte [yang_2025_scarfdetr] ve M3FD'de [jiang_2026_contamination] sayıları aynı yönde, ama yazarlar genellemiyor. Bu yüzden gözlem bağımsız bir keşif olarak sunulamaz. Literatürde zaten görülen asimetrinin **iki zıt baskınlıkla sınanması** olarak sunulmalı.

---

## 3. Soru 2: Baskınlığı farklı mimarileri karşılaştıran çalışma var mı?

**(i) Aynı veri setinde baskınlığın mimariye göre değiştiği gösterilmiş (dropout'suz):**
- [jiang_2026_contamination] Tablo 1, M3FD, mAP50 (ortak / yalnız-RGB / yalnız-IR):
  - ADCNet: 80.2 / ~0 / 72.2. IR'ye yaslanıyor.
  - RSDet: 87.8 / 71.2 / 13.1. RGB'ye yaslanıyor.
  - DAMSDet: 79.6 / 66.7 / 25.3. RGB'ye yaslanıyor.
  - MS2Fusion: 90.2 / 75.2 / 52.8. RGB'ye yaslanıyor.
  - Aynı tablo LLVIP'te hemen hepsinin IR'ye yaslandığını gösteriyor. → **Baskınlık hem veri setine hem mimariye bağlı.**
- [yang_2025_scarfdetr] Tablo 1, M3FD, mAP (yalnız-IR / yalnız-VIS):
  - **CFT 12.6 / 34.5**, ICAFusion 20.3 / 25.0, DAMS-DETR 26.9 / 46.6.
  - §4.2: "the trend reverses for M3FD: here, the VIS modality plays a more critical role in detection" (FLIR ve LLVIP'te IR baskın).
  - → **CFT'nin M3FD'de RGB'ye yaslandığına bağımsız birincil teyit.** Proje içi bulgumuz da bu (CFT taban: RGB karartma 9.61, IR karartma 32.62; k3-cft-v2).
- [zhang_2024_unimodalbias]: füzyon derinliğinin tek-modalite yanlılığını belirlediğine kuramsal dayanak.
- [ma_2022_missingtransformer]: en iyi füzyon stratejisi veri setine bağlı.

**(ii) Birden çok mimariye dropout uygulayan çalışmalar:**
- [maheshwari_2024_m3l]: 3 mimari, hepsinde aynı baskınlık.
- [yang_2025_scarfdetr] Tablo 8 (Ek C): 4 DETR türevi. Ancak dropout etkisini dropout'suz çok-modaliteli eşine göre ayırmıyor.

**(iii) Bulunamayan:** Aynı veri setinde, aynı dropout uygulanan ve **baskın modalitesi zıt** iki (ya da daha çok) mimaride kazancın yönünün baskınlığı izlediğini gösteren çalışma. Taranan sorgular: dominant modality + modality dropout + architecture, reversal, RGB-T/LiDAR-camera, 2024–2026; ayrıntı için §7.
- Bulunamayan bir başka konu: ön-eğitimin (COCO-RGB) baskınlığı belirlediğini dropout bağlamında gösteren tespit çalışması. [du_2023_unimodal] ve [li_2023_robustmissing] tek-modalite ön-eğitimini konu ediyor, ama dropout × baskınlık × mimari çaprazlaması yok.
- **Doğrulanamadı:** Univ. of Twente yüksek lisans tezi (DroneVehicle'da üç RGB-TIR füzyon tasarımı; bir arama özetine göre "hangi sensörün zayıf nokta olacağını füzyon tasarımı belirler"). Tez sayfası (essay.utwente.nl/p/110866) içerik döndürmedi. Yazar, yıl ve kesin başlık teyit edilemedi, bib'e alınmadı. Sonuç (iii)'yi zayıflatabilecek tek aday bu. Faz 3'te yeniden denenmeli.

---

## 4. Bizim verimizle çapraz kontrol (proje içi; konumlamayı doğrudan etkiliyor)

YOLOv8n dual (sıfırdan, IR'ye yaslanıyor). Kaynaklar:
- Taban: k3-yolo-v3 aşama-2, n = 3.
- Dropout: k4-h01 aşama-2/3, n = 3.
- Temiz ebeveyn değeri 32.67 H04 kartından alındı (c_kar hesabında kullanılan değer).

| Senaryo | Taban | +Dropout | Mutlak Δ | Açık (temiz − taban) | Açık kapanma oranı Δ/açık |
|---|---|---|---|---|---|
| IR karartma (baskın kayıp) | 9.11 | 22.38 | **+13.27** | 23.56 | **0.56** |
| RGB karartma (baskın olmayan kayıp) | 19.53 | 31.06 | **+11.53** | 13.14 | **0.88** |

Sonuçlar:
1. YOLOv8n'de mutlak asimetri **küçük**: 13.27 − 11.53 = 1.74 mAP50. H04 kartı tek-seed RGB-karartma σ'sını 1.20 veriyor. Bu yüzden "yoğunlaşır" iddiası YOLOv8n için seed-eşli bir fark testi gerektirir. CFT'de asimetri (RGB +15.7) daha belirgin görünüyor, ama CFT'nin IR-karartma Δ'sı bu notta kontrol edilmedi. Kol B değerleri elimde yok.
2. Açığa normalize edilince YOLOv8n'de dropout baskın olmayan modalitenin açığını **daha çok** kapatıyor (0.88 > 0.56). Mutlak kazancın baskın kayıpta büyük olması kısmen **tavan payı (headroom)** etkisi. Literatürdeki asimetrilerin (UniBEV, Scarf) de aynı etkiyi taşıdığı not edilmeli.
3. İki mimari aynı anda omurga, ölçek (206M ile ~3M), ön-eğitim (COCO ile sıfırdan), füzyon türü (transformer ile orta-füzyon) ve rejim (ince ayar ile tam eğitim) bakımından farklı. Bu yüzden "baskınlık" kazanç yönünün **nedeni** olarak yazılamaz. Ancak iki noktalı bir **eşleşme** (korelasyon) olarak yazılabilir.

---

## 5. Karar (a/b/c) ve gerekçe

**(b) Kısmen bilinen.**

| Bileşen | Durum | Künye + yer |
|---|---|---|
| Füzyon modelleri tek modaliteye yaslanır | Açıkça bilinen | [peng_2022_ogmge] özet; [wu_2022_greedy] özet; [huang_2022_competition] özet; [wang_2020_gradblend] özet; [du_2023_unimodal] özet |
| Dropout bu yaslanmaya karşı kullanılır; baskın modaliteyi seçerek düşürmek önerilmiştir | Açıkça bilinen | [hussenabdelaziz_2020_moddropout] özet; [maheshwari_2024_m3l] §1; [wei_2024_opm] özet; [nizam_2026_shapko] özet |
| Dropout kazancı baskın modalite eksikken daha büyüktür (tek mimari) | Bilinen: sayısal; bir kaynakta açık sözlü | [wang_2024_unibev] Tablo III + §IV-C2 (açık); [yang_2025_scarfdetr] Tablo 6; [jiang_2026_contamination] Tablo 3 (M3FD, yorumsuz); [maheshwari_2024_m3l] Tablo 5 |
| Baskın olmayan modalite kaybında dropout/kararma eğitimi az kazandırır | Bilinen (tek kaynak, tek mimari) | [karacaoglan_2026_visibledeg] özet + Tablo III–IV |
| Aynı veri setinde baskınlık mimariye göre değişir; CFT M3FD'de RGB'ye yaslanır | Bilinen (dropout'suz) | [jiang_2026_contamination] Tablo 1; [yang_2025_scarfdetr] Tablo 1 + §4.2 |
| **Zıt baskınlıklı iki mimaride aynı dropout → kazanç yönü baskınlığı izler (modalite kimliğini değil)** | **Bulunamadı (farkımız)** | — |
| Yakınsamış, ön-eğitimli RGB-T dedektörüne 20 ep dropout ince ayarıyla aynı örüntü | Bulunamadı | — (H04 taramasıyla tutarlı) |

---

## 6. Makalede kullanılacak konumlama cümlesi (abartısız)

**Türkçe (önerilen):**
> Modalite-dropout eksik modaliteye dayanıklılık için yaygın bir yöntemdir [neverova_2016_moddrop; hussenabdelaziz_2020_moddropout]. Ortak eğitilen füzyon modellerinin tek bir modaliteye yaslanma eğilimi de iyi bilinmektedir [peng_2022_ogmge; wu_2022_greedy]. Önceki çalışmalarda dropout kazancının, modelin yaslandığı modalite eksikken daha büyük olduğu tek bir mimari üzerinde raporlanmıştır (kamera-LiDAR [wang_2024_unibev]; RGB-IR [yang_2025_scarfdetr; jiang_2026_contamination]). Biz aynı veri setinde (M3FD) baskın modalitesi zıt iki dedektöre aynı dropout'u uyguladık: RGB'ye yaslanan, COCO ön-eğitimli CFT ve IR'ye yaslanan, sıfırdan eğitilmiş YOLOv8n. Mutlak mAP50 kazancı iki modelde de kendi baskın modalitesinin kaybında daha büyüktü. Yani bu iki modelde kazancın yönü modalitenin türüne değil, modelin hangi modaliteye yaslandığına göre belirlendi. Bu bulgu iki mimariyle ve doğrulama kümesiyle sınırlıdır. Mimariler ön-eğitim, ölçek ve eğitim rejimi bakımından da farklı olduğundan nedensel bir sonuç çıkarılamaz. Kazanç açığa oranlandığında (açık kapanma oranı) YOLOv8n'de bu yön tersine döner.

**İngilizce karşılığı (paper_en için):**
> Modality dropout is a standard remedy for missing inputs [neverova_2016_moddrop], and jointly trained fusion models are known to over-rely on one modality [peng_2022_ogmge; wu_2022_greedy]. Within a single architecture, prior work has reported that dropout helps most when the relied-upon modality is missing (camera–LiDAR [wang_2024_unibev]; RGB–IR [yang_2025_scarfdetr; jiang_2026_contamination]). We apply the same dropout to two detectors on M3FD whose dominant modality is opposite: an RGB-reliant, COCO-pretrained CFT and an IR-reliant YOLOv8n trained from scratch. In both, the absolute mAP50 gain is larger when the model's own dominant modality is lost, i.e., the direction follows the model's reliance rather than the sensor type. With two architectures that also differ in pretraining, scale and training regime, this is a correlational observation; normalized by the clean–blackout gap, the ordering reverses for YOLOv8n.

**Yazılmaması gerekenler:** "ilk kez gösteriyoruz", "baskınlık kazancı belirler", "genel bir yasa". Bir de, YOLOv8n'deki 1.7 puanlık asimetri seed-eşli testle anlamlı çıkmadan "yoğunlaşır" ifadesi YOLOv8n için kullanılmamalı.

**Önerilen ek analiz (ucuz, yerel):**
1. Her iki mimari için tabloda hem mutlak Δ hem açık kapanma oranı verilsin.
2. Asimetri farkı Δ_baskın − Δ_diğer, seed-eşli ortalama ± std ile verilsin.
3. CFT'nin M3FD'de RGB'ye yaslandığı [yang_2025_scarfdetr] Tablo 1 ile bağımsız olarak teyit edilsin.

---

## 7. Taranan sorgular (özet)

Sorgular:
- "modality dropout" + dominant modality + robustness
- McKinzie ICML 2023
- OPM / OGM
- LiDAR-camera robustness benchmark
- UniBEV
- RGB-T modality imbalance + missing modality 2025
- Scarf-DETR
- "dominant modality" + missing at test + asymmetric
- Du (modality laziness)
- Zhang–Latham–Saxe
- modality reliance + architecture + RGB-T
- adaptive dropout + dominant modality 2025–2026
- RGBT tracking modality-missing
- Ramazanova (egocentric missing modality)

OpenAlex künye aramaları: UniBEV, Gradient Blending, OGM, ModDrop, Hussen Abdelaziz, Ma 2022, Maheshwari, Ramazanova, Input Dropout, Lu IJCV.

## 8. Kaynak listesi (URL; erişim 2026-12-08)

- Gradient Blending: https://arxiv.org/abs/1905.12681 ; OpenAlex: https://api.openalex.org/works?search=What%20makes%20training%20multi-modal%20classification%20networks%20hard
- OGM-GE: https://arxiv.org/abs/2203.15332 ; OpenAlex araması (DOI 10.1109/CVPR52688.2022.00806)
- OPM/OGM TPAMI: https://arxiv.org/abs/2410.11582
- Modality Competition: https://arxiv.org/abs/2203.12221 ; https://proceedings.mlr.press/v162/huang22e.html
- Greedy learning: https://arxiv.org/abs/2202.05306 ; https://proceedings.mlr.press/v162/wu22d.html
- Uni-Modal Teacher: https://arxiv.org/abs/2106.11059
- Du 2023: https://proceedings.mlr.press/v202/du23e.html ; https://arxiv.org/abs/2305.01233
- Unimodal bias (Zhang, Latham, Saxe): https://proceedings.mlr.press/v235/zhang24aa.html ; https://arxiv.org/abs/2312.00935
- ModDrop: OpenAlex araması (DOI 10.1109/TPAMI.2015.2461544)
- Modality Dropout talking faces: https://arxiv.org/abs/2005.13616 ; OpenAlex (DOI 10.1145/3382507.3418840)
- Input Dropout: https://arxiv.org/abs/2002.02852 ; OpenAlex (DOI 10.1109/ICIP40778.2020.9190858)
- Ma vd. 2022: https://arxiv.org/abs/2204.05454 ; OpenAlex (DOI 10.1109/CVPR52688.2022.01764)
- ShaSpec: OpenAlex (DOI 10.1109/CVPR52729.2023.01524)
- McKinzie vd.: https://proceedings.mlr.press/v202/mckinzie23a.html ; https://ar5iv.labs.arxiv.org/html/2304.04385
- Li vd. 2023: https://arxiv.org/abs/2310.06383
- Maheshwari vd.: https://arxiv.org/html/2304.10756 ; OpenAlex (DOI 10.1109/WACV57701.2024.00106)
- MiDl / Ramazanova: https://arxiv.org/html/2404.15161v1 ; OpenAlex (DOI 10.25781/kaust-dnp18)
- MMP: https://arxiv.org/abs/2410.03010 ; https://arxiv.org/html/2410.03010
- PDMP: https://arxiv.org/abs/2604.05773
- ShapKO: https://arxiv.org/abs/2607.09884
- Yu vd. (LiDAR-kamera benchmark): https://arxiv.org/abs/2205.14951 ; https://ar5iv.labs.arxiv.org/html/2205.14951 ; CVF (403): https://openaccess.thecvf.com/content/CVPR2023W/E2EAD/papers/Yu_Benchmarking_the_Robustness_of_LiDAR-Camera_Fusion_for_3D_Object_Detection_CVPRW_2023_paper.pdf
- UniBEV: https://arxiv.org/html/2309.14516v3 ; OpenAlex (DOI 10.1109/IV55156.2024.10588783)
- Scarf-DETR: https://arxiv.org/abs/2511.06406 ; https://arxiv.org/html/2511.06406v1
- Jiang vd. 2026: https://arxiv.org/abs/2612.01770 ; https://arxiv.org/html/2612.01770
- Karacaoglan & Gardi 2026: https://arxiv.org/abs/2612.04661 ; https://arxiv.org/html/2612.04661
- Lu vd. (RGBT izleme): https://arxiv.org/abs/2312.16244 ; OpenAlex (DOI 10.1007/s11263-024-02311-4)
- İncelendi, bib'e alınmadı (soruyla ilgisi zayıf): MDQF https://arxiv.org/abs/2601.08458 ; Admoab-DETR https://arxiv.org/abs/2611.34163
- Doğrulanamadı: Twente tezi https://essay.utwente.nl/p/110866 (içerik yok); ilgili ödev sayfası https://www.utwente.nl/en/eemcs/ps/education/master%20theses/Adarsh/
- Proje içi sayılar: `sonuclar/_gelen/k3-yolo-v3/sonuclar/beklenti-ozel-k3-yolo-v3-asama2.md`, `sonuclar/_gelen/k4-h01/sonuclar/beklenti-ozel-k4-h01-asama3.md`, `sonuclar/beklenti-ozel-k3-cft-v2-asama3.md`, `hipotezler/H04.md`
