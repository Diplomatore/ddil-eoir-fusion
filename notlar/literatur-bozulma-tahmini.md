# Hedefli tarama: bozulma oranı/konumu tahmini ve ona göre modalite ağırlıklandırma

*Hazırlayan: literatür-araştırmacısı. Tarih: 2026-12-08. Tüm URL'lere erişim tarihi 2026-12-08.*
*Yeni künyeler `notlar/bozulma-tahmini.bib` dosyasında. `cekirdek:` önekli anahtarlar `references-cekirdek.bib`, `baskin:` önekli olanlar `baskin-modalite.bib` dosyasındadır. Önceki notlardaki künyeler yeniden doğrulanmadı.*
*Kaynaklı her sayı tablo veya bölüm numarasıyla verildi. "Proje içi" etiketli sayılar `sonuclar/tahlil-H11-d1.md`, `sonuclar/tahlil-H09b.md` ve `hipotezler/H02.md` dosyalarından alındı. "BULUNAMADI" taramada çıkmadı demektir. "DOĞRULANAMADI" ise kaynak var ama birincil sayfaya erişilemedi demektir.*

---

## 0. Kısa yanıt ve karar

**Kullanıcının sorusu:** "Bozulma oranını/konumunu tahmin edip modaliteleri ona göre ağırlıklandırmak" literatürde var mı?

**Genel fikir: BİLİNİYOR.** Üç ayrı biçimde çalışılmış:
1. **Koşul tahmini ile modalite ağırlığı:** IAF R-CNN [cekirdek: li_2019_iafrcnn], [guan_2019_illumination], MBNet [cekirdek: zhou_2020_mbnet]. Burada koşul aydınlanmadır (gündüz/gece), kare düzeyindedir ve gündüz/gece etiketiyle denetlenir.
2. **Açık bozulma türü, şiddeti ve uzamsal maskesi ile denetlenen güvenilirlik:** PG-FM [cekirdek: shi_2026_pgfm] RGB-T tespitte bozulma türünü, şiddetini ve 14×14 yama maskesini Aşama 1'de açıkça denetliyor. VG-SAF [tao_2026_vgsaf] kamera-LiDAR'da yoğun sürekli bozulma maskesiyle piksel başına güvenilirlik denetliyor.
3. **Elle tasarlanmış ya da örtük güvenilirlik:** TriNetra, spektral tanımlayıcılar, Seeing Through Fog, UNO, QMF, UTFNet, MQCODet (§1).

**Bizim kurgumuzdaki dar soru: KISMEN BİLİNİYOR, dar bir boşluk var.** Dar soru şu: paket/dilim kaybında, gerçekçi gizleme (gri, önceki satır, codec gizlemesi) altında, kayıp konumu/oranını öğrenip füzyon ağırlığına bağlayan ve sıfır imzası olmayan bir protokolde değerlendirilen RGB-T tespit.
- Bileşenlerin hepsi başka bağlamlarda var.
- Paket kaybı gizlemesi + RGB-T tespit + açık kayıp-maskesi tahmini + sıfır-imzası kontrolü birlikte **BULUNAMADI**.

**Kâhin maske (iletim katmanından gelen yan bilgi): RGB-T füzyonda BULUNAMADI. İletişim-ML'de ise standart.**
- Sinir kodeklerinde alıcı kaybolan paketleri bilir ve o konumları sıfırlar [cheng_2024_grace] §(paketleme).
- İşbirlikli zekâda kayıp öznitelik konumları bilinir ve gizleme bu konumlara uygulanır [bajic_2021_latentinpainting].
- Klasik video kod çözmede de kayıp konumu bilinir ("kör olmayan" gizleme).
- Kanal durumunu füzyon kuralına sokmanın kökeni karar düzeyi füzyondur [chen_2004_channelaware].
- **Ancak piksel düzeyi bir kayıp maskesinin iletim katmanından alınıp çok-modaliteli (RGB-T) bir dedektörün füzyon ağırlığına verildiği bir çalışma bulunamadı.**

---

## 1. (a) RGB-T / çok-modaliteli füzyonda kalite tahmini ve güvenilirlik ağırlıklı füzyon

Sınıflandırma ölçütü şu: güvenilirlik sinyali bozulma etiketiyle (tür, şiddet ya da konum) **açıkça denetleniyor mu**, elle mi tasarlanmış, yoksa görev kaybından **örtük** olarak mı öğreniliyor?

| Kaynak | Ne yapıyor | Veri | Açık / örtük | Sayı (kaynakta) | Bizim kurguyla farkı |
|---|---|---|---|---|---|
| [cekirdek: li_2019_iafrcnn] IAF R-CNN | Aydınlanma ölçüsü üzerinde tanımlı kapı fonksiyonu renk ve termal alt-ağların ağırlığını tahmin ediyor ve ortak eğitiliyor (arXiv 1803.05347 özeti) | KAIST | **Açık koşul** (gündüz/gece), kare düzeyi | Bu notta alınmadı | Koşul küresel ve doğal. Konum yok. Paket kaybı yok |
| [guan_2019_illumination] | Aydınlanma-farkında ağırlıklandırma ve çok-görevli segmentasyon. Gündüz görüntülerinde gündüz alt-ağına yüksek ağırlık veriyor (özet) | KAIST | Açık koşul, kare düzeyi | — | Aynı |
| [cekirdek: zhou_2020_mbnet] MBNet | Aydınlanma-farkında öznitelik hizalama (çekirdek notta) | KAIST | Açık koşul | — | Aynı |
| **[cekirdek: shi_2026_pgfm] PG-FM** (arXiv 2610.41204v1, 2026-10-30) | Yama başına (14×14) istem gömmeleri üretiyor. Aşama 1'de "corruption type, severity, and spatial masks supervise Stage 1 only" (html). Maskeli yamalara bozulma uygulanıyor, maskesizler temiz kalıyor. Güvenilirlik, dondurulmuş ICAFusion'ın füzyon katmanlarına **örnek başına** FiLM/LoRA düzeltmesi olarak veriliyor. Konum başına RGB/TIR ağırlığı değil | FLIR-aligned, KAIST. Sıfır-atış: M3FD, LYNRED-MDS, ATR-UMOD | **Açık: tür + şiddet + uzamsal maske** | FLIR robust mAP50: dondurulmuş ICAFusion 40.5 → LoRA 61.3 (+20.8), FiLM 57.7 (Tablo 2). Konum başına "prompt spatial" kapı tabanı 47.9, PG-FM 57.7. L_pair olmadan 55.2. Maske denetimini kaldıran ablasyon **yok**. Şiddet tahmin doğruluğu **raporlanmamış** | **En yakın çalışma.** Bozulmalar görünür türden (gürültü, bulanıklık, karartma, ölü piksel; 10 RGB + 9 TIR tür, Tablo 1). Paket kaybı ve gizleme yok. Aşama 2 tam-kare bozulma. Karartmanın sıfır mı olduğu ek malzemeye bırakılmış (**BULUNAMADI**). Sıfır-imzası kontrolü yok |
| **[tao_2026_vgsaf] VG-SAF** (arXiv 2608.24366) | Fiziksel artırıcı kamera ve LiDAR arızalarını benzetiyor ve **sürekli uzamsal maske** üretiyor. Bu maske "dense supervision without additional annotation" sağlıyor. Uzmanlar piksel başına güvenilirlik ölçeği tahmin ediyor, karma dikkat güvenilmez bölgeyi bastırıyor (özet) | CARLA Longest6, uçtan uca sürüş | **Açık: yoğun uzamsal maske** | Özette sayı yok. Maske denetimi ablasyonu özette yok | Fikir olarak bizim önerimize en yakın. Ama kamera-LiDAR ve sürüş görevi. Paket kaybı ya da gizleme değil, sensör arızası |
| [alfia_2025_caf] CAF (CAIP 2025) | LiDAR bozulma tahmin modülü, LiDAR kalitesine göre ayarlanmış birkaç tespit başından birini seçiyor. Kazanç şiddetle artıyor (arama özeti) | nuScenes-C (özet) | Açık bozulma tahmini (denetim türü **DOĞRULANAMADI**) | **DOĞRULANAMADI** (Springer erişilemedi) | Kamera-LiDAR. Küresel seçim |
| [cekirdek: khatib_2026_trinetra] TriNetra | Etiketsiz termal güvenilirlik katsayısı (entropi, Laplace varyansı vb.) | M3FD | Elle tasarlanmış, açık | Termal bozulmada +5.1 (çekirdek §6) | Yalnız termal. Kare düzeyi |
| [cekirdek: wu_2026_spectralreliability] | Parametresiz 7 boyutlu spektral güvenilirlik tanımlayıcısı → SRF kapısı + uzman yönlendirme (özet) | DroneVehicle | Elle tasarlanmış | 6 sentetik bozulmada tutma %95.0 / %92.0 / %87.9 (özet) | Kare düzeyi |
| [cekirdek: bijelic_2020_seeingfog] | Entropi-yönlendirmeli uyarlamalı füzyon | STF | Elle tasarlanmış | — | Hava koşulu |
| [li_2026_mqcodet] MQCODet (arXiv 2611.28850) | Bölgesel güvenilirlik logitleri. Hedef, **görevden türetilen** bir skor: her modalitenin yerel yoklayıcısının sınıf ve kutu hatasından exp(−(e_cls+e_box)). Kalite ya da bozulma etiketi yok (html Denk. 26–29) | RGBTDronePerson 54.7 mAP50; VTUAV-det 79.4; DroneVehicle 86.3 | **Örtük ama yerel denetimli** (görev-türevli hedef) | Bozulma ya da eksik-modalite testi **yok** | Bizim H02'nin başarısızlığına bir alternatif: etiketsiz ama yerel bir hedef |
| [cekirdek: tian_2025_imbalance] | Kalite-farkında yeniden ağırlıklandırma + sözde bozulma eğitimi | FLIR | Örtük | Çekirdek §6 | — |
| [mees_2016_choosingsmartly] | Uzman karışımı. Kapı ağı uzmanların üst-düzey özniteliklerinden, "without the use of prior information" ile ağırlık veriyor | RGB-D kişi tespiti | Örtük | — | Tarihsel öncül |
| [valada_2020_ssma] SSMA | Öz-denetimli model uyarlama ile füzyon | Çok-modaliteli segmentasyon | Örtük | — | UNO'nun tabanı |
| [tian_2020_uno] UNO (ICRA 2020) | Modaliteye özgü softmax çıktıları belirsizlikle ölçekleniyor, noisy-or ile birleştiriliyor. Eğitimde görülmemiş bozulmaları hedefliyor | AirSim segmentasyon | Örtük (belirsizlik) | SSMA'ya göre mIoU +%28 (özet) | Geç füzyon. Konum yok |
| [zhang_2023_qmf] QMF (ICML 2023) | Enerji-tabanlı belirsizlikle modalite kalitesi. Kuram: dinamik füzyonun genellemesi belirsizlik kestiriminin başarısına bağlı | Sınıflandırma | Örtük | — | Kuramsal dayanak: ağırlık, kalite kestiriminden iyi olamaz |
| [han_2023_tmc] | Kanıtsal (Dirichlet) + Dempster-Shafer dinamik füzyon | Çok-görünümlü sınıflandırma | Örtük | — | — |
| [wang_2023_utfnet] UTFNet | Modalite başına Dirichlet belirsizliği + Dempster-Shafer birleştirme (arama özeti) | RGB-T segmentasyon | Örtük | Sayı alınmadı | — |
| [li_2020_cat] CAT; [zhu_2018_fanet] FANet | CAT: zorluk etiketleriyle (ör. aydınlanma değişimi) zorluk-özgü dallar. FANet: GAP+FC+softmax ile modalite güvenilirlik ağırlığı (arama özeti) | RGBT izleme | CAT **açık** (zorluk etiketi), FANet örtük | — | İzleme |
| [tang_2025_controlfusion] ControlFusion (NeurIPS 2025) | Bozulma türü ve **şiddet düzeyi** metin istemleriyle görüntü füzyonu. Görsel adaptör "autonomously perceives degradations in source images" (özet) | IR-görünür görüntü füzyonu | Açık (tür + düzey) | — | Tespit değil, görüntü füzyonu |
| [alotaibi_2026_trainingfree] (Technologies 2026) | Eğitimsiz geç füzyon + kural tabanlı güvenilirlik denetleyicisi (baskınlık skoru, uyuşma, eşik bantları) | M3FD, FLIR-aligned, FLIR v2 | Kural tabanlı | FLIR-aligned AP50 @0.35: sabit füzyon 0.6658. Denetleyici ≈0.003 altında (%95 GA sıfırı içeriyor). M3FD kare-düzeyi micro-F1 0.8341 → 0.8344. Yazarlar "negative result" diyor | **M3FD'de güvenilirlik kurallarının sabit füzyonu geçemediğine dair yayımlanmış negatif sonuç.** H02 başarısızlığıyla aynı yönde (geç füzyon, kural tabanlı) |

**Sentez (a):**
- **Açık konumlu bozulma denetimi** RGB-T tespitte PG-FM'de, kamera-LiDAR'da VG-SAF'ta var. Bu yüzden "konum/şiddet tahmini + füzyon" fikri tek başına yeni sayılamaz.
- Ancak ikisinde de bozulma **görsel olarak belirgin** (gürültü, karartma, ölü piksel, sensör arızası).
- İkisinde de **iletim kaybı ve gizleme** yok. **Dolgu değerinin modele kısayol vermesi** (bizim "sıfır imzası") hiç tartışılmıyor.
- PG-FM'de maske denetiminin kendi katkısı ablasyonla ayrılmamış.

---

## 2. (b) Paket kaybı ve gizleme sonrası bozulmuş bölgenin tespiti

| Kaynak | Ne yapıyor | Dedektöre yardımcı girdi mi? |
|---|---|---|
| [reibman_2004_qualitymonitoring] (IEEE TMM 6(2)) | Referanssız video kalite izleme. Üç yaklaşım öneriyor: (i) yalnız ağ ölçümü (paket kayıp oranı), (ii) kaybın uzay-zamansal etkisinin kestirimi, (iii) içerikten bilgi çıkarma (özet) | Hayır (kalite izleme) |
| [kanumuri_2006_plvisibility] (IEEE TMM 8(2)) | Tek bir paket kaybının görünür olup olmadığını CART/GLM ile tahmin ediyor. 72 dakikalık MPEG-2 videoda 1.080 enjekte kayıp, öznel test (özet) | Hayır. **Önemli ders:** gizlenmiş kayıpların bir kısmı insan için bile görünmez |
| EUSIPCO 2008, "Video packet loss concealment detection based on image content"; PLAM/PLDA (referanssız iletim artefaktı tespiti, ResearchGate/IEEE 8448669) | Gizlemeyi görüntü içeriğinden tespit ediyor | **DOĞRULANAMADI** (sayfalar zaman aşımı). Bib'e alınmadı |
| [wang_2020_vcnet] VCNet (ECCV 2020) | **Kör inpainting:** önce maske tahmini (anlamsal tutarsız bölgeler), sonra maske hatasına dayanıklı onarım. Maske hatası "severe artifacts" doğurur | Hayır. Ama "önce kayıp maskesini tahmin et, sonra kullan" deseninin en yakın görüntü-işleme öncülü |
| [li_2019_hpfcn] (ICCV 2019) | Derin inpainting izlerini yüksek-geçiren FCN ile yerelleştiriyor (adli bilişim) | Hayır |
| [eldesokey_2020_uncertaintydc] (CVPR 2020) | Derinlik tamamlamada, NCNN tabanlı öz-denetimli bir **girdi güven kestiricisi** "disturbed measurements"ı belirliyor (özet) | Evet, ama tek-modaliteli derinlik. Burada sorun da bizimkine benziyor: geçerli görünen ama bozuk değerler |
| [uhrig_2017_sparsity]; [liu_2018_partialconv] | Bilinen maskeyle seyrek/eksik girdi işleme | Bkz. §5, kâhin maske tasarımı |

**Sentez (b):**
- Gizleme izi tespiti video kalite değerlendirmesinde (2004–2008, büyük ölçüde derin öğrenme öncesi) ve görüntü adli bilişiminde (inpainting yerelleştirme) çalışılmış.
- **Bu tür bir maskenin bir nesne dedektörüne ya da füzyon ağırlığına yardımcı girdi olarak verildiği çalışma BULUNAMADI.**
- Derin öğrenmeyle gizleme bölgesini yerelleştiren 2020–2022 çalışması da taramada çıkmadı.

**Proje içi bağlam:**
- H11 §4d'ye göre bizim gri ve önceki-satır şeritlerimiz **kuralla tanınabilir** (16 satırı özdeş şerit temiz val'de 0/420).
- Yani bizim sentetik gizlemelerimiz literatürdeki codec gizlemesinden daha kolay tespit edilir.
- Kör tahminci ancak **zamansal gizlemede** (komşu kareden kopya) zorlanır.

---

## 3. (c) İletim ve kanal durumuyla uyarlamalı füzyon

| Kaynak | Kanal bilgisi füzyona nasıl giriyor? | Görev / veri | Sayı | Bizim kurguyla farkı |
|---|---|---|---|---|
| [chen_2004_channelaware] (IEEE TSP 52(12)) | Sönümlemeli kanal katmanı ekleniyor. Olabilirlik-oranı füzyon kuralı, yerel karar başarımını ve **kanal durumunu** biliyor (özet) | Dağıtık algılayıcılarla karar füzyonu | — | Kavramsal kök: kanal durumu bilgisi füzyon kuralına girer. Karar düzeyinde, öğrenme yok |
| [xu_2022_adjscc] ADJSCC (IEEE TCSVT 32(4)) | SNR, kanal-bazlı yumuşak dikkatle öznitelikleri yeniden ölçekliyor. Tek ağ birçok SNR'de çalışıyor | Kablosuz görüntü iletimi (JSCC) | — | Kanal durumunun **FiLM benzeri koşullama** girdisi olması. Tek modalite |
| [wang_2026_lmscip] LM-SCIP (arXiv 2607.01772, PIMRC 2026) | CASM bağlantı göstergelerini bir "Channel Prompt"a çeviriyor ve dış radar özniteliklerini kapılıyor. Düşük SNR'de görüye geri çekiliyor (özet) | nuScenes, VIRAT; konum, yörünge | nuScenes konum RMSE −%40 (görüye göre) | **Kanal kalitesiyle modalite kapılamanın en yakın örneği.** Ama küresel (SNR), konumsuz, radar-görü, tespit değil |
| TAMF-SC, "Task-Oriented Adaptive Semantic Communication with Multi-Modal Fusion for UAV Object Tracking" (IEEE Xplore 11555430) | SNR-uyarlamalı kanal kazancı, RGB-IR, izleme (arama özeti) | — | — | **DOĞRULANAMADI** (sayfa boş). Bib'e alınmadı |
| [li_2023_v2vlossy] (IEEE TIV 8(4)) | Kayıp öznitelikler **düzgün dağılımlı gürültüyle** değiştiriliyor. LCRN **maske almadan** onarım yapıyor ("must infer the damage from the features themselves"). Ardından dikkat füzyonu | OPV2V (araçlar arası LiDAR) | Towns AP@0.5: V2VAM 0.709 → +LCRN 0.841. Culver 0.761 → 0.846 (Scheme II) | **Kör onarım + füzyon.** Dolgu gürültü olduğu için sıfır imzası yok. Tek modalite, araçlar arası |
| [ren_2024_v2xincop] V2X-INCOP (IEEE TIV 9(4)) | Alınan mesaj kümesi R_i^(t) füzyonu belirliyor ("adaptive to the communication state"). Kesinti göstergesi ayrı bir girdi değil. Kayıp mesaj geçmişten tahmin ediliyor | OPV2V, V2X-Sim, DAIR-V2X | Bireysel algıya göre ortalama +%14.06 / +%13.9 / +%12.07 (özet) | **Mesaj düzeyinde kâhin** (hangi araçtan veri gelmedi bilinir). Kare-altı konum yok |
| [yang_2026_lrv2x] LR-V2X (arXiv 2610.11264) | Alıcı S̃ = S ⊙ M gözlüyor, yani kayıp hücreler **sıfır**. M ayrı bir girdi olarak verilmiyor | DAIR-V2X, V2XREAL | DAIR mAP@0.5: kayıpsız 76.16 → %90 kayıpta 66.90 (metin tablosu) | Kayıp, sıfır imzası yoluyla örtük olarak bildiriliyor (bizim H05 durumumuz) |
| [zhou_2026_afformer] AFFormer (arXiv 2605.01888) | Belirsizlik-güdümlü füzyon. Entropi tabanlı. Gürültü, sönümleme, girişim (özet) | V2XSet, DAIR-V2X | Özette sayı yok | Kanal durumu açık girdi değil (özetten) |
| [bajic_2021_latentinpainting] (ICC 2021 genişletilmişi) | İşbirlikli tespit. Kayıp paketlerin konumu tensörde görünür ("black lines ... indicating the locations of the missing packets"). Gizleme yalnız bu konumlara uygulanıyor (PDE inpainting) | YOLOv3, COCO val2017 | Kayıpsız mAP@0.5 0.56. %5 kayıpta sıfır dolguyla ~0.36. p 0.05–0.30 ortalamasında onarımsıza göre kazanç Navier-Stokes 0.3823, Telea 0.3837, SiLRTC-250 0.3101 (birim ve tanım Şekil 3'e bağlı, ayrıntısı alınmadı) | **Kâhin konumla gizleme, tek modalite.** "%5 kayıp ≈ −20 mAP50 puanı" sıfır dolgunun ne kadar yıkıcı olduğunu gösteriyor |
| [cheng_2024_grace] GRACE (NSDI 24) | "If a packet is lost, the decoder assigns zero to each element whose position is mapped to the lost packet." Alıcı kaybı biliyor ve kodlayıcıya bildiriyor. Eğitimde gizil tensör rastgele sıfırlanıyor: %80 olasılıkla kayıp 0, %20 olasılıkla {10…60}% arasından | Gerçek zamanlı video | FEC'e göre çözülemeyen kare −%95, takılma −%90 (özet) | **Sıfır dolgu burada meşru bir kâhin kodlamasıdır**, çünkü alıcı kaybın yerini gerçekten biliyor ve tasarım bunu kullanıyor |

**Sentez (c):**
1. İletişim tarafında kayıp konumu **alıcıda bilinen meşru bir yan bilgidir.** Sinir kodeklerinde ve öznitelik iletiminde bu bilgi en sık **sıfır yazılarak** modele aktarılır [cheng_2024_grace; yang_2026_lrv2x].
   - Bu yüzden bizim "sıfır imzası" bulgumuz bir hata türü değildir. Örtük bir kâhin kanalıdır.
   - Sorun, piksel alanında gizleme yapan bir kod çözücüde (gri, önceki satır, hareket-dengelemeli gizleme) bu kanalın **kapanmasıdır.**
2. Kanal kalitesiyle **modalite** kapılama yalnız küresel SNR düzeyinde var [wang_2026_lmscip]. Piksel ya da dilim düzeyinde iletim maskesiyle RGB-T füzyon ağırlığı **BULUNAMADI.**
3. **DDIL / taktik ağ** bağlamında RGB-T tespit füzyonunu paket kaybı profiliyle sayısal olarak değerlendiren birincil çalışma **BULUNAMADI.** Aramada yalnız kavram ve mimari yazıları çıktı (SEI/CMU blogu, Atlantic Council notu). Bunlar hakemli değil, bib'e alınmadı.
4. Pratik not: FFmpeg `AVFrame` yapısında kare düzeyinde bir `decode_error_flags` alanı var. Makroblok düzeyinde hata haritası bu API sayfasında görülmedi (doxygen, kısmi okuma).
   - Yani yaygın bir kod çözücüde kayıp konumu uygulamaya **kendiliğinden** gelmeyebilir. Taşıma (RTP sıra numarası) ve dilim eşlemesinden türetilmesi gerekir.
   - Bu bir mühendislik çıkarımıdır, kaynaklı bir bulgu değildir.

---

## 4. (d) Yardımcı görev olarak bozulma tahmini

| Kaynak | Ne yapıyor | Sağlamlık kazancı (sayı) | Modalite |
|---|---|---|---|
| [cekirdek: shi_2026_pgfm] | Aşama 1: tür sınıflandırması + şiddet sıralaması + uzamsal maske. Aşama 2: tespit | Tür-tek / şiddet-tek ablasyonu (Tablo 4, ATR-UMOD aktarımı): 25.4 / 28.2, tamamı 35.7. Maske ablasyonu yok | **Çok-modaliteli (RGB-T)** |
| [gu_2026_pdad] PDAD (Sci. Rep. 16:35431) | Dedektör özniteliklerinden bozulma türünü ve şiddetini kestiren yardımcı dal ("Param predict"). Çıkarımda atılıyor (özet + arama parçası) | Özette "gains over SOTA" (HomeObjects-3K). Sayısal ablasyon **DOĞRULANAMADI** (nature.com oturum yönlendirmesi) | Tek (RGB) |
| [becker_2026_selfaware] (ACCV 2026) | Karşıtsal bozulma gömme başı ve temiz prototipe uzaklıkla öz-farkındalık. Ana amaç izleme (AUROC) | Tespit mAP'ine etkisi özette **yok** | Tek |
| [guo_2019_cbdnet] CBDNet | Gürültü kestirim alt-ağı + kör olmayan gürültü giderici. Asimetrik kayıp, gürültünün **az** kestirilmesini daha çok cezalandırıyor | Gerçek gürültüde SOTA (özet) | Tek. **Kör = kestirim + kâhin-koşullu** deseninin klasik örneği |
| [zhang_2018_ffdnet] FFDNet | Gürültü düzeyi haritası girdi olarak veriliyor (kâhin koşullama) | — | Tek |
| [wang_2020_vcnet] | Maske tahmini, sonra onarım | — | Tek |
| [li_2020_cat] | Zorluk etiketleriyle zorluk-özgü dallar | — | RGBT izleme |

**Sentez (d):**
- Bozulma türü veya şiddetini yardımcı görev olarak kestirmek tek-modaliteli tespitte [gu_2026_pdad] ve çok-modaliteli RGB-T'de [cekirdek: shi_2026_pgfm] var.
- **Yardımcı şiddet regresyonunun tespit mAP'ine katkısını izole eden kontrollü ablasyon BULUNAMADI.** PG-FM'de maske denetimi ablasyonu yok. PDAD sayıları doğrulanamadı.
- "Kör kestirici + kâhin-koşullu işlemci" ayrıştırması (CBDNet/FFDNet) bizim önerimiz için hazır bir şablon. Kâhin koşulu üst sınırı verir, kör kestirici o sınırın ne kadarını geri kazandığını gösterir.

---

## 5. Kâhin maske ve "dolgu değerinden bağımsızlık": doğrudan ilgili kaynaklar

| Kaynak | Bulgu (birincil özetten) | Bizim için anlamı |
|---|---|---|
| [liu_2018_partialconv] | Mevcut yöntemler "conditioned on both valid pixels as well as the substitute values in the masked holes (typically the mean value)". Kısmi evrişim "masked and renormalized to be conditioned on only valid pixels" | **Maske biliniyorsa dolgu değeri ilke olarak önemsizleşir.** H05'in sıfır-imzası bağımlılığının doğrudan çaresi |
| [uhrig_2017_sparsity] | Sıradan CNN'ler seyrek veride "perform poorly ... even when the location of missing data is provided to the network" | **Maskeyi yalnız ek kanal olarak vermek yetmeyebilir.** Maske evrişime ya da füzyon ağırlığına yapısal olarak girmeli |
| [yi_2020_zeroimputation] | Sıfır atama, ağın çıktısını eksik giriş sayısına göre büyük ölçüde değiştiriyor (değişken seyreklik sorunu). Çare: seyreklik normalizasyonu | Sıfır doldurulmuş girdide ağın "kayıp oranı"nı sıfır sayısından okuması bilinen bir olgu. Bizim sıfır-imzası bulgumuzun genel ML karşılığı. Önerilen yeniden normalizasyon (geçerli oranla ölçekleme), kâhin füzyonda doğal bir varyant |
| [eldesokey_2020_uncertaintydc] | Bilinen geçerlilik + öğrenilmiş girdi güveni | Kâhin (geçerlilik) ile kör (bozuk ölçüm) birlikte kullanılıyor |
| [shin_2024_crm] CRM (ICRA 2024) | RGB-T'de tamamlayıcı rastgele **yama maskeleme** (oran 0.5, yama 32 en iyi: 61.2 mIoU). Maskelenen yamalar **öğrenilebilir maske jetonu** ile dolduruluyor (Denk. 1). Testte yalnız tam modalite düşürme var: MFNet RGB-düş 53.1, THR-düş 52.7 (CMX 44.7 / 39.2, Tablo I) | H05'e (blok-dropout) en yakın RGB-T öncül. Öğrenilebilir jeton da bir "imza"dır. Testte kısmi kayıp ve gerçekçi dolgu **denenmemiş** |
| [cheng_2024_grace]; [bajic_2021_latentinpainting]; [ren_2024_v2xincop] | Alıcı kaybı biliyor, tasarım bunu kullanıyor | Kâhin maskenin **meşruiyeti** için atıf zinciri |
| Proje içi H09b (s0, n = 1) | Kayıp yeri bilinip düşen modalite yerelde sıfırlanınca (kâhin-0) kapısız H01 p50'de +6.61 mAP50 kazanıyor (H02: +7.27). Aynı kâhin altında H01, H02'den +4.14 iyi | Kâhin maskenin etki büyüklüğü için **proje içi çıpa** |
| Proje içi H11 d1 (s0, n = 1) | H05 (sıfır-dolgulu blok-dropout) H01'e göre: sıfır dolguda paket +8.16, gri −1.22, önceki satır −0.57. H05'in kazancı H01'in "küresel modalite öldü" kusurunu geri alıyor (§4b) | Kör kestiricinin hangi dolguda sınanacağını belirliyor |

---

## 6. BOŞLUK DEĞERLENDİRMESİ

| İddia | Durum | Dayanak |
|---|---|---|
| Koşul/kalite tahminiyle modalite ağırlıklandırma (küresel) | **Bilinen** | IAF R-CNN, Guan 2019, MBNet, TriNetra, spektral tanımlayıcılar, UNO, QMF, LM-SCIP |
| Bozulma türü + şiddeti + **uzamsal maskesi** açıkça denetlenen güvenilirlik → füzyon modülasyonu (RGB-T tespit) | **Bilinen** (bir çalışma, ön-baskı) | PG-FM (arXiv 2610.41204) |
| Yoğun uzamsal bozulma maskesi denetimiyle piksel başına modalite ağırlığı | **Bilinen** (kamera-LiDAR, sürüş) | VG-SAF (arXiv 2608.24366) |
| İletim kaybında alıcının kayıp konumunu bilmesi ve bunu gizleme/onarımda kullanması | **Bilinen** (tek modalite / araçlar arası) | GRACE, Bajić 2021, V2X-INCOP |
| Sıfır doldurmanın ağa eksiklik miktarını sızdırması (sıfır-imzası) | **Genel ML'de bilinen** | Yi 2020 (VSP), Liu 2018 (dolguya koşullanma) |
| RGB-T tespitte **paket/dilim kaybında** sıfır-imzası kısayolunun gösterilmesi: blok-dropout kazancı yalnız sıfır dolguda var, gri ve önceki satırda yok | **BULUNAMADI → bizim protokol bulgumuz** | Proje içi H11 d1 (n = 1, dalga 2 bekleniyor) |
| **Gerçekçi gizleme altında kayıp konumunu/oranını kör olarak öğrenip RGB-T füzyon ağırlığına bağlayan, sıfır-imzasız protokolde değerlendirilen tespit** | **Kısmen bilinen; dar boşluk.** Fikir PG-FM/VG-SAF ile bilinir. Paket kaybı, gizleme dolgusu, sıfır-imzası kontrolü ve kâhin üst sınırıyla kıyas yok | §1, §2, §3 |
| **Kâhin maske (iletim katmanından, ör. RTP sıra no / dilim eşlemesi) → RGB-T füzyon ağırlığı; dolgu türünden bağımsızlık testi** | **BULUNAMADI (boşluk).** İletişim-ML'de kâhin bilgi standart, ama çok-modaliteli piksel-alanı füzyonda kullanılmamış | §3, §5 |

**Karar:**
- "Bozulma tahmini + ağırlıklandırma" **genel olarak bilinen** bir fikirdir. Makalede "ilk kez" denemez. PG-FM ve VG-SAF mutlaka atıflanmalı.
- Savunulabilir yeni katkı **iki parçalıdır:**
  1. **Kâhin–kör ayrıştırması:** iletim yan bilgisiyle (kâhin maske) elde edilen kazancın, kör kayıp kestiricisiyle ne kadarının geri kazanıldığı.
  2. **Bu ayrıştırmanın sıfır-imzası olmayan dolgularda yapılması.**
- İkisi birlikte, H11 bulgusunu ("sıfır dolgu kazancı şişirir") olumlu bir tasarım sonucuna çevirir.

---

## 7. Hipotez önerisi (yeni ve test edilebilir; ucuzdan pahalıya)

### Öneri 1: H-KM "Kâhin maske füzyonu, dolgudan bağımsız mı?" (0 L4, yalnız çıkarım, ilk yapılmalı)
- **Tasarım:** H01 s0 ağırlığı (eğitim yok). Paket p30/p50, üç dolgu: sıfır, gri, önceki satır. Kayıp maskesi M_m (modalite m, piksel düzeyi) dışarıdan verilir; bu, alıcının bildiği yan bilgidir. Füzyon noktalarında (P3/P4/P5, H09b'deki kâhin-0 kancası) üç kol:
  - **(K0)** düşen modalitenin özniteliği kayıp hücrelerde sıfırlanır. Bu H09b'nin aynısıdır, ama gri ve satır dolgusunda.
  - **(KR)** K0'a ek olarak, sağlam modalite o hücrede yeniden normalize edilir. Ölçek = toplam modalite sayısı / o hücrede geçerli modalite sayısı; tek modalite kaybolduğunda 2 olur. Bu kısmi evrişim [liu_2018_partialconv] ve seyreklik normalizasyonu [yi_2020_zeroimputation] mantığıdır (ölçek tanımı bizim uyarlamamız, kaynaklarda bu biçimde yok).
  - **(Kp)** yalnız kayıp **oranı** p (küresel skaler) bilinir. Modalite özniteliği (1−p) ile ölçeklenir. "Konum gerekli mi?" kontrolüdür.
- **Öngörü:** K0 kazancı (H01'e göre) gri ve satır dolgusunda da sıfır dolgudaki kadar olur (+5…+7). Gerekçe: maske dolgu içeriğini füzyondan çıkarır [liu_2018_partialconv]. Kp ≈ 0 olur.
- **Proje içi çıpa:** H09b kâhin-0 p50 +6.61 (sıfır dolgu).
- **Karar kuralı önerisi:** R_KM = Δ_K0(gri) / Δ_K0(sıfır) ≥ 0.6 ise **dolgudan bağımsız**; < 0.3 ise **dolguya bağlı.**
- **Neden yeni:** RGB-T'de iletim maskesiyle füzyon ve dolgudan bağımsızlık testi literatürde bulunamadı (§6).
- **Görülmemiş kadar iyi eşiği (öneri):** kâhin altında paket p50 mAP50 > temiz mAP50 − 1 ise KIRMIZI BAYRAK. Kayıp bilgisi yok edilen içeriği geri getiremez.

### Öneri 2: H-KK "Kör kayıp kestiricisi, kâhin açığının ne kadarını kapatır?" (eğitim, ≈1 L4-sa)
- **Tasarım:** H01 ebeveyni üzerine her modalite için hafif bir **maske kestirim başı** eklenir (P3 çözünürlüğünde; BCE + Dice). Hedef, simüle edilen M_m'dir; etiket maliyeti yoktur.
  - Füzyon ağırlığı w_m = 1 − m̂_m (durdurulmuş gradyan), K0/KR ile aynı yerden uygulanır.
  - **Kritik protokol:** eğitimde dolgu rastgeleleştirilir (sıfır / gri / önceki satır / gürültü). Böylece sıfır kısayolu kapanır.
  - Değerlendirmede bir **tutulmuş gizleme** kullanılır: komşu kareden zamansal kopya. M3FD ardışık video karelerinden oluşur (çekirdek §8-1), dolayısıyla bu gerçekçi codec gizlemesine yakın ve kuralla tanınması zor bir dolgudur.
- **Ölçütler:**
  - Maske AUROC/IoU (dolgu başına).
  - Paket mAP50.
  - **Kâhin açığı kapanma oranı** C = (Kör − H01) / (Kâhin − H01), dolgu başına.
- **Öngörü:**
  - Gri ve önceki satırda C yüksek olur (≥0.6), çünkü bu şeritler kuralla tanınabilir (H11 §4d).
  - Zamansal kopyada C düşük olur (<0.3).
  - Temiz performansa etki ±1 içinde kalır.
- **Neden yeni:** PG-FM'de maske denetimi var, ama dolgu kısayolu, gizleme ve kâhin karşılaştırması yok. VG-SAF kamera-LiDAR'da. Kör/kâhin ayrıştırmasının (CBDNet/FFDNet şablonu) RGB-T paket kaybında yapılması bulunamadı.
- **H02 dersi:** H02'nin denetimsiz uzamsal kapısı yerel kayıp sinyali olmadığı için başarısız oldu (H02.md "Öğrenilen"). Bu öneri o eksikliği açık maske denetimiyle giderir. MQCODet'in görev-türevli yerel hedefi [li_2026_mqcodet], etiketsiz bir alternatif kol olarak eklenebilir.
- **Görülmemiş kadar iyi eşiği:** Kör > Kâhin + 0.5 mAP50 ise KIRMIZI BAYRAK (maske sızıntısı ya da kâhin uygulama hatası). Tutulmuş zamansal kopyada maske AUROC > 0.95 ise sızıntı denetimi yapılmalı.

### Öneri 3 (isteğe bağlı): H-KF "Kanal oranıyla FiLM"
ADJSCC [xu_2022_adjscc] ve LM-SCIP [wang_2026_lmscip] tarzında p (paket kayıp oranı) FiLM koşulu olarak verilir. Öneri 1'deki Kp ≈ 0 çıkarsa **atlanmalıdır.**

**Öncelik:** Öneri 1 → (K0 gri/satırda tutarsa) Öneri 2. Öneri 1 maliyetsizdir ve sonucu ne olursa olsun makaleye bir cümle kazandırır:
- Tutarsa: "iletim yan bilgisi gerçekçi gizlemede de kazandırır."
- Tutmazsa: "kâhin kazancı da sıfır imzasına bağlıdır."

---

## 8. Makalede kullanılabilecek konumlama cümlesi (abartısız)

**Türkçe:**
> Bozulma kestirimiyle modalite ağırlıklandırma RGB-T tespitte yeni değildir: aydınlanma-farkında ağırlıklandırma [li_2019_iafrcnn; guan_2019_illumination] ve bozulma türü, şiddeti ve uzamsal maskesiyle denetlenen güvenilirlik modülasyonu [shi_2026_pgfm] önerilmiştir. Kamera-LiDAR'da yoğun bozulma maskesiyle piksel başına güvenilirlik de çalışılmıştır [tao_2026_vgsaf]. Bu çalışmaların bozulmaları görsel olarak belirgindir. İletim kaybında ise alıcı kayıp konumunu bilir ve sinir kodekleri bu bilgiyi kayıp konumları sıfırlayarak kullanır [cheng_2024_grace; bajic_2021_latentinpainting]. Biz, piksel alanında gizleme yapılan (gri, önceki satır) bir RGB-T tespit hattında, sıfır dolgunun modele örtük bir kayıp göstergesi sağladığını ve blok-dropout kazancının bu göstergeye bağlı olduğunu gösteriyoruz. Ardından iletim katmanından gelen kayıp maskesinin (kâhin) ve öğrenilmiş bir kayıp kestiricisinin (kör) füzyondaki katkısını, sıfır imzası olmayan dolgularda ayrıştırıyoruz.

**İngilizce karşılığı:**
> Degradation-aware modality weighting is not new in RGB-T detection: illumination-aware weighting [li_2019_iafrcnn; guan_2019_illumination] and reliability modulation supervised by corruption type, severity and spatial masks [shi_2026_pgfm] have been proposed, and dense degradation-mask supervision has been used for camera–LiDAR fusion [tao_2026_vgsaf]. These works consider visually salient corruptions. Under transmission loss, by contrast, the receiver knows where data were lost, and neural codecs exploit this by zeroing lost positions [cheng_2024_grace; bajic_2021_latentinpainting]. We show that in an RGB-T detection pipeline with pixel-domain concealment, zero filling acts as an implicit loss indicator on which block-dropout gains depend, and we then separate the contribution of a transport-layer loss mask (oracle) from that of a learned loss estimator (blind) under fills that carry no such signature.

**Yazılmaması gerekenler:**
- "ilk bozulma-farkında RGB-T füzyon"
- "kayıp konumu tahmini yenidir"
- PG-FM ve VG-SAF'ı anmadan yenilik iddiası

---

## 9. Türkçe terim önerileri

| Türkçe | İngilizce |
|---|---|
| hata gizleme | error concealment |
| kör / kör olmayan gizleme | blind / non-blind concealment |
| kâhin (iletim) maskesi | oracle (transport-layer) loss mask |
| kayıp kestiricisi | loss (corruption) mask estimator |
| sıfır imzası / sıfır-atama yanlılığı | zero-fill signature / zero-imputation (sparsity) bias |
| kanal-bilgili füzyon | channel-aware fusion |
| kısmi evrişim | partial convolution |
| kâhin açığı kapanma oranı | oracle-gap closure ratio |
| yardımcı şiddet regresyonu | auxiliary severity regression |

---

## 10. Taranan sorgular (özet)

- illumination-aware IAF R-CNN; RGB-T quality estimation + explicit degradation severity
- QMF; ControlFusion degradation prompts; corruption-aware LiDAR-camera fusion
- Choosing Smartly; blind inpainting VCNet; GRACE packet loss; collaborative intelligence + tensor completion
- no-reference packet-loss artifact detection; V2V lossy communication; channel-aware decision fusion; ADJSCC
- channel-aware multimodal semantic communication; DDIL edge fusion; detection under packet loss
- UAV semantic comm multimodal; RGB-T evidential fusion; auxiliary degradation estimation for detection
- CBDNet; missing-indicator / mask token in RGB-T; CRM; sparsity invariant / confidence propagation
- spatial reliability map + corruption mask supervision; packet-loss-aware cooperative perception; zero imputation
- OpenAlex künye doğrulamaları (aşağıda)

## 11. Kaynak listesi (URL; erişim 2026-12-08)

- IAF R-CNN: https://arxiv.org/pdf/1803.05347 ; https://ar5iv.arxiv.org/html/1803.05347
- Guan 2019: https://arxiv.org/pdf/1802.09972 ; OpenAlex https://api.openalex.org/works?search=Fusion%20of%20multispectral%20data%20through%20illumination-aware%20deep%20neural%20networks%20for%20pedestrian%20detection
- PG-FM: https://arxiv.org/html/2610.41204
- VG-SAF: https://arxiv.org/abs/2608.24366
- CAF: https://link.springer.com/chapter/10.1007/978-3-032-05060-1_13 (yönlendirme) ; https://api.openalex.org/works/doi:10.1007/978-3-032-05060-1_13
- MQCODet: https://arxiv.org/abs/2611.28850 ; https://arxiv.org/html/2611.28850
- Alotaibi 2026: https://www.mdpi.com/2227-7080/14/11/720
- Spektral tanımlayıcılar: https://arxiv.org/abs/2606.01173
- Mees 2016: https://arxiv.org/abs/1707.05733v2 ; OpenAlex https://api.openalex.org/works?search=Choosing%20smartly%20adaptive%20multimodal%20fusion%20for%20object%20detection%20in%20changing%20environments
- SSMA: OpenAlex https://api.openalex.org/works?search=Self-Supervised%20Model%20Adaptation%20for%20Multimodal%20Semantic%20Segmentation
- UNO: https://arxiv.org/abs/1911.05611 ; OpenAlex https://api.openalex.org/works?search=Uncertainty-aware%20Noisy-Or%20Multimodal%20Fusion%20for%20Unanticipated%20Input%20Degradation
- QMF: https://arxiv.org/abs/2306.02050 ; https://proceedings.mlr.press/v202/zhang23ar.html
- TMC (Han vd.): OpenAlex https://api.openalex.org/works?search=Trusted%20Multi-View%20Classification%20with%20Dynamic%20Evidential%20Fusion
- UTFNet: https://api.openalex.org/works/doi:10.1109/LGRS.2023.3322452
- CAT: OpenAlex https://api.openalex.org/works?search=Challenge-Aware%20RGBT%20Tracking ; FANet: https://arxiv.org/pdf/1811.09855 ; OpenAlex araması
- CRM: https://ar5iv.labs.arxiv.org/html/2303.17386 ; OpenAlex https://api.openalex.org/works?search=Complementary%20Random%20Masking%20for%20RGB-Thermal%20Semantic%20Segmentation
- ControlFusion: https://arxiv.org/abs/2503.23356 ; https://arxiv.org/html/2503.23356v3
- RSGMamba (incelendi, bib'e alınmadı): https://arxiv.org/abs/2604.12319
- PDAD: https://www.nature.com/articles/s41598-026-63984-0 (yönlendirme) ; OpenAlex https://api.openalex.org/works?search=Progressive%20degradation-aware%20distillation%20robust%20indoor%20object%20detection
- Becker vd.: https://arxiv.org/abs/2602.18394
- CBDNet: https://openaccess.thecvf.com/content_CVPR_2019/html/Guo_Toward_Convolutional_Blind_Denoising_of_Real_Photographs_CVPR_2019_paper.html ; OpenAlex araması
- FFDNet: OpenAlex https://api.openalex.org/works?search=FFDNet%20Toward%20a%20Fast%20and%20Flexible%20Solution%20for%20CNN%20based%20Image%20Denoising
- VCNet: https://arxiv.org/abs/2003.06816 ; OpenAlex araması
- Li & Huang 2019: OpenAlex https://api.openalex.org/works?search=Localization%20of%20Deep%20Inpainting%20Using%20High-Pass%20Fully%20Convolutional%20Network
- Partial conv: https://arxiv.org/abs/1804.07723 ; https://research.nvidia.com/labs/adlr/publication/partialconv-inpainting/ ; https://api.openalex.org/works/doi:10.1007/978-3-030-01252-6_6
- Sparsity Invariant CNNs: https://arxiv.org/abs/1708.06500 ; OpenAlex araması
- Eldesokey 2020: https://arxiv.org/abs/2006.03349 ; https://openaccess.thecvf.com/content_CVPR_2020/html/Eldesokey_Uncertainty-Aware_CNNs_for_Depth_Completion_Uncertainty_from_Beginning_to_End_CVPR_2020_paper.html
- Yi 2020: https://arxiv.org/abs/1906.00150 ; https://iclr.cc/virtual/2020/poster/1858
- Reibman 2004: https://engineering.purdue.edu/~reibman/papers/IEEETransMultiMedia04_MSE.pdf ; OpenAlex araması
- Kanumuri 2006: https://escholarship.org/uc/item/3fv6p9xn ; OpenAlex araması
- Bajić 2021: https://arxiv.org/abs/2102.00142 ; https://ar5iv.labs.arxiv.org/html/2102.00142 ; ICC: OpenAlex https://api.openalex.org/works?search=Latent%20Space%20Inpainting%20for%20Loss-Resilient%20Collaborative%20Object%20Detection
- GRACE: https://arxiv.org/abs/2305.12333 ; https://arxiv.org/html/2305.12333v4 ; https://www.usenix.org/conference/nsdi24/presentation/cheng
- Li vd. 2023 (V2V lossy): https://ar5iv.labs.arxiv.org/html/2212.08273 ; OpenAlex araması
- V2X-INCOP: https://arxiv.org/abs/2304.11821 ; https://arxiv.org/html/2304.11821v2 ; OpenAlex araması
- LR-V2X: https://arxiv.org/abs/2610.11264 ; https://arxiv.org/html/2610.11264
- AFFormer: https://arxiv.org/abs/2605.01888
- Chen vd. 2004: OpenAlex https://api.openalex.org/works?search=Channel%20aware%20decision%20fusion%20in%20wireless%20sensor%20networks
- ADJSCC: https://arxiv.org/abs/2012.00533 ; OpenAlex araması
- LM-SCIP: https://arxiv.org/abs/2607.01772
- FFmpeg AVFrame: https://ffmpeg.org/doxygen/trunk/structAVFrame.html
- arXiv kategori doğrulaması: http://export.arxiv.org/api/query?id_list=1802.09972,2303.17386,2611.28850,2503.23356,1804.07723,1708.06500,2212.08273,1811.09855
- Doğrulanamayanlar: https://ieeexplore.ieee.org/document/11555430/ (boş) ; https://pmc.ncbi.nlm.nih.gov/articles/PMC13364440/ ve https://www.mdpi.com/1424-8220/26/13/4145 (erişim engeli) ; https://www.eurasip.org/Proceedings/Eusipco/Eusipco2008/papers/1569101860.pdf (zaman aşımı) ; https://ece.uwaterloo.ca/~z70wang/publications/iciar20_macroblk.pdf (zaman aşımı) ; https://www.researchgate.net/publication/327323210_Video_Transmission_Artifacts_Detection_Using_No-Reference_Approach (yalnız arama özeti)
- Hakemsiz bağlam (bib'e alınmadı): https://www.sei.cmu.edu/blog/networking-at-the-tactical-and-humanitarian-edge/ ; https://www.atlanticcouncil.org/content-series/strategic-insights-memos/employing-artificial-intelligence-for-joint-operations/
