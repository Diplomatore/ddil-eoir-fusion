# FFmpeg sürüm sabitleme (H15 aşama 0; 2026-12-09, ilk kodlamadan önce)

Makine-okur kayıt: `env/ffmpeg.json` (`h15_kodek.py arac` üretir; her `hazirla` ve kuyruk kapısı ffmpeg.exe sha256'sını buna karşı sınar).

| Alan | Değer |
|---|---|
| Kaynak | gyan.dev Windows yapısı, `ffmpeg-9.1-essentials_build.zip` (programatik indirme) |
| zip sha256 | `b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd` (yayımcının sha256 dosyasıyla aynı) |
| Yol | `env/araclar/ffmpeg/ffmpeg-9.1-essentials_build/bin/ffmpeg.exe` |
| ffmpeg.exe sha256 | `ed8f66cb877087a96f5bbb40a2944f0e764f2ad8870d5cb647360d912e62bc07` |
| ffprobe.exe / ffplay.exe sha256 | `df0199f6…` / `b548206c…` (kullanılmıyor) |
| `-version` | `ffmpeg version 9.1-essentials_build-www.gyan.dev` · libavcodec 63.24.100 · libavutil 61.19.100 · libavformat 63.16.100 |
| `-buildconf` | `--enable-gpl --enable-version3 --enable-static … --enable-libx264 …` (tam dizge ffmpeg.json `configuration`) |
| libx264 | `x264 - core 165 r3223 0480cb0` (kodlanan akışın SEI kullanıcı verisinden) · pix_fmt: yuv420p … gray (4:0:0 destekli) |
| Lisans | FFmpeg LGPL-2.1+; bu yapı `--enable-gpl --enable-version3` ile → bütünüyle **GPL-3.0+** (kart GPL-2.0+ varsaymıştı: version3 bayrağı yüzünden v3). x264 GPL-2.0+. |
| Kullanım | Yalnız yerel alt süreç (boru üzerinden ham görüntü). İkili ya da değiştirilmiş kod **dağıtılmaz**; betiklerimiz FFmpeg'e bağlanmaz → betik lisansı etkilenmez. H.264 patent havuzu yükümlülüğü dağıtım/ticari kullanıma bağlı; yerel akademik değerlendirmede yok. |
| Sürüm şartı (kart ≥ 6.1) | 9.1 ✓ |

## HEVC gizleme denetimi (kart Ablasyon (i))
FFmpeg `n9.1` etiketinin `libavcodec/hevc/` kaynakları (hevcdec.c/h, cabac, filter, mvs, parse, parser, pred, ps, refs, sei, dsp, data; GitHub raw, 2026-12-09) içinde `ff_er_` / `ERContext` çağrısı **yok** (aynı sürümde `h264_slice.c`: `ff_er_frame_start`, `ff_er_add_slice`; `h264dec.c`: `ff_er_init`). Sonuç: HEVC kod çözücüsünde error_resilience gizlemesi bağlı değil → H.265 kolu kapsam dışı kalır (kartın beklentisiyle aynı).

## Kodlayıcı/kod çözücü gözlemleri (betimleyici; kart komutu AYNEN)
- x264 CQP'de `-qp 23` P-kare QP'sidir; tüm-intra akışta I-kare QP'si ip_ratio 1.40 ile ≈ 20 (x264 seçenek dizgesi ffmpeg.json'da). Kart komutu değiştirilmedi; makalede "QP 23 (x264 CQP; I-kare etkin QP ≈ 20)" yazılmalı.
- Kod çözme: kart komutu + `-fps_mode passthrough` (kare düşürme/çoğaltma yok) ve çıktı `-pix_fmt` RGB için yuv420p (renk dönüşümü kodlamadakiyle aynı BT.601 sınırlı aralık OpenCV matrisiyle Python'da), IR için gray.
- Makale cümlesi: "FFmpeg 9.1 (libx264 core 165), varsayılan hata gizleme (guess_mvs+deblock), tek iş parçacığı".
