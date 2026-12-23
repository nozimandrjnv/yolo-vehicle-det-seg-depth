[README.md](https://github.com/user-attachments/files/36758346/README.2.md)
# ARAÇ ANALİZ AI SUITE — ÇEVRİMDIŞI MODEL PAKETİ
`app/src/main/assets/models/`

> **Ostim Teknik Üniversitesi • Bilgisayar Mühendisliği**  
> **BİL 403 Mobil Sistemlerde Uygulama Geliştirme** • Öğr. Gör. Cengizhan Dumlu  
> **Ekip:** Nozima Nodirjonova (nesne tespiti) • Süeda Berra Kuru (segmentasyon) • İrem Gürsoy (metrik derinlik)

---

## İÇİNDEKİLER
1. [Bu klasör ne işe yarar?](#1-bu-klasör-ne-işe-yarar)
2. [Özet tablo](#2-özet-tablo)
3. [Model kartları](#3-model-kartları)
   - [3.1 Nesne tespiti — vehicle_detection.tflite](#31-nesne-tespiti--vehicle_detectiontflite)
   - [3.2 Segmentasyon — car_parts_yolo26_seg.tflite](#32-segmentasyon--car_parts_yolo26_segtflite)
   - [3.3 Metrik derinlik — yolo26m_depth_best_640_fp32.tflite](#33-metrik-derinlik--yolo26m_depth_best_640_fp32tflite)
4. [Ortak ön işleme ve geri dönüşüm](#4-ortak-ön-işleme-ve-geri-dönüşüm)
5. [Son işleme (çıkışların çözülmesi)](#5-son-işleme-çıkışların-çözülmesi)
6. [Doğrulama kuralları (yanlış model nasıl reddedilir?)](#6-doğrulama-kuralları-modelrepository--modelvalidator)
7. [Eşikler ve ayarlar](#7-eşikler-ve-ayarlar-analysissettings--yalnızca-bellekte)
8. [En yakın nokta ölçümü](#8-en-yakın-nokta-ölçümü-coredepthdepthmeasurementkt)
9. [Renk ölçeği](#9-renk-ölçeği-iki-panel-ortak)
10. [Canlı akıcılık ve performans](#10-canlı-akıcılık-ve-performans)
11. [Gizlilik ve çevrimdışı çalışma](#11-gizlilik-ve-çevrimdışı-çalışma)
12. [Bir modeli değiştirme / yeni model ekleme](#12-bir-modeli-değiştirme--yeni-model-ekleme)
13. [Sık karşılaşılan hatalar](#13-sık-karşılaşılan-hatalar)
14. [Bütünlük kontrolü (SHA-256)](#14-bütünlük-kontrolü-sha-256)
15. [Sürüm notları](#15-sürüm-notları)

---

## 1. BU KLASÖR NE İŞE YARAR?
Uygulamanın kullandığı üç yapay zekâ modelinin tamamı bu klasörde, APK'nın içinde gelir. Modeller cihazın işlemcisinde LiteRT (TensorFlow Lite 1.4) ile çalışır.

- İnternet bağlantısı, sunucu, giriş veya model indirme **YOKTUR**.
- Eğitim, doğrulama, test veri seti veya GT (ground truth) dosyası pakete **KONMAZ**; uygulama veri seti istemez ve indirmez.
- Klasörde yalnızca `.tflite` modelleri ve bu belge bulunur. Model bilgileri (görev, sınıf listesi, giriş boyutu) her `.tflite` dosyasının içine gömülü `metadata.json`'dan okunur.

---

## 2. ÖZET TABLO

| Dosya | Görev | Mimari | Sınıf | Boyut | Kullanan mod(lar) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `vehicle_detection.tflite` | detect | YOLOv8m | 13 | 98,9 MB | Object Detection |
| `car_parts_yolo26_seg.tflite` | segment | YOLO26m-seg | 3 | 90,0 MB | Segmentation, Depth |
| `yolo26m_depth_best_640_fp32.tflite` | depth | YOLO26m-depth | — | 84,4 MB | Depth |

Tüm modeller: FP32, giriş `FLOAT32 [1,3,640,640]` NCHW, RGB, `piksel/255.0`.

---

## 3. MODEL KARTLARI

### 3.1 NESNE TESPİTİ — `vehicle_detection.tflite`
**Sorumlu:** Nozima Nodirjonova

- **Kaynak dosya:** `last.tflite`
- **Mimari:** YOLOv8m (Ultralytics), FP32
- **Giriş:** `FLOAT32 [1,3,640,640]` NCHW
- **Çıkış:** `FLOAT32 [1# 🚗 Araç Analiz AI Suite

**Çevrimdışı, cihaz içinde çalışan üç modelli araç görüntü analizi uygulaması (Android)**

Nesne tespiti • Örnek segmentasyonu • Metrik derinlik tahmini

| | |
| :--- | :--- |
| **Üniversite / Bölüm** | Ostim Teknik Üniversitesi • Bilgisayar Mühendisliği |
| **Ders** | BİL 403 (1) – Mobil Sistemlerde Uygulama Geliştirme |
| **Öğretim Görevlisi** | Öğr. Gör. Cengizhan Dumlu |
| **Platform** | Android 7.0+ (API 24) • hedef API 36 |
| **Dil** | Kotlin • Jetpack Compose |

### 👥 Ekip

| Ad Soyad | Öğrenci No | Sorumlu olduğu modül |
| :--- | :---: | :--- |
| Nozima Nodirjonova | 230206921 | Nesne tespiti (YOLOv8m) |
| Süeda Berra Kuru | 230206026 | Segmentasyon (YOLO26m-seg) |
| İrem Gürsoy | 230206018 | Metrik derinlik (YOLO26m-Depth) |

---

## 📑 İçindekiler

1. [Proje hakkında](#-proje-hakkında)
2. [Özellikler](#-özellikler)
3. [Kullanılan teknolojiler](#-kullanılan-teknolojiler)
4. [Yapay zekâ modelleri](#-yapay-zekâ-modelleri)
5. [Mimari](#-mimari)
6. [Kurulum ve çalıştırma](#-kurulum-ve-çalıştırma)
7. [Kullanım](#-kullanım)
8. [Proje yapısı](#-proje-yapısı)
9. [Testler](#-testler)
10. [Gizlilik ve güvenlik](#-gizlilik-ve-güvenlik)
11. [Bilinen kısıtlar ve gelecek çalışmalar](#-bilinen-kısıtlar-ve-gelecek-çalışmalar)
12. [Lisans](#-lisans)

---

## 📌 Proje hakkında

**Araç Analiz AI Suite**, bir araç görüntüsünü üç farklı yapay zekâ modeliyle analiz eden bir Android uygulamasıdır. Üç model de **telefonun kendi işlemcisinde** çalışır. Bu yüzden internet bağlantısı, sunucu veya hesap gerekmez.

**Çözdüğü problem:** Araç görüntüsü analiz eden çözümlerin çoğu görüntüyü bir sunucuya gönderir. Bu yaklaşım internet gerektirir, gecikmeye yol açar ve plaka ya da yüz gibi kişisel verileri cihazın dışına çıkarır. Bu uygulamada görüntü telefondan hiç çıkmaz.

**Hedef kitle ve kullanım alanları:**
- Ekspertiz ve hasar inceleme: aracın dış parçalarını hızlıca işaretlemek
- Sürücü destek sistemleri üzerine araştırma: kameradan araca tahmini uzaklığı ölçmek
- Mobil yapay zekâ eğitimi: birden fazla modelin cihazda birlikte çalıştığı uçtan uca bir örnek
- Verinin cihazdan çıkmaması gereken sahalar

---

## ✨ Özellikler

| Mod | Ne yapar? | Girdi |
| :--- | :--- | :--- |
| **Object Detection** | Aracın 13 dış parçasını (kapı, far, ayna, tekerlek, stop lambası…) kutu ve güven skoruyla bulur | Fotoğraf yükle • Fotoğraf çek • Canlı kamera |
| **Segmentation** | Aracı, tekerlekleri ve ön camı piksel düzeyinde maskeler | Fotoğraf yükle • Fotoğraf çek • Canlı kamera |
| **Depth** | Her pikselin kameraya uzaklığını metre olarak tahmin eder; dokunulan aracın **en yakın görünür noktasını** ve uzaklığını gösterir | Fotoğraf yükle • Fotoğraf çek • Canlı kamera |

Tüm modlarda ortak olanlar:
- 📷 **Fotoğraf yükleme:** Photo Picker veya "Dosyalardan seç" ile
- 🎥 **Canlı analiz:** Akıcı önizleme, ekranda FPS ve işlem süresi göstergesi. Analizler arasında işaretler hareket takibiyle aracın üzerinde tutulur.
- ⏺️ **İşlenmiş video kaydı:** Canlı analiz, çizimleriyle birlikte H.264 MP4 olarak kaydedilir.
- 💾 **Dışa aktarma:** Sonuç PNG olarak, kullanıcının seçtiği konuma kaydedilir.
- 🎚️ **Ayarlar:** Araç sınıfı için ayrı güven eşiği (0,30–0,95). Maske, kenar çizgisi, etiket ve lejant açılıp kapatılabilir. Derinlikte otomatik ya da sabit renk aralığı seçilebilir.
- 🕘 **Oturum geçmişi:** Yalnızca bellekte (RAM) tutulur, uygulama kapanınca silinir.

---

## 🛠 Kullanılan teknolojiler

| Alan | Teknoloji | Sürüm |
| :--- | :--- | :--- |
| Dil | Kotlin | 2.4.21 |
| Derleme | Android Gradle Plugin / Gradle | 9.1.1 / 9.3.1 |
| Arayüz | Jetpack Compose + Material 3 | BOM 2024.09.00 |
| Gezinme | Navigation Compose | 2.8.9 |
| Durum yönetimi | ViewModel + StateFlow (Lifecycle) | 2.8.7 |
| Eşzamanlılık | Kotlin Coroutines | — |
| Kamera | CameraX (core, camera2, lifecycle, view) | 1.5.0 |
| Model çalıştırma | LiteRT (TensorFlow Lite) | 1.4.0 |
| Video kodlama | MediaCodec (H.264) + kendi yazdığımız MP4 yazıcı | — |
| Dosya erişimi | Photo Picker + Storage Access Framework (SAF) | — |
| Model eğitimi | Ultralytics YOLO, Google Colab (Tesla T4) | — |

---

## 🧠 Yapay zekâ modelleri

Modeller `app/src/main/assets/models/` klasöründe, APK'nın içinde gelir. Hepsi FP32 formatındadır ve `[1,3,640,640]` boyutunda RGB girdi alır.

| Model dosyası | Görev | Mimari | Sonuç |
| :--- | :--- | :--- | :--- |
| `vehicle_detection.tflite` | Nesne tespiti, 13 sınıf | YOLOv8m | mAP@50 **%98,4** • mAP@50-95 **%89,3** • P **%97,7** • R **%95,8** |
| `car_parts_yolo26_seg.tflite` | Segmentasyon: car, wheel, front_windscreen | YOLO26m-seg | Mask mAP@50 **%97,5** (car %98,7 • wheel %97,8 • ön cam %96,1) |
| `yolo26m_depth_best_640_fp32.tflite` | Metrik derinlik (metre) | YOLO26m-Depth | CARLA RMSE **4,25 → 2,80 m** • KITTI RMSE **1,85 → 1,82 m** |

**Eğitim özeti**
- **Nesne tespiti:** ~20.000 görsel, 60 epoch
- **Segmentasyon:** SAM ile maskelenmiş 2.163 görsel (1.730 eğitim / 216 doğrulama / 217 test), 120 epoch
- **Derinlik:** CARLA + KITTI ile ince ayar. AdamW optimizasyonu, öğrenme oranı 1e-6; bilgi damıtma (knowledge distillation) kullanıldı. 864 adım eğitildi, en iyi ağırlık 576. adımda elde edildi.

> 📄 Tensör şekilleri, sınıf listeleri, ön işleme, doğrulama kuralları ve SHA-256 değerleri için ayrıntılı model belgesine bakın: [`app/src/main/assets/models/README.txt`](app/src/main/assets/models/README.txt)

---

## 🏗 Mimari

Uygulama katmanlara ayrılmıştır. Analiz çekirdeği saf Kotlin'dir ve Android'e bağımlı değildir; bu sayede emülatör olmadan birim testleriyle doğrulanabilir.

```mermaid
flowchart TB
    subgraph UI["Sunum katmanı · Jetpack Compose"]
        D[Ana ekran] --> OD[Object Detection]
        D --> SG[Segmentation]
        D --> DP[Depth]
        D --> H[Geçmiş - RAM]
    end
    subgraph VM["Durum katmanı · ViewModel + StateFlow"]
        S[Mod oturumu]
        Q[LatestFrameQueue<br/>yalnızca en son kare]
        M[MotionEstimator<br/>analizler arası kayma]
    end
    subgraph CORE["Analiz çekirdeği · saf Kotlin"]
        P[Letterbox 640×640<br/>ön işleme]
        Y[YoloDecoder<br/>NMS + maske]
        DM[DepthMeasurement<br/>en yakın nokta]
        R[OverlayPainter<br/>ekran / PNG / MP4]
    end
    subgraph MODEL["Model katmanı"]
        MR[ModelRepository<br/>metadata + tensör doğrulama]
        L[LiteRT Interpreter<br/>her ekrana ayrı oturum]
    end
    IN[Kamera · Fotoğraf] --> Q
    UI <--> VM
    VM --> CORE
    CORE --> MODEL
    R --> OUT[PNG · MP4 · SAF]
```

**Önemli tasarım kararları**

| Karar | Neden? |
| :--- | :--- |
| Her ekranın kendi model oturumu ve kilidi var (`ModeSessions`, `GuardedRunner`) | Modeller birbirinin tamponunu bozamaz, ekrandan çıkınca bellek serbest kalır |
| Gömülü metadata ve tensör şekilleri doğrulanıyor (`ModelValidation`) | Aynı adla konmuş yanlış bir model (ör. 80 sınıflı COCO) sessizce çalışmaz, açık bir hatayla reddedilir |
| Depth modunda segmentasyon ve derinlik paralel çalışıyor (`async/await`) | Aynı kare iki modele birlikte verilir; sonuçlar aynı kare kimliğiyle eşleşmeden ekrana gelmez |
| Canlı modda yalnızca en son kare işleniyor (`CONFLATED` kuyruk) | Model yavaş olsa bile gecikme birikmez |
| Analizler arasında blok eşleştirmeyle hareket takibi (`MotionEstimator`) | Model saniyede bir sonuç verse bile kutu ve maskeler aracın üzerinde kalır |
| En yakın nokta: maske aşındırma + en düşük %3 + 5×5 medyan (`DepthMeasurement`) | Tek pikseldeki gürültü ve maske kenarındaki zemin sonucu bozamaz |
| Ekran, PNG ve MP4 aynı çizim koduyla üretiliyor (`OverlayPainter`) | Kaydedilen çıktı ekranda görünenle birebir aynı olur |

---

## 🚀 Kurulum ve çalıştırma

### Gereksinimler
- **Android Studio**: AGP 9.1 destekleyen güncel bir sürüm
- **Android SDK 36**: Android Studio ilk açılışta eksikse kurmayı önerir
- **Git**: `git-scm.com`
- **Bilgisayar**: en az 8 GB RAM önerilir. Üç model toplamda ~275 MB olduğu için diskte de yer gerekir.
- JDK'yı ayrıca kurmanız gerekmez. Gradle, gereken JDK'yı kendisi indirir (bkz. `gradle/gradle-daemon-jvm.properties`).

### 1. Projeyi indirin
**Android Studio ile:** `File › New › Project from Version Control` seçin ve şu adresi yapıştırın:
```
https://github.com/nozimandrjnv/yolo-vehicle-det-seg-depth.git
```
**veya terminalden:**
```bash
git clone https://github.com/nozimandrjnv/yolo-vehicle-det-seg-depth.git
```
> ⚠️ Model dosyaları büyük olduğu için ZIP olarak indirmek yerine `git clone` kullanmanız önerilir. Klonlamadan sonra `app/src/main/assets/models/` klasöründe **üç `.tflite` dosyası** olduğunu kontrol edin (~84–99 MB).

### 2. Android Studio'da açın
1. `File › Open` ile **`settings.gradle.kts` dosyasının bulunduğu klasörü** seçin.
2. Gradle senkronizasyonunun bitmesini bekleyin. İlk seferde bağımlılıklar indiği için birkaç dakika sürebilir.

### 3. Cihaz hazırlayın

**Seçenek A: Emülatör.** `Device Manager › + › Create Virtual Device` yolunu izleyin ve şu ayarları kullanın:

| Ayar | Önerilen değer |
| :--- | :--- |
| Cihaz | Pixel 7 veya Pixel 8 |
| Sistem görüntüsü | API 34/35 **Google APIs**, x86_64 |
| RAM | 4 GB veya üzeri |
| Dahili depolama | 8 GB veya üzeri |
| Kamera (arka) | `Webcam0` (bilgisayar kamerası) veya `VirtualScene` |

**Seçenek B: Fiziksel cihaz.** Telefonda `Ayarlar › Geliştirici seçenekleri › USB hata ayıklama` seçeneğini açın ve telefonu USB ile bağlayın.

### 4. Çalıştırın
Üstteki cihaz listesinden cihazınızı seçin, çalıştırma yapılandırmasının **`app`** olduğundan emin olun ve **▶ Run** (`Shift+F10`) düğmesine basın. Uygulama ilk açılışta kamera izni ister.

> ℹ️ Proje **debug** olarak çalıştırılır. Release derlemesi için kendi imza anahtarınızı (`KEYSTORE_PATH`) tanımlamanız gerekir.

### Sık karşılaşılan sorunlar

| Sorun | Çözüm |
| :--- | :--- |
| Bir mod devre dışı veya model hatası veriyor | `assets/models/` klasöründe üç `.tflite` dosyasının tam boyutta olduğunu kontrol edin |
| Gradle bellek hatası | Android Studio'yu yeniden başlatın. `gradle.properties` içindeki `-Xmx4g` ayarını silmeyin. |
| Emülatörde kamera siyah | AVD ayarlarında arka kamerayı `Webcam0` veya `VirtualScene` yapın, emülatörü **Cold Boot** ile açın |
| Analiz yavaş | Emülatörde CPU ile çalıştığı için normaldir. Gerçek cihazda daha hızlıdır. |

---

## 📱 Kullanım

1. **Ana ekrandan** bir mod seçin: Object Detection, Segmentation veya Depth.
2. Girdi seçin:
   - **Fotoğraf yükle:** galeriden veya dosyalardan bir araç fotoğrafı
   - **Fotoğraf çek:** kamerayla tek kare
   - **Canlı:** sürekli analiz. Sol üstte FPS ve işlem süresi görünür.
3. Depth modunda bir **araca dokunun**. Aracın en yakın noktası işaretlenir ve `Araç uzaklığı ≈ X,XX m` kartı açılır.
4. Sonucu **PNG olarak indirin** ya da canlı modda **kaydı başlatıp durdurun**. Her iki durumda da dosyayı nereye kaydedeceğinizi siz seçersiniz.

**Ölçülen süreler** (Android emülatörü, x86_64, yalnızca CPU):

| Mod | Kare başına süre |
| :--- | :--- |
| Nesne tespiti | ~4,2–5,2 sn |
| Segmentasyon | ~6,9–7,4 sn |
| Depth (iki model paralel) | segmentasyon ~3,5–4,9 sn + derinlik ~2,9 sn |
| Akıcı önizleme | 8–17 FPS |

---

## 📂 Proje yapısı

```text
app/src/main/
├── assets/models/                 # 3 adet .tflite model + model belgesi (README.txt)
└── java/com/example/
    ├── MainActivity.kt
    └── vehicle_vision_ai/
        ├── core/
        │   ├── analysis/          # AnalysisEngine, ayarlar, ortak ViewModel tabanı
        │   ├── depth/             # En yakın nokta ölçümü, renk ölçeği, araç takibi
        │   ├── export/            # PNG dışa aktarma (SAF)
        │   ├── geometry/          # Letterbox dönüşümleri, maske konturları
        │   ├── history/           # Yalnızca RAM'de oturum geçmişi
        │   ├── json/              # Gömülü metadata için küçük JSON okuyucu
        │   ├── model/             # ModelRepository, doğrulama, LiteRT oturumları
        │   ├── pipeline/          # LatestFrameQueue, FPS istatistikleri
        │   ├── recording/         # MP4 yazıcı, YUV dönüştürücü, video kaydedici
        │   ├── render/            # OverlayPainter (ekran / PNG / MP4)
        │   ├── session/           # Oturum ve yayın koruması
        │   ├── tracking/          # MotionEstimator (hareket takibi)
        │   ├── util/              # Bitmap okuma, EXIF
        │   └── yolo/              # YoloDecoder, InstanceMask
        ├── feature/
        │   ├── objectdetection/   # Nesne tespiti ekranları + ViewModel
        │   ├── segmentation/      # Segmentasyon ekranları + ViewModel
        │   └── depth/             # Derinlik ekranları + ViewModel
        └── ui/                    # Ana ekran, analiz ekranı, kamera, gezinme, tema
app/src/test/                      # Saf Kotlin birim testleri
app/src/androidTest/               # Cihaz üzerinde model yükleme testi
```

---

## 🧪 Testler

| Test türü | Kapsam |
| :--- | :--- |
| **Birim testleri** (`app/src/test/`) | Letterbox dönüşümleri, YOLO çözücü ve NMS, en yakın nokta ölçümü, model doğrulama, hareket takibi, kare kuyruğu, MP4 yazıcı (56 test) |
| **Cihaz testi** (`app/src/androidTest/`) | Üç modelin gerçekten yüklenip doğrulandığını ve çıktı ürettiğini kontrol eder |
| **Referans karşılaştırması** | Kotlin çözücünün çıktısı, üç gerçek görselde Python (LiteRT + NumPy) referansıyla piksel piksel aynı bulundu |
| **Video doğrulaması** | Kaydedilen MP4 dosyası ffmpeg ile açıldı; kareler ve zaman damgaları doğru |

Testleri çalıştırmak için:
- **Android Studio:** `app/src/test` klasörüne sağ tıklayıp `Run 'Tests in…'` seçin
- **Terminal (macOS/Linux):** `./gradlew testDebugUnitTest`

---

## 🔒 Gizlilik ve güvenlik

- ❌ **`INTERNET` izni yok.** Telemetri, giriş ve otomatik yükleme bulunmaz.
- 🧠 Görüntüler ve analiz geçmişi **yalnızca bellekte** tutulur.
- 💾 Diske yalnızca kullanıcının başlattığı PNG/MP4 dışa aktarımı yazılır. Kaydedilecek konumu kullanıcı SAF ile seçer; geniş depolama izni istenmez.
- 📷 Kamera izni yalnızca kamera açılırken, çalışma zamanında istenir.
- ☁️ `android:allowBackup="false"`: uygulama verisi bulut yedeğine gitmez.
- 🗂 Veri setleri ve GT (ground truth) dosyaları repoya ve APK'ya **dahil edilmemiştir**.
- 🔑 Repoda gizli anahtar, şifre veya imza dosyası bulunmaz (`.gitignore`: `local.properties`, `.env`, `debug.keystore`).

---

## ⚠️ Bilinen kısıtlar ve gelecek çalışmalar

**Kısıtlar**
- Modeller FP32 ve CPU üzerinde çalıştığı için kare başına süre saniyeler mertebesindedir.
- Derinlik değerleri **tahminidir**. Kamera açısı, odak uzaklığı ve ışık sonucu etkiler; uygulama güvenlik amaçlı kullanılmamalıdır.
- Nesne tespitinde arka açıdan, yansımalı camlarda nadiren sınıf karışıklığı görülür (ör. arka cam → sunroof).

**Gelecek çalışmalar**
- FP16/INT8 nicemleme ve GPU/NNAPI hızlandırmasıyla daha yüksek FPS
- Kamera kalibrasyonuyla daha doğru metrik mesafe
- Hasar sınıfları (çizik, göçük, kırık)
- Farklı telefonlarda geniş saha testi

---

## 📜 Lisans

Bu proje, BİL 403 dersi kapsamında eğitim amaçlı geliştirilmiştir. Modeller [Ultralytics](https://github.com/ultralytics/ultralytics) çerçevesiyle eğitilmiştir. Ultralytics **AGPL-3.0** lisansı ile dağıtılmaktadır ve bu projeyi kullanırken ya da dağıtırken bu lisansın koşullarına uyulmalıdır.
,17,8400]`, ham (`end2end=false`) = 4 kutu (`cx, cy, w, h; [0,1]` normalize) + 13 sınıf skoru (sigmoid uygulanmış; NMS uygulamada yapılır)
- **Sınıflar:**
  - `0 car`, `1 headlamp`, `2 wheel_front_low`, `3 door`, `4 front_windscreen*`, `5 hood`, `6 rear_lamp`, `7 rear_windscreen*`, `8 side_mirror`, `9 side_window`, `10 tailgate`, `11 wheel`, `12 sunroof`
  - `(*)` Export metadata'sında `"front_windsceen"` / `"rear_winsceen"` yazımıyla geçer; doğrulamada takma ad olarak kabul edilir, ekranda doğru yazım gösterilir.
- **Eğitim:** ~20.000 görsel, 60 epoch, Google Colab (Tesla T4)
- **Doğrulama:** mAP@50 **%98,4** • mAP@50-95 **%89,3** • Precision **%97,7** • Recall **%95,8** (değerlendirme eşiği `0,25`)
- **Bilinen sınır:** Arka açıda, özellikle yansımalı arka camda, nadiren `"sunroof"` ile karışma ve arka tekerlekte sınıf karışıklığı görülmüştür. Uygulamada araç sınıfı için ayrı ve yüksek eşik (`0,70`) kullanılarak yanlış pozitifler azaltılır.

### 3.2 SEGMENTASYON — `car_parts_yolo26_seg.tflite`
**Sorumlu:** Süeda Berra Kuru

- **Kaynak dosya:** `best.tflite`
- **Mimari:** YOLO26m-seg (Ultralytics), FP32
- **Giriş:** `FLOAT32 [1,3,640,640]` NCHW
- **Çıkışlar:**
  - `[1,39,8400]` = 4 kutu + 3 sınıf + 32 maske katsayısı (ham, `end2end=false`)
  - `[1,32,160,160]` = maske prototipleri (NCHW)
- **Kesin sınıf sırası:** `0 car` • `1 wheel` • `2 front_windscreen`
- **Veri seti:** `yolo_3class_combined` — SAM ile maskelenmiş 2.063 + 100 görsel = 2.163 görsel; %80 eğitim (1.730) / %10 doğrulama (216) / %10 test (217)
- **Eğitim:** 120 epoch
- **Doğrulama:** Mask mAP@50 **%97,5** (`car` %98,7 • `wheel` %97,8 • `front_windscreen` %96,1). Sınıflar arası karışıklık gözlenmedi.
- **Not:** Segmentation ve Depth modları bu ortak üç sınıflı profili kullanır. ZIP'teki eski `car_parts_yolo26_seg.tflite` (YOLOv8n-seg, 80 sınıflı COCO örneği, SHA-256 `faae9b52…7113`) uygulamadan çıkarıldı. Aynı adla tekrar eklenirse metadata denetimi onu `"80 sınıflı COCO örnek modeli"` gerekçesiyle reddeder; hiçbir modda yedek olarak kullanılmaz.

### 3.3 METRİK DERİNLİK — `yolo26m_depth_best_640_fp32.tflite`
**Sorumlu:** İrem Gürsoy

- **Mimari:** YOLO26m-depth-log, FP32
- **Giriş:** sabit `FLOAT32 [1,3,640,640]` NCHW, RGB, `piksel/255.0` (R, G, B düzlemleri ayrı)
- **Çıkış:** `FLOAT32 [1,1,640,640]`, satır öncelikli (`indeks = y*640 + x`), doğrudan **METRE**
- **Önemli:** EXP ve kalibrasyon modelin grafiğinde uygulanmıştır. Uygulama ikinci bir exp, ters derinlik, sigmoid, ölçek, a/b düzeltmesi veya 20 ile çarpma **UYGULAMAZ**.
- **İnce ayar:** CARLA (sentetik) + KITTI (gerçek); AdamW, öğrenme oranı `1e-6`; bilgi damıtma (knowledge distillation) ile önceki başarım korundu; 864 adım, en iyi ağırlık 576. adımda.
- **Sonuçlar:**

| Veri | Metrik | Önce | Sonra | Not |
| :--- | :--- | :---: | :---: | :--- |
| CARLA | RMSE (m) | 4,249 | 2,804 | (daha iyi) |
| CARLA | MAE (m) | 3,887 | 2,413 | (daha iyi) |
| CARLA | AbsRel | 0,394 | 0,2667 | (daha iyi) |
| CARLA | δ1 | %31,15 | %51,72 | (daha iyi) |
| KITTI | RMSE (m) | 1,853 | 1,822 | (daha iyi) |
| KITTI | MAE (m) | 1,208 | 1,154 | (daha iyi) |
| KITTI | AbsRel | 0,1129 | 0,1086 | (daha iyi) |
| KITTI | δ1 | %89,75 | %89,40 | (ihmal edilebilir düşüş) |

- **Metadata:** `depth_model_info.json` bu teslimde verilmedi; gömülü `metadata.json` kullanılır. Dosya eklenirse Bölüm 12'deki yan JSON kurallarıyla gömülü metadata ve tensörlerle karşılaştırılır.
- **Bütünlük:** SHA-256 oturum açılırken doğrulanır (Bölüm 14).
- **Sınır:** Değerler tahminidir; kamera açısı, odak uzaklığı ve ışık koşulları sonucu etkiler. Güvenlik amaçlı kullanılmamalıdır.

---

## 4. ORTAK ÖN İŞLEME VE GERİ DÖNÜŞÜM
1. Yönlendirme bir kez uygulanır:
   - Fotoğraf: EXIF yönü
   - CameraX: `cropRect` + `rotationDegrees` (+ ön kamerada yatay ayna)
2. 640×640 letterbox:
   - En-boy oranı korunur, boşluk `RGB(114,114,114)` ile doldurulur.
   - Gerçek ölçeklenmiş boyutlar ve dört yöndeki tamsayı dolgular saklanır (tek sayılı dolguda sol/üst = floor).
3. Tensör: RGB → `[0,1]` aralığına (`/255.0`) → NCHW düzlemleri.
4. Geri dönüşüm: kutu, maske, kontur ve ölçüm noktası letterbox koordinatından, dolgu çıkarılıp ölçek bölünerek orijinal görüntüye taşınır. Dolgu bölgesi hiçbir ölçüme girmez.

Depth modunda segmentasyon ve derinlik **AYNI** kare ve **AYNI** letterbox pikselleri üzerinde çalışır; derinlik ızgarası ile maske düzlemi aynı olduğundan aralarındaki eşleme birim dönüşümdür. Varsayım: derinlik modeli de Ultralytics LetterBox ile eğitildi/değerlendirildi. Referans ön işleme farklıysa `ModelProfile`'a eklenmeli ve ayrı bir ters dönüşüm kullanılmalıdır.

---

## 5. SON İŞLEME (ÇIKIŞLARIN ÇÖZÜLMESİ)
Tespit ve segmentasyon (`core/yolo/YoloDecoder.kt`):
1. 8400 aday için en yüksek sınıf skoru alınır.
2. Sınıfa özel güven eşiği uygulanır (Bölüm 7).
3. `cxcywh` → `x1y1x2y2` dönüşümü yapılır.
4. Sınıf bazlı NMS (IoU `0,45`).
5. Segmentasyonda: `maske = sigmoid(katsayılar · prototip)`, 160×160 → 640×640 ölçeklenir, kutuya kırpılır, `0,50` eşiğiyle ikili maskeye çevrilir.

Kotlin çözücünün çıktısı, üç gerçek görselde Python (LiteRT + NumPy) referans uygulamasıyla piksel piksel karşılaştırılmış ve aynı bulunmuştur.

Derinlik: çıkış doğrudan metredir; yalnızca geçersiz değerler (`NaN`, `≤0`, sonsuz) ölçümden çıkarılır.

---

## 6. DOĞRULAMA KURALLARI (`ModelRepository` / `ModelValidator`)
Amaç: yanlış veya uyumsuz bir modelin sessizce çalışıp hatalı sonuç vermesini engellemek.

- Her `.tflite` için gömülü `metadata.json` (Ultralytics) okunur; yoksa doğrulanmış yan JSON aranır.
- Görev, sınıf listesi ve sırası, `imgsz` (640), kanal (3), batch (1) profil ile birebir eşleşmelidir.
- Oturum açılırken tensörler okunur:
  - Giriş `[1,3,640,640]` veya `[1,640,640,3]` FLOAT32 olmalıdır.
  - Çıkışlar şekillerine göre tanınır (sıra varsayılmaz).
  - Prototip NCHW/NHWC denetlenir.
  - Ham kanal sayısı = 4 + sınıf sayısı + katsayı sayısı olmalıdır.
  - `end2end` export'ta `[1,K,6+32]` satırı `x1,y1,x2,y2,skor,sınıf,katsayı` olarak okunur ve tekrar NMS yapılmaz.
- Bilinmeyen veya çelişen model açık bir hata mesajıyla reddedilir.
- Bir görev için birden fazla uyumlu dosya varsa ana ekranda açık profil seçimi çıkar.
- Modlar birbirinden bağımsızdır:
  - `vehicle_detection.tflite` yoksa yalnızca Object Detection devre dışı kalır; diğer modlar etkilenmez.
  - Segmentasyon modeli yoksa Segmentation ve Depth modlarında `"Üç sınıflı segmentasyon modeli bekleniyor"` gösterilir.
  - Uyumlu dosya eklendiğinde kod değişikliği gerekmeden, yeniden derlemeyle çalışır.
- Her ekran kendi model oturumunu (Interpreter, tamponlar, kilit) kullanır; modeller birbirinin bellek tamponunu bozamaz. Ekrandan çıkınca oturum kapatılır ve bellek serbest bırakılır.

---

## 7. EŞİKLER VE AYARLAR (`AnalysisSettings` — yalnızca bellekte)

| Ayar | Varsayılan | Aralık | Açıklama |
| :--- | :---: | :---: | :--- |
| Araç eşiği (`car`) | 0,70 | 0,30–0,95 | Yalnızca `"car"` sınıfı; ekrandan ayarlanır |
| Güven eşiği | 0,45 | — | `car` dışındaki tüm sınıflar |
| IoU eşiği | 0,45 | — | Sınıf bazlı NMS |
| Maske eşiği | 0,50 | — | Segmentasyon maskesi |
| Otomatik renk | Açık | Açık/Kapalı | Derinlik renk aralığı (Bölüm 9) |

Ayarlar diske yazılmaz; uygulama kapanınca varsayılana döner.

---

## 8. EN YAKIN NOKTA ÖLÇÜMÜ (`core/depth/DepthMeasurement.kt`)
Kullanıcı Depth modunda bir araca dokunduğunda, kameraya en yakın noktası ve uzaklığı şu adımlarla bulunur:

1. Araç maskesi 4 px aşındırılır. Böylece kenardaki zemin/gölge taşması ve derinlik kenar karışması atılır; küçük araçlarda aşındırma kademeli küçülür.
2. Maske içindeki en düşük %3'lük derinlik değerleri aday olur.
3. Her aday için 5×5 penceredeki maske içi geçerli değerlerin medyanı alınır.
4. En küçük medyan seçilir; uzaklık `"Araç uzaklığı ≈ X,XX m"` olarak gösterilir.

Neden doğrudan minimum değil? Tek piksellik aykırı değerler ve maske kenarındaki arka plan pikselleri sonucu bozar. Bu yöntemde sonucu tek bir piksel belirleyemez. Pencere desteği zayıfsa ekranda `"Tekil tahmin • güven düşük"` uyarısı gösterilir.

---

## 9. RENK ÖLÇEĞİ (iki panel ortak)
- Yakın kırmızı → turuncu → sarı → yeşil → camgöbeği → uzak mavi (Turbo paleti, ters çevrilmiş).
- Varsayılan `"Otomatik renk aralığı"`: karedeki derinliklerin %2–%98 dilimi kullanılır ve renkler dağılıma göre eşitlenir (16 yüzdelik düğüm). Böylece yakın aralıktaki (ör. 0–5 m) küçük farklar da ayırt edilir. Canlı modda titrememesi için aralık zaman içinde yumuşatılır.
- Kapatılırsa sabit 0,5–20 m logaritmik skala kullanılır.
- Lejant o karenin gerçek metre değerlerini gösterir.
- Renk yalnızca görselleştirmedir; mesafe ölçümü her zaman ham metre değerinden yapılır.

---

## 10. CANLI AKICILIK VE PERFORMANS
- Kamera 640×480 analiz edilir ve her kare ekranda gösterilir (`"Akıcı önizleme"`).
- Kare kuyruğu yalnızca EN SON kareyi tutar (`LatestFrameQueue`, `CONFLATED`); model meşgulken gelen eski kareler beklemeden atılır, gecikme birikmez.
- İki analiz arasında, son analiz karesi ile güncel kare arasındaki kayma küçük gri görüntülerde blok eşleştirmeyle bulunur ve kutu, maske, kontur ve işaretler o kadar kaydırılır (`core/tracking/MotionEstimator.kt`, ~3 ms/kare). Model çıktısı değişmez; kayıt ve PNG her zaman birebir eşleşmiş analiz karesini kullanır.
- Depth modunda segmentasyon ve derinlik paralel çalışır (coroutine `async/await`); sonuçlar aynı kare kimliğiyle eşleşmeden yayınlanmaz.
- FPS rozeti: görüntü FPS'i, analiz FPS'i ve kare başına işlem süresi.
- İş parçacığı sayısı: derinlikte çekirdek/2, diğerlerinde en fazla 4.

**Ölçülen süreler (Android emülatörü, x86_64, yalnızca CPU):**
- Nesne tespiti: ~4,2–5,2 sn/kare
- Segmentasyon: ~6,9–7,4 sn/kare
- Depth (paralel): segmentasyon ~3,5–4,9 sn + derinlik ~2,9 sn
- Önizleme: 8–17 FPS

Gerçek telefonda ve donanım hızlandırmayla bu süreler kısalır.

---

## 11. GİZLİLİK VE ÇEVRİMDIŞI ÇALIŞMA
- `INTERNET` izni yoktur; telemetri ve otomatik yükleme yoktur.
- Analiz geçmişi yalnızca RAM'de tutulur; uygulama kapanınca silinir.
- Diske yalnızca kullanıcının kendisi başlattığı PNG/MP4 dışa aktarımı yazılır; konum SAF (Storage Access Framework) ile kullanıcı tarafından seçilir. Geniş depolama izni istenmez.
- Kamera izni yalnızca kamera açılırken, çalışma zamanında istenir.
- `android:allowBackup="false"` — uygulama verisi bulut yedeğine gitmez.

---

## 12. BİR MODELİ DEĞİŞTİRME / YENİ MODEL EKLEME
1. Ultralytics ile `.tflite` olarak export edin (`imgsz=640`, FP32 önerilir). Gömülü `metadata.json` dosyanın içinde olmalıdır.
2. Dosyayı bu klasöre aynı adla koyun (veya yeni ad + profil seçimi).
3. Sınıf listesi ve sırası Bölüm 3'tekiyle **AYNI** olmalıdır; değilse model reddedilir. Sınıf değiştiyse önce `core/model/ModelProfiles.kt` güncellenir.
4. Derinlik modeli değiştiyse yeni SHA-256 değeri profilde güncellenir.
5. Gradle ile yeniden derleyin; kod değişikliği gerekmez.

İsteğe bağlı yan JSON: `models/<ad>.json`, `models/<ad>_info.json` veya derinlik için `models/depth_model_info.json`.  
Desteklenen anahtarlar: `task`, `names` (liste veya `{"0": ...}`), `imgsz`, `channels`, `batch`, `end2end`, `input_shape`, `output_shapes`.  
Gömülü metadata veya tensörlerle çelişen her alan modeli reddettirir.

Örnek:
```json
{
  "task": "segment",
  "names": ["car", "wheel", "front_windscreen"],
  "imgsz": 640,
  "channels": 3,
  "batch": 1,
  "end2end": false
}
