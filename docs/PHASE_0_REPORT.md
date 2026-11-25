# FAZ 0 Tamamlanma Raporu

> **Not (FAZ 0-R1):** Bu rapor tarihsel kayıt olarak korunmuştur. Araştırma kapsamı, modeller, bütçe ve istatistik planı FAZ 0-R1'de revize edildi; güncel durum için [PHASE_0_R1_REPORT.md](PHASE_0_R1_REPORT.md) belgesine bakınız. Bu rapordaki literatür sayımı düzeltildi (ERRATA E-02).

Tarih: 2026-11-25 · Kapsam: yalnızca FAZ 0 (araştırma tasarımı ve ortam denetimi)

## 1. Genel durum: **PARTIAL**

Kriterlerin büyük kısmı karşılandı. Fazı PASSED yapmayı engelleyen açık maddeler şunlar:

- **Veri seti lisansı doğrulanamadı.** Kaggle sayfasının gövdesi otomatik olarak okunamadı.
- **Kritik kaynak L09 tam metin okunamadı** (HTTP 403). Bu makale (Šafář ve ark., 2026), Elliptic'te sızıntı olduğunu bildiriyor.
- **Özgünlük kapsamı kullanıcı onayı bekliyor** (D-01).

## 2. Ortam denetimi

Ayrıntılar: [ENVIRONMENT_REPORT.md](ENVIRONMENT_REPORT.md)

| Öğe | Değer |
|---|---|
| İşletim sistemi | Windows 10 Home SL 10.0.19045, 64-bit |
| CPU | Intel i5-10300H, 4 çekirdek / 8 iş parçacığı |
| RAM | 15.87 GB (denetim anında 6.57 GB boş) |
| GPU | GTX 1650, 4096 MiB, compute capability 7.5 |
| Sürücü / CUDA | 552.44 / en fazla CUDA 12.4 runtime; `nvcc` yok |
| Disk | C: 657 GB boş, D: 221.9 GB boş |
| Python | 3.13.3 (varsayılan), 3.12.3, 3.10; Anaconda var ama PATH'te değil |
| Git | 2.47.1 |
| PyTorch | **2.6.0+cpu** (Py3.12 kullanıcı site-packages): CUDA desteği yok |
| PyG, sklearn, xgboost, scipy, optuna, pytest, ruff | Kurulu değil |

## 3. Literatür özeti

- **Sayılar:** 31 kaynak belirlendi. 25'i tam metin ya da üst veri düzeyinde doğrulandı; 3'ü yalnızca ikincil kaynaklardan; 3'ü kısmi (L09, L12 ve kısmen L10).
- **En yakın çalışmalar:**
  - Dir-SAGE (Rossi ve ark., 2023)
  - ACM-GNN (Luan ve ark., 2022)
  - edGNN (2019), R-GCN (2018)
  - AML için ters yönlü mesaj geçişi (Egressy ve ark., AAAI 2024)
  - Maganti (2026, ön baskı): zamansal bölmede RF bütün GNN'leri geçiyor; karıştırılmış kenarlar gerçek çizgeden daha iyi sonuç veriyor.
- **Açık kalan boşluklar:**
  - Yönlü ve derece korumalı rastgeleleştirme kontrolü
  - Elliptic üzerinde yön ablasyonu
  - Kapasite kontrollü yön kapılaması
  - Kapı davranışı analizi
  - Zaman adımı blok bootstrap'ı ile test kilitli protokol

## 4. Özgünlük değerlendirmesi

- **"Direction-Aware GraphSAGE" = Dir-SAGE.** Yani bu mevcut bir yöntem.
- **DA-Gated**, Dir-SAGE'e ACM tarzı düğüm bazlı kanal karıştırmanın uygulanması. Bu bir **artımsal mimari uyarlama**.
- **Önerilen odak:** test kilitli, kontrollü bir ampirik çalışma (birincil katkı), kapasite kontrollü kapı değerlendirmesi (ikincil katkı) ve betimsel kapı analizi.
- **Kullanılmayacak ifadeler:** "first", "novel architecture", "SOTA".

## 5–6. Araştırma soruları ve protokol

Bkz. [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) ve [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md).

| RQ | Deney grubu |
|---|---|
| RQ1 | E1 |
| RQ2 | E2 (+E1) |
| RQ3 | E3 |
| RQ4 | E4 |
| RQ5 | E6 |
| RQ6 | E5 |
| RQ7 | E7 |
| C4 | E8 |

Protokolün ana hatları:
- **Bölme:** geliştirme için 1–34, kilitli test için 35–49; F1, F2 ve F3 kaydırmalı katlar.
- **Birincil metrik:** adım fonksiyonlu AP.
- **İstatistik:** zaman adımı düzeyinde eşleştirilmiş bootstrap; 6 karşılaştırmalık önceden kaydedilmiş birincil aile, Holm düzeltmesi.
- **Test kilidi:** token gerektiren, fail-closed bir mekanizma.

## 7. Hesaplama bütçesi

- **MVP:** HPO 960 eğitim + geliştirme 456 eğitim = 1.416 eğitim. Final kampanyası: 152 test değerlendirmesi (A seçeneğinde yeniden eğitim yok).
- **Genişletilmiş kapsam:** 2.586 eğitim.
- **Pilot:** yaklaşık 46 eğitim.
- **Süre tahmini verilmedi.** FAZ 6'daki ölçümlerden sonra hesaplanacak.

## 8–10. Dosyalar, kalite kontrolleri, Git

Sohbetteki tamamlanma raporuna bakınız.
