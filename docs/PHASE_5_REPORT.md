# FAZ 5 Tamamlanma Raporu (özet)

Tarih: 2026-11-26. Başlangıç commit'i: `0077bd5`. Ayrıntılı rapor sohbette sunuldu.

## Durum: **PASSED (yalnızca sentetik veri)**, FAZ 6 öncesi bir istatistik kararı açık

- **Modeller:** Dir-SAGE-G, RA-DirSAGE, RI-DirSAGE-G ve SP-DirSAGE ortak bir yönlü katman üzerinde uygulandı;
  masked-uniform fusion modu da hazır (opsiyonel, bütçe dışı). Phase 4 Dir-SAGE değiştirilmedi.
  - Ayrıntılar: PROPOSED_ARCHITECTURE.md, CONTROLLED_ABLATION_MODELS.md, MASKED_DIRECTIONAL_GATING.md.
- **Parametre sayıları (TX, d = 64):**

  | Model | Parametre | Not |
  |---|---|---|
  | Dir-SAGE-G | 27.335 | |
  | RA-DirSAGE | 27.359 | Dir-SAGE-G'den +24 |
  | SP-DirSAGE | 27.359 | RA ile birebir aynı |
  | RI-DirSAGE-G | 27.591 | |
  | uniform | 26.177 | |

- **Matematiksel doğrulama:** masked softmax, yönlü ortalamalar ve elle hesaplanmış katman doğrulandı. Eşdeğerlik
  testleri E0–E6 ve proxy koşullandırma testi geçti (13/13; CPU ve CUDA).
- **Sentinel'ler:** A1–A12 eklendi; M1–M13 ve S1–S12 korunuyor. Hepsi PASS.
- **Sentetik uçtan uca kontrol:** dört model ve uniform mod CPU ve CUDA'da geçti; checkpoint yeniden yükleme farkı
  ≤ 2.8e-8 ve gate diagnostics geçerli.
  - XGBoost CUDA'da kapalı şekilde başarısız oluyor; bu beklenen ortam kısıtıdır (D-60, D-72).
- **XGBoost erken durdurma:** artık sklearn AP'si ile birebir aynı metriği kullanıyor (D-63).
- **İstatistik:**
  - Uygulananlar: O-STAT-2, O-STAT-3, O-STAT-4 (PF7 sarmalayıcısı) ve O-STAT-5.
  - O-STAT-1 için merkezlenmiş bootstrap uygulandı. Sentetik çalışmada hem bu test hem ön kayıtlı SAP p-değeri,
    gerçekte fark yokken α = 0.05'te yaklaşık %10 oranında red veriyor; yani testler liberal.
  - Gerçek sonuç görülmeden alternatif önerildi (D-73, kesin step-level randomization testi). Kullanıcı onayı
    gerekiyor.
- **Adapter:** gerçek veri adapter'ının arayüzü ve doğrulama sözleşmesi hazır; yalnızca sentetik fixture'larla test
  edildi. Development kaynağı, hiçbir artifact okunmadan reddediliyor.
- **Testler:** 434 mevcut test regresyonsuz; toplam kapsam %99, yeni modüllerde %96–100.
  - Mevcut testlerde değişen 3 assertion'ın nedenleri ERRATA'da.
- **Test kilidi:** LOCKED. Gerçek veri eğitimi veya çıkarımı yapılmadı.

## Kullanıcı kararı bekleyen konular

- D-73 / O-STAT-1: birincil hipotez testi yöntemi.
- D-69: masked-uniform fusion kullanımı (A seçeneği +5 eğitim, B seçeneği 0 eğitim, C seçeneği kullanmamak).
- D-56: hiperparametre değer listeleri ve yer tutucular (FAZ 6'da dondurulacak).

## Son teyit

| Durum | |
|---|---|
| Dir-SAGE-G implemented | YES |
| RA-DirSAGE implemented | YES |
| RI-DirSAGE-G implemented | YES |
| SP-DirSAGE implemented | YES |
| Uniform fusion control implemented | YES |
| Masked softmax validated | YES |
| RA/SP parameter equality verified | YES |
| Synthetic training performed | YES |
| Real dataset training performed | NO |
| Real dataset inference performed | NO |
| HPO started | NO |
| Pilot experiments started | NO |
| Main experiments started | NO |
| Final test graphs constructed | NO |
| Final test evaluation performed | NO |
| Final test lock | LOCKED |
| FAZ 6 started | NO |
| Global environment modified | NO |
| GitHub push performed | NO |
