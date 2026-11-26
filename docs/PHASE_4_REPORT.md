# FAZ 4 Tamamlanma Raporu (özet)

Tarih: 2026-11-26. Başlangıç commit'i: `f4204cb`. Ayrıntılı rapor sohbette sunuldu.

## Durum: **PASSED (yalnızca sentetik veri)**

- **Baseline'lar:** RF, XGBoost, MLP, GraphSAGE ve Dir-SAGE tek bir arayüzün arkasında uygulandı
  (BASELINE_MODELS.md, MODEL_INTERFACE.md). Hiçbir model gerçek Elliptic verisiyle eğitilmedi ya da
  değerlendirilmedi.
- **Ortak eğitim motoru:** Loss, düğüm düzeyinde ortalamadır ve snapshot gruplamasından bağımsızdır (D-57). Erken
  durdurma doğrulama AP'si üzerindendir; eşitlikte önceki epoch seçilir (TRAINING_ENGINE.md).
- **Metrikler ve eşikler:** AP sklearn ile birebir aynı. Tanımsız metrikler NaN olarak raporlanır. Eşikler (0.5,
  F1-optimal, düşük FPR = 0.01) yalnızca doğrulama verisinde seçilir.
- **İstatistik:** seed özetleri, eşli etkiler, Holm (PF1–PF8), eşli zamansal bootstrap (iid, blok, hiyerarşik) ve
  RDA uygulandı ve bilinen değerlerle test edildi. Gerçek bir hipotez testi yapılmadı.
- **Checkpoint'ler:** torch `weights_only`, XGBoost UBJSON, RF için hash doğrulamalı pickle (D-58, T35).
- **Sentinel'ler:** M1–M13 hepsi PASS. `metrics validate` 8/8, `statistics validate` 7/7.
- **Sentetik uçtan uca kontrol:**
  - CPU'da 5/5 model; CUDA'da MLP, GraphSAGE ve Dir-SAGE geçti.
  - XGBoost CUDA'da **kapalı şekilde başarısız oluyor**: wheel CUDA 13.3 için derlenmiş, sürücü 12.4. Sessiz CPU'ya
    düşüş engellendi (D-60, T36, ERRATA).
- **Testler:** 434 test geçti, 0 atlandı (`--require-gpu`); toplam kapsam %99, yeni modüllerde %95–100.
- **Test kilidi:** LOCKED. Final test verisine erişilmedi.

## Kullanıcı kararı bekleyen konular

- D-56: XGBoost değer listeleri ve epoch/patience yer tutucuları (PROPOSED; FAZ 6'da dondurulacak).
- D-62: istatistiksel açık sorular O-STAT-1…O-STAT-5 (STATISTICAL_ANALYSIS_PLAN §12).
- XGBoost'un GPU'da çalışması için farklı bir XGBoost derlemesi gerekir. Bu bir bağımlılık değişikliğidir ve onay
  gerektirir.

## Son teyit

| Durum | |
|---|---|
| Random Forest implemented | YES |
| XGBoost implemented | YES |
| MLP implemented | YES |
| GraphSAGE implemented | YES |
| Dir-SAGE implemented | YES |
| Training engine implemented | YES |
| Metrics implemented | YES |
| Statistics implemented | YES |
| Synthetic training performed | YES |
| Real dataset training performed | NO |
| Real dataset inference performed | NO |
| HPO performed | NO |
| Pilot experiments performed | NO |
| RA-DirSAGE implemented | NO |
| Dir-SAGE-G implemented | NO |
| RI-DirSAGE-G implemented | NO |
| SP-DirSAGE implemented | NO |
| Final test graphs constructed | NO |
| Final test evaluation performed | NO |
| FAZ 5 started | NO |
| Global environment changed | NO |
| Push performed | NO |
| Final test lock | LOCKED |
