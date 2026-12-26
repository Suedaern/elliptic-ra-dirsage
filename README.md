# RA-DirSAGE: Elliptic Üzerinde Güvenilirlik Duyarlı Yönlü Graf Öğrenmesi

**Yasa Dışı Bitcoin İşlemlerinin Sınıflandırılması için Güvenilirlik Duyarlı Yönlü Graf Öğrenmesi: Veri Sızıntısını
Gözeten Yapısal Dayanıklılık Değerlendirmesi**

*English title:* Reliability-Aware Directional Graph Learning for Illicit Bitcoin Transaction Classification: A
Leakage-Conscious Evaluation of Structural Robustness

> **Durum:** Proje tamamlandı. Araştırma protokolü v1.0.6 olarak dondurulmuştur (freeze `a0d2bd8c…`). Tek seferlik
> kilitli nihai test kampanyası yürütülmüş ve kapatılmıştır (1/1). Dondurulmuş istatistiksel analiz bir kez
> çalıştırılmıştır. İngilizce IEEE makale paketi `paper/` klasöründedir.

## Proje hakkında

Bu depo, yüksek lisans yapay zeka dersi kapsamında yürütülen ve IEEE konferans makalesi biçiminde raporlanan bir
araştırma projesinin kodunu, protokollerini, deney kayıtlarını ve toplu sonuçlarını içerir.

- **Görev:** Elliptic Bitcoin işlem grafında denetimli ikili düğüm sınıflandırması. Pozitif sınıf yasa dışı
  işlemlerdir; etiketi bilinmeyen düğümler graf bağlamında tutulur, ancak kayıp ve metrik hesabına katılmaz.
- **Önerilen model:** RA-DirSAGE. Gelen ve giden komşulukları ayrı kanallarda işleyen yönlü GraphSAGE katmanlarını,
  dört etiketten bağımsız göstergeyle (logaritmik gelen/giden derece ve ortalama gelen/giden kosinüs benzerliği)
  koşullandırılmış maskeli bir kanal kapısıyla birleştirir. Yeni bir kuram değil, kontrollü bir deney içinde sınanan
  artımlı bir mimari uyarlamadır (docs/NOVELTY_ASSESSMENT.md).
- **Karşılaştırılan modeller:** Random Forest, XGBoost, MLP, GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE ve üç kontrol
  modeli (RI-DirSAGE-G: göstergeler girdi olarak; SP-DirSAGE: göstergeler kesit içinde karıştırılmış; Uniform Fusion:
  eşit kanal ağırlıkları).
- **Öznitelik kümeleri:** Birincil küme **TX-21** (işleme özgü 21 öznitelik). LOCAL-93 ve FULL-165 duyarlılık
  analizinde kullanılır. Yayımlanan özniteliklerde ileriye dönük adres bilgisi ve bölümler arası paylaşılan adresler
  bulunduğundan değerlendirme sızıntıdan tamamen arındırılmış değildir (docs/LEAKAGE_PAPER_ASSESSMENT.md).
- **Veri ayrımı:** Kronolojik, genişleyen pencereler. F3: eğitim 1–28, doğrulama 29–34, nihai test 35–49.

### Araştırma soruları

| Kod | Soru |
|---|---|
| RQ1 | Gerçek işlem topolojisi, yerel özniteliklerin ötesinde katkı sağlıyor mu? |
| RQ2 | Yönlü toplama ve kapılı kanal birleştirme GraphSAGE'i iyileştiriyor mu? |
| RQ3 | Güvenilirlik göstergeleriyle koşullandırılmış kapı, girdi ve kapasite kontrollerine göre ek katkı sağlıyor mu? |
| RQ4 | Önerilen model yapısal bozunumlara (kenar silme, derece koruyan yeniden bağlama) karşı daha dayanıklı mı? |
| RQ5 | Zamansal dağılım değişimi performansı nasıl etkiliyor? (betimsel) |
| RQ6 | Öznitelik kümesi seçimi performansı ve model sıralamalarını nasıl etkiliyor? (betimsel) |

## Başlıca sonuçlar

TX-21 nihai test Average Precision (AP) değerleri, beş rastgele tohumun ortalaması ± örneklem standart sapması:

| Model | Test AP |
|---|---|
| Random Forest | 0.508 ± 0.004 |
| SP-DirSAGE (kontrol) | 0.476 ± 0.042 |
| Dir-SAGE-G | 0.464 ± 0.065 |
| RA-DirSAGE | 0.407 ± 0.083 |
| MLP | 0.406 ± 0.139 |
| RI-DirSAGE-G (kontrol) | 0.388 ± 0.069 |
| Dir-SAGE | 0.381 ± 0.037 |
| XGBoost | 0.342 ± 0.135 |
| Uniform Fusion (kontrol) | 0.307 ± 0.048 |
| GraphSAGE | 0.287 ± 0.063 |

- Nihai testte en yüksek ortalama AP'yi Random Forest elde etmiştir; doğrulamadaki model sıralaması test dönemine
  aktarılamamıştır.
- Yönlü toplama (Dir-SAGE − GraphSAGE: +0.094, 5/5 tohum) ve öğrenilebilir kapılama (Dir-SAGE-G − Dir-SAGE: +0.083)
  olumlu betimsel farklar üretmiştir.
- Güvenilirlik koşullandırması desteklenmemiştir: RA-DirSAGE, göstergesiz kapılı modelin (−0.056) ve karıştırılmış
  gösterge kontrolünün (−0.068) gerisinde kalmıştır.
- RA-DirSAGE önceden belirlenen ortak yapısal dayanıklılık ölçütünü karşılamamıştır (P2 altında daha yüksek RDA ve
  daha düşük ortalama bozulmuş AP).
- Performans ve model sıralamaları öznitelik kümesine güçlü biçimde bağlıdır; 43. zaman adımından sonra bütün
  modellerde belirgin düşüş gözlenmiştir.
- Raporlanan aralıklar nominal %95 bootstrap belirsizlik aralıklarıdır, doğrulanmış güven aralıkları değildir; bütün
  istatistiksel sonuçlar keşifseldir.

Ayrıntılar: docs/FINAL_SCIENTIFIC_ANALYSIS.md, docs/PF1_PF8_RESULTS.md, docs/RESEARCH_QUESTION_ANSWERS.md ve
docs/NEGATIVE_RESULTS_AND_INTERPRETATION.md. Tam hassasiyetli değerler `artifacts/analysis/FAZ10/results.json`
dosyasındadır.

### Deney kapsamı

- 265 model eğitimi: 10 pilot, 132 hiperparametre araması (44 aday × 3 kat), 98 ana geliştirme, 25 kontrol ve
  topoloji deneyi.
- 670 nihai çıkarım: 130 referans çıkarım ve 540 yapısal bozunum çıkarımı.
- 783 otomatik regresyon testi.

## Kurulum ve doğrulama (Windows PowerShell)

Python 3.12 ve GPU kullanımı için NVIDIA sürücüsü ≥ 551.61 gerekir. Sistem genelinde hiçbir şey değiştirilmez.
Ayrıntılı kılavuz: docs/ENVIRONMENT_SETUP.md.

```powershell
& C:\Python312\python.exe -m venv .venv
& .venv\Scripts\python.exe -m pip install pip==25.3
& .venv\Scripts\python.exe -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
& .venv\Scripts\python.exe -m pip install -r requirements\lock-win-py312-cu124.txt
& .venv\Scripts\python.exe -m pip install --no-deps -e .

# doğrulama
& .venv\Scripts\python.exe -m pip check
& .venv\Scripts\elliptic-gnn.exe doctor --smoke --require-gpu
& .venv\Scripts\elliptic-gnn.exe protocol validate
& .venv\Scripts\python.exe -m pytest --require-gpu --cov
& .venv\Scripts\ruff.exe check src tests scripts
& .venv\Scripts\ruff.exe format --check src tests scripts
& .venv\Scripts\mypy.exe
& .venv\Scripts\python.exe scripts\validate_docs.py
```

CUDA paketi **yalnızca** resmi PyTorch dizininden (`download.pytorch.org/whl/cu124`) kurulur. Diğer bütün paketler
PyPI'dan, `requirements/lock-win-py312-cu124.txt` dosyasındaki sürümlerle kurulur.

### Veri

Elliptic veri seti bu depoda **bulunmaz**. Kaggle üzerinden, lisans koşulları kabul edilerek indirilmelidir:

```powershell
elliptic-gnn data status      # lisans kontrolü, ham dosyalar, manifest durumu
elliptic-gnn data download    # lisans kontrolü -> resmi indirme -> güvenli açma
elliptic-gnn data validate    # bütünlük doğrulaması
elliptic-gnn data manifest --verify
```

İndirilen dosyalar, depodaki veri manifestosunun SHA-256 değerleriyle eşleşmelidir. Yeniden üretim adımları:
docs/FINAL_REPRODUCIBILITY_GUIDE.md.

## Komut satırı arayüzü

| Komut | Amaç |
|---|---|
| `elliptic-gnn version` | paket sürümü |
| `elliptic-gnn doctor [--smoke] [--require-gpu] [--json]` | ortam denetimleri (isteğe bağlı sentetik GPU/PyG denemeleri) |
| `elliptic-gnn config validate [path]` · `config hash <file> [--kind]` | tipli doğrulama ve kanonik SHA-256 |
| `elliptic-gnn protocol validate` | protokol ve deney matrisinin katı doğrulaması |
| `elliptic-gnn ledger status` | deney defteri sayımları |
| `elliptic-gnn artifacts verify <run_dir>` | manifest ve SHA-256 bütünlük kontrolü |
| `elliptic-gnn test-lock status` | kilitli test koruma durumu |
| `elliptic-gnn data status · download · validate · manifest [--verify] · feature-mapping · split-validate · eda` | veri seti komutları (önce lisans kontrolü) |
| `elliptic-gnn graph status · build · validate · manifest · proxies · perturb · leakage-check` | geliştirme grafı komutları (yalnızca 1–34. adımlar; `--include-test` reddedilir) |
| `elliptic-gnn models list · describe <id> · validate · math-check · parameters · synthetic-check` | model durumu, mimari ve parametreler, sentetik matematiksel denetimler |
| `elliptic-gnn research …` | kampanya yetkilendirme, yürütme, denetim ve dondurma komutları (docs/CAMPAIGN_EXECUTION_GUIDE.md) |
| `elliptic-gnn metrics validate` · `statistics validate · calibrate · calibration-report` | metrik ve istatistik kodunun bilinen değerlerle denetimi; sentetik kalibrasyon |
| `train`, `optimize`, `evaluate` | **uygulanmadı**: çıkış kodu 3, hiçbir işlem yapılmaz |

Çıkış kodları: 0 başarılı, 1 denetim başarısız, 2 kullanım hatası, 3 uygulanmadı, 4 iç hata.

## Lisanslar

- **Kod:** MIT (`LICENSE`). Yalnızca bu deponun kendi kaynak kodu için geçerlidir.
- **Veri:** Elliptic Data Set, Kaggle üzerinde **CC BY-NC-ND 4.0** lisansıyla dağıtılmaktadır (resmi Kaggle API
  meta verisi, `data/manifests/license_record.json`). Ticari olmayan kullanım; yeniden dağıtım yok. Kullanımda
  Elliptic'e atıf yapılmalı ve Weber ve arkadaşları (2019) kaynak gösterilmelidir.
- Ham ve işlenmiş veri, işlem kimlikleri, düğüm bazında tahminler, model kayıtları, bozulmuş graflar ve bölüm kimlik
  listeleri bu depoda **yeniden dağıtılmaz**; yalnızca toplu sonuçlar ve SHA-256 manifestoları yer alır.
- MIT lisansı veri setini, türetilmiş verileri, üçüncü taraf yayınları veya diğer dış kaynakları kapsamaz.

## Depo yapısı

```
src/elliptic_gnn/      config/ · infrastructure/ (defter, artifact, test erişimi, tohumlar, kaynaklar, günlük)
                       · data/ · graphs/ · models/ · training/ · evaluation/ · statistics/ · experiments/
                       · finaltest/ · analysis/ · visualization/ · cli/
tests/                 unit/ · integration/ · leakage/ · reproducibility/   (yalnızca sentetik fikstürler)
configs/               project.yaml · protocols/ · experiments/ · data/ · models/ · authorizations/
data/                  raw/ · processed/ (git dışı) · manifests/ (toplu SHA-256 manifestoları)
artifacts/             manifests/ · metrics/ · analysis/ · figures/ · tables/ (toplu çıktılar)
paper/                 İngilizce IEEE makale paketi, ek materyal, tablo ve şekil üretim araçları
requirements/          lock-win-py312-cu124.txt
scripts/validate_docs.py
docs/                  protokoller, faz raporları, kararlar ve denetimler
```

## Belge haritası

| Dosya | İçerik |
|---|---|
| docs/PROJECT_SCOPE.md · docs/RESEARCH_PROTOCOL.md | Kapsam, katkılar ve araştırma protokolü |
| docs/DATASET_SPECIFICATION.md · docs/FEATURE_MAPPING.md · docs/TEMPORAL_PARTITION_REPORT.md | Veri seti, öznitelik kümeleri ve zamansal bölümler |
| docs/PROPOSED_ARCHITECTURE.md · docs/RELIABILITY_PROXY_SPECIFICATION.md · docs/CONTROLLED_ABLATION_MODELS.md | RA-DirSAGE, güvenilirlik göstergeleri ve kontrol modelleri |
| docs/STRUCTURAL_ROBUSTNESS_PROTOCOL.md · docs/STATISTICAL_ANALYSIS_PLAN.md · docs/EXPERIMENT_MATRIX.md | Bozunum protokolü, istatistik planı ve deney bütçesi |
| docs/HPO_PROTOCOL.md · docs/HPO_CONFIGURATION_SELECTION.md | Hiperparametre araması ve seçilen yapılandırmalar |
| docs/FINAL_SCIENTIFIC_ANALYSIS.md · docs/PF1_PF8_RESULTS.md · docs/RESEARCH_QUESTION_ANSWERS.md | Nihai sonuçlar ve araştırma sorularının yanıtları |
| docs/NEGATIVE_RESULTS_AND_INTERPRETATION.md · docs/THREATS_TO_VALIDITY.md · docs/LEAKAGE_PAPER_ASSESSMENT.md | Olumsuz sonuçlar, geçerlilik tehditleri ve veri sızıntısı değerlendirmesi |
| docs/FINAL_REPRODUCIBILITY_GUIDE.md · docs/PUBLIC_RELEASE_CHECKLIST.md · docs/FINAL_PROJECT_ACCEPTANCE.md | Yeniden üretim, yayın kuralları ve nihai kabul |
| docs/DECISION_LOG.md · docs/ERRATA.md · docs/PHASE_PLAN.md | Kararlar, sapmalar ve faz planı |
| docs/LITERATURE_REVIEW.md · docs/NOVELTY_ASSESSMENT.md | Literatür taraması ve yenilik değerlendirmesi |

Faz raporları `docs/PHASE_*_REPORT.md` dosyalarındadır (FAZ 0 – FAZ 11). Teknik belgeler İngilizcedir.

## Temel kurallar

- Nihai test kümesi (35–49. zaman adımları) bir kez değerlendirilmiştir; test kilidi kapalıdır ve yeniden
  açılmamalıdır.
- Dondurulmuş protokol, tarihsel deney çıktıları ve bilimsel sonuçlar değiştirilmez.
- Veri setinden türetilmiş düğüm düzeyindeki hiçbir çıktı depoya eklenmez.
