# FAZ 6A Tamamlanma Raporu (özet)

Tarih: 2026-11-27. Başlangıç commit'i: `92f5818`. Ayrıntılı rapor sohbette sunuldu.

## Durum: **PASSED (teknik hazırlık)**; FAZ 6B başlatılmadı

FAZ 6C öncesinde birincil istatistik yaklaşımı için kullanıcı kararı gerekiyor (D-82).

- **Başlangıç doğrulaması kod değişikliğinden önce yapıldı.** Doğrulananlar: manifest'ler, 616 artifact, 37 sentinel, 505 test, test kilidi.
- **Onaylanan kararlar:** D-63 korundu. D-69 A seçeneği uygulandı: E-UNI grubu eklendi, bütçe 265 eğitim. D-71 ve D-56 korunuyor.
- **Gerçek adapter:** development artifact'larıyla model çalıştırmadan doğrulandı.
  - F1, F2 ve F3 için TX; F3 için LOCAL ve FULL fold'ları oluşturuldu.
  - Label'lar ve düğüm sırası manifest'le uyumlu.
  - TX tam olarak 21 onaylı kolon içeriyor; adım 35 reddediliyor.
- **Proxy tutarlılığı (T40):** float64 yolu, kayıtlı proxy'leri bitwise aynı üretiyor (fark 0.0). Hiçbir artifact yeniden üretilmedi.
- **Orkestrasyon:**
  - Plan: 265 eğitim, 7 checkpoint yeniden kullanımı, 549 development çıkarımı.
  - Dry run: 821 iş, hiçbiri çalıştırılmadı.
  - Sentetik yürütme ve OOM/hata politikası test edildi.
- **Pilot:** mevcut PIL grubunun planı makine-okunur hale getirildi (hash `55b81e77…`). Pilot yetkilendirme mekanizması sentetik fixture'larla doğrulandı; gerçek bir yetkilendirme oluşturulmadı.
- **İstatistik:**
  - Kalibrasyon tasarımı ve kabul kriterleri sonuçlardan önce commit edildi (`7a0346e`).
  - Sınırlı kampanya (1 sa 42 dk) ve önceden tanımlı karar kuralına göre: hiçbir test C2 ve C3 kriterlerini birlikte sağlamadı; hiçbir aralık C4'ü sağlamadı.
  - Öneri: kestirim odaklı analiz (Method D). Exhaustive randomization, yalnızca sharp-null yorumuyla duyarlılık analizi olarak kullanılır.
- **Sentinel'ler:** R1–R14 eklendi; mevcut 37 sentinel ile birlikte toplam 51, hepsi PASS.
- **Test kilidi:** LOCKED. Gerçek veride model forward, eğitim veya tahmin yapılmadı.
