# FAZ 6B Tamamlanma Raporu (özet)

Tarih: 2026-11-27. Başlangıç commit'i `4659fdd`; yürütme öncesi commit `f06070f`. Ayrıntılı rapor sohbette sunuldu.

## Durum: **PASSED**; FAZ 6C başlatılmadı

- **Başlangıç doğrulaması, herhangi bir değişiklik ve yürütmeden önce yapıldı.** Doğrulananlar: manifest'ler, 616
  artifact, 51 sentinel, 528 test, plan hash'i `55b81e77…`, test kilidi LOCKED (0/1).
- **Yetkilendirme.** Mühürlü pilot yetkilendirmesi (`430cd143…`): 12 iş kimliği, her işin konfigürasyon hash'i ve
  cihazı, F3/TX, seed 42, en fazla 10 eğitim ve 2 çıkarım. Pilot sonunda kapatıldı ve iptal edildi.
- **Yürütme.** 10/10 eğitim ve 2/2 perturbation değerlendirmesi COMPLETED. Başarısız iş 0, yeniden deneme 0, yetkisiz
  iş 0. Toplam süre yaklaşık 4,5 dakika; her iş tek başına ve sırayla çalıştı.
- **Denetim.** `research pilot-audit` 11/11 kontrolden geçti.
- **Belirlenimcilik.** Run 7 ile run 10 sayısal olarak farklı ama aynı yörüngede: en iyi epoch 48, durma epoch'u 68.
  Validation AP farkı 1,6e-6, tahminlerde en büyük fark 1e-4. Neden: CUDA scatter-add toplama sırası.
- **Perturbation (run 7, ρ = 0,25).** Pooled AP: temiz 0,675; P1 0,626 (−0,050); P2 0,565 (−0,110). Tek seviye
  olduğu için RDA hesaplanmadı.
- **Hesaplama projeksiyonu** (ekstrapolasyon). Kalan iş yaklaşık 2,2 / 9,2 / 19,9 saat (alt / merkezi / temkinli).
  Disk yaklaşık 3,3 GB (temkinli 6,7 GB). Bütçe değişikliği önerilmiyor.
- **İstatistik.** Method D, FAZ 6C dondurması için niyet edilen birincil analiz olarak kaydedildi; dondurulmadı.
- **Pilot sonuçlarının statüsü.** Pilot sonuçları yalnızca fizibilite gözlemidir (PILOT_ONLY): sıralama, model seçimi
  ya da tasarım değişikliği için kullanılmaz.
