# MorphTR — deney sırası ve makale hazırlığı

**Ana soru:** Güçlü encoder’lar aynı konu ve kökler korunurken anlamı değiştiren Türkçe ekleri ne zaman kaçırıyor? Hedefli eğitim bu hatayı, genel Türkçe retrieval performansını koruyarak azaltabiliyor mu?

## P0 — ödül hedefi için ana deney

- [ ] **Minimal çift müdahalesi:** Gold ile yalnızca hedef morfolojik biçimde ayrışan `hard_01` adayını karşılaştır. V2 testindeki uygun çiftleri metriklere bakmadan belirle. Biçim farkı anlamı gerçekten değiştirmiyorsa veya başka farklar da varsa ayrı işaretle; bu çiftleri ana minimal çift analizine katma. Seçim kurallarını ve örnek sayılarını kaydet.
- [ ] **Aynı encoder, üç eğitim koşulu:** Base (eğitimsiz), standart LoRA ve morfolojik hard negatiflere ağırlık veren LoRA. E5-large ile başla. İki LoRA koşulunda aynı 5K veri sürümü, seed’ler, örnekleme, adım bütçesi ve checkpoint seçim kuralı kullanılsın; değişen tek unsur kayıp ağırlığı olsun.
- [ ] **Ana ölçü:** V2 testindeki uygun minimal çiftlerde gold’un `hard_01`’i geçme oranı (eşitlik 0,5). Ana fark hedefli LoRA − standart LoRA; aynı gruplar üzerinden eşleştirilmiş %95 güven aralığı ve her koşul için 3 seed. Doğal sorgularda morfolojik hard doğruluğunu, Recall@1 ve MRR@10’u ayrıca göster. Küçük dilimlerde örnek sayısını yaz.
- [ ] **Genelleme ve maliyet:** Görülmemiş zincir ve kök–zincir birleşimi dilimlerini ayrı raporla; görülmemişlik iddiasını dondurulmuş train’e karşı doğrula. Kazancı BGE-M3’te tekrarla. Genel Türkçe retrieval’da aynı tam koleksiyon ve qrels ile base/LoRA farkını ölç; geliştirme ve final dış değerlendirme verisini ayır. Farkın belirsizliğini raporla; anlamlı düşüş görmemek tek başına korunumu kanıtlamaz.

## Yürütme sırası

| Sıra | Train kontrolü bitmeden? | Yapılacak iş |
|---|---|---|
| 1 | **Evet, hemen** | 1.200’lük [notebook](test/notebooks/morph_baseline_eval_1200_colab.ipynb) ile yalnız validation’da BM25 ve encoder baseline koşularını doğrula; model sürümleri, prefix’ler, metrikler ve raporları kaydet. |
| 2 | **Evet, paralel** | 200 validation kaydında minimal çift ölçümü ve hata tablosunu hazırla. Onaylı küçük train alt kümesinde LoRA ve ağırlıklı kayıp akışını dene; pilot skorunu final sonuç diye kullanma. Veri/yöntem bölümünü yazmaya başla. |
| 3 | **Hayır** | 611 inceleme kararını işle, düzeltilenleri doğrula ve reject’leri çöz. 5.000 benzersiz ve eğitim için uygun aileyi, kaynak hash’lerini ve sızıntı denetimini manifestle dondur. |
| 4 | **Hayır** | E5-large ana deneyini çalıştır. Checkpoint/ayar seçimini yalnız validation’da yap; sonra BGE-M3 tekrarını ve genel retrieval karşılaştırmasını çalıştır. |
| 5 | **Hayır** | Vakit varsa kök/ek kolunu, aynı boyutta morfoloji bilgisi olmayan kontrolle karşılaştır. İkinci öncelik: iç içe 1K/2.5K/5K ölçekleme. Genel retrieval kaybı varsa karma eğitimi ayrı ablation olarak dene. |
| 6 | **Hayır** | Koşulları ve raporu sabitle; 1.000 test sorgusunu çalıştır. V1/V2 ve birleşik skorları ayrı, full-corpus skorlarını aynı test koleksiyonunda raporla. Final testten sonra ayar seçme; daha önce kullanılmış V1’i yeni V2 ile aynı tür kanıt diye sunma. |

## Bitirme ölçütü

- Ana figür: fenomene göre base, standart LoRA ve hedefli LoRA karşılaştırması; minimal çift etkisi ve genel retrieval farkı yan yana.
- Şubat sonu: validation baseline’ları ve ana deney akışı; mart sonu: ana model koşuları; 15 Nisan: ekip içi taslak hedefi.
- Yeni mimari basit karşılaştırmaları geçmezse onu ana katkı olarak sunma. Öncelik, hangi hatanın hangi müdahaleyle azaldığını güvenilir biçimde göstermek.
- Veri ölçekleme ve simetri ayrıntıları: [5K deney planı](train/docs/experiment_plan_5000.md).
