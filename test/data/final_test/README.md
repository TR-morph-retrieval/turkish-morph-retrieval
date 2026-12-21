# İnsan kontrollü final test parçaları

Bu klasör, insan kontrolünden sonra düzeltilmiş test parçalarını birleştirme öncesinde
ayrı ve izlenebilir biçimde tutar.

## Murat — Codex 151–300

- `murat_codex_151_300.jsonl`: değerlendirmede kullanılacak 150 düzeltilmiş family.
- `murat_codex_151_300.json`: aynı family'leri kaynak sıraları ve paket metadata'sıyla taşır.
- `murat_codex_151_300.html`: insan inceleme arayüzünün teslim edilen kopyasıdır.

Kontrol sonucu, 150 benzersiz family'nin ve her family'deki `1 positive + 8 hard + 2 easy`
aday yapısının korunduğunu doğruladı. Kaynak review paketine kıyasla 49 family'nin
metin veya anotasyon alanlarında düzeltme vardır. JSONL SHA-256:
`310aced8981475a2c72c5b292efbf68ae999bcd10f06b60f02b2292e5bfc86b1`.

HTML seçimleri tarayıcının `localStorage` alanında tutulduğu için bu üç dosya bağımsız
bir karar günlüğü içermez. Ayrı bir `murat_review.json` gelirse aynı klasörde saklanmalıdır.

## Emir — Codex 1–150

- `emir_codex_001_150_FINAL.json`: insan kontrolü sonrası düzeltilmiş 150 family'yi
  paket metadata'sıyla birlikte taşır.

Kontrol sonucu 150 benzersiz family, her family için `1 positive + 8 hard + 2 easy`
aday yapısı ve geçerli gold kimliği doğrulandı. Kaynak review paketine göre 80 family'de
metin veya anotasyon düzeltmesi vardır. Dosya SHA-256:
`d4f9815361ae4982dd98536bcc1d4190f34aef992d49477c8a42e02497a2ec47`.

## Burak — Claude 1–150

- `burak_claude_001_150.fixed.jsonl`: insan kontrolü sonrası düzeltilmiş 150 family.

Kontrol sonucu 150 benzersiz family, her family için `1 positive + 8 hard + 2 easy`
aday yapısı ve geçerli gold kimliği doğrulandı. Kaynak review paketine göre 24 family'de
düzeltme vardır. Dosya SHA-256:
`f07c6110533e796268e99754d81b3cb6596f455222b8fa145279ee52839983b7`.

## Kuzey — Claude 151–300

- `kuzey_claude_151_300.fixed.jsonl`: insan kontrolü sonrası düzeltilmiş 150 family.

Kontrol sonucu 150 benzersiz family, her family için `1 positive + 8 hard + 2 easy`
aday yapısı ve geçerli gold kimliği doğrulandı. Kaynak review paketine göre 40 family'de
düzeltme vardır. Dosya SHA-256:
`ee0169912d9046852fece85dc773483eb5d14deeb94e8724d563880f3b601e71`.

Hazır insan kontrollü toplam: **600 family**
(Emir 150 + Murat 150 + Burak 150 + Kuzey 150).

## Birleşik final dosya

`morph_test_600_human_reviewed.json`, dört insan-kontrollü parçanın özgün 600-family
sırası korunarak birleştirilmiş kanonik değerlendirme dosyasıdır. Dosyanın `curation`
alanında kaynak dosyalar, reviewer/producer bilgileri ve SHA-256 değerleri bulunur.

- 600 benzersiz family
- 300 Claude + 300 Codex
- 600 positive + 4.800 hard negative + 1.200 easy negative
- SHA-256: `53ef9cd3aec930c0d897210922be288e7b97270c9d2d346caee5eb51fd7d139e`

## V2 uzantısı

`morph_test_v2_600_human_reviewed.json`, V2 için üretilen 600 family'yi içerir; V1 bu dosyaya dahil
değildir. V1 (600) ve V2 (600) birlikte toplam **1.200 family** eder: 200 validation + 1.000 test.
V2 dağılımı: 100 development + 500 sealed_test; 300 Codex + 300 Claude; her family 1 positive +
8 hard negative + 2 easy negative. SHA-256:
`408c164a62e64f2cbc59e542c6dd40d307b32d484ceb92a46e29e8ede80a9708`.

İnsan incelemesi dört kişi tarafından tamamlandı. Paylaşılan karar dosyaları `human_review_v2/<ad>/` altındadır:

| İnceleyici | Konum | Onay | Düzeltme | Ret | Karar dosyası |
|---|---:|---:|---:|---:|---|
| arda | 601–750 | 117 | 33 | 0 | Karar özeti; düzeltilmiş teslim `arda/arda_v2.fixed.jsonl` |
| emir | 751–900 | 121 | 29 | 0 | `emir/emir_v2_review.json` |
| kuzey | 901–1050 | 109 | 39 | 2 | `kuzey/kuzey_v2_review.json` |
| burak | 1051–1200 | 132 | 17 | 1 | `burak/burak_v2_review.json` |

Kuzey ve Burak'ın karar dosyalarındaki `assisted_by` alanı yapay zekâ ön incelemesi desteğini
yazar. Arda ve Emir'in karar dosyalarında bu alan yoktur. Ret kayıtlarından 3'ü (968, 1038, 1175)
finalize sırasında düzeltildi. Ek düzeltme konumları final dosyanın
`curation.additional_curated_positions` alanında listelenir.

Tüm metinler için ikinci bir insan onayı veya tam bir otomatik yeniden yargılama yapılmadı.
Değişen kayıtlar üzerinde hedefli hakem turları yapıldı. Son 1034 turunda morfoloji, doğallık
ve iç tutarlılık bulgusu çıkmadı; semantik hakem iki hastanın ateşinin düşmesini şart koşan
negatifi uygun buldu. Bu karar, sorgunun Efe'nin ateşini açıkça koşul dışı bırakmasıyla çeliştiği
için etiketler değiştirilmedi.
Dosyayı dört inceleme tesliminden yeniden oluşturmak ve orijinal slot planına göre doğrulamak için
repo kökünde `python3 -m test.curation.finalize_v2` çalıştırın. Toplam 1.200 family'nin V1+V2
skorları için `test/notebooks/morph_baseline_eval_1200_colab.ipynb` dosyasını kullanın.
