# 5K train üretim sahipliği

## Güncel devir kararı

- İlk 2.820 slot birden fazla üreticinin tamamlanmış shardlarından oluşur; kesin
  kaynak bilgisi ilgili shard manifestlerindedir.
- `train_002821`–`train_003620` aralığı **Burak** tarafından tamamlanmıştır.
- Kalan `train_003621`–`train_005000` aralığının üretim sorumlusu **Murat**'tır.
- Arda tarafından daha önce üretilip judge/policy hattını geçen beş kısmi kayıt
  `train/data/handoff/arda_2821_2830_judged_partial.jsonl` dosyasında Burak'a
  devredilmiştir.
- Handoff dosyası final shard değildir; Burak ilgili 20'lik final shardı
  oluştururken bu kayıtları aynı slot kimlikleriyle kullanabilir.

## Sözleşme notu

`assignments.json` ve run planı 5.000 slotu kapsar. 2.821–3.620 aralığı Burak'ta
korunur; kalan 3.621–5.000 arasındaki 20'lik blokların tamamı Murat'a atanmıştır.
Önceki shardların üretici/provenance bilgisi değiştirilmemiştir.

Murat her tamamlanan 20-family shardı doğrulayıp ayrı commit olarak `main`
dalına gönderir. Aynı slot başka bir üretici tarafından yeniden üretilmez.
