# Burak · V2 insan kontrolü · Claude 1051–1200

Arda'nın 2026-12-06 dağıtımı (`human_review_v2_4_kisi.zip`, paket `source_sha256` `a68226df35d75eca1e8f4fb6cc02945751d17714e10242e9112088089213ba7e`).
Kaynak satırlar main'deki `test/data/v2_extension_shards/claude_1051_1065 … claude_1186_1200` ile bayt bayt aynı; shard dosyalarına dokunulmadı.

**Yöntem:** 150 kaydın tamamı Claude Opus 5.5 ile ön-incelendi, notlar bağımsız ikinci bir ajanla baştan kontrol edildi. Kararlar ve düzeltmeler Claude tarafından önerildi; Burak onayladı. Düzeltmeler küçük metin değişiklikleridir; slot, hedef özellik, gold, aday id/rolleri ve qrels değişmedi; yalnız beş strict çiftte `edit_script.minimal_negative_form` (#1060, #1079, #1091, #1137, #1182) ve iki kayıtta `critical_word_query` (#1097, #1121) metne uyacak şekilde güncellendi. Değişen her satır `test.validators.validate_family` ve `config_v2_extension_opus55.json` ile doğrulandı (lexical_audit yeniden hesaplandı).

| Karar | Sayı |
|---|---:|
| approve | 132 |
| needs_fix | 17 |
| reject | 1 |

Dosyalar: `burak_v2_review.json` (HTML karar formatı), `burak_v2.fixed.jsonl` (150 satır; düzeltilenler dışındakiler birebir).

## Yeniden üretilmeli (reject)

- **#1175** (RECP.CAUS): Gold yanlış: query'de borcu Mert ile Can paylaşıp ödüyor, gold'da borcu anne paylaştırıp ödüyor. Hard'lar arasında da sorguyu karşılayan aday yok. Aynı slot ve hedef fenomenle (RECP.CAUS) yeniden üretilmeli.

Bu satır `burak_v2.fixed.jsonl` içinde değiştirilmeden duruyor.

## Düzeltilen kayıtlar (needs_fix)

### #1060 · NMLZ.CASE.CNTR
hard_01 'yatırıldığından' yatırma ve limit açılmasının ikisini de gerçekleşmiş anlatıyor; sorguyu karşılıyordu. 'yatırılacağından' yapıldı (edit_script minimal_negative_form da güncellendi).
- edit_script.minimal_negative_form: «yatırıldığından» → «yatırılacağından»
- hard_01 (c06): «Teminat bedeli Ege Lojistik tarafından bloke hesaba yatırıldığından şirketin işletme kredisi limiti banka tarafından yeniden kullanıma açıldı.» → «Teminat bedeli Ege Lojistik tarafından bloke hesaba yatırılacağından şirketin işletme kredisi limiti banka tarafından yeniden kullanıma açıldı.» (kritik kelime → `yatırılacağından`)

### #1071 · EVID.COND.NEG
hard_07 'yansımasa, sebebi … dolması olurdu' sorgunun kuralını varsayımsal olarak veriyordu. 'olmazdı' ile sebep reddedildi.
- hard_07 (c09): «Temsilciye göre kampanya ürünleri için indirim sepete yansımasa, bunun sebebi kupon kodunun süresinin dolması olurdu.» → «Temsilciye göre kampanya ürünleri için indirim sepete yansımasa, bunun sebebi kupon kodunun süresinin dolması olmazdı.»

### #1075 · PRF.EVID
Query 'Tutanakta, heyet … biliniyor' anlatım bozukluğu; 'Tutanağa göre heyet …' yapıldı. Kritik ifade korunuyor.
- query: «Tutanakta, heyet binaya ulaşmadan önce arşiv odasındaki nem cihazının çalışmayı bıraktığı yalnızca gece bekçisinin anlatımıyla biliniyor.» → «Tutanağa göre heyet binaya ulaşmadan önce arşiv odasındaki nem cihazının çalışmayı bıraktığı yalnızca gece bekçisinin anlatımıyla biliniyor.»

### #1077 · REL.GEN.POSS
hard_07 'kaptanın haritasında işaretli olan plaj' işaretleyeni belirsiz bırakıp gold'a yaklaşıyordu. 'kaptanın haritasında rehberin işaretlediği plaj' ile işaretleyen ayrıştırıldı.
- hard_07 (c03): «Belediye sözcüsü dün, kaptanın haritasında işaretli olan plajın yüzmeye kapatıldığını açıkladı.» → «Belediye sözcüsü dün, kaptanın haritasında rehberin işaretlediği plajın yüzmeye kapatıldığını açıkladı.»

### #1079 · ALLO.DAT
hard_01 'yatırımcılara' gold'dan yalnız sayıyla ayrılıyor, sorguyu karşılıyordu. 'yatırımcıdan' (ayrılma) yapıldı (edit_script güncellendi).
- edit_script.minimal_negative_form: «yatırımcılara» → «yatırımcıdan»
- hard_01 (c08): «Saklamadaki hisseler, aracı şirketin izni iptal edildikten sonra yatırımcılara devredildi.» → «Saklamadaki hisseler, aracı şirketin izni iptal edildikten sonra yatırımcıdan devredildi.» (kritik kelime → `yatırımcıdan`)

### #1087 · AGT
Gold ve h1/h6/h8 zorlama devrik cümlelerdi; kurallı söz dizimine çevrildi. Kelimeler ve kritik biçimler aynı.
- hard_06 (c02): «Ev sahibiyle önceden hiç tanışıklığı yokmuş, kira davasında bize atanan arabulucunun.» → «Kira davasında bize atanan arabulucunun ev sahibiyle önceden hiç tanışıklığı yokmuş.»
- hard_01 (c03): «Ev sahibiyle önceden konuşulmuş, kira davasında bize önerilen arabuluculuk.» → «Kira davasında bize önerilen arabuluculuk ev sahibiyle önceden konuşulmuş.»
- positive_01 (c05): «Ev sahibiyle önceden tanışıklığı varmış, kira davasında bize atanan arabulucunun.» → «Kira davasında bize atanan arabulucunun ev sahibiyle önceden tanışıklığı varmış.»
- hard_08 (c11): «Kira davasında ev sahibiyle önceden tanışıyormuş, bize tanıklık edecek apartman kapıcısı.» → «Kira davasında bize tanıklık edecek apartman kapıcısı ev sahibiyle önceden tanışıyormuş.»

### #1091 · PL.POSS.CASE
hard_01 'hepimizi koltuklarına' konuşma dilinde 'kendi koltuklarımıza' diye okunuyordu. 'koltuğuna' ile başkasının koltuğu netleşti (edit_script güncellendi).
- edit_script.minimal_negative_form: «koltuklarına» → «koltuğuna»
- hard_01 (c05): «Hostes, uçak kalkmadan önce koridorda bekleyen hepimizi koltuklarına geri gönderdi.» → «Hostes, uçak kalkmadan önce koridorda bekleyen hepimizi koltuğuna geri gönderdi.» (kritik kelime → `koltuğuna`)

### #1097 · POSS.2PL
Query 'vadesi biten sizin tasarrufunuz' doğal değil; 'vadesi dolan tasarrufunuz' yapıldı (critical_word_query 'tasarrufunuz').
- query: «Kooperatif başkanının açıklamasına göre vadesi biten sizin tasarrufunuz ortak fona geçecek ve faiz ödemesi de aynı hafta hesaplara işlenecek.» → «Kooperatif başkanının açıklamasına göre vadesi dolan tasarrufunuz ortak fona geçecek ve faiz ödemesi de aynı hafta hesaplara işlenecek.»
- critical_word_query: «sizin tasarrufunuz» → «tasarrufunuz»

### #1121 · POSS.2PL
Query ve h5/h6'da dolaylı anlatımla 'odanızın' kişi karışıklığı vardı; doğrudan alıntıya çevrildi (critical_word_query 'odanız').
- query: «Fabrika müdürü, bakım ekibine hitaben dinlenme odanızın genişletileceğini söyledi. Söz konusu açıklama tek bir çalışana değil, ekibin bütününe yönelikti.» → «Fabrika müdürü, bakım ekibine hitaben "Dinlenme odanız genişletilecek" dedi. Söz konusu açıklama tek bir çalışana değil, ekibin bütününe yönelikti.»
- critical_word_query: «odanızın» → «odanız»
- hard_05 (c02): «Fabrika müdürü bakım ekibine, dinlenme odanızın daraltılacağını ve alanın depoya verileceğini söyledi.» → «Fabrika müdürü bakım ekibine, "Dinlenme odanız daraltılacak, alan depoya verilecek" dedi.» (kritik kelime → `daraltılacak`)
- hard_06 (c09): «Fabrika müdürü bakım ekibine hitaben, dinlenme odanızın temizlik saatlerinin değişeceğini söyledi.» → «Fabrika müdürü bakım ekibine hitaben "Dinlenme odanızın temizlik saatleri değişecek" dedi.» (kritik kelime → `saatleri`)

### #1127 · PL.POSS.CASE
Gold 'onun tarafından yazılmış' yapaydı; 'tek tek kendisi yazmış' yapıldı.
- positive_01 (c09): «Selin Hoca'nın anlattığına göre matematik puanları öğrencilerin defterlerine tek tek onun tarafından yazılmış.» → «Selin Hoca'nın anlattığına göre matematik puanlarını öğrencilerin defterlerine tek tek kendisi yazmış.»

### #1137 · FUT.PST
hard_01 ve hard_03 'ben sunuyordum, fakat program değişince…' plan okumasıyla sorguyu karşılıyordu ve neredeyse aynı cümleydi. h1 'sundum', h3 'sunmuştum' yapıldı (edit_script güncellendi).
- edit_script.minimal_negative_form: «sunuyordum» → «sundum»
- hard_03 (c02): «Hatırladığım kadarıyla seçim akşamı sonuç bültenini ekranda ben sunuyordum, fakat program son anda değişince stüdyoya başka bir spiker girdi.» → «Hatırladığım kadarıyla seçim akşamı sonuç bültenini ekranda ben sunmuştum, fakat program son anda değişince stüdyoya başka bir spiker girdi.» (kritik kelime → `sunmuştum`)
- hard_01 (c09): «Hatırladığım kadarıyla seçim akşamı sonuç bültenini canlı yayında ben sunuyordum, fakat program son anda değişince stüdyoya başka bir spiker girdi.» → «Hatırladığım kadarıyla seçim akşamı sonuç bültenini canlı yayında ben sundum, fakat program son anda değişince stüdyoya başka bir spiker girdi.» (kritik kelime → `sundum`)

### #1140 · EVID.COND.NEG
hard_03 'ödeyemezse' sorgudaki 'ödememişse' koşuluyla pratikte aynıydı. 'ödeyebilirse' yapıldı.
- hard_03 (c06): «Banka görevlisi Leyla'ya, kart borcunu ayın beşine kadar ödeyemezse kendisini altısında tekrar arayacağını söyledi.» → «Banka görevlisi Leyla'ya, kart borcunu ayın beşine kadar ödeyebilirse kendisini altısında tekrar arayacağını söyledi.» (kritik kelime → `ödeyebilirse`)

### #1149 · EVID.COND.NEG
hard_07 'paketlemezse takip numarası oluşmuyor' sorgunun kuralıyla aynıydı. 'paketleyince' yapıldı. Not: hard_02 'paketlemeyecekse' hâlâ yakın; tek sözcüklü değişiklik lexical kapıları bozduğu için dokunulmadı.
- hard_07 (c08): «Mağazanın yardım sayfasında anlatıldığına göre, satıcı siparişi paketlemezse takip numarası oluşmuyor.» → «Mağazanın yardım sayfasında anlatıldığına göre, satıcı siparişi paketleyince takip numarası oluşmuyor.» (kritik kelime → `paketleyince`)

### #1169 · CASE.ROLE.FRAME
Gold kaynağı 'Emanet listesi', query 'Site defteri' diyordu. Gold 'Site defterinde' yapıldı.
- positive_01 (c04): «Emanet listesinde geçen cumartesi için şu not var: Derya çim biçme makinesini Sinan'a teslim etmiş.» → «Site defterinde geçen cumartesi için şu not var: Derya çim biçme makinesini Sinan'a teslim etmiş.»

### #1181 · EVID.COND.NEG
hard_03 'kapattıramamışsa' ve hard_02 'kapattırmazsa … açmayacak' sorgunun koşul ve sonucunu veriyordu. h3 'kapattırabilmişse', h2 'yeni sözleşmeyi yine de açacak' yapıldı.
- hard_03 (c08): «Önceki kiracı su aboneliğini kapattıramamışsa idare bize yeni sözleşme açmıyor.» → «Önceki kiracı su aboneliğini kapattırabilmişse idare bize yeni sözleşme açmıyor.» (kritik kelime → `kapattırabilmişse`)
- hard_02 (c10): «Önceki kiracı su aboneliğini kapattırmazsa idare bize yeni sözleşme açmayacak.» → «Önceki kiracı su aboneliğini kapattırmazsa idare bize yeni sözleşmeyi yine de açacak.»

### #1182 · EQU
hard_01 'gösterdiğinden baştan yazdığı' dilbilgisi dışıydı. 'gösterdiğinde' yapıldı (edit_script güncellendi). Gold'daki 'gösterdiğince' kitabi ama kabul edilebilir.
- edit_script.minimal_negative_form: «gösterdiğinden» → «gösterdiğinde»
- hard_01 (c08): «Arda, öğretmeninin gösterdiğinden baştan yazdığı kompozisyonunu bugün teslim etti.» → «Arda, öğretmeninin gösterdiğinde baştan yazdığı kompozisyonunu bugün teslim etti.» (kritik kelime → `gösterdiğinde`)

### #1198 · COP.NEG
hard_07 'faizsiz değilse bile … kapatacak' sorgunun koşullu sonucunu içeriyordu. 'kapatmayacak' yapıldı.
- hard_07 (c08): «Çektiği kredi faizsiz değilse bile Murat borcunu vadesi gelmeden kapatacak.» → «Çektiği kredi faizsiz değilse bile Murat borcunu vadesi gelmeden kapatmayacak.»

## Uygun, ama not düşülenler

- **#1054**: ALLO: query hedef eki taşımıyor ('şurubun'); allomorf eşleşmesi dolaylı ölçülüyor.
- **#1057**: hard_03 'kurul adına muhtarlıkça' ve hard_07 'muhtar da' gold'a yakın ama farklı fail/yer; negatif kabul.
- **#1062**: Gold 'içilebilirliğinin artık sağlandığı' bürokratik ama dilbilgisel; morfoloji hakemi gold'u doğrulamamıştı, türetim farkı korunsun diye değiştirilmedi.
- **#1069**: hard_01 'Bence…' kaynak farklı; query kaynağı açıkça verdiği için negatif.
- **#1073**: hard_02 olgu aynı, kaynak farklı; query kaynağı açıkça sorduğu için negatif.
- **#1076**: hard_01 'iten' karşılıklılık taşımıyor; hedef karşıtlık, negatif.
- **#1083**: hard_02 'boşaltılamadığını' query'ye yakın ama neden/yetersizlik ekliyor; zayıf risk.
- **#1086**: hard_06 bağlamdaki gecikme bilgisiyle hafif çelişiyor; küçük.
- **#1089**: ALLO: query hedef eki taşımıyor ('Necati Bey'den').
- **#1090**: hard_01 bilinçli MWE tuzağı.
- **#1092**: hard_01 ile hard_07 anlamca aynı (çeşitlilik düşük).
- **#1095**: Gold tarihsel şimdiki zaman, query ve bağlam geçmiş; PRS.PROG hedefi gereği kabul edildi.
- **#1104**: hard_02 'vereceği gün' query'deki anla kısmen çakışıyor; zayıf risk.
- **#1109**: hard_03 dolaylı sonuç; zayıf risk.
- **#1111**: hard_01 'eksikmiş' yalnız kanıtsallıkla ayrılıyor; tasarım gereği (COP.TAM). Kanıtsallık farkı tek başına negatif sayılmalı mı, koordinatörle ortak karar gerekli.
- **#1113**: hard_04 başka bir uçuşu anlatıyor; 'de' önvarsayımı zayıf.
- **#1119**: Gold 'karşılıklı mektup yazdırdığımı' paraphrase; hedef ek gold'da yok ama controlled_diverse için kabul edilebilir.
- **#1125**: hard_01 'ortak bir deneme düzenleyecek' ertelemeye yakın; zayıf risk.
- **#1135**: hard_02 olgu aynı, kaynak farklı; query kaynağı açıkça verdiği için negatif.
- **#1145**: hard_01 ve hard_05 kaynak/kullanım olarak yakın; zayıf risk.
- **#1151**: ALLO: query hedef eki taşımıyor ('kamp alanını terk ettik').
- **#1156**: Query/gold anlatımı mekanik ama doğru.
- **#1157**: hard_07 'değiştirmediğim' yalnız kişiyle ayrılıyor; zayıf risk.
- **#1158**: Gold 'ilacını' kimin ilacı belirsiz; bağlamda babanın ilacı okunuyor.
- **#1162**: hard_01 'geçer' yalnız kanıtsallıkla ayrılıyor; tasarım gereği (PRF.EVID). 1111 ile aynı ortak karar.
- **#1164**: hard_08 tekil 'ilacı'; query çoğulluğu açıkça kurduğu için negatif.
- **#1167**: ALLO: query hedef eki taşımıyor ('Kaş'ı geride bırakıp').
- **#1170**: hard_02 'arabamızla' yalnız kişiyle ayrılıyor; query sahipliği açıkça kurduğu için negatif.
- **#1174**: hard_01 'depolarından ulaştırıldı' eksik yapı; strict çift olduğu için dokunulmadı.
- **#1180**: hard_03 'yenilemeliydim' de işlem yapılmamış; zayıf risk.
- **#1194**: hard_07 'silinebilirmiş' ve hard_03 'ödersek' gold'a yakın; zayıf risk.
- **#1195**: hard_01 'hasarlı koli' gold'dan yalnız belirlilikle ayrılıyor; tasarım gereği (ALLO.ACC minimal çift). Koordinatörle ortak karar gerekli.
- **#1196**: Gold 'hazır idi' diğer adaylardaki 'hazırdı'dan üslupça ayrılıyor; strict çift ve lexical kapılar nedeniyle dokunulmadı. hard_01 'hazır imiş' yalnız kanıtsallıkla ayrılıyor (1111 ile aynı karar).
