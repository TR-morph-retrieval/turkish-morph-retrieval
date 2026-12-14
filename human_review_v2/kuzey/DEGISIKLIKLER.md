# Kuzey · V2 insan kontrolü · Claude 901–1050

Arda'nın 2026-12-06 dağıtımı (`human_review_v2_4_kisi.zip`, paket `source_sha256` `be1eeb2817f4da0c2710510afe4b2ec3ea7e8254035f3cf9c8d6515257ad6ffa`).
Kaynak satırlar main'deki `test/data/v2_extension_shards/claude_901_915 … claude_1036_1050` ile bayt bayt aynı; shard dosyalarına dokunulmadı.

**Yöntem:** 150 kaydın tamamı Claude Opus 5.5 ile ön-incelendi: her aile için bir inceleyici ajan + onu çürütmeye çalışan bir doğrulayıcı ajan (gold sorguyu karşılıyor mu, ikinci doğru aday var mı, hedef morfolojik fark doğru mu, Türkçe doğallık). Kuzey kararları toplu olarak onayladı; aile aile ayrı ayrı incelemedi. Düzeltmeler küçük metin değişiklikleridir (slot, hedef fenomen, gold, aday id/rol ve qrels aynı). Değişen her satır `test.validators.validate_family` ile (`config_v2_extension_opus55.json`) yeniden doğrulandı: 0 sorun; `lexical_audit` yeniden hesaplandı.

| Karar | Sayı |
|---|---:|
| approve (uygun) | 109 |
| needs_fix (düzeltildi) | 39 |
| reject (yeniden üretilmeli) | 2 |

Dosyalar: `kuzey_v2_review.json` (HTML'in karar formatı), `kuzey_v2.fixed.jsonl` (150 satır; 39'u düzeltilmiş, diğerleri birebir), `kuzey_v2_claude_prereview.json` (inceleyici/doğrulayıcı ayrıntısı).

## Yeniden üretilmeli (reject)

- **#968** (ALLO.DAT): Varış noktası bir taşıyıcı (lojistik firma) olduğu için yönelme/ayrılma karşıtlığı anlamı ayırmıyor: hard_01 (c06) 'lojistik firmadan yollandı' gündelik dilde 'firma aracılığıyla gönderildi' diye okunuyor ('kargodan yolladım' gibi). hard_03 (c03) 'firmanın aracıyla yollandı' ve hard_02 (c08) 'firmada bekletildi' de ütünün firmaya ulaştığını ima ediyor. Katı minimal çift korunarak yerel düzeltme mümkün değil; taşıyıcı olmayan bir varış noktasıyla (servis, depo, üretici) yeniden üretilmeli.
- **#1038** (PL.POSS.CASE): hard_01 (c09) 'velilerimize', okulun resmî dilinde ('Sayın velilerimiz') öğrencilerin velileri demek, yani gold ile aynı kişiler; ikinci doğru cevap oluyor. Tek sözcüklü alternatifler de ya eşanlamlı (velisine, velilere, velilerinize) ya dilbilgisi dışı (velilerinden/velilerinde teslim edildi), bu yüzden minimal negatif yeniden üretilmeli. Ayrıca hard_03 (c10) 'Karne ... öğrencinin kendisine değil velisine' genel/dağıtımsal okunup sorgudaki 'her öğrencinin velisine' ile örtüşüyor. hard_05 (c02) 'teslim edilecek' de ortak bağlam cümlesindeki 'teslim tutanakları ... arşive kaldırılmıştır' ile çelişiyor.

Bu iki satır `kuzey_v2.fixed.jsonl` içinde değiştirilmeden duruyor; aynı slot ve hedef fenomenle yeniden üretim gerekiyor.

## Düzeltilen kayıtlar (needs_fix)

### #904 · FUT.PST
hard_04 (c03) 'kardeşim ... itiraz edecekti, ama sonunda o da vazgeçti' cümlesindeki 'o da', konuşanın da vazgeçtiğini ima ediyor ve sorgudaki 'itiraz edecektim ama vazgeçtim' önermesini dolaylı olarak sızdırıyor. 'o da' çıkarıldı, böylece negatif yalnız kardeşi anlatıyor. Kritik kelime değişmedi.
- c03: «ama sonunda o da vazgeçti» → «ama sonunda vazgeçti»

### #910 · ABIL
hard_02 (c01) 'iptal etmek isteyen alıcılara ... geri gönderildi': iptal edebilen her müşteri iptal etmek isteyenlerin içinde olduğu için cümle sorguyu mantıksal olarak kapsıyor, yani ikinci doğru aday. 'gönderildi' → 'gönderilemedi' ile iade o gün yapılamamış oluyor ve sorguyla açıkça çelişiyor; kritik sözcük 'isteyen' aynen kalıyor.
- c01: «tutar talep günü içinde geri gönderildi» → «tutar talep günü içinde geri gönderilemedi»

### #913 · ALLO.LOC
hard_01 (c10)'da 'kan şekeri sonucunu poliklinikten aldığını' ölçümün poliklinikte yapıldığını güçlü biçimde ima ediyor. Düzeltmeyle cümle 'ölçümü için poliklinikten randevu aldığını' oluyor: ABL korunuyor, ölçüm henüz yapılmamış. Aynı ima hard_03 (c06)'da da var (poliklinikteki doktor sonucu telefonla bildiriyor). 'doktora telefonla bildirdiğini' ile sonucu Nermin Hanım kendisi bildiriyor, yani ölçüm başka yerde yapılmış.
- c10: «kan şekeri sonucunu mahalledeki poliklinikten aldığını» → «kan şekeri ölçümü için mahalledeki poliklinikten randevu aldığını»
- c06: «doktorun telefonla bildirdiğini» → «doktora telefonla bildirdiğini»

### #925 · REFL
hard_02 (c11) 'turnuvadan önceki son hafta ... hazırlanacak' gelecek zaman, oysa aynı belgedeki 'Turnuva ... düzenlendi' geçmiş zaman; belge kendi içinde çelişiyor. 'hazırlanacaktı' ile zaman tutarlı oluyor; cümle gerçekleşmemiş bir planı anlatıyor ve olumsuz aday olarak kalıyor.
- c11: «hazırlanacak» → «hazırlanacaktı» (kritik kelime → `hazırlanacaktı`)

### #930 · CAUS.PASS.NEG
hard_02 (c02) 'bekletilmeyecek kişi ... oldu' 'bekletilmemesine karar verilen kişi Hatice'ydi' diye okunuyor, 'bekletilecek' yapıldı. hard_03 (c05) 'sırada beklememiş' sorguyu fiilen gerektiriyor (beklemediyse bekletilmemiştir), 'beklemiş' yapıldı. hard_06 (c08) 'sıraya bile alınmamış' yaşlıya öncelik okumasında 'sıraya girmeden işlem gördü' anlamına gelebiliyor; 'alınmadan geri çevrilmiş' ile reddedilme anlamı netleşiyor.
- c02: «bekletilmeyecek» → «bekletilecek» (kritik kelime → `bekletilecek`)
- c05: «beklememiş» → «beklemiş» (kritik kelime → `beklemiş`)
- c08: «sıraya bile alınmamış» → «sıraya bile alınmadan geri çevrilmiş» (kritik kelime → `çevrilmiş`)

### #933 · REFL
hard_03 (c10) 'şüpheli, sevkiyat rafının arkasına gizletti' nesnesiz ve ettirilen kişisiz olduğu için kırık okunuyor; düzeltme 'kolileri' nesnesini ekleyip cümleyi doğallaştırıyor. hard_01 (c07) 'gizledi' de nesnesiz, ama strict çift olduğu için dokunulmadı. Türkçede nesne düşürmek dilbilgisel; doğallığını Kuzey onaylamalı.
- c10: «şüpheli, sevkiyat rafının arkasına gizletti» → «şüpheli, kolileri sevkiyat rafının arkasına gizletti»

### #945 · POSS.3PL
hard_03 (c10) 'iki avukatla paylaştığımız ortak odamıza' diyor. Bu oda da iki avukatın birlikte kullandığı oda olduğu için sorgunun önermesini karşılıyor. Düzeltme 'iki avukatın değil, bizim ortak odamıza' ile 1PL ve 3PL sahip arasındaki karşıtlığı açık hale getiriyor. Örtüşme kapısı korunuyor.
- c10: «iki avukatla paylaştığımız ortak odamıza» → «iki avukatın değil, bizim ortak odamıza»

### #948 · POSS.2PL
hard_03 (c02) 'itirazınızı ... yeniden görüşeceksiniz', failsiz edilgen 'yeniden görüşülecek' ile pratikte aynı bilgiyi veriyor ve doğal da değil. Fiil 'yeniden düzenleyeceksiniz' yapılıyor. hard_08 (c06)'da sahipsiz 'itiraz' muhalefetin kendi itirazı gibi okunabiliyor; 'vatandaş itirazı' ile itirazın başkasına ait olduğu netleşiyor. Not: hard_01 (c09) 'itirazın' gruba 2SG hitap ettiği için pragmatik olarak tuhaf ama minimal çift gereği bırakıldı.
- c02: «yeniden görüşeceksiniz» → «yeniden düzenleyeceksiniz» (kritik kelime → `düzenleyeceksiniz`)
- c06: «reddettiği itiraz gelecek» → «reddettiği vatandaş itirazı gelecek»

### #950 · POSS.PL.ABL
hard_07 (c04) 'Ayşe kredi kartından tamamen vazgeçti' cümlesi 'tamamen' ile birlikte genel okumada 'kredi kartı kullanmayı tümden bıraktı' anlamına geliyor, yani sorguyu da karşılıyor. 'en çok kullandığı kredi kartından' eklemesi tek bir kartı kastettiğini netleştiriyor; tekil iyelik+ayrılma (kartından) korunuyor.
- c04: «Ayşe kredi kartından tamamen vazgeçti» → «Ayşe en çok kullandığı kredi kartından tamamen vazgeçti»

### #951 · ALLO.DAT
hard_01 (c04) 'durakta unutulmuş ilaç poşetinin eczaneden alındığını' kayıp eşya bağlamında 'poşet eczaneden teslim alındı' diye okunabiliyor. Bu okuma poşetin önce eczaneye bırakıldığını gerektirdiği için c04 ikinci doğru cevaba yaklaşıyor. 'satın alındığını' yapınca yalnız 'eczaneden satın alınmış' okuması kalıyor; ABL kritik sözcüğü korunuyor.
- c04: «eczaneden alındığını» → «eczaneden satın alındığını»

### #954 · DAT
hard_02 (c07) 'ekibi İzmir ofisinde tuttu, başka bir yere taşımadı', sorgudaki 'İzmir bürosundan ayrılmadı, oraya yerleştirildi' ile fiilen aynı şeyi söylüyor; ikinci doğru aday. Düzeltmede ekip bir süre İzmir'de tutulup sonra başka yere taşınıyor, LOC 'ofisinde' korunuyor. Sorgu ile gold'daki 'ayrılmadı/çekmedi + oraya taşıdı' kurgusu biraz tuhaf ama birbiriyle tutarlı.
- c07: «tuttu, ekibi başka bir yere taşımadı» → «bir süre tuttu, sonra ekibi başka bir yere taşıdı»

### #957 · FUT.PST
hard_03 (c08) 'imzalayacakmış': sorgu ('Ayşe'den duyduğuma göre') da aday ('Ayşe'nin anlattığına bakılırsa') da duyum çerçevesinde, bu yüzden -AcAkmIş'ın 'imzalayacaktı (söylenene göre)' okuması sorguyu karşılıyor. 'imzalamıştı' (PLUPRF, gerçekleşmiş olay) -DI geçmiş katmanını koruyor ve gerçekleşmemiş niyet ↔ gerçekleşmiş olay karşıtlığını netleştiriyor.
- c08: «imzalayacakmış» → «imzalamıştı» (kritik kelime → `imzalamıştı`)

### #960 · PASS
hard_03 (c09) 'iki kez aranamadı' doğal değil; 'iki kez arandı ama ulaşılamadı' diye okunursa sorguyu (alıcıyı iki kez aradılar) karşılıyor. 'bir kez bile aranamadı' yapılınca hiç aranmadığı netleşiyor, kritik kelime 'aranamadı' (ABIL.NEG) korunuyor; lexical gate hâlâ geçiyor (gold kadar örtüşen hard 7→6, eşik 4).
- c09: «iki kez aranamadı» → «bir kez bile aranamadı»

### #962 · POSS.1PL
hard_08 (c04) 'rehberimizin tur otobüsü' rehberin bizimle bindiği otobüs, yani bizim otobüsümüz olarak okunabiliyor; 'arkamızdaki tur otobüsü' ile -mız eki başka sözcükte kalıyor ve otobüs açıkça başka oluyor. hard_03 (c05) 'onların' bağlamdaki kafileyi gösteriyor, yani gold ile aynı otobüs; 'başka bir kafilenin' 3. kişi iyeliği koruyup gönderimi ayırıyor. Not: c10 'tur otobüsüm' şoför ağzından aynı otobüs de olabilir, ama bu POSS.1PL↔1SG karşıtlığının doğasında var.
- c04: «rehberimizin» → «arkamızdaki» (kritik kelime → `arkamızdaki`)
- c05: «onların» → «başka bir kafilenin»

### #965 · POSS.2SG
hard_07 (c07) 'hikâyeniz' nezaket (siz) okumasıyla tek kişinin hikâyesi olabilir ve gold'la eşleşir; 'ortak hikâyeniz' ile ortak/çoğul sahiplik zorunlu hâle getirildi. hard_03 (c01) 'hikâyenden bir bölüm seçilmiş' kısmen 'hikâyen seçildi' sayılabilir; 'hikâyenden esinlenen bir şiir seçilmiş' ile ABL korunup net negatif yapıldı. Minimal çift (c04/c03) değişmedi.
- c07: «hikâyeniz seçilmiş» → «ortak hikâyeniz seçilmiş»
- c01: «hikâyenden bir bölüm seçilmiş» → «hikâyenden esinlenen bir şiir seçilmiş»

### #966 · RECP.CAUS
hard_03 (c06) 'mühendisler robotları çocuklara çarpıştırttı': sorgudaki 'onların yönlendirmesiyle' 'mühendislerin rehberliğiyle' diye okunursa c06 da sorguyu karşılıyor, çünkü çarpışma yine mühendislerin yönlendirmesiyle oluyor (morfoloji yargıcı da c06'yı belirsiz işaretlemiş). Sorguya 'bizzat' eklemek yönlendirmeyi mühendislerin kendisine bağlıyor; gold c01 etkilenmiyor. Minimal negatif c02 'mühendisler ... çarpıştı' anlamca tuhaf ama katı minimal çiftin kaçınılmaz sonucu.
- sorgu: «kendiliğinden değil, onların» → «kendiliğinden değil, bizzat onların»

### #971 · NEG.ABIL
hard_07 (c10)'da Elif, Deniz'in bilgisayarında oynamak istemiş ama ekran kartı yetmediği için oynayamamış. Sorgunun ana bilgisi (engel isteksizlik değil donanım) aynen karşılanıyor, tek fark bilgisayarın sahibi. Düzeltme oyuncu ile sahibi yer değiştiriyor: 'Deniz, Elif'in eski dizüstü bilgisayarında ... oynayamadı'.
- c10: «Elif, Deniz'in eski» → «Deniz, Elif'in eski»

### #976 · RECP
hard_04 (c09) 'ekibiyle ambalaj tedarikçisiyle' art arda iki -(y)lA kullanıyor; kulağa ağır geliyor ve belirsiz. Gold'daki yapıya uygun olarak 'ekibiyle birlikte' yapıldı. hard_07 (c05) işteş fiilde rol çevirmesi yazışmanın kendisini değiştirmiyor, fark yalnız kaydı kimin geçirdiğinde (Deniz Hanım değil taşıyıcı temsilcisi); yine de geçerli bir negatif.
- c09: «ekibiyle ambalaj tedarikçisiyle» → «ekibiyle birlikte ambalaj tedarikçisiyle»

### #977 · ANAPHOR.AGR
hard_05 (c04) 'yenileyecek… ayıracak' gelecek zamanı, ortak bağlamdaki 'Noterdeki işlem yarım saat kadar sürdü' ile çelişiyor. İlk yüklemi 'yeniledi' yapmak zaman tuzağını ('ayıracak') koruyor ve metni tutarlı hale getiriyor. c07'deki 'kendilerine' kiracılara gönderimli okunuyor; nezaket çoğulu okuması zayıf, sorun yok.
- c04: «sözleşmesini noterde yenileyecek,» → «sözleşmesini noterde yeniledi,»

### #981 · ALLO.DAT
hard_01 (c02) 'raporun TBMM'de düzenlenen bir toplantıda sunulması' milletvekillerine sunum, yani 'Meclis'e sundu' olarak okunabilir. Düzeltme toplantıyı 'basın toplantısı' yapıyor: rapor Meclis'e değil basına sunulmuş oluyor. Kritik sözcük 'TBMM'de' aynı kalıyor.
- c02: «bir toplantıda» → «bir basın toplantısında»

### #982 · ALLO.ACC
hard_02 (c04) 'otobanın gişelerini kapattığını': kar haberlerinde gişelerin kapatılması otoyolun trafiğe kapatılması demek, bu yüzden c04 sorguyu karşılıyor sayılabilir. 'dinlenme tesislerini' ile GEN'li 'otobanın' korunuyor ve kapatılan şey açıkça otoyol olmaktan çıkıyor. c08 'komşu ilin otoyolu' pragmatik olarak biraz tuhaf ama farklı bir otoyol, sorun değil.
- c04: «gişelerini» → «dinlenme tesislerini»

### #985 · CASE.ROLE.FRAME
positive (c05) 'Selin, geçen hafta Bora'nın birikimini ... aktardığını söyledi' iki türlü okunuyor: Bora aktarmış, ya da Selin Bora'nın birikimini aktarmış ('Bora'nın' = iyelik). İkinci okuma sorguyla çelişiyor. 'Bora'nın geçen hafta birikimini' sıralamasıyla Bora özne olarak sabitlendi; minimal çift bozulmasın diye aynı değişiklik hard_01 (c02)'ye, gold'a kelime sırası avantajı kalmasın diye c01/c06/c07/c10'a da uygulandı. c09 ('aktaracağını') bilerek değişmedi, çünkü 'geçen hafta' orada 'söyledi'ye bağlı.
- c05: «Selin, geçen hafta Bora'nın birikimini» → «Selin, Bora'nın geçen hafta birikimini»
- c02: «Selin, geçen hafta Bora'nın birikimini» → «Selin, Bora'nın geçen hafta birikimini»
- c06: «Selin, geçen hafta Bora'nın birikimini» → «Selin, Bora'nın geçen hafta birikimini»
- c07: «Selin, geçen hafta Bora'nın birikimini» → «Selin, Bora'nın geçen hafta birikimini»
- c10: «Selin, geçen hafta Bora'nın birikimini» → «Selin, Bora'nın geçen hafta birikimini»
- c01: «Selin, geçen hafta Bora'nın maaşını» → «Selin, Bora'nın geçen hafta maaşını»

### #986 · COP.NEG
hard_03 (c05) 'açık değildir': 2020 raporu bağlamında bugünden bakınca 'açık değildi' ile aynı olguyu veriyor, ikinci doğru cevap gibi okunabilir. 'artık' eklenince koleksiyonun önceden açık olduğu ima ediliyor ve sorguyla çelişiyor. Ayrıca hard_05 (c08) '2021'de dijitalleştirdiği' koleksiyon 2020 faaliyet raporunda geçiyor (kronoloji hatası); '2018'de' ile zaman tuzağı korunuyor.
- c05: «koleksiyonu araştırmacıların» → «koleksiyonu artık araştırmacıların»
- c08: «2021'de» → «2018'de»

### #1001 · POSS.PL.ABL
hard_08 (c04) 'komisyonlardaki raportörlük görevlerimden çekilmiştim', sorgudaki 'komisyonların her birindeki görevi bırakmıştım' ifadesini karşılıyor, çünkü sorgu görev türünü belirtmiyor. Önerilen 'üyeliklerimi ise sürdürmüştüm' eki sorunu çözmüyor, sorgunun 'üyesi olduğum' ifadesi de üyeliğin sürdüğüyle uyumlu. 'komisyonlar dışındaki görevlerimden' ile komisyon görevlerinin sürdüğü netleşiyor ve kapsam tuzağı korunuyor.
- c04: «komisyonlardaki raportörlük görevlerimden» → «komisyonlar dışındaki görevlerimden»

### #1006 · MWE.MORPH
hard_07 (c05) 'kefil olacaktı ama ev sahibi gelmedi' ile ortak bağlamdaki 'Noter memuru tarafların kimlik bilgilerini inceleyip belgeyi onayladı' çelişiyor: ev sahibi gelmediyse belge onaylanamaz. 'ev sahibi başka bir kefili tercih etti' Selim'in kefil olmadığını koruyor ve iki bağlam cümlesiyle de tutarlı. c06/c11 ile bu bağlam cümlesi arasındaki gerilim hafif, olduğu gibi kalabilir.
- c05: «ev sahibi gelmedi» → «ev sahibi başka bir kefili tercih etti»

### #1007 · PRSM
hard_08 (c10) sorgudaki olayın tamamını ('kulaklıklar dağıtıldıktan sonra başlattı') düz -dı ile ve kaynak belirtmeden veriyor; hemen ardından 'kayıt saatlerinden anlaşıldığı kadarıyla' geldiği için okuyucu metnin tamamını kayıta dayalı sayıp doğru cevap kabul edebilir. Başa 'Salondakilerin bizzat gördüğü üzere' eklemek ana olayın gözleme dayandığını açıkça gösteriyor. Sınırda bir vaka, Kuzey onayı gerekir.
- c10: «Deniz Aksoy panel oturumunu çeviri kulaklıkları dağıtıldıktan sonra başlattı;» → «Salondakilerin bizzat gördüğü üzere Deniz Aksoy panel oturumunu çeviri kulaklıkları dağıtıldıktan sonra başlattı;»

### #1008 · TENSE.PERS.NEG
hard_07 (c02) 'para göndermeyecekti' tek başına yalnızca niyet bildiriyor; sonucu açık kaldığı için 'göndermedi' gibi okunup sorguya uyabiliyor. 'ama son anda havale etti' eklenince paranın gönderildiği netleşiyor; kritik sözcük değişmiyor. 'gönderdi' yerine 'havale etti' seçildi, çünkü reviewer'ın 'gönderdi' ifadesi BM25'te gold'u en üste çıkarıyordu.
- c02: «para göndermeyecekti.» → «para göndermeyecekti ama son anda havale etti.»

### #1011 · PST.PROG
hard_02 (c11) 'henüz inceleyecekti' doğal değil. 'tam inceleyecekti' (tam incelemek üzereydi) yapıldı; 'henüz başlamamıştı ↔ hâlâ sürüyordu' karşıtlığı korunuyor. c02 (şimdiki zaman) ve c08 (geçmişte alışkanlık) zaman/görünüş farkına dayanan ince ama geçerli negatifler.
- c11: «henüz inceleyecekti» → «tam inceleyecekti»

### #1016 · TENSE.PERS.NEG
Yargıcın hard_03 (c03) kararı yanlış: 'binmeseydim ... dönecektim' tura binildiğini ima ediyor, iyi bir olumsuz. hard_02 (c06) 'binmeyeceğim ... döneceğim' gelecek zaman, bağlamdaki 'O hafta deniz dalgalıydı' ile çelişiyor; aile 925'teki düzeltmeyle tutarlı olarak 'binmeyecektim ... dönecektim' yapıldı, gerçekleşmemiş plan olarak olumsuz kalıyor.
- c06: «binmeyeceğim, İstanbul'a da öyle döneceğim» → «binmeyecektim, İstanbul'a da öyle dönecektim» (kritik kelime → `binmeyecektim`)

### #1021 · POSS.PL.ABL
hard_02 (c08) 'tartırmıştı' yanlış; 'tartmak' fiilinin ettirgeni 'tarttırmak', düzeltme 'tarttırmıştı'. Ayrıca hard_03 (c11) 'grup valizlerinden ayrı kalmıştı', aynı cümledeki 'eşyalarına ancak otele vardığında kavuşan' ile birleşince yolcunun kendi valizlerinin de grup valizleri arasında olduğunu ima ediyor, yani ikinci doğru sayılabilir. Bunu yerel bir düzeltmeyle temizleyemedim (ör. 'grubun ortak malzeme valizlerinden'), Kuzey karar vermeli. c01/c10 sorgudan yalnız tekil/çoğul farkıyla ayrılıyor; bu tasarım gereği.
- c08: «tartırmıştı» → «tarttırmıştı»

### #1025 · REFL
hard_03 (c03) 'kendimi bir arkadaşıma süslettim' sorgudaki 'süslendim' ile uyumlu: 'kuaförde süslendim' gibi, süslenmek başkasının elinden de olabilir. 'dolabımı' ile ettirgen korunuyor ve süslenen şey konuşan olmaktan çıkıyor. c01 'süsledim' nesnesiz ve biraz eksik duruyor ama strict çiftin doğası gereği kabul edilebilir.
- c03: «kendimi» → «dolabımı»

### #1026 · CAUS.PASS.NEG
hard_02 (c01) 'tarttırılmadan ... ek desi ücreti yansıttı' gold ile aynı olguları veriyor (judge da aynı anlama geldiğini yazmış). Düzeltme 'tarttırılmasına rağmen' oluyor: koliler tartılmış ama ücret yine yansımış. Reviewer'ın 'kargo aracına yüklenmedi' önerisi örtüşme kapısını bozuyordu (gold kadar örtüşen hard sayısı 4'ten 3'e iniyor, alt sınır 4). hard_07 (c11)'de fail kurum olduğu için ettirgen ekinin yokluğu anlamı değiştirmiyor; 'teslimden sonra şubede tartılmadığından' ile neden farklılaşıyor.
- c01: «tarttırılmadan kargo» → «tarttırılmasına rağmen kargo» (kritik kelime → `tarttırılmasına`)
- c11: «teslimden önce depo yönetimince tartılmadığından» → «teslimden sonra şubede tartılmadığından»

### #1029 · NMLZ.CASE.CNTR
hard_08 (c09) 'yalnızca asgari tutarı ödediği için değil, gelir belgesini yenilemediği için' Türkçede en doğal okumayla 'yalnız bu yüzden değil, ayrıca şu yüzden' anlamına geliyor; bu okumada sorgudaki neden de geçerli kalıyor. 'yalnızca' yerine 'iki ay üst üste' konunca anlam açıkça 'bu yüzden değil, şu yüzden' oluyor. Not: gold c10 (-mAsI+ydı) NMLZ.CASE.CNTR'yi gevşek gerçekliyor ama tanım belirsiz olduğu için hata sayılmadı.
- c09: «yalnızca asgari tutarı ödediği için değil» → «iki ay üst üste asgari tutarı ödediği için değil»

### #1033 · PLUPRF
hard_03 (c01) 'doldurmuş olmalı' çıkarım bildiriyor ama 'büyük ihtimalle doldurmuştu' diye okunup sorguyu karşılıyor sayılabilir (bir judge da öyle saydı). 'ama bu kesin değil' eklenerek belirsizlik açık hâle getirildi. Kritik kelime ve minimal çift (c02/c10) değişmiyor.
- c01: «doldurmuş olmalı;» → «doldurmuş olmalı, ama bu kesin değil;»

### #1034 · POSS.2SG
Sorgudaki 'Ateşinin' hem ateş-in-in (2. tekil) hem ateş-i-nin (3. tekil) okunabiliyor ve bağlamsız sorguda 3. tekil okuma daha olası. Bu okumada minimal negatif hard_01 (c03) 'ateşi düştükten sonra' doğru cevap oluyor (semantik yargıç da c03 ve c07'yi işaretlemiş). Sorguya 'Senin' eklemek 2. tekil okumayı zorunlu kılıyor; gold ve negatiflere dokunulmuyor.
- sorgu: «Ateşinin» → «Senin ateşinin»

### #1035 · ABL
hard_02 (c10) 'sezonun ilk yolculuğunda Kars'ta iki saat bekletildi': Kars hattın uç noktası olduğu için 'Kars'tan iki saat geç kalktı' diye okunabiliyor, yani ikinci doğru aday. 'yolcular trenden indirilmeden' eki bekletmenin varışta olduğunu gösteriyor, LOC 'Kars'ta' korunuyor. Kalkış öncesi bekleme okuması tamamen kapanmıyor; Kuzey isterse 'perona girmeden önce' gibi daha kesin bir ifade seçebilir.
- c10: «Kars'ta iki saat bekletildi» → «Kars'ta yolcular trenden indirilmeden iki saat bekletildi»

### #1042 · ACC
hard_06 (c08) 'sel bölgesi için satın alınan jeneratörlerle ilgili tartışmaların günlerdir sürdüğü' cümlesi, tartışılan jeneratörlerin sel bölgesi için alındığını önvarsayıyor ve sorguyu kısmen karşılıyor; 'satın alınması planlanan' bu önvarsayımı kaldırıyor. hard_01 (c09) çıplak 'jeneratör' ile kurulan belirli/belirsiz nesne karşıtlığı ince ama doğru; Kuzey teyit etsin.
- c08: «için satın alınan jeneratörlerle» → «için satın alınması planlanan jeneratörlerle»

### #1044 · DERIV.IG_CHAIN
hard_03 (c08) 'esnaf vadesi geçen kredilerini kendisi yapılandırabilir hâle geldi' hem doğal değil hem de sorguyu içeriyor: esnaf kredisini yapılandırabiliyorsa yapılandırma mümkün olmuş demektir. Düzeltme özneyi 'esnaf değil, büyük şirketler' yapıyor, etken 'yapılandırabilir' korunuyor. Katı minimal çift c05/c06 (-Abil-Ir ↔ -mIş) doğru; c06 ve c03 fiilen yapılandırmayı bildiriyor (olanak ↔ gerçekleşme), bu tasarlanmış karşıtlık kabul edilebilir.
- c08: «esnaf vadesi geçen kredilerini kendisi yapılandırabilir» → «esnaf değil, büyük şirketler vadesi geçen kredilerini yapılandırabilir»

### #1048 · FUT.PST
hard_05 (c11) 'pansiyonun ayarladığı şoför karşılamayacaktı, o yüzden hiç gelmedi' mantıkça tuhaf: şoför ayarlandıysa neden karşılamayacaktı? 'transferi önceden iptal ettiğimiz için' eklenince cümle tutarlı hale geliyor. Sorgudaki 'geçerli plan gerçekleşmedi' anlamından farkı da korunuyor.
- c11: «karşılamayacaktı, o yüzden hiç gelmedi.» → «karşılamayacaktı; transferi önceden iptal ettiğimiz için hiç gelmedi.»
