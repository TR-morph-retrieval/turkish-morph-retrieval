"""Export Arda's 33 proposed V2 fixes without overwriting the review source."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT / "human_review_v2_4_kisi/arda"

# Candidate tuples: slot, replacement critical sentence, replacement critical word.
C = {
    601: [("hard_01", "Ece kendisine ait olmayan bir afişle kendi videosunu buluta aktardı.", "videosunu")],
    606: [("hard_01", "Küratör, festivalin dijital sergisi açılırsa müzenin artırılmış gerçeklik gözlüğünü girişte ziyaretçilerin denemesine sunacak.", "müzenin")],
    608: [("positive_01", "Arabulucuyla belediyede görüşmem bittikten sonra onun telefon numarasını rehberime kaydetmiş olduğumu hatırlıyorum.", "numarasını")],
    620: [("hard_07", "Kayıt görevlisi, Derya’nın salı sabahı dahiliye randevusu olduğunu ama randevuya gitmemiş olduğunu aktardı.", "gitmemiş")],
    633: [("positive_01", "Derya doğru söylüyorsa biz terminale ulaştığımızda otobüs biletlerini çoktan satın almıştı; yani alım bizim varışımızdan önce tamamlanmıştı.", "almıştı")],
    635: [("hard_01", "Hekim, vizit sona ermeden hastane sistemine başka bir reçete kaydetti; daha önce belirlenen reçeteyi kaydetmedi.", "reçete")],
    638: [("positive_01", "Hatırladığım kadarıyla ürünlerimizden üçünü sezon indiriminin dışında bırakan bendim.", "ürünlerimizden")],
    640: [("positive_01", "Hemşire bildirince servis sorumlusu, hastanın gece hastaneden çıkmasına izin verilmediğini sabah vizitinden önce öğrenmiş.", "verilmediğini")],
    641: [("hard_07", "Editör büroya geldiğinde sel fotoğraflarını haber masasına iletmemişim; onları editör geldikten sonra yolladığımı hatırlıyorum.", "iletmemişim")],
    646: [("positive_01", "Ece müdüre, haftalık raporu hazırlamamışsa öğleden sonraki ekip toplantısının planlanan saatte başlayamayacağını bildirdi.", "hazırlamamışsa")],
    648: [("hard_07", "Hemşire, “Ece kan alınırken değil, işlem bittikten sonra bayılmış,” dedi.", "bayılmış")],
    659: [("positive_01", "Ana borunun patladığı o gün, belediye binasının önündeki canlı bağlantıya hazırlanıyordum.", "hazırlanıyordum")],
    663: [("hard_01", "Görevli itiraz evrakını değerlendirirken adliyenin dosya koridorundan çıkıp avluda yürüdüğümü anımsıyorum.", "koridorundan")],
    674: [("positive_01", "Banka mesajını okuyan Derya, yıllık kart ücretinin kendi hesabından kesilmemiş olduğunu anlamış.", "kesilmemiş")],
    678: [("hard_07", "Dün Aslı’yı şirket törenine kurul değil, şirketin genel müdürü çağırdı.", "çağırdı")],
    679: [
        ("hard_01", "Otobüs hareket etmeden önce Mert, telefonundaki uygulamadan başka bir yolcunun rezervasyonunu onayladı.", "rezervasyonunu"),
        ("hard_03", "Araç yola çıkmadan evvel Mert, cep telefonundaki uygulamadan arkadaşlarının otobüs rezervasyonlarını onayladı; kendi rezervasyonuna dokunmadı.", "rezervasyonlarını"),
    ],
    684: [("positive_01", "Kurul kararına, ruhsat sahibinin savunmayı duruşma başlamadan önce sunmasının planlandığı yazıldı.", "sunmasının")],
    686: [
        ("positive_01", "Sabah saatlerinde cihaz arızası yüzünden hastaların kan tahlilleri laboratuvarda gecikti.", "laboratuvarda"),
        ("hard_07", "Sabah kan tahlilleri, laboratuvarda değil acil serviste arızalanan cihaz yüzünden orada gecikti; laboratuvar da durumu yönetime bildirdi.", "da"),
    ],
    696: [("positive_01", "Nöbetçi hekim alerji bulgusunu uzmanla paylaştı ve hastanın gözlem odasına götürülmesini sağladı.", "odasına")],
    700: [("positive_01", "Akşam işten çıkan mahalle sakini, parkta bulduğu anahtarlığı doğruca belediyeye teslim etti.", "belediyeye")],
    702: [("hard_01", "Ameliyattan sonra Mert’in tek bir uzun yürüyüşü tamamlamasına rağmen uzun yürüyüşlere düzenli olarak dayanamaması fizyoterapisti şaşırttı; bu tepki yalnız fizyoterapiste aitti.", "dayanamaması")],
    709: [
        ("hard_01", "Geçen cuma heyet, Derya’nın hazırladığı bir itiraz dilekçesi kabul etti, ancak söz konusu dosyaya ait dilekçeyi reddetti.", "dilekçe"),
        ("hard_03", "Geçen haftanın son iş gününde heyet, Derya’nın başka dosyalar için hazırladığı itiraz dilekçelerini kabul etti.", "dilekçelerini"),
    ],
    717: [
        ("positive_01", "Ürün partisini ana depoda sayan ekip, sipariş kolilerini de aynı yerde etiketledi.", "depoda"),
        ("hard_02", "Ana stok merkezinin görevlileri ürün partisini yan depoda saydı ve sipariş kolilerini de yan depoda etiketledi.", "merkezinin"),
    ],
    719: [("hard_01", "Bu masa örtüsünün temizlenebilirliğini değerlendirmeden lekeyi sildik ve örtüyü yeniden serdik.", "değerlendirmeden")],
    726: [
        ("hard_01", "Ece’nin başını sağlık ocağından dışarı yayılan keskin koku, o binanın dışında beklerken döndürdü; baş dönmesi içeride başlamadı.", "ocağından"),
        ("hard_02", "Ece’nin başını, sağlık ocağına dışarıdan ulaşan keskin koku binanın dışında beklerken döndürdü.", "ocağına"),
    ],
    727: [("hard_01", "Müdür, danışmanın yalnız ders programını yenilediğini ve sınav takvimine dokunmadığını bildirdi.", "programını")],
    733: [("hard_07", "Satış sorumlusu, ek kargo ücretini ön siparişe açılan ürüne değil, stoktaki ürüne mi tanımladı?", "mi")],
    734: [("positive_01", "Denetim kaydı, teminat komisyonunun cari dönem faaliyet giderlerinden değil, dördüncü çeyrek gelirinden mahsup edileceğini belirtiyor.", "edileceğini")],
    738: [("hard_07", "Yanlış beden gönderildiği için pazar yeri desteği satıcıya alıcıyı arattı, ancak alıcı telefonu açmadı.", "arattı")],
}

Q = {
    602: ("Kan sonucu çıktığında Murat hemşireden pansumanı yenilemesini istedi; hemşire de pansumanı yeniledi.", "hemşire de pansumanı yeniledi"),
    617: ("Dün satıcının kısmi iade talebini işlem kaydında ben onaylamadım.", "onaylamadım"),
    624: ("Küratör her konuştuğunda dijital serginin sistemi açıklamaları ekrana otomatik olarak aktarıyor.", None),
    702: ("Mert’in ameliyattan sonra uzun yürüyüşlere düzenli olarak dayanabilmesi fizyoterapisti şaşırttı. Bu tepki yalnız fizyoterapiste aitti.", "dayanabilmesi"),
    726: ("Sağlık merkezinin içinde bekleyen Ece’nin başını içeride yayılan keskin koku döndürdü. Baş dönmesine başka bir durum değil, merkezdeki koku yol açtı.", "merkezdeki"),
    736: ("Cihaz soğukta doğru ölçüm yapamayacağı için il sağlık müdürlüğü yarın köylerdeki tansiyon taramalarını erteleyecek.", None),
}


def main():
    packet = json.loads((PACKET / "arda_v2.json").read_text(encoding="utf-8"))
    original = {r["source_position"]: json.dumps(r["family"], sort_keys=True)
                for r in packet["records"]}
    assert len(original) == 150
    for row in packet["records"]:
        pos, fam = row["source_position"], row["family"]
        if pos in Q:
            fam["query"], word = Q[pos]
            if word or fam["critical_word_query"] not in fam["query"]:
                assert word, (pos, fam["critical_word_query"])
                fam["critical_word_query"] = word
        for slot, sentence, word in C.get(pos, []):
            candidate = next(c for c in fam["candidates"] if c["candidate_slot"] == slot)
            old = candidate["critical_sentence"]
            assert candidate["text"].count(old) == 1 and word in sentence, pos
            candidate["text"] = candidate["text"].replace(old, sentence, 1)
            candidate["critical_sentence"] = sentence
            candidate["critical_word"] = word
            if slot == "positive_01":
                fam["critical_word_positive"] = word
            if fam["edit_script"]["applies"] and slot in {"positive_01", "hard_01"}:
                fam["edit_script"]["applies"] = False
                fam["strict_minimal_pair"] = False
                fam["family_mode"] = "controlled_diverse"
    changed = {r["source_position"] for r in packet["records"]
               if json.dumps(r["family"], sort_keys=True) != original[r["source_position"]]}
    assert changed == C.keys() | Q.keys() and len(changed) == 33, changed
    packet["draft_review"] = {"edited_positions": sorted(changed), "status": "pending_arda_reread",
                              "original_qc_not_rejudged": True}
    stem = PACKET / "arda_v2_duzeltme_taslagi"
    stem.with_suffix(".json").write_text(json.dumps(packet, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    stem.with_suffix(".jsonl").write_text("".join(json.dumps(r["family"], ensure_ascii=False)+"\n" for r in packet["records"]), encoding="utf-8")


if __name__ == "__main__":
    main()
