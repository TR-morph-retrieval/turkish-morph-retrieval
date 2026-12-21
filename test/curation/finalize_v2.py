"""Merge the 600 reviewed V2 extension families; never read or rewrite V1."""
import json
import os
import re
from pathlib import Path
from test.config import load_config
from test.planner import build_plan
from test.validators import validate_family

ROOT = Path(__file__).resolve().parents[2]
PACKETS = ROOT / "human_review_v2_4_kisi"
REVIEW = ROOT / "human_review_v2"

PATCHES = {
    635: {"hard_01": ("Hekim, vizit bitmeden sisteme başka bir reçete kaydetti.", "reçete")},
    638: {"query": ("Yanlış anımsamıyorsam kampanya dışında bıraktığım üç parça kendi ürün grubumuzdandı.", "ürün grubumuzdandı")},
    659: {"query": ("Ana borunun patladığı gün bina önündeki canlı yayın için hazırlık halindeydim. Hatırladığım kadarıyla o sırada bu iş hâlâ sürüyordu.", "hazırlık halindeydim")},
    674: {"query": ("Derya mesajı okuyunca bankanın senelik kart aidatını tahsil etmediği sonucuna varmış.", "tahsil etmediği")},
    717: {"hard_02": ("Ana stok merkezinin görevlileri ürünleri yan depoda sayıp kolileri etiketledi.", "merkezinin")},
    617: {"query": ("Satıcının dün kayda geçen kısmi iade isteğini ben kabul etmedim.", "kabul etmedim")},
    709: {"hard_01": ("Geçen cuma heyet, Derya’nın bu dosyadaki değil başka bir itiraz dilekçesini kabul etti.", "dilekçesini")},
    968: {
        "query": ("İadesi onaylanan kusurlu buharlı ütü, anlaşmalı lojistik şirketin iade deposuna gönderildi.", "deposuna"),
        "positive_01": ("İade başvurusu kabul edilince arızalı buharlı ütü, anlaşmalı firmanın iade deposuna yollandı.", "deposuna"),
        "hard_01": ("İade başvurusu kabul edilince arızalı buharlı ütü, firmanın iade deposundan müşterinin evine yollandı.", "deposundan"),
    },
    1038: {
        "hard_01": ("Karneler, kurul kararı gereğince öğrencilerin kendilerine değil öğretmenlerine elden teslim edildi.", "öğretmenlerine"),
        "hard_03": ("Kurul kararına rağmen, yalnız bir öğrencinin karnesi velisine elden verildi; kalan karneler teslim edilmedi.", "velisine"),
        "hard_05": ("Karneler velilere elden teslim edilmedi; kurul bunların daha sonra postalanmasına karar verdi.", "edilmedi"),
    },
    1175: {
        "query": ("Annem babamın kart borcunu Mert ile Can arasında bölüştürdü ve son taksiti bu ay kendisi ödedi.", "bölüştürdü"),
        "hard_01": ("Annem babamın kart borcunu Mert ile Can arasında bölüştürmedi; borcun tamamını kendisi üstlenip son taksiti bu ay ödedi.", "bölüştürmedi"),
    },
}
PAIR_REPAIRS = {
    828: ("Muhabir, girişteki araçlara bakıp denetim ekibi tüneldedir, dedi.",
          "Muhabir, girişteki araçlara bakıp denetim ekibi tüneldeydi, dedi.", "tüneldedir", "tüneldeydi"),
    968: ("İade başvurusunun kabulünün ardından arızalı buharlı ütü, sözleşmeli lojistik firmanın iade deposuna yollandı.",
          "İade başvurusunun kabulünün ardından arızalı buharlı ütü, sözleşmeli lojistik firmanın iade deposundan yollandı.", "deposuna", "deposundan"),
    1175: ("Babamın kart borcunu Mert ile Can arasında paylaştıran annem, son ödemeyi bu ay yaptı.",
           "Babamın kart borcunu Mert ile Can arasında paylaştırmayan annem, son ödemeyi bu ay yaptı.", "paylaştıran", "paylaştırmayan"),
    726: ("Ece'nin başını sağlık ocağında algıladığı keskin koku döndürdü; baş dönmesine başka bir durum değil, bu koku yol açtı.",
          "Ece'nin başını sağlık ocağının dışında algıladığı keskin koku döndürdü; baş dönmesine başka bir durum değil, bu koku yol açtı.", "ocağında", "ocağının dışında"),
    640: ("Hemşire bildirince servis sorumlusu, hastanın gece taburcu edilmediğini sabah vizitinden önce öğrenmiş.",
          "Hemşire bildirince servis sorumlusu, hastanın gece taburcu edildiğini sabah vizitinden önce öğrenmiş.", "edilmediğini", "edildiğini"),
    663: ("Görevli itiraz evrakını değerlendirirken adliyenin dosya koridorunda yürümeye başladığımı anımsıyorum.",
          "Görevli itiraz evrakını değerlendirirken adliyenin dosya koridoruna yürümeye başladığımı anımsıyorum.", "koridorunda", "koridoruna"),
    702: ("Ameliyattan sonra Mert'in uzun yürüyüşlere dayanıklılığı fizyoterapisti şaşırttı; bu tepki yalnız fizyoterapiste aitti.",
          "Ameliyattan sonra Mert'in uzun yürüyüşlere dayanıksızlığı fizyoterapisti şaşırttı; bu tepki yalnız fizyoterapiste aitti.", "dayanıklılığı", "dayanıksızlığı"),
    719: ("Bu masa örtüsünün kolay temizlenebilirliğini fark ettikten sonra lekeyi sildik ve örtüyü yeniden serdik.",
          "Bu masa örtüsünün kolay temizlenemezliğini fark ettikten sonra lekeyi sildik ve örtüyü yeniden serdik.", "temizlenebilirliğini", "temizlenemezliğini"),
    734: ("Teminat komisyonunun faaliyet giderlerine yazılmayıp dördüncü çeyrek gelirinden mahsup edileceği kayda geçti.",
          "Teminat komisyonunun faaliyet giderlerine yazılmayıp dördüncü çeyrek gelirinden mahsup edildiği kayda geçti.", "edileceği", "edildiği"),
    608: ("Belediyede arabulucuyla görüştükten sonra numarasını telefon rehberime eklediğimi anımsıyorum.",
          "Belediyede arabulucuyla görüştükten sonra numaramı telefon rehberime eklediğimi anımsıyorum.", "numarasını", "numaramı"),
    646: ("Ece müdüre, haftalık raporu hazırlamamışsa öğleden sonraki ekip toplantısının planlanan saatte başlayamayacağını bildirdi.",
          "Ece müdüre, haftalık raporu hazırlamışsa öğleden sonraki ekip toplantısının planlanan saatte başlayamayacağını bildirdi.", "hazırlamamışsa", "hazırlamışsa"),
    684: ("Kurul kararında, ruhsat sahibinin savunmayı duruşma başlamadan önce sunması kayda geçirildi.",
          "Kurul kararında, ruhsat sahibinin savunmayı duruşma başlamadan önce sunduğu kayda geçirildi.", "sunması", "sunduğu"),
}
PATCHES[640] = {"query": ("Gece boyunca hastanın taburcu edilmediği, nöbetçi hemşirenin anlatımıyla servis sorumlusuna sonradan ulaşmış. Bu bilgi sabah vizitinden önce verilmiş.", "taburcu edilmediği")}
PATCHES[734] = {"query": ("Gelecek mahsup için denetim belgesinde teminat komisyonunun hangi kalemden düşüleceği açıklanmış: dördüncü çeyrek geliri, cari dönem faaliyet gideri değil. Kayıt yalnız bu iki dönemi karşılaştırıyor.", "düşüleceği")}
PATCHES.update({
    726: {"query": ("Sağlık ocağındaki keskin kokudan Ece'nin başı döndü. Baş dönmesinin nedeni başka bir durum değil, kokuydu.", "ocağındaki")},
    734: {"query": ("Denetim kaydı, teminat komisyonunun cari dönem faaliyet giderlerinden değil, dördüncü çeyrek gelirinden düşüleceğini belirtiyor. Karşılaştırma yalnız bu iki muhasebe dönemiyle sınırlı tutuluyor.", "düşüleceğini")},
    794: {"query": ("Derya, ekrandaki bildirimi görünce döviz talimatına bankanın izin vermediği sonucuna varmış; bunu ben de kendisinden duydum.", "izin vermediği"),
          "positive_01": ("Derya, döviz talimatının onaylanmadığını uyarıdan çıkarmış; bunu bana anlatmış.", "onaylanmadığını"),
          "hard_01": ("Derya, döviz talimatının onaylandığını uyarıdan çıkarmış; bunu bana anlatmış.", "onaylandığını")},
    841: {"query": ("Meclis, kurulun başkanlığına onay verdiğini toplantı tutanağına yazdı.", "başkanlığına")},
    864: {"query": ("İncelemeyi yürüten denetçi, platformca geri istenen şarj cihazlarının mağaza tarafından alıcılara satılmadığını haberden öğrenmiş.", "satılmadığını")},
    968: {"query": ("Onaydan sonra sorunlu buharlı ütü, anlaşmalı taşıyıcının iadeleri kabul ettiği depoya sevk edildi.", "depoya")},
    1175: {"query": ("Annem babamın kart borcunu Mert ile Can'a ayrı paylar düşecek biçimde bölüştürdü; son ödemeyi de bu ay kendisi yaptı.", "bölüştürdü"),
           "hard_02": ("Babamın kart borcunu Mert ile Can arasında annem değil babam paylaştırdı, son ödemeyi de bu ay babam yaptı.", "paylaştırdı"),
           "hard_03": ("Babamın kart borcunu bu ay Mert ile Can arasında annem paylaştırdı, ancak son ödemeyi Mert yaptı.", "paylaştırdı"),
           "hard_05": ("Babamın kart borcunu bu ay Can ile annem aralarında bölüştü; Mert pay almadı ve son ödemeyi Can yaptı.", "bölüştü"),
           "hard_06": ("Babamın kart borcunu Mert ile Can arasında annem paylaştırdı ama son ödemeyi bu ay yapamadı.", "paylaştırdı")},
    659: {"query": ("Borunun patladığı gün belediyenin önünden yayına bağlanmak üzereydim. Hatırladığım kadarıyla hazırlık o sırada henüz bitmemişti.", "bağlanmak üzereydim")},
    663: {"query": ("İtiraz evrakına bakılırken adliyedeki dosya koridorunda ilk adımlarımı attığımı hatırlıyorum. Yalnız o sırada nerede olduğumu anlatıyorum.", "koridorunda")},
    686: {"query": ("Sabah vardiyasında analiz cihazı bozulunca hastaların tetkik sonuçları laboratuvarın içinde gecikmişti. Sorun öğleden sonra yaşanmadı.", "laboratuvarın içinde")},
    696: {"query": ("Alerji bulgusunu ilgili uzmana ileten nöbetçi doktor, hastayı izlem için ayrılmış odaya aldırdı.", "odaya")},
    764: {"query": ("Kontrolde hekim, Ece’nin geciken zatürre aşısı vaktinde yapılsaydı ağır enfeksiyon nedeniyle geçen hafta yatışının önlenebileceğini anlattı. Hastaneye yatışta gecikmenin belirleyici olduğunu söyledi.", "yapılsaydı")},
    835: {"hard_05": ("İndirimli seramik kupaların alışveriş sepetine hiç eklenmediğini fark ettim.", "sepetine")},
    876: {"query": ("Belediye pazar yeri tahsis bedelini denetim olduğunda yükseltiyor, yokluğunda önceki tarifeye bağlı kalıyor.", "olduğunda")},
})
for position, (gold, hard, gold_word, hard_word) in PAIR_REPAIRS.items():
    PATCHES.setdefault(position, {}).update(positive_01=(gold, gold_word), hard_01=(hard, hard_word))

POST_JUDGE = {
    641: {"hard_02": ("Editör büroya geldikten sonra sel fotoğraflarını haber masasına ilettim; o anı hâlâ net hatırlıyorum.", "ilettim")},
    727: {"hard_07": ("Müdür, danışmanın sınav takvimi ve ders programındaki başlıkları yalnızca incelediğini, iki belgeyi de yenilemediğini bildirdi.", "programındaki")},
    734: {
        "hard_02": ("Teminat komisyonu dördüncü çeyrek gelirinden değil, cari dönem faaliyet giderlerinden mahsup ediliyor.", "ediliyor"),
        "hard_03": ("Teminat komisyonu dördüncü çeyrek gelirinden değil, cari dönem faaliyet giderlerinden mahsup edilmeli.", "edilmeli"),
    },
    1038: {"hard_02": ("Kurul kararı uyarınca karneler öğrencilerin kendilerine değil, velilerinin görevlendirdiği temsilcilere elden teslim edildi.", "velilerinin"),
           "hard_04": ("Kurul kararı uyarınca öğrencilerin kendilerine değil velilerine elden devamsızlık yazıları teslim edildi, karneler okulda kaldı.", "velilerine")},
    1149: {"hard_08": ("Mağazanın yardım sayfasında böyle anlatılıyor ama doğru değil: satıcı siparişi paketlememişse de takip numarası oluşuyor.", "paketlememişse"),
           "hard_07": ("Mağazanın yardım sayfasında, satıcı siparişi paketlememişse takip numarası oluşmuyor diye bir kural bulunmadığı anlatılıyor.", "bulunmadığı")},
}
POST_JUDGE[1149]["hard_02"] = ("Mağazanın yardım sayfasında anlatıldığına göre, satıcı siparişi bugün değil yarın paketleyecekse takip numarası yine de oluşuyor.", "paketleyecekse")
POST_JUDGE[1149]["hard_03"] = ("Mağazanın yardım sayfasına göre, satıcı siparişi depodaki ekibe paketletmemişse bile takip numarası otomatik oluşuyor.", "paketletmemişse")


def load_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def align(word, sentence):
    if word in sentence:
        return word
    match = re.search(re.escape(word), sentence, re.IGNORECASE)
    if not match:
        raise ValueError((word, sentence))
    return match.group()


def main():
    cfg = load_config(ROOT / "test/config_v2_extension_opus55.json")
    plan = build_plan(cfg)
    slots = {s["slot_id"]: s for s in plan}
    originals = {row["slot_id"]: row
                 for shard in (ROOT / "test/data/v2_extension_shards").glob("*.jsonl")
                 for row in load_lines(shard)}
    items = []
    counts = {}
    validation = {}
    for name in ("arda", "emir", "kuzey", "burak"):
        first = {"arda": 601, "emir": 751, "kuzey": 901, "burak": 1051}[name]
        generator = "generator_a" if first < 901 else "generator_b"
        offset = (first - 601) % 300
        ordered = [s for s in plan if s["generator_id"] == generator][offset:offset+150]
        assignment = [(first+i, originals[s["slot_id"]]) for i, s in enumerate(ordered)]
        source = (REVIEW / name / "arda_v2.prevalidation.jsonl" if name == "arda"
                  else REVIEW / name / f"{name}_v2.fixed.jsonl")
        rows = load_lines(source)
        by_slot = {r["slot_id"]: r for r in rows}
        assert len(rows) == len(by_slot) == len(assignment) == 150
        counts[name] = 0
        for pos, original in assignment:
            row = by_slot[original["slot_id"]]
            before = json.dumps(row, sort_keys=True)
            assert all(row[k] == original[k] for k in ("family_id", "target_feature", "generator_id", "target_split"))
            changes = PATCHES.get(pos, {})
            if pos in PAIR_REPAIRS:
                for key in ("family_mode", "strict_minimal_pair"):
                    row[key] = original[key]
                row["edit_script"] = dict(original["edit_script"],
                    positive_form=PAIR_REPAIRS[pos][2], minimal_negative_form=PAIR_REPAIRS[pos][3])
                row["hard_profile"] = original["hard_profile"]
            if "query" in changes:
                row["query"], row["critical_word_query"] = changes["query"]
            row["critical_word_query"] = align(row["critical_word_query"], row["query"])
            candidates = row["candidates"]
            expected = {"positive_01", *(f"hard_{i:02}" for i in range(1, 9)), "easy_01", "easy_02"}
            assert len(candidates) == 11 and {c["candidate_slot"] for c in candidates} == expected
            assert len({c["text"].strip() for c in candidates}) == 11, pos
            assert len({c["id"] for c in candidates}) == 11
            assert set(row["qrels"]) == {c["id"] for c in candidates}
            for c in candidates:
                slot = c["candidate_slot"]
                if slot in changes:
                    sentence, word = changes[slot]
                    assert c["text"].count(c["critical_sentence"]) == 1
                    c["text"] = c["text"].replace(c["critical_sentence"], sentence, 1)
                    c["critical_sentence"], c["critical_word"] = sentence, word
                if slot in POST_JUDGE.get(pos, {}):
                    sentence, word = POST_JUDGE[pos][slot]
                    assert c["text"].count(c["critical_sentence"]) == 1
                    c["text"] = c["text"].replace(c["critical_sentence"], sentence, 1)
                    c["critical_sentence"], c["critical_word"] = sentence, word
                if pos in PAIR_REPAIRS and slot == "hard_01":
                    c["subtype"] = "minimal_morph_negative"
                assert c["critical_sentence"] in c["text"], (pos, slot)
                c["critical_word"] = align(c["critical_word"], c["critical_sentence"])
                assert row["qrels"][c["id"]] == int(slot == "positive_01"), pos
                assert (c["role"] == "positive") == (slot == "positive_01"), pos
                if slot == "positive_01":
                    assert row["gold_id"] == c["id"]
                    row["critical_word_positive"] = c["critical_word"]
            if pos == 794:
                row["edit_script"].update(positive_form="onaylanmadığını", minimal_negative_form="onaylandığını")
            if pos == 1038:
                row["edit_script"]["minimal_negative_form"] = "öğretmenlerine"
            counts[name] += before != json.dumps(row, sort_keys=True)
            if not row["edit_script"]["applies"]:
                row["edit_script"].update(positive_form="", minimal_negative_form="",
                                          operation="", changed_feature="", invariants=[])
            if problems := validate_family(row, slots[row["slot_id"]], cfg):
                validation[pos] = problems
            items.append((pos, row))
    items.sort()
    assert [p for p, _ in items] == list(range(601, 1201))
    naturalness = json.loads(Path(__file__).with_name("v2_naturalness_fixes.json").read_text(encoding="utf-8"))
    for index, (pos, prior) in enumerate(items):
        if str(pos) not in naturalness:
            continue
        revised = naturalness[str(pos)]
        if pos == 1034:
            revised["query"] = "Deniz, serumun ancak kendi ateşin normale dönünce çıkarılacak; Efe'nin ateşinin düşmesini beklemeyeceğiz."
            revised["critical_word_query"] = "ateşin"
            replacements = {
                "hard_01": ("Deniz, serumunu Efe'nin ateşi düştükten sonra çıkaracağız.", "Efe'nin ateşi"),
                "positive_01": ("Deniz, serumunu senin ateşin düştükten sonra çıkaracağız.", "senin ateşin"),
                "hard_07": ("Hemşire, Deniz ile Efe'nin ateşleri normale dönene kadar Deniz'in serumunu çıkarmayacak.", "ateşleri"),
                "hard_03": ("Deniz ve Efe, ateşiniz ikinizde de normale dönünce Deniz'in serumunu çıkaracağız.", "ateşiniz"),
                "hard_08": ("Senin ateşinin düşmesinin ardından serum değil, kolundaki bandaj çıkarılacak.", "bandaj"),
                "hard_02": ("Ateşim düştükten sonra serumum çıkarılacak, diye not düştü Efe.", "ateşim"),
                "hard_06": ("Ateşin normale dönünce serumunu çıkarmayacağız; tedavi bir süre daha devam edecek.", "ateşin"),
            }
            for candidate in revised["candidates"]:
                if candidate["candidate_slot"] in replacements:
                    sentence, word = replacements[candidate["candidate_slot"]]
                    candidate["text"] = candidate["text"].replace(candidate["critical_sentence"], sentence, 1)
                    candidate.update(critical_sentence=sentence, critical_word=word)
            for slot, field in (("positive_01", "positive_form"), ("hard_01", "minimal_negative_form")):
                revised["edit_script"][field] = "senin ateşin" if slot == "positive_01" else "Efe'nin ateşi"
            revised["critical_word_positive"] = "senin ateşin"
        for key in ("slot_id", "family_id", "target_feature", "target_split", "generator_id", "gold_id", "qrels"):
            assert revised[key] == prior[key], (pos, key)
        validation.pop(pos, None)
        if problems := validate_family(revised, slots[revised["slot_id"]], cfg):
            validation[pos] = problems
        items[index] = (pos, revised)
    rows = [r for _, r in items]
    for key in ("slot_id", "family_id"):
        assert len({r[key] for r in rows}) == 600
    final = dict(dataset_name="MorphTR V2 extension", version="v2",
                 total_families=600, split="sealed_test",
                 curation={"scope": "V2 only; V1 unchanged", "reviewers": ["arda", "emir", "kuzey", "burak"],
                           "repaired_reject_positions": [968, 1038, 1175],
                           "additional_curated_positions": sorted(set(PATCHES) | set(map(int, naturalness))),
                           "original_automatic_judge_results_not_rerun": True},
                 items=rows)
    if validation:
        report = PACKETS / "v2_validation_errors.json"
        report.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{len(validation)} failed: {report}")
        raise SystemExit(1)
    path = ROOT / "test/data/final_test/morph_test_v2_600_human_reviewed.json"
    if draft := os.environ.get("MORPHTR_V2_DRAFT"):
        Path(draft).write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    arda = rows[:150]
    dest = REVIEW / "arda" / "arda_v2.fixed.jsonl"
    dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in arda), encoding="utf-8")
    dest.with_suffix(".json").write_text(json.dumps(
        {"reviewer": "arda", "validation": "passed", "items": arda},
        ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    path.write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(counts, path)


if __name__ == "__main__":
    main()
