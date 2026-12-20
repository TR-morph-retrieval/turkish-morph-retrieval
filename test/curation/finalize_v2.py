"""Merge the 600 reviewed V2 extension families; never read or rewrite V1."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKETS = ROOT / "human_review_v2_4_kisi"
REVIEW = ROOT / "human_review_v2"

PATCHES = {
    968: {
        "query": ("İadesi onaylanan kusurlu buharlı ütü, anlaşmalı lojistik şirketin iade deposuna gönderildi.", "deposuna"),
        "positive_01": ("İade başvurusu kabul edilince arızalı buharlı ütü, anlaşmalı firmanın iade deposuna yollandı.", "deposuna"),
        "hard_01": ("İade başvurusu kabul edilince arızalı buharlı ütü, firmanın iade deposundan müşterinin evine yollandı.", "deposundan"),
    },
    1038: {
        "hard_01": ("Karneler, kurul kararı gereğince öğrencilerin velilerine değil, öğretmenlerine elden teslim edildi.", "öğretmenlerine"),
    },
    1175: {
        "query": ("Annem babamın kart borcunu Mert ile Can arasında bölüştürdü ve son taksiti bu ay kendisi ödedi.", "bölüştürdü"),
        "hard_01": ("Annem babamın kart borcunu Mert ile Can arasında bölüştürmedi; borcun tamamını kendisi üstlenip son taksiti bu ay ödedi.", "bölüştürmedi"),
    },
}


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
    items = []
    counts = {}
    for name in ("arda", "emir", "kuzey", "burak"):
        packet = PACKETS / name
        assignment = json.loads((packet / f"{name}_v2.json").read_text())["records"]
        source = (packet / "arda_v2_duzeltme_taslagi.jsonl" if name == "arda"
                  else REVIEW / name / f"{name}_v2.fixed.jsonl")
        rows = load_lines(source)
        by_slot = {r["slot_id"]: r for r in rows}
        assert len(rows) == len(by_slot) == len(assignment) == 150
        counts[name] = 0
        for entry in assignment:
            original = entry["family"]
            pos = entry["source_position"]
            row = by_slot[original["slot_id"]]
            before = json.dumps(row, sort_keys=True)
            assert all(row[k] == original[k] for k in ("family_id", "target_feature", "generator_id", "target_split"))
            changes = PATCHES.get(pos, {})
            if "query" in changes:
                row["query"], row["critical_word_query"] = changes["query"]
            if changes and row["edit_script"]["applies"]:
                row["edit_script"]["applies"] = False
                row["strict_minimal_pair"] = False
                row["family_mode"] = "controlled_diverse"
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
                assert c["critical_sentence"] in c["text"], (pos, slot)
                c["critical_word"] = align(c["critical_word"], c["critical_sentence"])
                assert row["qrels"][c["id"]] == int(slot == "positive_01"), pos
                assert (c["role"] == "positive") == (slot == "positive_01"), pos
                if slot == "positive_01":
                    assert row["gold_id"] == c["id"]
                    row["critical_word_positive"] = c["critical_word"]
            counts[name] += before != json.dumps(row, sort_keys=True)
            items.append((pos, row))
        if name == "arda":
            dest = REVIEW / name / "arda_v2.fixed.jsonl"
            dest.parent.mkdir(exist_ok=True)
            dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    items.sort()
    assert [p for p, _ in items] == list(range(601, 1201))
    rows = [r for _, r in items]
    for key in ("slot_id", "family_id"):
        assert len({r[key] for r in rows}) == 600
    final = dict(dataset_name="MorphTR V2 extension", version="v2",
                 total_families=600, split="sealed_test",
                 curation={"scope": "V2 only; V1 unchanged", "reviewers": ["arda", "emir", "kuzey", "burak"],
                           "repaired_reject_positions": sorted(PATCHES),
                           "original_automatic_judge_results_not_rerun": True},
                 items=rows)
    path = ROOT / "test/data/final_test/morph_test_v2_600_human_reviewed.json"
    path.write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(counts, path)


if __name__ == "__main__":
    main()
