"""Export local review packets for the V2 extension only."""
import hashlib
import html
import json
from pathlib import Path

from test.config import load_config
from test.planner import build_plan
from .split_manual_review import STYLE, SCRIPT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "human_review_v2_4_kisi"


def main():
    pools = {}
    seen = set()
    for producer, generator, first, config in (
        ("codex", "generator_a", 601, "config_v2_extension.json"),
        ("claude", "generator_b", 901, "config_v2_extension_opus55.json"),
    ):
        plan = [s["slot_id"] for s in build_plan(load_config(ROOT / config))
                if s["generator_id"] == generator]
        rows = {}
        for path in (ROOT / "data/v2_extension_shards").glob(f"{producer}_*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row["slot_id"] in seen:
                        raise ValueError(f"Duplicate slot: {row['slot_id']}")
                    seen.add(row["slot_id"])
                    rows[row["slot_id"]] = (row, line)
        if len(plan) != 300 or set(plan) != rows.keys():
            raise ValueError(f"{producer}: missing {set(plan)-rows.keys()}, unexpected {rows.keys()-set(plan)}")
        pools[producer] = [(first+i, *rows[sid]) for i, sid in enumerate(plan)]

    esc = lambda value: html.escape(str(value))
    assignments = []
    for reviewer, producer, offset in (
        ("kuzey", "claude", 0), ("burak", "claude", 150),
        ("arda", "codex", 0), ("emir", "codex", 150),
    ):
        selected = [(producer, *item) for item in pools[producer][offset:offset+150]]
        records = [dict(producer=p, source_position=n, family=r) for p,n,r,_ in selected]
        sha = hashlib.sha256(json.dumps(records, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        priority = lambda r: bool(r["qc"].get("human_review_priority"))
        count = sum(priority(r) for _,_,r,_ in selected)
        packet = dict(reviewer=reviewer, source_sha256=sha, count=len(records),
                      human_review_priority=count, producer=producer,
                      start=selected[0][1], end=selected[-1][1])
        assignments.append(packet)
        path = OUT / reviewer / f"{reviewer}_v2"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".json").write_text(json.dumps({**packet, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
        path.with_suffix(".jsonl").write_text("\n".join(line for *_,line in selected)+"\n", encoding="utf-8")
        cards = []
        for p,n,r,_ in sorted(selected, key=lambda x: (not priority(x[2]), x[1])):
            fid = esc(r["family_id"])
            candidates = "".join(f'<li class="{("gold" if c["role"]=="positive" else "")}">{esc(c["candidate_slot"])} · {esc(c["text"])}</li>' for c in r["candidates"])
            warning = f'<p class="warning">{esc("; ".join(r["qc"].get("human_review_priority_reasons", [])))}</p>' if priority(r) else ""
            cards.append(f'''<article data-id="{fid}" data-position="{n}" data-priority="{str(priority(r)).lower()}"><h2>{p} #{n} · {esc(r["target_feature"])}</h2><small>{fid} · {esc(r.get("family_mode", ""))}</small>{warning}<p>{esc(r["query"])}</p><ol>{candidates}</ol><select id="{fid}-decision"><option value="pending">Henüz incelenmedi</option><option value="approve">Uygun</option><option value="needs_fix">Düzeltme gerekli</option><option value="reject">Yeniden üretilmeli</option></select><p><textarea id="{fid}-notes" placeholder="Sorunlu aday, gerekçe ve varsa düzeltme önerisi"></textarea></p></article>''')
        script = SCRIPT.replace("'morph-review-'", "'morph-review-v2-'+document.body.dataset.hash+'-'").replace("+'_review.json'", "+'_v2_review.json'")
        path.with_suffix(".html").write_text(f'''<!doctype html><html lang="tr"><meta charset="utf-8"><title>{reviewer} · V2 insan kontrolü</title><style>{STYLE}</style><body data-reviewer="{reviewer}" data-hash="{sha}"><header><strong>{reviewer.title()} · V2 · {len(records)} kayıt · {count} öncelikli</strong><p><button id="save">Kararları JSON olarak indir</button> <label><input id="filter" type="checkbox">Yalnız öncelikliler</label></p></header><p>V1 bu turun dışında. {len(records)} kaydın tamamında gold adayın sorguyu karşılayıp karşılamadığını, başka doğru aday olup olmadığını ve hedef morfolojik farkı kontrol edin. Öncelik etiketi hata kararı değildir. Düzenli JSON yedeği alın ve tamamlanınca koordinatöre gönderin.</p>{''.join(cards)}<script>{script}</script></body></html>''', encoding="utf-8")
    (OUT / "assignments.json").write_text(json.dumps(assignments, indent=2), encoding="utf-8")
    print(json.dumps(assignments, indent=2))


if __name__ == "__main__":
    main()
