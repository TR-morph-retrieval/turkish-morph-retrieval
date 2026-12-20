"""Run existing judges on changed V2 texts only; write a standalone report."""
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from test.config import load_config
from test import pipeline as p

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "test/runs/v2_changed_judging"


def signature(row):
    return row["query"], {c["id"]: c["text"] for c in row["candidates"]}


def main():
    cfg = load_config(ROOT / "test/config_v2_extension_opus55.json", runtime=True)
    source = {}
    for path in (ROOT / "test/data/v2_extension_shards").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                assert row["slot_id"] not in source
                source[row["slot_id"]] = row
    final_path = ROOT / "test/data/final_test/morph_test_v2_600_human_reviewed.json"
    draft = os.environ.get("MORPHTR_V2_DRAFT")
    if draft:
        source = {r["slot_id"]: r for r in json.loads(final_path.read_text())["items"]}
    final = json.loads((Path(draft) if draft else final_path).read_text())["items"]
    assert len(source) == len(final) == 600 and {r["slot_id"] for r in final} == source.keys()
    work = [(n, f) for n, f in enumerate(final, 601) if signature(f) != signature(source[f["slot_id"]])]
    specs = cfg["generation"]["judges"]
    print("Changed texts:", len(work), Counter((n-601)//150 for n, _ in work), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    judges = {k: p.make_provider(specs[k], OUT / k, {}) for k in ("semantic", "morphology")}

    def judge(entry):
        n, f = entry
        row = {"position": n, "slot_id": f["slot_id"]}
        for kind in judges:
            try:
                if kind == "semantic":
                    responses = [judges[kind].call_json(p.SEMANTIC_JUDGE_SYSTEM, p.build_semantic_judge_prompt(f, perm),
                                 p.SEMANTIC_JUDGE_SCHEMA, f"semantic_judge_{perm}") for perm in specs[kind]["permutations"]]
                    problems, details = p.interpret_semantic_judges(f, [r.data for r in responses], cfg)
                else:
                    responses = [judges[kind].call_json(p.MORPHOLOGY_JUDGE_SYSTEM, p.build_morphology_judge_prompt(f),
                                 p.MORPHOLOGY_JUDGE_SCHEMA, "morphology_judge")]
                    problems, details = p.interpret_morphology_judge(f, responses[0].data, cfg)
                row[kind] = {"problems": problems, "details": details,
                             "requests": [p._request_provenance(r) for r in responses]}
            except Exception as exc:
                row[kind] = {"error_type": type(exc).__name__, "error": str(exc)[:350]}
        return row

    first = judge(work[0])
    report = OUT / ("followup.jsonl" if draft else "results.jsonl")
    with report.open("w", encoding="utf-8") as out:
        def save(row):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
        save(first)
        if any("error" in first[k] for k in judges):
            print({k: first[k].get("error", "ok") for k in judges}, flush=True)
            raise SystemExit(1)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, row in enumerate(pool.map(judge, work[1:]), 2):
                save(row)
                if i % 20 == 0 or i == len(work):
                    print(f"{i}/{len(work)}", flush=True)


if __name__ == "__main__":
    main()
