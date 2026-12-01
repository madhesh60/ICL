"""Prepare the task 7 challenger and score a fresh run against the December journal."""

import argparse
import json
from pathlib import Path

import yaml

from cairn.eval.metrics import is_correct
from scripts.compare_e003 import ROOT, dev_queries, paired, rows_by_id, save


def comparison_inputs():
    queries = dev_queries(7)
    ids = [q.id for q in queries]
    old = json.loads((ROOT / "docs/results/dec01-task7.json").read_text(encoding="utf-8"))
    if (
        len(set(ids)) != 60
        or len(ids) != 60
        or set(old["answers"]) != set(ids)
        or set(old["candidates"]) != set(ids)
        or sum(is_correct(old["answers"][q.id], q.gold) for q in queries) != 24
        or (old["correct"], old["seconds"], old["model"]) != (24, 7064.7, "Qwen3-4B")
    ):
        raise ValueError("The December 24/60 baseline does not match this development split")
    return queries, old


def prepare(out):
    comparison_inputs()
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    cfg["tasks"][7]["strategy"].update(
        escalation_probe=0,
        reason_first=True,
        vote_n=3,
        use_trivia_selection=True,
    )
    (out / "task7.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def compare(out):
    queries, old = comparison_inputs()
    ids = [q.id for q in queries]
    task = out / "task7"
    new = rows_by_id(task / "dev.journal.jsonl", "query_id", ids)
    report = json.loads((task / "dev.report.json").read_text(encoding="utf-8"))
    before = [is_correct(old["answers"][q.id], q.gold) for q in queries]
    after = [is_correct(new[q.id]["answer"], q.gold) for q in queries]
    if (
        (report["task"], report["model"], report["measured_on"], report["n"])
        != (7, "Qwen3-4B", "dev", 60)
        or report["eval"]["correct"] != sum(after)
        or not report["config"]["strategy"]["use_trivia_selection"]
    ):
        raise ValueError("The challenger report and rescored predictions disagree")
    result = paired(ids, before, after)
    result.update(
        old_seconds=old["seconds"],
        new_seconds=report["seconds"],
        delta_seconds=round(report["seconds"] - old["seconds"], 1),
        old_candidate_hits=sum(q.gold.strip() in old["candidates"][q.id] for q in queries),
        new_candidate_hits=sum(
            q.gold.strip() in [*new[q.id]["meta"].get("candidates", []), new[q.id]["answer"]]
            for q in queries
        ),
    )
    changes = {
        q.id: {"before": old["answers"][q.id], "after": new[q.id]["answer"], "gold": q.gold}
        for q, a, b in zip(queries, before, after, strict=True)
        if a != b
    }
    result["changed_answers"] = changes
    save(out / "comparison.json", result)
    print(f"Task 7 exact matches: 24/60 -> {sum(after)}/60 ({sum(after) - 24:+d} correct)")
    for label, key in [("Gains", "gained_ids"), ("Losses", "regressed_ids")]:
        print(f"{label}: {len(result[key])}")
        for ident in result[key]:
            item = changes[ident]
            print(f"  {ident}: {item['before']!r} -> {item['after']!r} (expected {item['gold']!r})")
    print(
        f"Correct answer among candidates: {result['old_candidate_hits']}/60 -> "
        f"{result['new_candidate_hits']}/60"
    )
    print(
        f"Task runtime: {old['seconds']:.1f}s -> {report['seconds']:.1f}s "
        f"({result['delta_seconds']:+.1f}s). Includes task setup; the old run probed 80 "
        "calibration clues. Both timers exclude package install and server startup."
    )
    print(f"Saved {out / 'comparison.json'}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "compare"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.out)
    else:
        compare(args.out)
