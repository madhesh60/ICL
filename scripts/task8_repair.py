"""Repair two Qwen kernels and compare the submitted source on all 24 December inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from cairn.cli import make_backend
from cairn.config import load_config
from cairn.data import load_task
from cairn.eval.replay import replay_kernels
from cairn.pipeline.annotator import Annotator
from cairn.pipeline.runner import TaskRunner
from cairn.submit import write_task_file
from cairn.tasks.kernel import parse_wrapper_signature
from cairn.tasks.kernel_exec import CALLABLE, PROVEN_GOOD
from cairn.tokens import get_counter
from cairn.types import Prediction

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/results/dec01-task8"
PART = "openseek-8.jsonl"


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_part(path, expected):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        ident, code = row["test_sample_id"], row["prediction"]
        if ident in rows or not isinstance(code, str) or not code.strip():
            raise ValueError(f"Invalid prediction for {ident} in {path}")
        rows[ident] = code
    if rows.keys() != set(expected):
        raise ValueError(f"Expected precisely the 24 December test IDs in {path}")
    return rows


def write_part(path, queries, rows):
    write_task_file(path, [Prediction(q.id, rows[q.id]) for q in queries])


def generate(out, task, queries, original, history):
    config = load_config(ROOT / "configs/default.yaml")
    backend = make_backend(config.backend, out / "responses.sqlite")
    runner = TaskRunner(task, backend, get_counter(), config.for_task(8))
    runner.prepare(queries)  # build the same 24-query context, including official demonstrations
    annotator = Annotator(runner.spec, runner.builder, runner.meter, runner.config.strategy)
    candidates = original.copy()
    decisions = {}
    for q in queries:
        failure = history["targets"].get(q.id)
        if not failure:
            continue
        pred = annotator.repair_kernel(q, original[q.id], failure["detail"])
        if pred.meta.get("exec_status") == "exec_ok":
            candidates[q.id] = pred.answer
        decisions[q.id] = {"wrapper": failure["wrapper"], "source": pred.source, **pred.meta}
        print(
            f"{failure['wrapper']}: {pred.meta.get('repair_method')} / {pred.meta.get('exec_status')}"
        )
    write_part(out / "candidate" / PART, queries, candidates)
    save(out / "repairs.json", decisions)


def verify(out, task, queries, original, history):
    path = out / "candidate" / PART
    candidate = read_part(path, original)
    targets = history["targets"]
    if any(candidate[i] != code for i, code in original.items() if i not in targets):
        raise ValueError("A prediction outside the two selected repairs was modified")
    print("Replaying the December kernels on all 24 signatures...")
    old = replay_kernels(ARCHIVE / PART, task, execute=True)
    save(out / "baseline-replay.json", old)
    print("Replaying the proposed kernels on the same 24 signatures...")
    new = replay_kernels(path, task, execute=True)
    save(out / "candidate-replay.json", new)
    if any(r["summary"]["statuses"].get("unavailable") for r in (old, new)):
        raise RuntimeError("Executor unavailable: inspect the per-case replay diagnostics")

    # Ship a changed answer only if the fresh post-server replay also confirms it.
    reverted = []
    for i in targets:
        if candidate[i] != original[i] and new["cases"][i]["exec_status"] not in PROVEN_GOOD:
            candidate[i] = original[i]
            reverted.append(i)
    final_path = out / "verified" / PART
    write_part(final_path, queries, candidate)
    final = replay_kernels(final_path, task, execute=True) if reverted else new
    save(out / "verified-replay.json", final)

    def counts(replay):
        statuses = [v["exec_status"] for v in replay["cases"].values()]
        return {
            "callable": sum(s in CALLABLE for s in statuses),
            "matches": sum(s in PROVEN_GOOD for s in statuses),
            "consistency": replay["summary"]["consistency"],
        }

    before, after = counts(old), counts(final)
    old_hits = {i for i, v in old["cases"].items() if v["exec_status"] in PROVEN_GOOD}
    hits = {i for i, v in final["cases"].items() if v["exec_status"] in PROVEN_GOOD}
    protected = set(history["matched_ids"])
    names = {i: v["wrapper"] for i, v in final["cases"].items()}
    retained = protected <= hits
    improved = bool(hits - old_hits) and not (old_hits - hits)
    passed = (
        retained
        and improved
        and after["matches"] >= 5
        and after["consistency"] > before["consistency"]
        and not final["summary"]["statuses"].get("unavailable")
    )
    result = {
        "n": len(queries),
        "baseline": before,
        "verified": after,
        "gained": sorted(names[i] for i in hits - old_hits),
        "lost": sorted(names[i] for i in old_hits - hits),
        "historical_matches_retained": sorted(names[i] for i in protected & hits),
        "historical_matches_missing": sorted(names[i] for i in protected - hits),
        "reverted": reverted,
        "target_met": passed,
    }
    save(out / "comparison.json", result)
    print(
        f"Task 8 · PyTorch matches {before['matches']}/24 -> {after['matches']}/24; "
        f"callable {before['callable']}/24 -> {after['callable']}/24; "
        f"consistency {before['consistency']:.4f} -> {after['consistency']:.4f}"
    )
    for i in targets:
        print(f"{names[i]}: {old['cases'][i]['exec_status']} -> {final['cases'][i]['exec_status']}")
    print(
        f"Gained: {result['gained']}; lost: {result['lost']}; "
        f"original four retained: {len(protected & hits)}/4; target met: {passed}"
    )
    print(f"Saved {out / 'comparison.json'}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["generate", "verify"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    task = load_task(8)
    queries = task.test[:24]
    history = json.loads((ARCHIVE / "baseline.json").read_text(encoding="utf-8"))
    if hashlib.sha256((ARCHIVE / PART).read_bytes()).hexdigest() != history["sha256"]:
        raise ValueError("December prediction file checksum mismatch")
    original = read_part(ARCHIVE / PART, [q.id for q in queries])
    target_names = {
        q.id: parse_wrapper_signature(q.input).full_name
        for q in queries
        if q.id in history["targets"]
    }
    if (
        set(target_names.values()) != {"argmax", "max"}
        or len(target_names) != 2
        or any(history["targets"][i]["wrapper"] != name for i, name in target_names.items())
        or len(set(history["matched_ids"])) != 4
        or not set(history["matched_ids"]) <= (original.keys() - target_names.keys())
    ):
        raise ValueError("December repair target or protected-set mismatch")
    if args.phase == "generate":
        generate(args.output, task, queries, original, history)
    else:
        verify(args.output, task, queries, original, history)


if __name__ == "__main__":
    main()
