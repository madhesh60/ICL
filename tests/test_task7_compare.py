import json
from types import SimpleNamespace

import pytest

from cairn.config import load_config
from cairn.decoding.parse import norm_trivia
from cairn.decoding.trivia import select_trivia
from cairn.decoding.vote import VoteResult
from cairn.llm.base import GenResponse
from scripts.task7_compare import compare, comparison_inputs, prepare


@pytest.mark.parametrize("agree", [True, False])
def test_order_check_can_rescue_new_proposal_or_keep_plurality(agree):
    options = []
    messages = [{"role": "user", "content": "Category and clue"}]

    def generate(request):
        if request.tag == "trivia_propose":
            return GenResponse(["new"])
        options.append(request.constraint.options)
        selected = "new" if agree else request.constraint.options[0]
        return GenResponse([selected])

    answer, audit = select_trivia(
        SimpleNamespace(generate=generate),
        SimpleNamespace(messages=messages),
        VoteResult("old", 1.0, 3, {"old": 3}),
        norm_trivia,
        0,
        32,
    )
    assert answer == ("new" if agree else "old")
    assert options == [("old", "new"), ("new", "old")]
    assert audit["selection_agreed"] == agree
    assert messages == [{"role": "user", "content": "Category and clue"}]


def test_no_valid_proposals_preserves_reasoning_answer():
    thought = VoteResult("old", 1.0, 2, {"old": 2})
    backend = SimpleNamespace(
        generate=lambda _: GenResponse(["truncated"], finish_reasons=["length"])
    )
    answer, audit = select_trivia(
        backend,
        SimpleNamespace(messages=[{"role": "user", "content": "clue"}]),
        thought,
        norm_trivia,
        0,
        32,
    )
    assert answer == "old" and audit["selections"] == []


def test_same_sixty_detects_gain_loss_and_runtime_even_if_rows_reordered(tmp_path):
    queries, old = comparison_inputs()
    prepare(tmp_path)
    cfg = load_config(tmp_path / "task7.yaml").for_task(7)
    assert cfg.strategy.use_trivia_selection and cfg.strategy.escalation_probe == 0
    answers = dict(old["answers"])
    win = next(q for q in queries if q.gold != answers[q.id])
    loss = next(q for q in queries if q.gold == answers[q.id])
    answers[win.id], answers[loss.id] = win.gold, "different"
    task = tmp_path / "task7"
    task.mkdir()
    rows = [dict(query_id=q.id, answer=answers[q.id], meta={}) for q in reversed(queries)]
    journal = task / "dev.journal.jsonl"
    journal.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    report = dict(
        task=7,
        model="Qwen3-4B",
        measured_on="dev",
        n=60,
        seconds=100,
        eval={"correct": 24},
        config={"strategy": {"use_trivia_selection": True}},
    )
    (task / "dev.report.json").write_text(json.dumps(report), encoding="utf-8")
    result = compare(tmp_path)
    assert result["gained_ids"] == [win.id] and result["regressed_ids"] == [loss.id]
    assert result["delta_seconds"] == -6964.7
    journal.write_text("\n".join(map(json.dumps, rows[1:])), encoding="utf-8")
    with pytest.raises(ValueError, match="input mismatch"):
        compare(tmp_path)
