import json
from types import SimpleNamespace

import pytest

from cairn.data import load_task
from cairn.llm.base import GenResponse
from cairn.pipeline.annotator import Annotator, StrategyConfig
from cairn.tasks import get_task
from cairn.tasks.indexed_reduce import repaired_indexed_reduction
from cairn.tasks.kernel import parse_wrapper_signature, static_check
from scripts.task8_repair import ARCHIVE, PART, read_part, verify, write_part


@pytest.mark.triton
@pytest.mark.parametrize("op", ["max", "argmax"])
def test_archived_failure_can_be_repaired_after_model_repeats_it(op, triton_python, monkeypatch):
    monkeypatch.setenv("CAIRN_TRITON_PYTHON", triton_python)
    monkeypatch.setenv("CAIRN_TRITON_INTERPRET", "1")
    task = load_task(8)
    queries = task.test[:24]
    rows = read_part(ARCHIVE / PART, [q.id for q in queries])
    history = json.loads((ARCHIVE / "baseline.json").read_text())
    query = next(q for q in queries if history["targets"].get(q.id, {}).get("wrapper") == op)
    previous = rows[query.id]
    error = history["targets"][query.id]["detail"]
    signature = parse_wrapper_signature(query.input)
    assert repaired_indexed_reduction("def unrelated(): pass", signature) is None
    prompt = SimpleNamespace(
        messages=[{"role": "user", "content": query.input}],
        cluster=0,
        stats=SimpleNamespace(unique_demo_tokens=0, prompt_tokens=0),
    )

    def repeat(request):
        assert previous in request.messages[-2][1]
        assert error in request.messages[-1][1]
        return GenResponse(texts=[f"```python\n{previous}\n```"])

    annotator = Annotator(
        get_task(8),
        SimpleNamespace(build=lambda *a, **kw: prompt),
        SimpleNamespace(generate=repeat),
        StrategyConfig(codegen_rounds=1),
    )
    prediction = annotator.repair_kernel(query, previous, error)
    assert static_check(prediction.answer, signature).ok
    assert prediction.meta["repair_method"] == "indexed_reduction_lowering"
    assert prediction.meta["exec_status"] == "exec_ok"


def test_unrequested_kernel_change_is_rejected_before_replay(tmp_path):
    task = load_task(8)
    queries = task.test[:24]
    old = read_part(ARCHIVE / PART, [q.id for q in queries])
    history = json.loads((ARCHIVE / "baseline.json").read_text())
    candidate = dict(old)
    candidate[history["matched_ids"][0]] += "\n# changed"
    write_part(tmp_path / "candidate" / PART, queries, candidate)
    with pytest.raises(ValueError, match="outside the two"):
        verify(tmp_path, task, queries, old, history)
