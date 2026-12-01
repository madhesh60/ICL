"""Generate clue-specific alternatives and check whether the selection survives reordering."""

from collections.abc import Callable

from cairn.context.builder import BuiltPrompt
from cairn.decoding.constraints import Choice
from cairn.decoding.parse import trivia_key
from cairn.decoding.vote import VoteResult, majority_vote
from cairn.llm.base import BadRequestError, GenRequest, LLMBackend


def select_trivia(
    backend: LLMBackend,
    prompt: BuiltPrompt,
    thought: VoteResult,
    clean: Callable[[str], str | None],
    seed: int,
    max_tokens: int,
) -> tuple[str | None, dict]:
    def ask(instruction, tag, options=()):
        messages = list(prompt.messages)
        last = messages[-1]
        messages[-1] = {**last, "content": last["content"] + "\n\n" + instruction}
        request = GenRequest.from_messages(
            messages,
            seed=seed,
            max_tokens=max_tokens,
            thinking=False,
            tag=tag,
            constraint=Choice(tuple(options)) if options else None,
        )
        try:
            response = backend.generate(request)
        except BadRequestError:
            return None
        if not response.texts or response.finish_reasons[:1] == ["length"]:
            return None
        return clean(response.texts[0])

    # Preserve article and spelling variants because the evaluation uses exact match.
    candidates = list(thought.counts)
    proposals = []
    for lens in (
        "Use the category to determine the required answer type, then identify the entity "
        "from the clue's most distinctive fact. Return one answer in the examples' style.",
        "Check the clue's wording, grammatical form, time period, and any wordplay. "
        "Consider a different interpretation before returning your single best answer.",
    ):
        answer = ask(lens, "trivia_propose")
        if answer:
            proposals.append(answer)
            if answer not in candidates:
                candidates.append(answer)

    # Each independent proposal gets one vote. Never use position in the judge's
    # display as the fallback when the judges disagree.
    replies = [a for a, n in thought.counts.items() for _ in range(int(n))]
    vote = majority_vote([*replies, *proposals], lambda a: a, group_key=trivia_key)
    winner = vote.answer
    picks = []
    if len(candidates) > 1:
        for order in (candidates, candidates[::-1]):
            listing = "\n".join(f"- {a}" for a in order)
            pick = ask(
                "Select the listed answer that satisfies all identifying facts, the category, "
                "and the requested grammatical form. For equivalent answers use the spelling "
                "and articles supported by the examples. Return its exact text.\n" + listing,
                "trivia_select",
                order,
            )
            picks.append(pick if pick in candidates else None)
        if picks[0] is not None and picks[0] == picks[1]:
            winner = picks[0]
    return winner, {
        "reason_votes": thought.counts,
        "proposals": proposals,
        "candidates": candidates,
        "selections": picks,
        "plurality": vote.answer,
        "selection_agreed": bool(picks and picks[0] and picks[0] == picks[1]),
    }
