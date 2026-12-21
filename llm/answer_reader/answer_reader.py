"""Read cached target hints without executing text or caching invalid responses."""

import ast
import math
from numbers import Real
from pathlib import Path

from llm.answer import get_answer


def _validate(label, answer):
    if not isinstance(answer, (list, tuple)):
        raise ValueError(f"Expected a list of hints for {label!r}")
    if not answer:
        return [], "everywhere", 0.0
    if len(answer) < 2:
        raise ValueError(f"LLM answer for {label!r} must end with a score and room")
    *alternatives, score, room = answer
    if not all(isinstance(x, str) and x.strip() for x in [*alternatives, room]):
        raise ValueError(f"Invalid alternatives or room for {label!r}")
    if (isinstance(score, bool) or not isinstance(score, Real)
            or not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError(f"Expected a finite score in [0, 1] for {label!r}")
    return [x.strip() for x in alternatives], room.strip(), float(score)


def read_answer(llm_answer_path, llm_response_path, label, llm_client):
    answers = Path(llm_answer_path)
    if answers.exists():
        with answers.open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith(f"{label}:"):
                    try:
                        entry = ast.literal_eval(line[len(label) + 1:].strip())
                    except (SyntaxError, ValueError) as exc:
                        raise ValueError(f"Invalid cached LLM answer for {label!r}") from exc
                    return _validate(label, entry)

    answer, response = get_answer(prompt=label, client=llm_client)
    result = _validate(label, answer)
    if answer:
        responses = Path(llm_response_path)
        answers.parent.mkdir(parents=True, exist_ok=True)
        responses.parent.mkdir(parents=True, exist_ok=True)
        with answers.open("a", encoding="utf-8") as stream:
            stream.write(f"\n{label}: {list(answer)!r}\n")
        with responses.open("a", encoding="utf-8") as stream:
            stream.write(f"\n{label}: {response}\n")
    return result
