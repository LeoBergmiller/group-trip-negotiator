"""Privacy filters for text that crosses from one agent to another or to the UI."""

from __future__ import annotations

import re

from constraints.public_text import DEALBREAKER, OVER_BUDGET, public_violation_text
from core.schemas import GroupRequest, TravelerProfile, TravelerVerdict, Violation

PRIVATE_MARK = "[private]"

# "$750", "$ 1,200", "$1.2k", "750 dollars", "750 USD", "750 bucks", "1.2 grand", and
# bare figures like "750" (not part of a date, id or longer number).
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"  # "1,200" or "1200.50", no trailing comma
_MONEY = re.compile(
    rf"\$\s?(?P<a>{_NUM})(?P<ka>\s?k\b)?"
    rf"|\b(?P<b>{_NUM})(?P<kb>\s?k)?\s?(?P<unit>dollars|usd|bucks|grand)\b"
    rf"|(?<![\w.,$/-])(?P<c>{_NUM})(?P<kc>\s?k\b)?(?![\w$/-])",
    re.IGNORECASE,
)


def _amount(m: re.Match[str]) -> tuple[float | None, bool]:
    """(dollar value, is a bare figure with no "$" or unit)."""
    for group, k in (("a", "ka"), ("b", "kb"), ("c", "kc")):
        if m[group] is not None:
            raw, thousands, bare = m[group], m[k], group == "c"
            break
    try:
        value = float(raw.replace(",", ""))
    except ValueError:
        return None, bare
    if thousands or (m["unit"] or "").lower() == "grand":
        value *= 1000
    return value, bare


def scrub_text(text: str, budget: int) -> str:
    """Replace any dollar amount within 10% of `budget`, and any bare figure equal to
    it ("over my 900 limit"), with [private]."""

    def repl(m: re.Match[str]) -> str:
        value, bare = _amount(m)
        if value is None:
            return m.group(0)
        if value == budget if bare else abs(value - budget) <= 0.1 * budget:
            return PRIVATE_MARK
        return m.group(0)

    return _MONEY.sub(repl, text)


def scrub_verdict(verdict: TravelerVerdict, profile: TravelerProfile) -> TravelerVerdict:
    """Remove the traveler's own budget figure (within 10%) from all free text."""
    b = profile.budget_max_usd
    return verdict.model_copy(
        update={
            "scores": [
                s.model_copy(update={"objections": [scrub_text(o, b) for o in s.objections]})
                for s in verdict.scores
            ],
            "concessions": [scrub_text(c, b) for c in verdict.concessions],
            "follow_up_answer": (
                scrub_text(verdict.follow_up_answer, b)
                if verdict.follow_up_answer is not None
                else None
            ),
        }
    )


def generic_reason(group: GroupRequest, v: Violation, *, name_people: bool) -> str:
    """Violation text without amounts, dates or dealbreaker contents.

    name_people=True is for the mediator (it needs to know whose constraint failed);
    False is for anything the browser sees, and gives the same wording as
    constraints.public_text: budget and dealbreaker reasons then do not say whose
    they are. Catalog and structure details carry no traveler data and pass through.
    """
    if not name_people:
        return public_violation_text(group, v)
    name = group.traveler(v.traveler_id).name if v.traveler_id else None
    match v.kind:
        case "budget":
            return f"over budget for {name}" if name else OVER_BUDGET
        case "dealbreaker":
            return f"violates a dealbreaker for {name}" if name else DEALBREAKER
        case _:
            return public_violation_text(group, v)
