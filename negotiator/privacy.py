"""Privacy filters for text that crosses from one agent to another or to the UI."""

from __future__ import annotations

import re

from core.schemas import GroupRequest, TravelerProfile, TravelerVerdict, Violation

PRIVATE_MARK = "[private]"

# "$750", "$ 1,200", "$1.2k", "750 dollars", "750 USD", "750 bucks"
_MONEY = re.compile(
    r"\$\s?(?P<a>\d[\d,]*(?:\.\d+)?)(?P<ka>\s?k\b)?"
    r"|\b(?P<b>\d[\d,]*(?:\.\d+)?)(?P<kb>\s?k)?\s?(?:dollars|usd|bucks)\b",
    re.IGNORECASE,
)


def _amount(m: re.Match[str]) -> float | None:
    raw, k = (m["a"], m["ka"]) if m["a"] is not None else (m["b"], m["kb"])
    try:
        value = float(raw.replace(",", ""))
    except ValueError:
        return None
    return value * 1000 if k else value


def scrub_text(text: str, budget: int) -> str:
    """Replace any dollar amount within 10% of `budget` with [private]."""

    def repl(m: re.Match[str]) -> str:
        value = _amount(m)
        if value is not None and abs(value - budget) <= 0.1 * budget:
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
    False is for anything the browser sees: budget and dealbreaker reasons then do
    not say whose they are. Catalog and structure details carry no traveler data
    and pass through.
    """
    name = group.traveler(v.traveler_id).name if v.traveler_id else None
    match v.kind:
        case "budget":
            return f"over budget for {name}" if name_people and name else (
                "over one traveler's budget"
            )
        case "dealbreaker":
            return f"violates a dealbreaker for {name}" if name_people and name else (
                "conflicts with someone's dealbreaker"
            )
        case "dates":
            return f"dates don't fit {name}" if name else "dates don't fit the group's limits"
        case _:
            return f"{v.kind}: {v.detail}"
