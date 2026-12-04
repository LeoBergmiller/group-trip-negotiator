"""Violation text that is safe to show the whole group (browser, logs, traces).

Dates may name people (dates aren't private). Budget and dealbreaker reasons never
name the traveler or state an amount.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from constraints.checker import check_itinerary
from core.schemas import Catalog, GroupRequest, Itinerary, Violation

OVER_BUDGET = "over one traveler's budget"
DEALBREAKER = "conflicts with someone's dealbreaker"

PRIVATE_KINDS = {"budget", "dealbreaker"}


def public_violation_text(group: GroupRequest, v: Violation) -> str:
    match v.kind:
        case "budget":
            return OVER_BUDGET
        case "dealbreaker":
            return DEALBREAKER
        case "dates":
            if v.traveler_id and any(t.id == v.traveler_id for t in group.travelers):
                return f"dates don't fit {group.traveler(v.traveler_id).name}"
            return "dates don't fit the group"
        case _:
            return f"{v.kind}: {v.detail}"


def public_violation(group: GroupRequest, v: Violation | dict[str, Any]) -> dict[str, Any]:
    """A Violation as a JSON dict with private details removed."""
    v = v if isinstance(v, Violation) else Violation.model_validate(v)
    return {
        "kind": v.kind,
        "traveler_id": None if v.kind in PRIVATE_KINDS else v.traveler_id,
        "detail": public_violation_text(group, v),
    }


def scrub_text(group: GroupRequest, text: str) -> str:
    """Rewrite free-text reasons that name whose budget or dealbreaker it is.

    For text produced elsewhere (e.g. critic feedback). Best effort, by pattern.
    """
    names = "|".join(re.escape(t.name) for t in group.travelers)
    if not names:
        return text
    who = rf"(?:{names})"
    text = re.sub(rf"\$\s?\d[\d,]*(?:\.\d+)?\s+per person is over {who}'s budget",
                  OVER_BUDGET, text)
    text = re.sub(rf"over (?:the )?budget for {who}\b", OVER_BUDGET, text, flags=re.IGNORECASE)
    text = re.sub(rf"over {who}'s budget", OVER_BUDGET, text, flags=re.IGNORECASE)
    text = re.sub(
        rf"(?:violates|includes|has) (?:a |an )?(?:dealbreaker|hard no)s?(?: tags \[[^\]]*\])?"
        rf" for {who}\b",
        DEALBREAKER, text, flags=re.IGNORECASE,
    )
    text = re.sub(rf"(?:is )?a dealbreaker for {who}\b", DEALBREAKER, text, flags=re.IGNORECASE)
    return text


def _public_rejected(
    group: GroupRequest, catalog: Catalog, r: dict[str, Any]
) -> dict[str, Any]:
    """Rebuild a rejected option's reasons from the checker, ignoring the given text."""
    try:
        it = Itinerary.model_validate(r["itinerary"])
        texts = [public_violation_text(group, v)
                 for v in check_itinerary(it, group, catalog).violations]
    except (KeyError, TypeError, ValidationError):
        texts = [scrub_text(group, str(t)) for t in r.get("violations") or []]
    return r | {"violations": list(dict.fromkeys(texts))}


def _public_check(group: GroupRequest, check: dict[str, Any]) -> dict[str, Any]:
    vs = check.get("violations") or []
    return check | {"violations": [public_violation(group, v) for v in vs]}


def public_payload(
    kind: str, payload: dict[str, Any], group: GroupRequest, catalog: Catalog
) -> dict[str, Any]:
    """An event payload as the browser may see it: no budget/dealbreaker owner or amount
    in rejected options, critic reports or the final check."""
    p = payload
    if kind == "proposal" and p.get("rejected"):
        p = p | {"rejected": [_public_rejected(group, catalog, r) for r in p["rejected"]]}
    if kind in ("critic", "final") and isinstance(p.get("check"), dict):
        p = p | {"check": _public_check(group, p["check"])}
    if kind == "critic" and p.get("feedback"):
        p = p | {"feedback": [scrub_text(group, str(f)) for f in p["feedback"]]}
    return p
