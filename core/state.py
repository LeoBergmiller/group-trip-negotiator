"""Shared negotiation state (the Agents SDK RunContext) and the privacy filter."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from core.schemas import (
    Catalog,
    CriticReport,
    FeasibleSet,
    GroupRequest,
    NegotiationEvent,
    Proposal,
    TravelerVerdict,
    Usage,
)

EmitFn = Callable[[NegotiationEvent], Awaitable[None]]

# Fields only the traveler's own agent may see, on top of profile.private_fields.
_SELF_ONLY_FIELDS: frozenset[str] = frozenset({"persona", "private_fields"})


@dataclass
class NegotiationContext:
    """Mutable per-run state. `proposals[i]`, `verdicts[i]` and `critic_reports[i]`
    belong to round i + 1."""

    group: GroupRequest
    catalog: Catalog
    feasible: FeasibleSet
    emit: EmitFn
    round: int = 0
    proposals: list[Proposal] = field(default_factory=list)
    verdicts: list[list[TravelerVerdict]] = field(default_factory=list)
    critic_reports: list[CriticReport] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)


def visible_profile(
    ctx: NegotiationContext, traveler_id: str, viewer_id: str
) -> dict[str, Any]:
    """The traveler's profile as `viewer_id` may see it, JSON-ready.

    This is the single place privacy is enforced: anything that puts a profile into
    a prompt or a shared space must go through here. Only the traveler themself
    (viewer_id == traveler_id) sees private_fields; every other viewer (another
    traveler, "mediator", "critic", the UI) gets the public view.
    """
    profile = ctx.group.traveler(traveler_id)
    if viewer_id == traveler_id:
        return profile.model_dump(mode="json")
    hidden = set(profile.private_fields) | _SELF_ONLY_FIELDS
    return profile.model_dump(mode="json", exclude=hidden)
