"""Trip rooms: one group's travelers entered from separate devices, plus one shared
run that every member can watch.

Kept in this process's memory: run Cloud Run with max instances = 1, and expect rooms
to disappear on a new deploy or when an idle instance shuts down. Never log a
member's profile: it holds their private budget and dealbreakers.
"""

from __future__ import annotations

import asyncio
import re
import secrets
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from core.schemas import GroupRequest, TravelerProfile

ROOM_TTL_S = 6 * 3600
MAX_ROOMS = 200
MAX_TRAVELERS = 5
MIN_TRAVELERS = 2

RoomStatus = Literal["open", "running", "done"]


class RoomError(Exception):
    """A request the room cannot accept; the message is safe to show the user."""


def _slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name.lower())
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "traveler"


def _same(a: str | None, b: str) -> bool:
    return a is not None and secrets.compare_digest(a.encode(), b.encode())


@dataclass
class Member:
    token: str
    profile: TravelerProfile


@dataclass
class Room:
    id: str
    host_token: str
    nights_min: int
    nights_max: int
    created: float = field(default_factory=time.time)
    members: dict[str, Member] = field(default_factory=dict)  # by member token
    status: RoomStatus = "open"
    run_id: int = 0  # increments per run, so viewers join each run once
    events: list[str] = field(default_factory=list)  # SSE lines of the latest run
    listeners: set[asyncio.Queue] = field(default_factory=set)
    task: asyncio.Task | None = None  # strong ref to the running negotiation

    # ------------------------------------------------------------ access
    def is_host(self, token: str | None) -> bool:
        return _same(token, self.host_token)

    def member(self, token: str | None) -> Member | None:
        if token is None:
            return None
        for t, m in self.members.items():
            if _same(token, t):
                return m
        return None

    # ------------------------------------------------------------ views
    def public(self) -> dict[str, Any]:
        """What any member may see: names and ids only, never profile fields."""
        return {
            "id": self.id,
            "nights_min": self.nights_min,
            "nights_max": self.nights_max,
            "status": self.status,
            "run_id": self.run_id,
            "travelers": [
                {"id": m.profile.id, "name": m.profile.name} for m in self.members.values()
            ],
            "min_travelers": MIN_TRAVELERS,
            "max_travelers": MAX_TRAVELERS,
        }

    def group(self) -> GroupRequest:
        return GroupRequest(
            travelers=[m.profile for m in self.members.values()],
            nights_min=self.nights_min,
            nights_max=self.nights_max,
        )

    # ------------------------------------------------------------ members
    def _free_id(self, name: str, own_token: str | None) -> str:
        taken = {m.profile.id for t, m in self.members.items() if t != own_token}
        base = _slug(name)
        tid, n = base, 2
        while tid in taken:
            tid, n = f"{base}-{n}", n + 1
        return tid

    def save_member(self, token: str | None, profile: TravelerProfile) -> Member:
        """Add a member (token None) or replace their own profile. The traveler id
        comes from the name, unique in the room; persona is always neutral."""
        if self.status == "running":
            raise RoomError("The negotiation is running. Wait for it to finish to make changes.")
        existing = self.member(token)
        if existing is None and len(self.members) >= MAX_TRAVELERS:
            raise RoomError(f"This room is full ({MAX_TRAVELERS} travelers).")
        key = existing.token if existing else secrets.token_urlsafe(16)
        member = Member(
            token=key,
            profile=profile.model_copy(
                update={"id": self._free_id(profile.name, key), "persona": "neutral"}
            ),
        )
        self.members[key] = member
        return member

    def remove_traveler(self, traveler_id: str) -> bool:
        if self.status == "running":
            raise RoomError("The negotiation is running. Wait for it to finish to make changes.")
        for t, m in list(self.members.items()):
            if m.profile.id == traveler_id:
                del self.members[t]
                return True
        return False

    # ------------------------------------------------------------ run stream
    def start_run(self) -> int:
        if self.status == "running":
            raise RoomError("The negotiation is already running.")
        if len(self.members) < MIN_TRAVELERS:
            raise RoomError(f"At least {MIN_TRAVELERS} travelers need to join first.")
        self.status = "running"
        self.run_id += 1
        self.events = []
        return self.run_id

    def publish(self, line: str) -> None:
        self.events.append(line)
        for q in self.listeners:
            q.put_nowait(line)

    def finish_run(self) -> None:
        self.status = "done"
        self.task = None
        for q in self.listeners:
            q.put_nowait(None)  # end of stream
        self.listeners.clear()


class RoomStore:
    def __init__(self) -> None:
        self._rooms: dict[str, Room] = {}

    def _prune(self) -> None:
        now = time.time()
        for rid, room in list(self._rooms.items()):
            if now - room.created > ROOM_TTL_S and room.status != "running":
                del self._rooms[rid]

    def create(self, nights_min: int, nights_max: int) -> Room:
        self._prune()
        if len(self._rooms) >= MAX_ROOMS:
            raise RoomError("Too many open trip rooms right now. Please try again later.")
        if not 1 <= nights_min <= nights_max <= 14:
            raise RoomError("Trip length must be 1 to 14 nights, minimum no more than maximum.")
        rid = secrets.token_urlsafe(6)
        while rid in self._rooms:
            rid = secrets.token_urlsafe(6)
        room = Room(id=rid, host_token=secrets.token_urlsafe(16),
                    nights_min=nights_min, nights_max=nights_max)
        self._rooms[rid] = room
        return room

    def get(self, room_id: str) -> Room | None:
        self._prune()
        return self._rooms.get(room_id)

    def clear(self) -> None:  # tests
        self._rooms.clear()
