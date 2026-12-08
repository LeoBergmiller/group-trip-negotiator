"""Trip rooms: separate devices join one group and watch one run. No model calls."""

import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
from presets.scenarios import load_scenarios
from rooms.store import MAX_TRAVELERS, Room, RoomError, RoomStore

PRIVATE_KEYS = {"budget_max_usd", "dealbreaker_tags", "dealbreaker_destination_ids",
                "private_fields", "persona"}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    new = dataclasses.replace(app_module.settings, fake_negotiate=True, fake_step_s=0.0)
    monkeypatch.setattr(app_module, "settings", new)
    monkeypatch.setattr(app_module, "rooms", RoomStore())
    # The context manager keeps one event loop alive, so a run started by one
    # request keeps going while later requests stream it.
    with TestClient(app_module.app) as c:
        yield c


def _profiles() -> list[dict]:
    easy = {s.id: s for s in load_scenarios()}["easy"]
    return [t.model_dump(mode="json") for t in easy.group.travelers]


def _create(client: TestClient) -> tuple[str, str]:
    r = client.post("/api/rooms", json={"nights_min": 3, "nights_max": 4})
    assert r.status_code == 200
    return r.json()["room_id"], r.json()["host_token"]


def _join(client: TestClient, room: str, profile: dict, token: str | None = None) -> dict:
    headers = {"X-Member-Token": token} if token else {}
    r = client.put(f"/api/rooms/{room}/me", json=profile, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def _events(client: TestClient, room: str) -> list[dict]:
    out = []
    with client.stream("GET", f"/api/rooms/{room}/stream") as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def test_room_view_shows_names_only(client: TestClient) -> None:
    room, _ = _create(client)
    p = _profiles()
    _join(client, room, p[0])
    _join(client, room, p[1])
    body = client.get(f"/api/rooms/{room}").json()
    assert [t["name"] for t in body["travelers"]] == [p[0]["name"], p[1]["name"]]
    dump = json.dumps(body)
    assert not PRIVATE_KEYS & {k for t in body["travelers"] for k in t}
    assert str(p[0]["budget_max_usd"]) not in dump
    assert body["is_host"] is False and body["you"] is None


def test_member_can_reload_own_profile_but_not_others(client: TestClient) -> None:
    room, host = _create(client)
    p = _profiles()
    mine = _join(client, room, p[0])
    _join(client, room, p[1])
    r = client.get(f"/api/rooms/{room}/me", headers={"X-Member-Token": mine["member_token"]})
    assert r.status_code == 200 and r.json()["budget_max_usd"] == p[0]["budget_max_usd"]
    assert client.get(f"/api/rooms/{room}/me").status_code == 404
    assert client.get(f"/api/rooms/{room}/me", headers={"X-Member-Token": host}).status_code == 404
    view = client.get(f"/api/rooms/{room}", headers={"X-Member-Token": mine["member_token"]})
    assert view.json()["you"] == mine["traveler_id"]


def test_update_keeps_identity_and_ids_are_unique(client: TestClient) -> None:
    room, _ = _create(client)
    p = _profiles()
    a = _join(client, room, p[0] | {"name": "Lena"})
    b = _join(client, room, p[1] | {"name": "Lena", "persona": "assertive"})
    assert (a["traveler_id"], b["traveler_id"]) == ("lena", "lena-2")
    again = _join(client, room, p[0] | {"name": "Lena", "budget_max_usd": 999},
                  token=a["member_token"])
    assert again["member_token"] == a["member_token"] and again["traveler_id"] == "lena"
    assert len(client.get(f"/api/rooms/{room}").json()["travelers"]) == 2
    rm = app_module.rooms.get(room)
    assert all(m.profile.persona == "neutral" for m in rm.members.values())


def test_only_host_runs_and_needs_two_travelers(client: TestClient) -> None:
    room, host = _create(client)
    p = _profiles()
    _join(client, room, p[0])
    assert client.post(f"/api/rooms/{room}/run").status_code == 403
    r = client.post(f"/api/rooms/{room}/run", headers={"X-Host-Token": host})
    assert r.status_code == 409 and "At least 2" in r.json()["detail"]
    assert client.get(f"/api/rooms/{room}/stream").status_code == 409  # nothing to watch yet


def test_run_streams_to_every_viewer(client: TestClient) -> None:
    room, host = _create(client)
    for prof in _profiles():
        _join(client, room, prof)
    r = client.post(f"/api/rooms/{room}/run", headers={"X-Host-Token": host})
    assert r.status_code == 200 and r.json()["run_id"] == 1
    first = _events(client, room)
    assert first[-1]["type"] == "final" and first[-1]["payload"]["outcome"]["kind"]
    # A late viewer, after the run ended, gets the same events replayed.
    assert _events(client, room) == first
    assert client.get(f"/api/rooms/{room}").json()["status"] == "done"
    dump = json.dumps(first)
    assert '"private_fields"' not in dump and '"budget_max_usd"' not in dump


def test_host_can_remove_and_member_can_leave(client: TestClient) -> None:
    room, host = _create(client)
    p = _profiles()
    a = _join(client, room, p[0])
    b = _join(client, room, p[1])
    assert client.delete(f"/api/rooms/{room}/travelers/{a['traveler_id']}").status_code == 403
    r = client.delete(f"/api/rooms/{room}/travelers/{a['traveler_id']}",
                      headers={"X-Host-Token": host})
    assert r.status_code == 200
    r = client.delete(f"/api/rooms/{room}/me", headers={"X-Member-Token": b["member_token"]})
    assert r.status_code == 200
    assert client.get(f"/api/rooms/{room}").json()["travelers"] == []


def test_unknown_room_and_bad_lengths(client: TestClient) -> None:
    assert client.get("/api/rooms/nope").status_code == 404
    assert client.post("/api/rooms", json={"nights_min": 5, "nights_max": 2}).status_code == 400


def test_room_rules_without_http() -> None:
    p = load_scenarios()[0].group.travelers
    room = Room(id="r", host_token="h", nights_min=2, nights_max=4)
    for i in range(MAX_TRAVELERS):
        room.save_member(None, p[i % len(p)])
    with pytest.raises(RoomError, match="full"):
        room.save_member(None, p[0])
    room.start_run()
    with pytest.raises(RoomError, match="running"):
        room.save_member(next(iter(room.members)), p[0])
    with pytest.raises(RoomError, match="already running"):
        room.start_run()
