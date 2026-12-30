"""本机来源接入：绑定、失败隔离与重新协商。"""

from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from visiontrainer.main import create_app
from visiontrainer.vlp.client import VlpClient
from visiontrainer.vlp.sources import Source
from vlp_helpers import FakeProducer, vlp_cfg

BASE = "/api/v1/vlp"


def source(p, **kwargs):
    def connect():
        return VlpClient("https://producer.example", transport=p.transport())
    return Source(p.instance_id, "trainer-main", {"task-a": {"project1", "project2"}}, connect, **kwargs)


def test_manual_sources(tmp_path, datasets_root):
    a, b = FakeProducer(), FakeProducer(instance_id="site-b")
    for p in (a, b):
        p.upsert("same")
        p.upsert("hidden", task="task-b")
    sources = [source(a), source(b)]
    with pytest.raises(ValueError, match="重复"):
        create_app(cfg=vlp_cfg(tmp_path), vlp_sources=sources * 2)
    with TestClient(create_app(cfg=vlp_cfg(tmp_path), serve_frontend=False, vlp_sources=sources)) as c:
        def sync(site):
            return c.post(BASE + "/sources/sync", params={"instance_id": site})

        def gallery(project):
            return c.get(BASE + "/observations", params={"visual_task_id": project}).json()["items"]

        assert sync("unknown").status_code == 404
        assert not a.calls and not b.calls
        for site in ("site-a", "site-b"):
            assert sync(site).json()["count"] == 1
        assert {r["instance_id"] for r in gallery("project1")} == {"site-a", "site-b"}
        assert gallery("project1") == gallery("project2")
        assert not gallery("none")
        a.instance_id = "replaced"
        assert sync("site-a").json()["status"] == "identity_changed"
        assert a.calls[-1][0] == "/v1/discovery"
        assert [r["instance_id"] for r in gallery("project1")] == ["site-b"]
        b.upsert("next")
        assert sync("site-b").json()["count"] == 2
        assert "trainer-main" not in c.get(BASE + "/sources").text


def test_expiry_and_version_mismatch_do_not_read():
    p = FakeProducer()
    assert source(p, expires_at=datetime.now(timezone.utc)).sync()["status"] == "grant_expired"
    assert not p.calls

    def reply(request):
        assert request.url.path == "/v1/discovery"
        return httpx.Response(200, json={"instance_id": "site-a", "role": "producer", "protocol_versions": ["1.1"],
                                         "capabilities": {"catalog": {}, "sync": {}, "assets": {}}})

    p.handle = reply
    assert source(p).sync()["status"] == "version_mismatch"


def test_busy_and_offline_are_isolated_from_other_sources():
    p, q = FakeProducer(), FakeProducer(instance_id="site-b")
    p.upsert("a")
    q.upsert("b")
    first, second = source(p), source(q)
    assert first.sync()["count"] == 1

    def offline(request):
        assert first.summary()["status"] == first.sync()["status"] == "syncing"
        assert first.observations("project1") == []
        assert second.sync()["count"] == 1
        raise httpx.ConnectError("offline")

    p.handle = offline
    assert first.sync()["status"] == "offline"
    assert len(first.observations("project1")) == 1


def test_checkpoint_restart_scope_and_expiry(tmp_path):
    p = FakeProducer()
    p.upsert("a")
    opts = dict(storage_dir=tmp_path, grant_id="grant1")
    assert source(p, **opts).sync()["count"] == 1
    p.calls.clear()
    restored = source(p, **opts)
    assert restored.summary()["status"] == "local"
    p.upsert("b")
    assert restored.sync()["count"] == 2
    assert [path for path, _ in p.calls] == ["/v1/discovery", "/v1/sync/changes"]
    assert source(p, storage_dir=tmp_path, grant_id="other").summary()["count"] == 0
    assert source(p, expires_at=datetime.now(timezone.utc), **opts).summary()["count"] == 0
    assert source(p, **opts).summary()["count"] == 0


def test_periodic_and_disabled(tmp_path):
    from threading import Event
    p = FakeProducer()
    seen = Event()
    original = p.handle

    def notify(request):
        seen.set()
        return original(request)

    p.handle = notify
    s = source(p, storage_dir=tmp_path, grant_id="grant1")
    s.configure("off", 300, "metadata", {})
    s.sync()
    assert not seen.is_set()
    s.start()
    try:
        s.configure("periodic", 300, "original", {"task-a": "metadata"})
        assert seen.wait(3)
    finally:
        s.stop()
    assert source(p, storage_dir=tmp_path, grant_id="grant1").summary()["settings"]["mode"] == "periodic"


def test_cache_and_hold_survive_separately(tmp_path, datasets_root):
    p = FakeProducer()
    for oid in ("a", "b", "c"):
        p.upsert(oid)
        p.make_available("res-" + oid, oid.encode())
        p.upsert(oid)
    p.resources["res-c"]["kind"] = "crop"
    p.upsert("c")
    p.blobs["res-b"] = b"bad"
    p.upsert("pending")
    opts = dict(storage_dir=tmp_path, grant_id="g")
    s = source(p, **opts)
    url = BASE + "/sources/"
    with TestClient(create_app(cfg=vlp_cfg(tmp_path), vlp_sources=[s], serve_frontend=False)) as c:
        settings = dict(mode="manual", interval=30, detail="metadata", overrides={"task-a": "original"})
        query = {"instance_id": "site-a"}
        assert c.put(url+"settings", params=query, json=settings).status_code == 200
        assert c.put(url+"settings", params=query, json={**settings, "interval": 0}).status_code == 400
        assert c.post(url+"sync", params=query).json()["pending"] == 2
        assert c.get(url+"media", params=dict(query, resource_id="res-c")).content == b"c"
        assert len(c.get(url+"resources", params=query).json()["items"]) == 4
        ids = ["res-a", "res-b", "res-pending", "missing"]
        assert c.post(url+"hold", params=query, json=ids).json()["results"] == dict(zip(
            ids, ["held", "integrity_error", "pending", "not_found"]))
        held = c.get(url+"held", params=query).json()["items"]
        assert len(held) == 1
        assert c.get(url+"held/media", params={**query, **held[0]}).content == b"a"
    p.resource_expired("a")
    restored = source(p, **opts)
    restored.sync()
    assert restored.media("res-a") is None
    assert restored.store.read("res-a", p.resources["res-a"]["sha256"], held=True) == b"a"


def test_preview_never_held_and_version_mismatch(tmp_path):
    p = FakeProducer()
    p.upsert("a")
    p.make_thumbnail_only("res-a", b"thumb")
    p.upsert("a")
    s = source(p, storage_dir=tmp_path, grant_id="g")
    s.sync()
    assert s.media("res-a-thumb") == b"thumb"
    assert s.hold(["res-a-thumb", "res-a"]) == {"res-a-thumb": "preview_only", "res-a": "expired"}
    p.make_available("res-a", b"full")
    p.upsert("a")
    s.sync()
    p.resources["res-a"]["version"] = "v2"
    assert s.hold(["res-a"]) == {"res-a": "version_mismatch"}
    p.status_override["res-a"] = 403
    assert s.hold(["res-a"]) == {"res-a": "forbidden"}
    assert source(p, storage_dir=tmp_path, grant_id="g").summary()["count"] == 0


def test_interrupted_rebuild_drops_old_authorization_before_network_io(tmp_path):
    p = FakeProducer()
    p.upsert("a")
    p.make_available("res-a", b"held")
    p.upsert("a")
    opts = dict(storage_dir=tmp_path, grant_id="g")
    s = source(p, **opts)
    s.configure("manual", 300, "original", {})
    s.sync()
    assert s.hold(["res-a"]) == {"res-a": "held"}
    p.upsert("b")
    p.upsert("c")
    p.trim_to(1)
    handler = p.handle

    def interrupted(request):
        if request.url.path == "/v1/tasks":
            assert source(p, **opts).summary()["count"] == 0
            raise httpx.ConnectError("offline")
        return handler(request)

    p.handle = interrupted
    assert s.sync()["status"] == "cursor_invalid"
    restored = source(p, **opts)
    assert restored.media("res-a") is None
    assert restored.store.holdings()[0]["resource_id"] == "res-a"
    p.handle = handler
    assert restored.sync()["count"] == 3
    assert restored.summary()["gap"]


def test_retry_after_restart_and_isolate_station_with_same_bytes(tmp_path):
    a, b = FakeProducer(), FakeProducer(instance_id="site-b")
    for producer in (a, b):
        producer.upsert("one")
        producer.make_available("res-one", b"shared")
        producer.upsert("one")
    opts = dict(storage_dir=tmp_path, grant_id="grant")
    first, second = source(a, **opts), source(b, **opts)
    for s in (first, second):
        s.configure("manual", 30, "original", {})
    handler = a.handle

    def interrupt(request):
        if "/resources/" in request.url.path:
            raise httpx.ReadError("offline")
        return handler(request)

    a.handle = interrupt
    assert first.sync()["pending"] == 1
    assert second.sync()["pending"] == 0
    a.handle = handler
    restored = source(a, **opts)
    assert restored.summary()["pending"] == 1
    assert restored.sync()["pending"] == 0
    assert restored.media("res-one") == b"shared"
    a.status_override["res-one"] = 403
    assert restored.hold(["res-one"]) == {"res-one": "forbidden"}
    assert source(a, **opts).media("res-one") is None
    assert source(b, **opts).media("res-one") == b"shared"


def test_partial_grant_restart_and_reauthorization(tmp_path):
    p = FakeProducer()
    for key in ("a", "b"):
        p.upsert(key, task="task-" + key)
        p.make_available("res-" + key, key.encode())
        p.upsert(key, task="task-" + key)

    def new_source():
        return Source("site-a", "trainer-main", {"task-a": {"p"}, "task-b": {"p"}},
                      lambda: VlpClient("https://site.example", transport=p.transport()),
                      storage_dir=tmp_path, grant_id="g")

    initial = new_source()
    initial.configure("manual", 300, "metadata", {"task-b": "original"})
    assert initial.sync()["count"] == 2
    assert initial.media("res-a") is None and initial.media("res-b") == b"b"
    del p.tasks["task-b"]
    p.upsert("late")
    p.upsert("next")
    p.trim_to(1)
    assert initial.sync()["excluded_tasks"] == ["task-b"]
    restored = new_source()
    assert restored.media("res-b") is None
    assert restored.summary()["last_sync"] == initial.summary()["last_sync"]
    assert all(row["observation"]["task_id"] == "task-a" for row in restored.observations("p"))
    p.tasks["task-b"] = "restored"
    assert restored.sync()["excluded_tasks"] == []
    assert restored.media("res-b") == b"b"
