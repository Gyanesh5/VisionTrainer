from visiontrainer.db.models import Task, Run

ROOT = "/api/v1/projects"
DETECT = dict(
    name="缺陷框", output="detect", classes=["裂纹"], min_width=32, min_height=20
)


def project(client, name="一线"):
    response = client.post(ROOT, json={"name": name})
    assert response.status_code == 201, response.text
    return f"{ROOT}/{response.json()['id']}/vision-tasks"


def vision(client, path, data=DETECT):
    response = client.post(path, json=data)
    assert response.status_code == 201, response.text
    return f"{path}/{response.json()['id']}"


def test_isolated_revisions(client):
    path = project(client)
    detection = vision(client, path)
    first = dict(
        DETECT, name="质量", output="classify", classes=["优", "差"], min_width=64
    )
    quality = vision(client, path, first)
    updated = dict(first, classes=["A", "B"], min_width=128, expected_version=1)
    assert client.put(quality, json=updated).status_code == 200
    assert client.put(quality, json=updated).status_code == 409
    assert client.get(quality).json()["history"] == [
        dict(first, version=1),
        dict(first, version=2, classes=["A", "B"], min_width=128),
    ]
    assert client.get(detection).json()["history"] == [dict(DETECT, version=1)]
    assert len(client.get(path).json()) == 2
    other = project(client, "二线")
    assert client.get(other).json() == []
    assert client.get(other + "/1").status_code == 404
    with client.app.state.manager.Session() as s:
        assert s.query(Task).count() == s.query(Run).count() == 0


def test_definition_guards(client):
    path = project(client)
    assert client.post(ROOT, json={"name": " 一线 "}).status_code == 409
    for invalid in [
        dict(classes=["A", " A "]),
        dict(min_width=0),
        dict(output="other"),
        dict(classes=[]),
    ]:
        assert client.post(path, json=DETECT | invalid).status_code == 422
    vision(client, path)
    assert client.post(path, json=DETECT).status_code == 409


def test_error_envelope_codes(client):
    """错误信封按 docs/api.md 枚举：404 not_found / 409 state_conflict；422 由 pydantic 网关层拦截。"""
    assert client.get(ROOT + "/9999/vision-tasks").json()["error"]["code"] == "not_found"
    assert client.get(ROOT + "/9999/vision-tasks/1").status_code == 404
    project(client)
    dup = client.post(ROOT, json={"name": "一线"})
    assert dup.status_code == 409 and dup.json()["error"]["code"] == "state_conflict"
    path = project(client, "二线")
    vision(client, path)
    same = client.post(path, json=DETECT)
    assert same.status_code == 409 and same.json()["error"]["code"] == "state_conflict"
    # 版本冲突：以过期 expected_version 提交 → 409 state_conflict
    stale = client.put(path + "/1", json=DETECT | dict(expected_version=99))
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "state_conflict"


def test_project_rename_and_strips_whitespace(client):
    """项目改名走 PUT；名称两端空白由 Pydantic strip 掉，空串拒绝。"""
    r = client.post(ROOT, json={"name": "  三线  "})
    assert r.status_code == 201 and r.json()["name"] == "三线"
    pid = r.json()["id"]
    assert client.put(f"{ROOT}/{pid}", json={"name": "三线改"}).json()["name"] == "三线改"
    assert client.put(f"{ROOT}/{pid}", json={"name": "   "}).status_code == 422
    other = client.post(ROOT, json={"name": "四线"}).json()["id"]
    assert client.put(f"{ROOT}/{other}", json={"name": "三线改"}).status_code == 409
    assert client.put(f"{ROOT}/9999", json={"name": "x"}).status_code == 404


def test_create_response_is_list_item_shape(client):
    """创建响应体与列表项同形 `{id, name}`——前端创建后直接塞进列表缓存再切换项目，
    不等刷新（避免刷新前 effectiveId 回落旧首项、把任务提交到旧项目）。"""
    created = client.post(ROOT, json={"name": "三线"}).json()
    assert set(created) == {"id", "name"}
    listed = client.get(ROOT).json()
    assert created in listed
    # 新建视觉任务同理：响应体与 tasks 列表项同形
    path = f"{ROOT}/{created['id']}/vision-tasks"
    task = client.post(path, json=DETECT).json()
    assert set(task) == {"id", "name"} and task in client.get(path).json()
