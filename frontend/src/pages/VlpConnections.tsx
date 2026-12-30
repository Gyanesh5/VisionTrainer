import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { vlpApi, type SourceInfo, type SyncSettings } from "../api/client";

const labels: Record<string, string> = {
  pending: "等待就绪", local: "本地索引", synced: "已同步", offline: "离线", syncing: "同步中",
  identity_changed: "工位身份已变化", version_mismatch: "版本不一致", grant_expired: "授权到期",
  cursor_invalid: "进度失效，等待重建", forbidden: "无权读取", unauthorized: "未认证", invalid_response: "响应无效", held: "已持有",
  available: "可用", expired: "已过期", write_failed: "写入失败", integrity_error: "完整性校验失败",
  full: "原图", crop: "原生裁剪", thumbnail: "缩略图", unavailable: "暂不可用",
};
const levels = <>
  <option value="thumbnail">元数据和缩略图</option>
  <option value="metadata">仅元数据</option>
  <option value="original">原图和原生裁剪</option>
</>;

function Connection({ source: s }: { source: SourceInfo }) {
  const id = s.instance_id;
  const client = useQueryClient();
  const refresh = () => client.invalidateQueries({ queryKey: ["vlp"] });
  const [draft, setDraft] = useState<SyncSettings>();
  const [selected, select] = useState<string[]>([]);
  const settings = draft ?? s.settings;
  const resources = useQuery({ queryKey: ["vlp", id, "resources"], queryFn: () => vlpApi.resources(id),
    enabled: !!s.persistent, refetchInterval: 10000 });
  const held = useQuery({ queryKey: ["vlp", id, "held"], queryFn: () => vlpApi.held(id), enabled: !!s.persistent });
  const save = useMutation({ mutationFn: (value: SyncSettings) => vlpApi.save(id, value),
    onSuccess: async () => { await refresh(); setDraft(undefined); } });
  const sync = useMutation({ mutationFn: () => vlpApi.sync(id), onSuccess: refresh });
  const hold = useMutation({ mutationFn: () => vlpApi.hold(id, selected),
    onSuccess: async () => { select([]); await refresh(); } });
  const error = save.error ?? sync.error ?? hold.error ?? resources.error ?? held.error;
  if (!settings || !s.settings) return <p>{id} · 同步中…</p>;
  const busy = save.isPending || sync.isPending || hold.isPending;
  return <section>
    <h3>{id} · {labels[s.status] ?? s.status}</h3>
    <p className="form-hint">{s.count} 条观测 · {s.pending} 项待取 · {s.last_sync
      ? "上次同步 " + new Date(s.last_sync).toLocaleString() : "尚未同步"} · {s.persistent ? "本地存储" : "仅内存"}</p>
    {s.gap && <p className="error-note">同步进度曾失效，部分历史可能缺失。</p>}
    {!!s.excluded_tasks.length && <p>授权范围已缩小，已隔离 {s.excluded_tasks.join("、")}</p>}
    <div className="form-pair">
      <div className="form-row"><label htmlFor={id+"-mode"}>同步方式</label>
        <select id={id+"-mode"} value={settings.mode} onChange={e => setDraft({...settings, mode: e.target.value})}>
          <option value="off">关闭</option><option value="manual">手动</option><option value="periodic">周期</option>
        </select></div>
      {settings.mode === "periodic" && <div className="form-row"><label htmlFor={id+"-interval"}>间隔（秒）</label>
        <input id={id+"-interval"} type="number" min={1} max={86400} value={settings.interval}
          onChange={e => setDraft({...settings, interval: Number(e.target.value)})}/></div>}
      <div className="form-row"><label htmlFor={id+"-level"}>同步内容</label>
        <select id={id+"-level"} value={settings.detail} disabled={!s.persistent}
          onChange={e => setDraft({...settings, detail: e.target.value})}>{levels}</select></div>
    </div>
    {s.persistent && <details><summary>按任务调整同步内容</summary>
      {s.tasks.map(task => <div className="form-row" key={task}><label htmlFor={id+"-"+task}>{task}</label>
        <select id={id+"-"+task} value={settings.overrides[task] ?? ""} onChange={e => {
          const overrides = {...settings.overrides};
          if (e.target.value) overrides[task] = e.target.value; else delete overrides[task];
          setDraft({...settings, overrides});
        }}><option value="">跟随来源</option>{levels}</select></div>)}</details>}
    <div className="btn-row">
      <button className="btn" disabled={busy || !draft || settings.interval < 1 || settings.interval > 86400}
        onClick={() => save.mutate(settings)}>保存设置</button>
      <button className="btn btn-primary" disabled={busy || !!draft || s.settings.mode === "off"}
        onClick={() => sync.mutate()}>{sync.isPending ? "同步中…" : "立即同步"}</button>
    </div>
    {error && <p role="alert" className="error-note">{error.message}</p>}
    {s.persistent && <details><summary>本地资源与独立副本</summary>
      <ul className="check-list">{resources.data?.items.map(r => <li key={r.resource_id}>
        <label><input type="checkbox" disabled={r.kind === "thumbnail" || r.status !== "available" || r.held}
          checked={selected.includes(r.resource_id)} onChange={e => select(e.target.checked
            ? [...selected, r.resource_id] : selected.filter(k => k !== r.resource_id))}/>
          {r.task_id} · {r.resource_id} · {labels[r.kind]} · {r.held ? "已持有" : labels[r.status] ?? r.status}</label>
        {r.cached && <a href={vlpApi.media(id, r.resource_id)} download>下载缓存</a>}
      </li>)}</ul>
      <button className="btn" disabled={busy || !selected.length || s.settings.mode === "off"}
        onClick={() => hold.mutate()}>独立保存（{selected.length}）</button>
      {Object.entries(hold.data?.results ?? {}).map(([rid, result]) => <p key={rid}>{rid} · {labels[result] ?? result}</p>)}
      {held.data?.items.map(item => <p key={item.resource_id+item.sha256}>
        <a download href={vlpApi.download(id, item)}>下载副本 · {item.resource_id} · {item.sha256.slice(0, 8)}</a></p>)}
    </details>}
  </section>;
}

export function VlpConnections() {
  const sources = useQuery({ queryKey: ["vlp", "sources"], queryFn: vlpApi.list, refetchInterval: 10000 });
  return <div className="card"><h2 className="card-title">VLP 来源管理</h2>
    {sources.isPending ? <p>正在读取来源…</p> : sources.isError ? <p className="error-note">读取来源失败</p>
      : sources.data.sources.length ? sources.data.sources.map(s => <Connection key={s.instance_id} source={s}/>)
      : <p className="placeholder-note">尚未登记来源。请先在宿主配置工位和授权。</p>}
  </div>;
}
