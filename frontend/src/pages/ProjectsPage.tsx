import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ApiRequestError,
  VISION_OUTPUT_ZH,
  projectsApi,
  type ProjectBrief,
  type VisionOutput,
  type VisionTaskSpec,
} from "../api/client";

/**
 * 项目页（openspec redesign-vision-training-platform 1.2）：项目下拉切换 + 新建项目表单 +
 * 视觉任务列表（每任务一张卡：定义历史按版本升序，类别表逐版本可见）+ 新建视觉任务表单。
 *
 * 历史隔离：所有查询的 key 都带当前 projectId——切换项目时 react-query 不复用上一项目的
 * 缓存数据（不用 placeholderData），上一项目的历史不残留。
 * 只走 projectsApi 适配层；错误信封 message 直显（409 版本冲突 / 同名等）。
 */

const EMPTY_SPEC: VisionTaskSpec = {
  name: "",
  output: "detect",
  classes: [],
  min_width: 32,
  min_height: 32,
};

function parseClasses(text: string): string[] {
  const seen = new Set<string>();
  for (const raw of text.split(/[\n,，、]+/)) {
    const c = raw.trim();
    if (c) seen.add(c);
  }
  return [...seen];
}

interface TaskDraft {
  spec: VisionTaskSpec;
  classesText: string;
}
const EMPTY_DRAFT: TaskDraft = { spec: EMPTY_SPEC, classesText: "" };

export function ProjectsPage() {
  const queryClient = useQueryClient();
  const [projectId, setProjectId] = useState<number | null>(null);
  const [newProject, setNewProject] = useState("");
  // 草稿按项目隔离：切项目不带走上一项目的任务草稿，切回时草稿还在
  const [drafts, setDrafts] = useState<Record<number, TaskDraft>>({});
  const [formError, setFormError] = useState<string | null>(null);

  const projectsQ = useQuery({ queryKey: ["projects"], queryFn: projectsApi.list });
  const projects = projectsQ.data ?? [];
  // 未手选时跟随列表首项；选中项从列表消失（如被删）时回落首项
  const effectiveId =
    projectId !== null && projects.some((p) => p.id === projectId)
      ? projectId
      : (projects[0]?.id ?? null);
  const draft = (effectiveId !== null && drafts[effectiveId]) || EMPTY_DRAFT;
  const { spec, classesText } = draft;

  function setDraft(pid: number, patch: Partial<TaskDraft>) {
    setDrafts((prev) => ({ ...prev, [pid]: { ...(prev[pid] || EMPTY_DRAFT), ...patch } }));
  }

  const tasksQ = useQuery({
    queryKey: ["projects", effectiveId, "vision-tasks"],
    queryFn: () => projectsApi.tasks(effectiveId as number),
    enabled: effectiveId !== null,
  });

  function invalidate() {
    return queryClient.invalidateQueries({ queryKey: ["projects"] });
  }

  // mutationFn 只能用 mutate 传入的 variables——直接读组件闭包会拿到 mutation 创建时的旧快照
  const createProject = useMutation({
    mutationFn: (name: string) => projectsApi.create({ name }),
    onSuccess: (created) => {
      setNewProject("");
      // 新项目先塞进列表缓存再切换：不等刷新，effectiveId 立刻命中新项目，
      // 此刻提交任务不会回落到旧首项
      queryClient.setQueryData<ProjectBrief[]>(["projects"], (old) =>
        old?.some((p) => p.id === created.id) ? old : [...(old ?? []), created],
      );
      setProjectId(created.id);
      return invalidate();
    },
    onError: (e: unknown) =>
      setFormError(e instanceof ApiRequestError ? e.message : "创建项目失败"),
  });

  const addTask = useMutation({
    // 目标项目随 variables 显式传入：不读闭包里的 effectiveId（可能是过期的）
    mutationFn: (v: { pid: number; body: VisionTaskSpec }) => projectsApi.addTask(v.pid, v.body),
    onSuccess: (_created, v) => {
      // 只清发起请求的那个项目的草稿；用户已切到别的项目写新草稿时不动它
      setDrafts((prev) => {
        if (!(v.pid in prev)) return prev;
        const next = { ...prev };
        delete next[v.pid];
        return next;
      });
      return invalidate();
    },
    onError: (e: unknown) =>
      setFormError(e instanceof ApiRequestError ? e.message : "创建视觉任务失败"),
  });

  const classes = parseClasses(classesText);
  const projectValid = newProject.trim().length > 0;
  const taskValid = spec.name.trim().length > 0 && classes.length > 0;

  function submitProject() {
    setFormError(null);
    if (!projectValid) {
      setFormError("项目名称不能为空");
      return;
    }
    createProject.mutate(newProject.trim());
  }

  function submitTask() {
    setFormError(null);
    if (!taskValid) {
      setFormError("任务名称与类别表不能为空");
      return;
    }
    addTask.mutate({ pid: effectiveId as number, body: { ...spec, name: spec.name.trim(), classes } });
  }

  return (
    <div className="page-body">
      <div className="page-head">
        <h1>项目</h1>
      </div>

      <div className="card" data-testid="project-picker">
        <div className="card-title">当前项目</div>
        <div className="form-row">
          <label htmlFor="project-select">当前项目</label>
          <div className="form-stack">
            <select
              id="project-select"
              value={effectiveId ?? ""}
              onChange={(e) => setProjectId(Number(e.target.value))}
              disabled={projectsQ.isPending || projects.length === 0}
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
            {projectsQ.isError ? (
              <span className="error-note">项目列表加载失败</span>
            ) : null}
          </div>
        </div>
        <div className="form-row">
          <label htmlFor="project-name">项目名称</label>
          <div className="form-stack">
            <input
              id="project-name"
              value={newProject}
              onChange={(e) => setNewProject(e.target.value)}
              placeholder="新项目名称"
            />
            <span className="form-hint">本地组织容器：一个项目下可建多个视觉任务，无需连接推理端</span>
          </div>
        </div>
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={createProject.isPending}
            onClick={submitProject}
          >
            创建项目
          </button>
        </div>
      </div>

      {formError ? (
        <div className="error-note" role="alert">
          {formError}
        </div>
      ) : null}

      {effectiveId === null ? (
        <div className="card empty-state">
          <p>还没有项目。先在上方创建一个项目，再在其中建立视觉任务。</p>
        </div>
      ) : (
        <>
          <div className="page-actions">
            <h2 className="section-title">视觉任务</h2>
          </div>
          {tasksQ.isPending ? (
            <div className="card empty-state" data-testid="tasks-loading">
              <p>加载中…</p>
            </div>
          ) : tasksQ.data && tasksQ.data.length > 0 ? (
            <div className="ds-grid" data-testid="vision-task-list">
              {tasksQ.data.map((t) => (
                <VisionTaskCard key={t.id} projectId={effectiveId} taskId={t.id} />
              ))}
            </div>
          ) : (
            <div className="card empty-state" data-testid="tasks-empty">
              <p>该项目的视觉任务为空</p>
            </div>
          )}

          <div className="card" data-testid="vision-task-form">
            <div className="card-title">新建视觉任务</div>
            <div className="form-row">
              <label htmlFor="task-name">任务名称</label>
              <input
                id="task-name"
                value={spec.name}
                onChange={(e) => setDraft(effectiveId as number, { spec: { ...spec, name: e.target.value } })}
                placeholder="如：缺陷框"
              />
            </div>
            <div className="form-row">
              <label htmlFor="task-output">输出类型</label>
              <select
                id="task-output"
                value={spec.output}
                onChange={(e) =>
                  setDraft(effectiveId as number, { spec: { ...spec, output: e.target.value as VisionOutput } })
                }
              >
                {(Object.keys(VISION_OUTPUT_ZH) as VisionOutput[]).map((o) => (
                  <option key={o} value={o}>
                    {VISION_OUTPUT_ZH[o]}
                  </option>
                ))}
              </select>
            </div>
            <div className="form-row">
              <label htmlFor="task-min-width">最小宽度</label>
              <input
                id="task-min-width"
                type="number"
                min={1}
                value={spec.min_width}
                onChange={(e) =>
                  setDraft(effectiveId as number, { spec: { ...spec, min_width: Number(e.target.value) } })
                }
              />
            </div>
            <div className="form-row">
              <label htmlFor="task-min-height">最小高度</label>
              <input
                id="task-min-height"
                type="number"
                min={1}
                value={spec.min_height}
                onChange={(e) =>
                  setDraft(effectiveId as number, { spec: { ...spec, min_height: Number(e.target.value) } })
                }
              />
            </div>
            <div className="form-row">
              <label htmlFor="task-classes">类别表</label>
              <div className="form-stack">
                <textarea
                  id="task-classes"
                  value={classesText}
                  onChange={(e) => setDraft(effectiveId as number, { classesText: e.target.value })}
                  placeholder="每行一个类别，或用逗号分隔"
                  rows={3}
                />
                <span className="form-hint">
                  类别表按视觉任务隔离——同项目的检测与分类任务可各持不同类别表
                  {classes.length > 0 ? `；已识别 ${classes.length} 个：${classes.join("、")}` : ""}
                </span>
              </div>
            </div>
            <div className="btn-row">
              <button
                type="button"
                className="btn btn-primary"
                disabled={addTask.isPending}
                onClick={submitTask}
              >
                创建视觉任务
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

/** 单个视觉任务卡：名称 + 输出类型徽章 + 定义历史（版本升序，逐版本列类别表与尺寸下限） */
function VisionTaskCard({ projectId, taskId }: { projectId: number; taskId: number }) {
  const historyQ = useQuery({
    queryKey: ["projects", projectId, "vision-tasks", taskId, "history"],
    queryFn: () => projectsApi.history(projectId, taskId),
  });
  const h = historyQ.data;
  return (
    <article className="card ds-card" data-testid={`vision-task-${taskId}`}>
      <div className="ds-card-head">
        <strong>{h?.name ?? "…"}</strong>
        {h?.history.length ? (
          <span className="badge">{VISION_OUTPUT_ZH[h.history[h.history.length - 1].output]}</span>
        ) : null}
      </div>
      {historyQ.isError ? (
        <span className="error-note">定义历史加载失败</span>
      ) : (
        <ol className="ds-card-stats">
          {(h?.history ?? []).map((v) => (
            <li key={v.version}>
              <span className="badge">{`v${v.version}`}</span>{" "}
              <span data-testid={`def-${taskId}-v${v.version}`}>
                {VISION_OUTPUT_ZH[v.output]} · ≥{v.min_width}×{v.min_height} · {v.classes.join("、")}
              </span>
            </li>
          ))}
        </ol>
      )}
    </article>
  );
}
