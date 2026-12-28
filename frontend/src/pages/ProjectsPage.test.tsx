import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ProjectsPage } from "./ProjectsPage";
import { projectsApi, type ProjectBrief, type VisionTaskBrief, type DefinitionHistory } from "../api/client";

/**
 * 项目页（openspec redesign-vision-training-platform 1.2）：不连工位——适配层整体 mock，
 * 验证创建项目、创建视觉任务、切换项目时历史隔离、定义历史按版本展示。
 */
vi.mock("../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api/client")>();
  return {
    ...actual,
    projectsApi: {
      list: vi.fn(),
      create: vi.fn(),
      rename: vi.fn(),
      tasks: vi.fn(),
      history: vi.fn(),
      addTask: vi.fn(),
      revise: vi.fn(),
    },
  };
});

const list = vi.mocked(projectsApi.list);
const create = vi.mocked(projectsApi.create);
const tasks = vi.mocked(projectsApi.tasks);
const history = vi.mocked(projectsApi.history);
const addTask = vi.mocked(projectsApi.addTask);

const a: ProjectBrief = { id: 1, name: "一线" };
const b: ProjectBrief = { id: 2, name: "二线" };
const detect: VisionTaskBrief = { id: 3, name: "缺陷框" };
const classify: VisionTaskBrief = { id: 4, name: "质量" };

const detectSpec = { name: "缺陷框", output: "detect" as const, classes: ["开裂"], min_width: 32, min_height: 20 };
const classifySpec = { name: "质量", output: "classify" as const, classes: ["优", "差"], min_width: 64, min_height: 64 };

const detectHistory: DefinitionHistory = {
  id: 3,
  name: "缺陷框",
  history: [
    { ...detectSpec, version: 1 },
    { ...detectSpec, version: 2, classes: ["开裂", "裂纹"] },
  ],
};
const classifyHistory: DefinitionHistory = {
  id: 4,
  name: "质量",
  history: [{ ...classifySpec, version: 1 }],
};

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <ProjectsPage />
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  list.mockResolvedValue([a, b]);
  tasks.mockImplementation(async (pid) => (pid === 1 ? [detect, classify] : []));
  history.mockImplementation(async (pid, tid) =>
    pid === 1 ? (tid === 3 ? detectHistory : classifyHistory) : { id: tid, name: "", history: [] },
  );
});

describe("ProjectsPage", () => {
  it("lists_projects_and_defaults_to_first", async () => {
    renderPage();
    expect(await screen.findByRole("option", { name: "一线" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "二线" })).toBeInTheDocument();
    expect(screen.getByLabelText("当前项目")).toHaveValue("1");
    // 首个项目的视觉任务列表（两类任务并存，各带输出类型徽章）；等历史加载完名称才落位
    const detectCard = (await screen.findByTestId("vision-task-3")).closest("article")!;
    expect(await within(detectCard).findByText("缺陷框")).toBeInTheDocument();
    expect(within(detectCard).getByText("检测")).toBeInTheDocument();
    const classifyCard = screen.getByTestId("vision-task-4").closest("article")!;
    expect(await within(classifyCard).findByText("质量")).toBeInTheDocument();
    expect(within(classifyCard).getByText("分类")).toBeInTheDocument();
  });

  it("creates_project_then_switches_to_it_with_empty_tasks", async () => {
    const user = userEvent.setup();
    create.mockResolvedValue({ id: 3, name: "三线" });
    // 新建后列表刷新：三线进入列表且为空项目
    list.mockResolvedValue([a, b, { id: 3, name: "三线" }]);
    renderPage();
    await screen.findByRole("option", { name: "一线" });
    await user.type(screen.getByLabelText("项目名称"), "三线");
    await user.click(screen.getByRole("button", { name: "创建项目" }));
    await waitFor(() => expect(create).toHaveBeenCalledWith({ name: "三线" }));
    // 新建后列表刷新并自动切到新项目
    await waitFor(() => expect(screen.getByLabelText("当前项目")).toHaveValue("3"));
    expect(screen.getByText("该项目的视觉任务为空")).toBeInTheDocument();
    expect(tasks).toHaveBeenLastCalledWith(3);
  });

  it("creates_vision_task_with_form_fields", async () => {
    const user = userEvent.setup();
    addTask.mockResolvedValue({ id: 9, name: "划痕" });
    renderPage();
    await screen.findByTestId("vision-task-3");
    await user.type(screen.getByLabelText("任务名称"), "划痕");
    await user.selectOptions(screen.getByLabelText("输出类型"), "segment");
    await user.type(screen.getByLabelText("类别表"), "划痕\n浅划痕");
    // number 输入框有初值：先清空再输入（user.type 默认在光标处追加）
    await user.clear(screen.getByLabelText("最小宽度"));
    await user.type(screen.getByLabelText("最小宽度"), "16");
    await user.clear(screen.getByLabelText("最小高度"));
    await user.type(screen.getByLabelText("最小高度"), "8");
    await user.click(screen.getByRole("button", { name: "创建视觉任务" }));
    await waitFor(() =>
      expect(addTask).toHaveBeenCalledWith(1, {
        name: "划痕",
        output: "segment",
        classes: ["划痕", "浅划痕"],
        min_width: 16,
        min_height: 8,
      }),
    );
  });

  it("shows_definition_history_and_isolates_on_switch", async () => {
    const user = userEvent.setup();
    renderPage();
    // 两个视觉任务的历史都可见，各自独立（分类 v1 与检测 v1/v2 类别表不同）；等历史加载完再断言
    const detectCard = (await screen.findByTestId("vision-task-3")).closest("article")!;
    expect(await within(detectCard).findByText("v1")).toBeInTheDocument();
    const classifyCard = screen.getByTestId("vision-task-4").closest("article")!;
    await within(classifyCard).findByText("v1");
    expect(within(detectCard).getByText("v2")).toBeInTheDocument();
    expect(within(detectCard).getByText("检测 · ≥32×20 · 开裂")).toBeInTheDocument();
    expect(within(detectCard).getByText("检测 · ≥32×20 · 开裂、裂纹")).toBeInTheDocument();
    expect(within(classifyCard).getAllByText("v1")).toHaveLength(1);
    expect(within(classifyCard).getByText("分类 · ≥64×64 · 优、差")).toBeInTheDocument();
    expect(within(classifyCard).queryByText(/裂纹/)).toBeNull();
    expect(within(detectCard).queryByText(/优/)).toBeNull();

    // 切到二线：历史清空，不残留一线的内容
    await user.selectOptions(screen.getByLabelText("当前项目"), "2");
    await waitFor(() => expect(screen.getByText("该项目的视觉任务为空")).toBeInTheDocument());
    expect(screen.queryByText(/裂纹/)).toBeNull();
    expect(screen.queryByText(/优、差/)).toBeNull();
    expect(screen.queryByTestId("vision-task-3")).toBeNull();
    expect(tasks).toHaveBeenLastCalledWith(2);
  });

  it("surfaces_409_message_on_duplicate_project", async () => {
    const user = userEvent.setup();
    create.mockRejectedValue(
      new (await import("../api/client")).ApiRequestError("名称已存在或版本已更新，请刷新后重试", 409, "state_conflict", {}),
    );
    renderPage();
    await screen.findByRole("option", { name: "一线" });
    await user.type(screen.getByLabelText("项目名称"), "一线");
    await user.click(screen.getByRole("button", { name: "创建项目" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("名称已存在或版本已更新，请刷新后重试");
  });

  it("prevents_submission_with_empty_name_or_classes", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("缺陷框");
    await user.click(screen.getByRole("button", { name: "创建项目" }));
    await user.click(screen.getByRole("button", { name: "创建视觉任务" }));
    expect(create).not.toHaveBeenCalled();
    expect(addTask).not.toHaveBeenCalled();
  });

  // ---------------------------------------------------------------- 延迟响应（竞态回归）

  /** 可控 Promise：测试手动 resolve，模拟慢网络下的"飞行中"状态 */
  function deferred<T>() {
    let resolve!: (v: T) => void;
    let reject!: (e: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    return { promise, resolve, reject };
  }

  it("created_project_is_target_even_before_list_refresh", async () => {
    /* 创建项目成功但列表刷新未返回时，effectiveId 不得回落到旧项目——此时提交任务必须进新项目 */
    const user = userEvent.setup();
    const created = deferred<ProjectBrief>();
    create.mockReturnValue(created.promise);
    // 列表刷新一直慢：invalidate 后的 list 调用挂着不回
    const slowList = deferred<ProjectBrief[]>();
    let listCalls = 0;
    list.mockImplementation(() => {
      listCalls += 1;
      return listCalls === 1 ? Promise.resolve([a, b]) : slowList.promise;
    });
    renderPage();
    await screen.findByRole("option", { name: "一线" });
    await user.type(screen.getByLabelText("项目名称"), "三线");
    await user.click(screen.getByRole("button", { name: "创建项目" }));
    await waitFor(() => expect(create).toHaveBeenCalledWith({ name: "三线" }));
    created.resolve({ id: 3, name: "三线" });
    // 创建已成功、列表尚未刷新：选择器应已指向三线（不能回落一线）
    await waitFor(() => expect(screen.getByLabelText("当前项目")).toHaveValue("3"));
    await user.type(screen.getByLabelText("任务名称"), "新任务");
    await user.type(screen.getByLabelText("类别表"), "x");
    await user.click(screen.getByRole("button", { name: "创建视觉任务" }));
    await waitFor(() => expect(addTask).toHaveBeenCalledTimes(1));
    expect(addTask.mock.calls[0][0]).toBe(3); // 目标 = 新项目，不是旧首项 1
    slowList.resolve([a, b, { id: 3, name: "三线" }]);
  });

  it("switching_project_isolates_task_draft", async () => {
    /* 切换项目时任务草稿按项目隔离：一线写的草稿不带到二线 */
    const user = userEvent.setup();
    renderPage();
    await screen.findByTestId("vision-task-3");
    await user.type(screen.getByLabelText("任务名称"), "一线草稿");
    await user.type(screen.getByLabelText("类别表"), "一线类别");
    await user.selectOptions(screen.getByLabelText("当前项目"), "2");
    await waitFor(() => expect(screen.getByText("该项目的视觉任务为空")).toBeInTheDocument());
    expect(screen.getByLabelText("任务名称")).toHaveValue("");
    expect(screen.getByLabelText("类别表")).toHaveValue("");
    // 切回一线：草稿回来（按项目记忆，不是丢掉）
    await user.selectOptions(screen.getByLabelText("当前项目"), "1");
    await waitFor(() => expect(screen.getByLabelText("任务名称")).toHaveValue("一线草稿"));
    expect(screen.getByLabelText("类别表")).toHaveValue("一线类别");
  });

  it("late_response_does_not_clear_new_project_draft", async () => {
    /* 一线提交任务后立刻切到二线开始新草稿；一线的迟到响应不得清空二线草稿 */
    const user = userEvent.setup();
    const pending = deferred<VisionTaskBrief>();
    addTask.mockReturnValue(pending.promise);
    renderPage();
    await screen.findByTestId("vision-task-3");
    await user.type(screen.getByLabelText("任务名称"), "一线任务");
    await user.type(screen.getByLabelText("类别表"), "a");
    await user.click(screen.getByRole("button", { name: "创建视觉任务" }));
    await waitFor(() => expect(addTask).toHaveBeenCalledWith(1, expect.objectContaining({ name: "一线任务" })));
    // 请求飞行中：切到二线，写新草稿
    await user.selectOptions(screen.getByLabelText("当前项目"), "2");
    await waitFor(() => expect(screen.getByText("该项目的视觉任务为空")).toBeInTheDocument());
    await user.type(screen.getByLabelText("任务名称"), "二线草稿");
    // 一线的响应现在才回来
    pending.resolve({ id: 9, name: "一线任务" });
    await waitFor(() => expect(screen.getByLabelText("当前项目")).toHaveValue("2"));
    // 二线草稿必须完好
    expect(screen.getByLabelText("任务名称")).toHaveValue("二线草稿");
    // 切回一线：一线表单已被清空（它自己的成功响应清的是它自己）
    await user.selectOptions(screen.getByLabelText("当前项目"), "1");
    await waitFor(() => expect(screen.getByLabelText("当前项目")).toHaveValue("1"));
    expect(screen.getByLabelText("任务名称")).toHaveValue("");
  });
});
