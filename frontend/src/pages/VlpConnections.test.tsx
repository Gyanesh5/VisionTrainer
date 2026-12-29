import { afterEach, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { vlpApi, type SourceInfo } from "../api/client";
import { VlpConnections } from "./VlpConnections";

afterEach(() => { vi.restoreAllMocks(); });

function mount() {
  const client = new QueryClient({defaultOptions: { queries: { retry: false } }});
  render(<QueryClientProvider client={client}><VlpConnections /></QueryClientProvider>);
}

it("未登记时不发起同步", async () => {
  vi.spyOn(vlpApi, "list").mockResolvedValue({sources: []});
  mount();
  expect(await screen.findByText(/尚未登记来源/)).toBeVisible();
  expect(screen.queryByText("立即同步")).toBeNull();
});

it("编辑周期、同步、逐项报告与独立副本", async () => {
  const user = userEvent.setup();
  const s: SourceInfo = {instance_id: "site-a", tasks: ["task-a"], status: "offline", gap: true,
    last_sync: null, pending: 1, persistent: true, count: 1, excluded_tasks: [],
    settings: {mode: "manual", interval: 300, detail: "thumbnail", overrides: {}}};
  vi.spyOn(vlpApi, "list").mockResolvedValue({sources: [s]});
  vi.spyOn(vlpApi, "resources").mockResolvedValue({items: [{task_id: "task-a", resource_id: "res-x",
    observation_id: "obs", kind: "full", status: "available", cached: false, held: false}]});
  vi.spyOn(vlpApi, "held").mockResolvedValue({items: []});
  const save = vi.spyOn(vlpApi, "save").mockResolvedValue(s);
  const sync = vi.spyOn(vlpApi, "sync").mockResolvedValue(s);
  const hold = vi.spyOn(vlpApi, "hold").mockResolvedValue({results: {"res-x": "integrity_error"}});
  mount();
  expect(await screen.findByText(/site-a · 离线/)).toBeVisible();
  expect(screen.getByText(/部分历史可能缺失/)).toBeVisible();
  await user.selectOptions(screen.getByLabelText("同步方式"), "periodic");
  await user.click(screen.getByText("保存设置"));
  await waitFor(() => expect(save).toHaveBeenCalledWith("site-a", {...s.settings, mode: "periodic"}));
  await waitFor(() => expect(screen.getByText("立即同步")).toBeEnabled());
  await user.click(screen.getByText("立即同步"));
  expect(sync).toHaveBeenCalledWith("site-a");
  await user.click(screen.getByText("本地资源与独立副本"));
  await user.click(screen.getByRole("checkbox"));
  await user.click(screen.getByText("独立保存（1）"));
  expect(hold).toHaveBeenCalledWith("site-a", ["res-x"]);
  expect(await screen.findByText(/完整性校验失败/)).toBeVisible();
});
