# Proposal

## Why

当前托管数据集同时持有文件和类别表，同一原图用于多个视觉问题时容易重复存储、误改标注。需要以共享资产支撑独立的视觉项目。

## What Changes

- **BREAKING** 新建数据以资产及来源关系为基础，视觉项目下建立多个视觉任务。
- 允许本地独立导入、生成可追溯的派生资产和跨项目引用。
- 提供存量对账及回退路径，区分视觉任务、训练请求和实际运行。

## Capabilities

### New Capabilities

- `vision-projects`：项目、任务及原始与派生资产的生命周期。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

涉及数据集服务、SQLite 迁移、文件存储和项目导航。保留历史训练、调参与外部数据集只读能力。
