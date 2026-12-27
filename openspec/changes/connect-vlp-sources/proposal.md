# Proposal

## Why

现有单一推理端按 ALP 拉包并回写状态，无法跨工位统一检索，也无法在不同项目重复发现相同记录。

## What Changes

- **BREAKING** 采用 VLP，退役单端导入和训练状态回写。
- 分别提供实时浏览与本地索引，支持手动、定期和关闭同步。
- 按任务覆盖同步粒度，支持多对多映射及资产持久化。

- 按授权范围隔离远端缓存，支持只读同步有来源依据的反馈及其更正。

## Capabilities

### New Capabilities

- `data-sources`：多来源目录、同步恢复和按需获取。

### Modified Capabilities

无。当前仓库尚无对应的 OpenSpec 主规格。

## Impact

替代 producer_pull、producer_writeback 及相关连接页和终态钩子。历史导入出处保留。

参见[总体设计](../redesign-vision-training-platform/design.md)中的领域依赖及兼容边界。
