# VLP 契约副本（测试夹具，不入运行时）

本目录是 **vrtoolkit** 仓 `vlp/` 子树在 `feature/vlp-integration` @ **f104c1fa**（introduce-vlp 契约，PR #73）的逐字副本：
十二份 JSON Schema（`schemas/`）、六份 OpenAPI 3.1（`openapi/`）、正反例与多页包装（`examples/`）。
`PIN.json` 记上游仓 / 分支 / 提交与逐文件 sha256；`tests/test_vlp_contract_pin.py` 对账——任何本地改动即红。

## 纪律

- 契约只能**整版换 pin**，不得就地改副本：换版时重拷全部文件、重算 sha256、更新 `PIN.json` 与
  `visiontrainer.vlp.CONTRACT_PIN`（两处同值，测试对账）。
- 运行时（`src/visiontrainer/`）**不得** import 本目录：平台不做契约校验依赖，只按契约形状收发；本目录只给测试做
  「本仓响应 / 请求是否合约」的对账（`tests/vlp_helpers.py` 的 `assert_contract`）。
- 契约本身是评审草案、未冻结（spec §11.2）；本仓不宣称支持 VLP，发现响应与端点随契约换版而变。
- 实然 vs 应然差异、契约缺口与待裁决项登记在 `docs/vlp-deviations.md`。

## 刷新

    # 在 vrtoolkit 检出里确认目标提交
    git -C <vrtoolkit> fetch origin feature/vlp-integration
    git -C <vrtoolkit> show <commit>:vlp/schemas/discovery.schema.json | head
    # 重新拷贝 schemas/ openapi/ examples/（不含 README），然后重算 PIN（见 tests/test_vlp_contract_pin.py 的字段）

## 示例的权威表

示例文件的 `$polarity` 元数据并不完整（部分 discovery 例无该键；`catalog/feedback_payload_*.negative.json` 的
`$polarity` 为 positive 但文件名与 vrtoolkit `tests/vlp/test_vlp_machine_readable.py` 的 `EXAMPLE_CASES` 表才是权威）。
本仓测试按该表逐条对账，不读 `$polarity`（登记为契约缺口 C6）。
