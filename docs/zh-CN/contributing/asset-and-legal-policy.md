# 资产与法律政策

`状态：v0.1.0 · Translation of: contributing/asset-and-legal-policy`

本页是项目政策，不构成法律意见。公开发布前，维护者须记录针对公开范围的法务审阅结论、
适用条件与发布决定。

## 公开仓库范围

本仓库只包含公开层的**源码、测试、文档、合成示例与配置模板**。“明文”指公开格式、输出以及
GT7/公开 `PVFS` 路径；GT5 归档导入按下文所述委托给用户自备的外部 GTToolsSharp。项目为
非官方项目，与 Sony Interactive Entertainment、Polyphony Digital、RyGT、GT5-Recomp、
ps3recomp、GTToolsSharp 或任何车辆厂商无关联、未获背书。

### 绝不提交

- 游戏资产/导出数据：模型、纹理、音频、缩略图、车标、数据库、IR、runtime pack、覆盖层、
  检查点、`PVFS`/`.raw`、CSV、dump、截图、存档。
- 密钥/凭据：`key.json`、keyset、加密密钥、`.env`、私钥/证书、令牌。
- 除“来源与表述”所列 v0.1 已记录例外外，六车/车辆专属叙事文本与专用参考数据（车商对话、
  历史页、描述、品牌坐标/事实、色卡槽位表、依赖这些文本的测试期望等）只能放在仓库外的用户
  本地参考包中。
- `packs/`、`private/` 私有伴生、`workspace/` 数据、`local-plan/`、工具二进制、字体、本地
  日志或生成物。
- 仓库内的密钥定位、加解密、加密游戏索引/卷读写、RT05 编辑、存档修改、反规避或真实部署
  代码。GT5 归档访问继续委托给下文所述的外部 GTToolsSharp 边界，不得在公开 Python 代码中
  重新实现。

### 允许的公开文件

审阅过的文本源码（`.py`）、文档（`.md`）、TOML/YAML/TXT 配置/工作流、`examples/packs/example/`
下的合成示例 JSON、治理文件与明确 allowlist 的常量。新文件类型需要审阅并在
`scripts/hygiene_allowlist.toml` 记录理由/审阅人/日期。

## 公开/私有边界

- 公开代码禁止 import、探测或读取 `<workspace>/private/`。
- 公开 VFS 只使用独立明文 `PVFS` 候选（`public-vfs`），不兼容原版加密索引/卷或游戏内挂载。
- GT5 归档访问委托给用户自备的外部 GTToolsSharp。公开 GT5 读取器以 `[gt5] key_dir` 作为
  工作目录启动 GTToolsSharp，使外部工具能使用用户的 `key.json`；公开 Python 代码不解析、
  不复制、不附带密钥，也不实现归档解密。该路径用于个人研究与和您拥有或有权使用的 GT5 副本
  互操作，不授予也不暗示任何特定使用、工具或密钥已获授权。
- 加密容器/RT05/部署工具仅属本地仓库外伴生，不作为公开功能或验收项。
- 公开输出为明文负载、`PVFS` 预览、JSON 报告、`localization_patch.json`、shop JSON；
  公开树不能直接生成可被 GT7 加载的加密覆盖层。

## 来源与表述

- 文件/事实来源记录在 [PROVENANCE](../../../PROVENANCE.md)。旧项目将其加密 VFS 层称为
  “自研”的说法已在该文件更正。
- 不要声称已从公开树移除全部车辆名称或参考数据。已记录的例外仍包括：`docs/known-issues.md`
  及中文镜像中的六车名称/pack 标签与历史特性矩阵；公开源码中 allowlist 记录的历史车辆/品牌
  标识符、车身贴图/模板/几何分支及固定参考常数（见 `PROVENANCE.md` 与
  `scripts/hygiene_allowlist.toml`）；以及守卫/测试中的负向样例。准确表述应为：叙事文本、
  专用参考数据表与本地参考包已移出。
- `public-vfs` 候选的自述（接口事实/黑盒对照由同一执行者完成，无独立双团队净室过程或
  法律认证）如实记录在 PROVENANCE。
- 旧项目部分叙事文本由 AI 根据搜索信息撰写，并非可核实的 GT5 原文；已移至本地 pack，
  不得冒充原版游戏文本。
- 使用 [证据等级](../../contributing/evidence-and-claims.md) 的四级口径；离线回读/只读解析
  不得写成实机验证。

## 许可与输出

- 源码采用 **GPL-2.0-only**；新源文件需 SPDX 与版权行。
- 贡献采用 DCO 1.1、inbound=outbound（见 [CONTRIBUTING](../../../CONTRIBUTING.md)）。
- 生成的 IR/负载/覆盖层/文本可能包含第三方或游戏衍生内容。仅运行本软件不会自动使输出受
  GPL 约束；若输出本身构成基于本程序的作品，则可能受 GPL 约束。本项目不授予第三方游戏内容
  的任何权利；未经授权或缺乏其他适用法律依据，不得再分发第三方材料。
  请勿将游戏衍生文件提交至本仓库。用户对输入、工具、密钥和合规自行负责。
- GTToolsSharp/.NET、vgmstream、系统字体均为用户自备，不随仓库分发。公开 GT5 读取器以
  `[gt5] key_dir` 为工作目录启动 GTToolsSharp；用户需自行确认其有权使用相关工具与密钥材料。

## 法务审阅与发布门禁

公开发布前，维护者须记录针对公开范围、`public-vfs` 来源/常量、README/文档/发布说明措辞、
商标与反规避问题的法务审阅结论与适用条件（包括已接受的剩余风险）。若审阅或发布决定改变
范围/措辞，需修改后重新运行扫描与等价验证；免责声明不能替代审阅结论。
