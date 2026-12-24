# GT Car Museum

`gt-car-museum` 是一个以 **GPL-2.0-only** 发布、仅提供源码的工具集，用于处理您自备且有权
使用的 Gran Turismo 5 副本中的车辆数据、导出明文中间表示（IR）并编译目标负载。仓库中也包含
实验性的 GT6 前端、IR 与共享目标辅助分支（见 [docs/reference/gt6.md](docs/reference/gt6.md)），
但不表示 GT6 端到端集成或游戏内验证已经完成。本仓库只包含**公开层**：格式读写、内容管线、
独立的明文 `PVFS` 容器、配置、通用参考包加载器、测试与文档。“明文”指公开格式、输出以及 GT7/公开 `PVFS` 路径；GT5 归档导入属于下文所述
的外部工具边界。

实验性的 [GT4 前端](docs/reference/gt4.md)可以归档资源、组装静态 GLB，并提供一个实验性的四轮/单前轮目标导入试验（轮组、CAR5、ENGN 音频与目标表转换），包括 1886 Daimler 与 Benz 马车。目标 IR 已接入公共加载、registry、`compile_gt7` 扩展、预览合并与 admission 路径；游戏内验证尚未纳入基线。

> 状态：v0.1.0 公开明文层迁移。许可证：GPL-2.0-only。版权：
> Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)。

## 公开边界与法律声明

本项目为非官方项目，与 Sony Interactive Entertainment、Polyphony Digital、RyGT、
GT5-Recomp、ps3recomp、GTToolsSharp 或任何车辆厂商**无关联、未获赞助或背书**。
Gran Turismo 是 Sony Interactive Entertainment Inc. 的商标。

**包含**：GT5 源辅助代码（将 PDIPFS/GT.VOL 列表与解包委托给用户自备外部工具）、GT7 明文
格式解析/写入、独立明文 `PVFS` 容器、模型/纹理/缩略图/音频转换、IR 导出、registry、命令行
工具、合成测试，以及通用 pack schema/空示例和文档。公开树不以车辆专属叙事文本（描述、
对话、历史页）或专用参考数据表（色卡槽位表、基线值、测试期望）为内容；已记录例外见下文。

**不包含也不支持**：游戏资产、密钥、仓库内密钥定位实现、加解密实现、加密 GT7 索引/卷写入、
RT05 编辑、存档修改或真实游戏部署；也不包含 `local-plan/`、`workspace/`、`packs/`、`private/`、
旧仓库历史、截图、游戏导出、外部工具、`key.json` 或生成产物。公开 `PVFS` 是新明文容器，
**不是**原版加密 VFS，不能在游戏中挂载；公开层不能直接生成可被游戏加载的加密覆盖层。

**GT5 导入不是纯明文路径**：公开 GT5 前端（`modkit/frontends/gt5/vol_reader.py`）读取所配置的
GT5 PDIPFS 目录与只读 `GT.VOL`，并把归档列表/解包委托给用户自备的外部 `GTToolsSharp` 进程。
该读取器以您配置的 `[gt5] key_dir` 作为工作目录启动 `GTToolsSharp`，外部工具从该目录读取
`key.json`；公开 Python 代码不解析、不复制、不附带密钥，也不实现归档解密。工具、.NET 运行时、
密钥与 GT5 输入均需您自行提供。

**预期用途与责任**：GT5 导入用于个人研究，以及与您拥有或有权使用的副本进行互操作。本仓库
不授予游戏数据、密钥或第三方工具的任何权利，也不表示任何特定使用、工具或密钥在您所在情形下
已获授权或允许；您需自行确认输入、工具及其使用符合适用规则。`vgmstream`、系统字体等其他外部
工具及本地非公开参考包同样由用户自备。

**已记录的例外**：[已知问题](docs/known-issues.md)（含[中文镜像](docs/zh-CN/known-issues.md)）
保留六车名称/pack 标签、品牌名与历史特性矩阵（等级/座舱、车色数、已知缺陷）；公开源码保留
少量为 v0.1 字节等价所需的历史车辆/品牌标识符、车身贴图/模板/几何分支及固定参考常数，守卫
覆盖的分支在 `scripts/hygiene_allowlist.toml` 中记录审阅人与理由。详见 [PROVENANCE.md](PROVENANCE.md)。

生成物可能包含第三方或游戏衍生内容；仅运行本软件不会自动使输出受 GPL 约束；若输出本身构成
基于本程序的作品，则可能受 GPL 约束。本项目不授予第三方游戏内容的任何权利；未经授权或缺乏
其他适用法律依据，不得再分发第三方材料。请勿将游戏衍生文件提交至本仓库。

来源、`public-vfs` 自述及 v0.1 历史例外见 [PROVENANCE.md](PROVENANCE.md)；第三方引用见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。以上仅为技术边界说明，不构成法律意见，也不
表示任何使用、工具或密钥已获授权。法务审阅与发布决定由维护者记录；本文件不构成法律意见。

## 已验证环境

- Windows 10/11 x64，Python 3.12.10；公开直接依赖：`numpy 2.5.5`、`Pillow 13.0.0`、
  `pyzstd 0.20.1`、`texture2ddecoder 1.0.6`、`crcmod 1.7`。在 Python 3.12 下，
  `pyzstd` 还会自动安装传递运行时依赖 `backports.zstd`（基线 `1.9.0`）与
  `typing_extensions`（基线 `4.16.0`）；许可证与版权说明见
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 外部工具：`GTToolsSharp`（.NET 10；完整 5.3.1 DLL + roll-forward 已验证，
  5.3.5 本地包缺运行文件）、`vgmstream-cli`、系统 `arialbd.ttf`（不分发）。
- GT5：用户自备 `GTToolsSharp`，以 `[gt5] key_dir` 为工作目录（其中放置 `key.json`）；
  GT5-PC（GT5-Recomp）布局、Asia `BCAS20108`、Master Mod 2.0.1、
  `PDIPFS_before_mod`/`mod_installed.txt`、只读 `GT.VOL`。
- GT7：v1.71 `CUSA24769` 为格式基线；公开层通过 `gt7.plaintext_archive` 读取用户自备的
  明文 PVFS；原版 eboot/index 仅用于哈希绑定，公开层不解密。
- 其他版本/平台/CPU 差异未验证；完整矩阵见
  [supported-versions](docs/getting-started/supported-versions.md)。

## 安装与检查

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m modkit doctor
.\.venv\Scripts\python.exe -m modkit test unit
.\.venv\Scripts\python.exe scripts\check_repo_hygiene.py --all
```

复制 `config.example.toml` 为 `config.local.toml`（已 git-ignored）并填写本地占位路径，
或运行 `python -m modkit config init`。配置优先级：CLI > `GTCM_*` 环境变量 > TOML >
默认推导。公开层从不下载或附带密钥、游戏数据或外部工具；GT5 导入只调用您配置的本地外部
GTToolsSharp（工作目录为 `[gt5] key_dir`）。

## 首次使用概览

```powershell
python -m modkit doctor
python -m modkit runtime build --out <workspace>/data/runtime-v1.zip
python -m modkit catalog build --out <workspace>/data/cars/catalog.json
python -m modkit registry build --out <workspace>/data/modkit/registry
python -m modkit ir export --gen gt5 --cars <label> --ir-root <workspace>/data/modkit/ir --reference-pack <pack-dir>
python -m modkit single <ir-dir> --runtime-pack <runtime-zip> --out <out-dir>
python -m modkit batch --cars <label>@1 --runtime-pack <runtime-zip> --reference-pack <pack-dir> --plaintext-archive <pvfs> --pack --audio --out <out-dir>
```

`<pack-dir>` 是用户本地非公开参考包；公开仓库只有空/合成示例。缺少 pack 时相关命令显式
报错、集成测试带原因 skip。详见中文 [安装与快速开始](docs/zh-CN/getting-started/installation.md)。

## 测试与文档

```powershell
python -m modkit test unit         # 纯合成，无游戏数据/网络/pack
python -m modkit test integration  # 本地 opt-in，缺少输入时显式 skip
python -m compileall -q modkit scripts
python scripts/check_repo_hygiene.py --all
python scripts/check_repo_hygiene.py --history
```

文档索引：[docs/README.md](docs/README.md)。关键参考：
[跨代 parity](docs/guides/source-generation-parity.md) ·
[添加源世代](docs/guides/adding-a-source-game.md) ·
[GT4](docs/reference/gt4.md) · [GT5](docs/reference/gt5.md) ·
[GT6](docs/reference/gt6.md) · [GT7](docs/reference/gt7.md)。
中文镜像：
[安装/快速开始](docs/zh-CN/getting-started/installation.md) ·
[资产与法律政策](docs/zh-CN/contributing/asset-and-legal-policy.md) ·
[已知问题](docs/zh-CN/known-issues.md)。许可证全文见 [LICENSE](LICENSE)，贡献规范见
[CONTRIBUTING.md](CONTRIBUTING.md)（GPL-2.0-only，DCO 1.1），安全问题见
[SECURITY.md](SECURITY.md)。
