# 安装与快速开始

`状态：v0.1.0 · 适用于：Windows 10/11 x64、Python 3.12.10 · Translation of: installation / quickstart`

本页覆盖公开层的安装、配置、自备输入准备和到首次 `single` 编译的流程。本项目不提供
游戏资产、密钥、导出数据或外部工具；所有游戏输入均由用户自备，且须为您有权使用的副本或
数据。GT5 导入另需用户自备的外部 GTToolsSharp 与用户配置的密钥目录（见下文边界说明）。
公开层不写入真实游戏安装、存档或加密覆盖层。

## 1. 安装 Python 包

```powershell
git clone <your-checkout> gt-car-museum
cd gt-car-museum
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m modkit doctor
```

- 支持源码安装（source-only）；`modkit` 是导入包，`gt-car-museum` 是发行名。
- 离线环境可使用已缓存依赖的 venv/uv cache；预创建的无 pip venv 可用
  `uv pip install -e .`。
- 安装守卫钩子：`python scripts\install_hook.py`；不要使用 `git add -A`。

## 2. 准备本地输入（不在仓库中）

| 输入 | 用途 | 配置 |
| --- | --- | --- |
| 本地工作区目录 | 生成物/日志/参考包/基线 | `[workspace] root` |
| 用户自备明文 GT7 `PVFS`（`.pvfs` + 同目录 `.raw`） | runtime/catalog/single/batch/six 的明文目标输入 | `[gt7] plaintext_archive` 或 `--plaintext-archive` |
| 原版 GT7 index/eboot | 仅用于 runtime pack 哈希绑定，不解密 | `[gt7] index`、`[gt7] eboot` |
| GT5 PDIPFS + 只读 `GT.VOL` | GT5 导入/registry/IR | `[gt5] pdipfs_dir`、`[gt5] vol_path` |
| 用户 `key.json` 目录 + 外部 GTToolsSharp/.NET 10 | 解包/读取 GT5 PDIPFS/GT.VOL（有缓存时可复用）；GTToolsSharp 以 `[gt5] key_dir` 为工作目录 | `[gt5] key_dir`、`[tools] gttools` |
| GT5 cache | 避免重复调用外部工具 | `[gt5] cache_dir` |
| `vgmstream-cli` | GT5 启动声/音频转换 | `[tools] vgmstream` |
| `arialbd.ttf` | 缩略图渲染（系统字体，不分发） | 系统字体 |
| 本地非公开参考包 | 六车文本/参考数据和 pack 驱动流程 | `[packs] dir` / `--reference-pack` |
| RyGT 明文 `shop_catalog_1710.json(.bak)` | 商店 JSON 输入/输出 | `[rygt] root` 或 `[rygt] shop_catalog` |
| runtime pack | 编译模板与版本绑定 | `[runtime] pack` / `--runtime-pack` |

GTToolsSharp 需在 .NET 10 下可执行；可配置完整 `.exe` 或 `.dll`（代码用 `dotnet` +
`DOTNET_ROLL_FORWARD=Major` 调用）。公开 GT5 读取器以 `[gt5] key_dir` 作为工作目录启动
GTToolsSharp，因此请把 `key_dir` 指向专用的可写密钥/临时目录（外部工具会从该目录读取
`key.json`，也可能写出 `log.txt`）。GT5 导入不是纯明文路径：公开 Python 代码不解析、不复制、
不附带密钥，也不实现归档解密；归档列表与解包由外部工具完成。该路径用于个人研究与和您拥有或
有权使用的 GT5 副本互操作；您需自行确认输入、工具与密钥在您所在情形下获准使用。公开发布的
法务审阅仍是发布门禁。

## 3. 初始化配置

```powershell
python -m modkit config init
python -m modkit config show
python -m modkit doctor
```

`config.local.toml` 已 git-ignored；`config.example.toml` 只有占位符。兼容模式
（`workspace.compat=true`，`workspace.data` 指向旧数据根）下源数据只读：`doctor` 会拒绝落在
源数据根内的输出路径；`gt5.cache_dir` 未显式设置时自动重定向到
`<workspace>/data/modkit/cache/gt5`。完整键/环境变量见英文
[configuration](../../getting-started/configuration.md)。

## 4. 首次使用流程

```powershell
# 环境与合成测试
python -m modkit doctor
python -m modkit test unit

# 由用户明文 PVFS 构建 runtime 布局包（也可复用已匹配的旧包）
python -m modkit runtime build --out <workspace>/data/runtime-v1.zip --plaintext-archive <pvfs>

# 最小目录与 registry
python -m modkit catalog build --out <workspace>/data/cars/catalog.json --plaintext-archive <pvfs>
python -m modkit registry build --out <workspace>/data/modkit/registry --catalog <workspace>/data/cars/catalog.json

# GT5 IR 导出（用于个人研究；需要 GT5 输入、外部 GTToolsSharp/key_dir 与本地 pack）
python -m modkit ir export --gen gt5 --cars <label> --ir-root <workspace>/data/modkit/ir --reference-pack <pack-dir>

# 单车编译
python -m modkit single <ir-dir> --color 1 --runtime-pack <workspace>/data/runtime-v1.zip --out <workspace>/scratch/single

# 可选：批量明文 PVFS 预览（--audio 需 vgmstream 与 IR 音频）
python -m modkit batch --cars <label>@1 --runtime-pack <workspace>/data/runtime-v1.zip --reference-pack <pack-dir> --plaintext-archive <pvfs> --pack --audio --out <workspace>/scratch/batch
```

说明：

- `--pack` 写出/回读的是**明文 PVFS 预览**（`preview/gt.pvfs` + `.raw`），不是加密游戏索引/卷。
- `six`（六车）流程还需要 `--previous-pvfs`（刷新构建保留此前 `info` 负载时）、本地商店
  `.bak` 和参考包；输出为明文 PVFS、`localization_patch.json`、shop JSON 与 manifest。
- 商店 `.bak`：编译/六车读取基础 `.bak` 并写到输出目录，不会修改 live 安装；缺失时显式报错。

## 5. 常见安装错误

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `No module named modkit` | 未安装/解释器不对 | 激活 venv 或 `pip install -e .` |
| `gt7.plaintext_archive is not configured` | 未配置明文输入 | 设置 `[gt7] plaintext_archive` 或传 `--plaintext-archive` |
| `Only PVFS v1 plaintext indexes are supported` | 指向加密/原版索引 | 在项目外准备明文 PVFS 归档 |
| `Runtime layout does not match...` | 哈希不匹配/旧 runtime pack | 用当前输入重建 runtime pack，不要手改 `layout.json` |
| `reference pack not found` / 哈希错 | pack 路径或内容不完整 | 重新提取/设置本地 pack；公开单测不需要 pack |
| `tools.gttools`/`tools.vgmstream` 未配置 | 缺外部工具 | 安装并按 `[tools]` 配置 |
| GTToolsSharp 缺 hostpolicy/runtimeconfig | drop 不完整 | 用完整 drop；DLL 配合 .NET 10 roll-forward |
| 缺 `mod_installed.txt` / `PDIPFS_before_mod` | GT5 布局不对 | 配置正确 GT5-PC 路径；原盘保持只读 |
| `key.json` 缺失 | 所配置 `[gt5] key_dir` 中无 `key.json`（`doctor` 检查存在性；外部 GTToolsSharp 需要它） | 设置 `[gt5] key_dir`；绝不提交密钥 |
| `WinError 5`/ACL 拒绝 | 权限或只读 | 复制到可写工作区；记录 BLOCKED，不改旧数据 |
| 输出落在只读 compat data 内 | 兼容模式输出未重定向 | 传 `--out`/`--build-dir` 或修改配置 |
| 字体缺失导致缩略图差异 | 无 `arialbd.ttf` | 安装系统 Arial Bold；回退字体可能改变字节 |
| overlay release table 缺失 | 无本地 `overlay-releases.json` | 用 `scripts/extract_overlay_releases.py` 从自备脚本/检查点生成 |

更多排障见英文 [troubleshooting](../../operations/troubleshooting.md)，已知限制见
[已知问题](../known-issues.md)。
