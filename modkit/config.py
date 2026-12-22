# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Layered configuration for the public plaintext layer.

Precedence: explicit overrides (CLI) > ``GTCM_*`` environment variables >
``config.local.toml`` (or ``GTCM_CONFIG`` / ``--config``) > defaults derived
from the workspace root. There are no hard-coded drive paths or user names.
Paths are resolved lazily by callers and never baked into import-time state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import shutil
import tomllib
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PREFIX = "GTCM_"


class ConfigError(ValueError):
    """Invalid or missing configuration."""


@dataclass
class WorkspaceConfig:
    root: Path
    data: Path
    diagnostics: Path
    screenshots: Path
    logs: Path
    baselines: Path
    local_docs: Path
    compat: bool = False


@dataclass
class PacksConfig:
    dir: Path
    default_pack: str = "six_signals"


@dataclass
class Gt5Config:
    pdipfs_dir: Path | None = None
    vol_path: Path | None = None
    key_dir: Path | None = None
    cache_dir: Path | None = None


@dataclass
class Gt6Config:
    pdipfs_dir: Path | None = None
    specdb_path: Path | None = None
    rtext_dir: Path | None = None
    key_dir: Path | None = None
    cache_dir: Path | None = None


@dataclass
class Gt7Config:
    plaintext_archive: Path | None = None
    game_dir: Path | None = None
    eboot: Path | None = None
    index: Path | None = None


@dataclass
class RygtConfig:
    root: Path | None = None
    shop_catalog: Path | None = None
    savedata_dir: Path | None = None


@dataclass
class ToolsConfig:
    gttools: Path | None = None
    vgmstream: Path | None = None


@dataclass
class OverlayConfig:
    releases: Path
    allow_live_writes: bool = False


@dataclass
class PathsConfig:
    catalog: Path


@dataclass
class RuntimeConfig:
    pack: Path


@dataclass
class RegistryConfig:
    dir: Path


@dataclass
class IrConfig:
    roots: list[Path] = field(default_factory=list)


@dataclass
class BuildConfig:
    dir: Path
    published_manifest: Path


@dataclass
class CheckpointsConfig:
    dir: Path


@dataclass
class TestConfig:
    target_root: Path
    target_manifest: Path
    six_checkpoint: Path
    six_run: str | None = None


@dataclass
class Config:
    repo_root: Path
    config_file: Path | None
    workspace: WorkspaceConfig
    packs: PacksConfig
    gt5: Gt5Config
    gt6: Gt6Config
    gt7: Gt7Config
    rygt: RygtConfig
    tools: ToolsConfig
    overlay: OverlayConfig
    paths: PathsConfig
    runtime: RuntimeConfig
    registry: RegistryConfig
    ir: IrConfig
    build: BuildConfig
    checkpoints: CheckpointsConfig
    test: TestConfig
    sources: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["repo_root"] = str(self.repo_root)
        value["config_file"] = None if self.config_file is None else str(self.config_file)
        return value

    def ensure_output_path(self, path: str | Path, *, label: str = "output") -> Path:
        """Resolve an output path and refuse writes into the read-only data root.

        With compat=true the source data tree is read-only. New workspaces are
        free to write under their own data tree.
        """
        resolved = resolve_path(path, self)
        if self.workspace.compat and is_within(resolved, self.workspace.data):
            raise ConfigError(
                f"{label} path {resolved} is inside the read-only compat data root "
                f"{self.workspace.data}; pass --out/--build-dir or configure an output "
                "outside the source data directory"
            )
        return resolved


_CONFIG: Config | None = None

_ENV_KEYS: dict[str, tuple[tuple[str, str], ...]] = {
    "GTCM_WORKSPACE": (("workspace", "root"),),
    "GTCM_DATA": (("workspace", "data"),),
    "GTCM_DIAGNOSTICS": (("workspace", "diagnostics"),),
    "GTCM_SCREENSHOTS": (("workspace", "screenshots"),),
    "GTCM_LOGS": (("workspace", "logs"),),
    "GTCM_BASELINES": (("workspace", "baselines"),),
    "GTCM_LOCAL_DOCS": (("workspace", "local_docs"),),
    "GTCM_COMPAT": (("workspace", "compat"),),
    "GTCM_PACKS_DIR": (("packs", "dir"),),
    "GTCM_DEFAULT_PACK": (("packs", "default_pack"),),
    "GTCM_GT5_PDIPFS": (("gt5", "pdipfs_dir"),),
    "GTCM_GT5_VOL": (("gt5", "vol_path"),),
    "GTCM_GT5_KEY_DIR": (("gt5", "key_dir"),),
    "GTCM_GT5_CACHE": (("gt5", "cache_dir"),),
    "GTCM_GT6_PDIPFS": (("gt6", "pdipfs_dir"),),
    "GTCM_GT6_SPECDB": (("gt6", "specdb_path"),),
    "GTCM_GT6_RTEXT_DIR": (("gt6", "rtext_dir"),),
    "GTCM_GT6_KEY_DIR": (("gt6", "key_dir"),),
    "GTCM_GT6_CACHE": (("gt6", "cache_dir"),),
    "GTCM_GT7_PLAINTEXT": (("gt7", "plaintext_archive"),),
    "GTCM_GT7_GAME": (("gt7", "game_dir"),),
    "GTCM_GT7_EBOOT": (("gt7", "eboot"),),
    "GTCM_GT7_IDX": (("gt7", "index"),),
    "GTCM_RYGT_ROOT": (("rygt", "root"),),
    "GTCM_RYGT_SHOP": (("rygt", "shop_catalog"),),
    "GTCM_RYGT_SAVEDATA": (("rygt", "savedata_dir"),),
    "GTCM_CATALOG": (("paths", "catalog"),),
    "GTCM_RUNTIME_PACK": (("runtime", "pack"),),
    "GTCM_GTTOOLS": (("tools", "gttools"),),
    "GTCM_VGMSTREAM": (("tools", "vgmstream"),),
    "GTCM_OVERLAY_RELEASES": (("overlay", "releases"),),
    "GTCM_ALLOW_LIVE_WRITES": (("overlay", "allow_live_writes"),),
    "GTCM_REGISTRY_DIR": (("registry", "dir"),),
    "GTCM_BUILD_DIR": (("build", "dir"),),
    "GTCM_PUBLISHED_MANIFEST": (("build", "published_manifest"),),
    "GTCM_CHECKPOINTS_DIR": (("checkpoints", "dir"),),
    "GTCM_TEST_MANIFEST": (("test", "target_manifest"),),
    "GTCM_TEST_TARGET_ROOT": (("test", "target_root"),),
    "GTCM_TEST_SIX_RUN": (("test", "six_run"),),
    "GTCM_TEST_SIX_CHECKPOINT": (("test", "six_checkpoint"),),
}


def resolve_path(value: str | Path, cfg: Config | None = None) -> Path:
    """Resolve a configured path (expand ``~``; relative to repository root)."""
    root = (cfg.repo_root if cfg is not None else REPO_ROOT)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def is_within(path: str | Path, root: str | Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def _merge(base: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    if len(parts) != 2:
        raise ConfigError(f"Expected section.key override, got {dotted!r}")
    section, key = parts
    data.setdefault(section, {})[key] = value


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    raise ConfigError(f"Expected a boolean value, got {value!r}")


def _parse_env() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for env_name, targets in _ENV_KEYS.items():
        if env_name in os.environ:
            for section, key in targets:
                out.setdefault(section, {})[key] = os.environ[env_name]
    if "GTCM_IR_ROOTS" in os.environ:
        out.setdefault("ir", {})["roots"] = [
            item for item in os.environ["GTCM_IR_ROOTS"].split(os.pathsep) if item
        ]
    return out


def _find_config_file(explicit: str | Path | None) -> Path | None:
    candidate = explicit or os.environ.get("GTCM_CONFIG")
    if candidate:
        path = Path(candidate).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise ConfigError(f"Configuration file not found: {path}")
        return path.resolve()
    default = REPO_ROOT / "config.local.toml"
    return default if default.is_file() else None


def load_config(config_path: str | Path | None = None,
                overrides: dict[str, Any] | None = None) -> Config:
    """Load configuration without caching it globally."""
    config_file = _find_config_file(config_path)
    raw: dict[str, Any] = {}
    if config_file is not None:
        try:
            with config_file.open("rb") as stream:
                raw = tomllib.load(stream)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Invalid TOML in {config_file}: {exc}") from exc
    _merge(raw, _parse_env())
    for key, value in (overrides or {}).items():
        _set_dotted(raw, key, value)

    def section(name: str) -> dict[str, Any]:
        value = raw.get(name, {})
        if not isinstance(value, dict):
            raise ConfigError(f"[{name}] must be a TOML table")
        return value

    ws = section("workspace")
    repo_root = REPO_ROOT

    def p(value: Any) -> Path | None:
        if value in (None, ""):
            return None
        return resolve_path(str(value), _PartialConfig(repo_root))

    root = p(ws.get("root")) or (repo_root / "workspace").resolve()
    # Re-resolve relative workspace-derived defaults against the workspace root.
    def ws_path(value: Any, default: Path) -> Path:
        if value in (None, ""):
            return default.resolve()
        candidate = Path(str(value)).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        return candidate.resolve()

    data = ws_path(ws.get("data"), root / "data")
    compat = _as_bool(ws.get("compat", False))
    diagnostics = ws_path(ws.get("diagnostics"), data / "modkit/build/gt7/diagnostics")
    packs_dir = p(section("packs").get("dir")) or (root / "packs").resolve()
    gt5_raw = section("gt5")
    # In compat mode an unset GT5 cache must not land in the read-only data root.
    cache_default = ((root / "data/modkit/cache/gt5") if compat else (data / "modkit/cache/gt5"))
    cache_dir = ws_path(gt5_raw.get("cache_dir"), cache_default)
    gt6_raw = section("gt6")
    gt6_cache_default = ((root / "data/modkit/cache/gt6") if compat else (data / "modkit/cache/gt6"))
    gt6_cache_dir = ws_path(gt6_raw.get("cache_dir"), gt6_cache_default)
    gt7_raw = section("gt7")
    rygt_raw = section("rygt")
    rygt_root = p(rygt_raw.get("root"))
    shop = p(rygt_raw.get("shop_catalog"))
    if shop is None and rygt_root is not None:
        shop = rygt_root / "data/CUSA24769/gt7offline/shop_catalog_1710.json"
    savedata = p(rygt_raw.get("savedata_dir"))
    if savedata is None and rygt_root is not None:
        savedata = rygt_root / "user/savedata"
    game_dir = p(gt7_raw.get("game_dir"))
    eboot = p(gt7_raw.get("eboot")) or (game_dir / "eboot.bin" if game_dir else None)
    index = p(gt7_raw.get("index")) or (game_dir / "contents/gt.idx" if game_dir else None)
    tools = section("tools")
    overlay_raw = section("overlay")
    build_raw = section("build")
    build_dir = ws_path(build_raw.get("dir"), data / "modkit/build/gt7")
    published = p(build_raw.get("published_manifest")) or (build_dir / "deploy_manifest.json")
    test_raw = section("test")
    target_root = ws_path(test_raw.get("target_root"), diagnostics / "wheel-motion")
    target_manifest = p(test_raw.get("target_manifest")) or (target_root / "deploy_manifest.json")
    default_pack = str(section("packs").get("default_pack") or "six_signals")
    ir_raw = section("ir")
    if "roots" in ir_raw:
        roots = [ws_path(item, Path(item)) for item in ir_raw["roots"]]
    else:
        roots = [
            data / "modkit/ir",
            data / "modkit/build/gt7/batch/ir",
            data / "modkit/build/gt7/batch/ir-turbo",
        ]
    cfg = Config(
        repo_root=repo_root,
        config_file=config_file,
        workspace=WorkspaceConfig(
            root=root,
            data=data,
            diagnostics=diagnostics,
            screenshots=ws_path(ws.get("screenshots"), root / "screenshots"),
            logs=ws_path(ws.get("logs"), root / "logs"),
            baselines=ws_path(ws.get("baselines"), root / "baselines"),
            local_docs=ws_path(ws.get("local_docs"), root / "local-docs"),
            compat=compat,
        ),
        packs=PacksConfig(dir=packs_dir, default_pack=default_pack),
        gt5=Gt5Config(
            pdipfs_dir=p(gt5_raw.get("pdipfs_dir")),
            vol_path=p(gt5_raw.get("vol_path")),
            key_dir=p(gt5_raw.get("key_dir")),
            cache_dir=cache_dir,
        ),
        gt6=Gt6Config(
            pdipfs_dir=p(gt6_raw.get("pdipfs_dir")),
            specdb_path=p(gt6_raw.get("specdb_path")),
            rtext_dir=p(gt6_raw.get("rtext_dir")),
            key_dir=p(gt6_raw.get("key_dir")),
            cache_dir=gt6_cache_dir,
        ),
        gt7=Gt7Config(
            plaintext_archive=p(gt7_raw.get("plaintext_archive")),
            game_dir=game_dir,
            eboot=eboot,
            index=index,
        ),
        rygt=RygtConfig(root=rygt_root, shop_catalog=shop, savedata_dir=savedata),
        tools=ToolsConfig(gttools=p(tools.get("gttools")), vgmstream=p(tools.get("vgmstream"))),
        overlay=OverlayConfig(
            releases=p(overlay_raw.get("releases")) or (root / "overlay-releases.json"),
            allow_live_writes=_as_bool(overlay_raw.get("allow_live_writes", False)),
        ),
        paths=PathsConfig(catalog=p(section("paths").get("catalog")) or (data / "cars/catalog.json")),
        runtime=RuntimeConfig(pack=p(section("runtime").get("pack")) or (diagnostics / "runtime-v1.zip")),
        registry=RegistryConfig(dir=ws_path(section("registry").get("dir"), data / "modkit/registry")),
        ir=IrConfig(roots=roots),
        build=BuildConfig(dir=build_dir, published_manifest=published),
        checkpoints=CheckpointsConfig(
            dir=ws_path(section("checkpoints").get("dir"), data / "modkit/checkpoints/gt7")
        ),
        test=TestConfig(
            target_root=target_root,
            target_manifest=target_manifest,
            six_run=(str(test_raw["six_run"]) if test_raw.get("six_run") else None),
            six_checkpoint=ws_path(test_raw.get("six_checkpoint"),
                                   ws_path(section("checkpoints").get("dir"), data / "modkit/checkpoints/gt7") / "wheel-motion"),
        ),
        sources={},
    )
    return cfg


class _PartialConfig:
    """Tiny path resolver shim used while assembling the final Config."""

    def __init__(self, repo_root: Path):
        self.repo_root = repo_root


def get_config() -> Config:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


def set_config(cfg: Config | None) -> None:
    global _CONFIG
    _CONFIG = cfg


def reset_config() -> None:
    set_config(None)


def write_default_config(path: str | Path, *, force: bool = False) -> Path:
    target = resolve_path(path)
    if target.exists() and not force:
        raise ConfigError(f"{target} already exists; pass --force to overwrite")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / "config.example.toml", target)
    return target


def format_config(cfg: Config) -> str:
    lines: list[str] = []
    if cfg.config_file:
        lines.append(f"# configuration file: {cfg.config_file}")
    lines.append(f"[workspace] root = {cfg.workspace.root}")
    lines.append(f"  data = {cfg.workspace.data}  diagnostics = {cfg.workspace.diagnostics}"
                 f"  compat = {cfg.workspace.compat}")
    lines.append(f"[packs] dir = {cfg.packs.dir}  default = {cfg.packs.default_pack}")
    for name in ("pdipfs_dir", "vol_path", "key_dir", "cache_dir"):
        lines.append(f"[gt5] {name} = {getattr(cfg.gt5, name)}")
    for name in ("plaintext_archive", "game_dir", "eboot", "index"):
        lines.append(f"[gt7] {name} = {getattr(cfg.gt7, name)}")
    lines.append(f"[tools] gttools = {cfg.tools.gttools}  vgmstream = {cfg.tools.vgmstream}")
    lines.append(f"[runtime] pack = {cfg.runtime.pack}")
    lines.append(f"[build] dir = {cfg.build.dir}  published_manifest = {cfg.build.published_manifest}")
    lines.append(f"[ir] roots = {', '.join(str(p) for p in cfg.ir.roots)}")
    return "\n".join(lines) + "\n"
