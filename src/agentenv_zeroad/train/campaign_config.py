"""Strict, offline campaign planning. Money is a shared ceiling, never a new allowance."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from agentenv_zeroad.train.config import RunConfig
from agentenv_zeroad.train.mix import llm_seat
from agentenv_zeroad.train.spec import GameSpec, SeatSpec


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def immutable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(text.encode())
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_text() != text:
                raise ValueError(f"immutable artifact changed: {path}") from None
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        stream.write((json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def checked(raw: Mapping, cls: type) -> dict:
    extra = set(raw) - {f.name for f in fields(cls)}
    if extra:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(extra)}")
    return dict(raw)


@dataclass(frozen=True)
class AnalystConfig:
    model: str = "local/selected"
    base_url: str | None = None
    api_key_env: str = "VLLM_API_KEY"
    max_tokens: int = 1024
    timeout_s: float = 120
    external_cap_usd: float = 0
    invalid_policy: str = "stop"

    def __post_init__(self):
        if not self.model or not 256 <= self.max_tokens <= 2048:
            raise ValueError("analyst needs a model and 256..2048 max_tokens")
        if not math.isfinite(self.timeout_s) or not 1 <= self.timeout_s <= 300:
            raise ValueError("analyst.timeout_s must be finite in 1..300")
        if not math.isfinite(self.external_cap_usd) or self.external_cap_usd < 0:
            raise ValueError("external analyst cap must be finite and nonnegative")
        if not self.model.startswith("local/") and (not self.base_url or self.external_cap_usd <= 0):
            raise ValueError("external analyst needs an explicit endpoint and spending cap")
        if self.invalid_policy not in ("stop", "control"):
            raise ValueError("invalid_policy must be stop or control")


@dataclass(frozen=True)
class CampaignConfig:
    campaign_id: str
    root: Path
    run_template: Path
    budget_usd: float
    max_hours: float
    max_trials: int = 2
    train_hours: float = 8
    evaluation_hours: float = 3
    completion_hours: float = 1
    development_games: int = 192
    confirmation_games: int = 192
    evaluation_horizon_minutes: float = 45
    development_seed_low: int = 1100000
    confirmation_seed_low: int = 1200000
    seed_domain_size: int = 10000
    game_seed: int = 41
    learner_seed: int = 41
    analyst_seed: int = 41
    alpha: float = 0.05
    min_win_gain: float = 0.05
    max_loss_regression: float = 0.02
    max_rejected_share: float = 0.02
    max_failed_call_share: float = 0
    initial_adapter: Path | None = None
    analyst: AnalystConfig = field(default_factory=AnalystConfig)
    shutdown: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping, base_dir: Path) -> CampaignConfig:
        value = checked(raw, cls)
        for name in ("root", "run_template", "initial_adapter"):
            if value.get(name) is not None:
                p = Path(value[name]).expanduser()
                value[name] = (base_dir / p).resolve() if not p.is_absolute() else p.resolve()
        value["analyst"] = AnalystConfig(**checked(value.get("analyst", {}), AnalystConfig))
        try:
            cfg = cls(**value)
        except TypeError as e:
            raise ValueError(str(e)) from e
        cfg.validate()
        return cfg

    def template(self) -> dict:
        return tomllib.loads(self.run_template.read_text())

    @property
    def rate(self) -> float:
        return RunConfig.from_dict(self.template()).box_usd_per_hour

    @property
    def required_hours(self) -> float:
        return self.max_trials * (2 * self.train_hours + 3 * self.evaluation_hours) + self.final_reserve_hours

    @property
    def final_reserve_hours(self) -> float:
        return 2 * self.evaluation_hours + self.completion_hours

    @property
    def source_hashes(self) -> dict[str, str]:
        source_dir = Path(__file__).parent
        sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_dir.glob("*.py"))}
        sources["llm.py"] = hashlib.sha256((source_dir.parent / "llm.py").read_bytes()).hexdigest()
        repo = source_dir.parents[2]
        for name in ("trainer/learner.py", "live/box/train-run.sh", "live/box/campaign-run.sh"):
            path = repo / name
            if path.exists():
                sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return sources

    @property
    def fingerprint(self) -> str:
        return digest({"config": asdict(self), "template": self.template(), "source": self.source_hashes})

    def provenance(self) -> dict:
        """Record observed identities without fetching models or inventing unavailable hashes."""
        repo = Path(__file__).parents[3]

        def git(*args):
            try:
                return subprocess.check_output(
                    ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                return None

        def version(name):
            try:
                return importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                return None

        model = os.environ.get("ZEROAD_PILOT_MODEL", "Qwen/Qwen3-8B")
        cache = Path(
            os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub")
        )
        cached = cache / ("models--" + model.replace("/", "--"))
        main = cached / "refs/main"
        revision = main.read_text().strip() if main.is_file() else None
        snapshot = cached / "snapshots" / revision if revision else Path(model).expanduser()
        tokenizer = snapshot / "tokenizer.json"
        status = git("status", "--porcelain")
        return {
            "schema": 1,
            "fingerprint": self.fingerprint,
            "code": {
                "git_sha": git("rev-parse", "HEAD"),
                "dirty": bool(status) if status is not None else None,
                "source_sha256": self.source_hashes,
            },
            "base_model": {"id": model, "cached_revision": revision, "weights_sha256": None},
            "tokenizer": {
                "source_model": model,
                "cached_revision": revision,
                "sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest() if tokenizer.is_file() else None,
            },
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "owner_packages": {name: version(name) for name in ("httpx", "torch", "transformers", "vllm", "peft")},
                "trainer_image": "zeroad-trainer",
                "trainer_image_digest": None,
            },
        }

    def validate(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.campaign_id):
            raise ValueError("campaign_id must be a plain name")
        for name in (
            "max_trials",
            "development_games",
            "confirmation_games",
            "game_seed",
            "learner_seed",
            "analyst_seed",
            "development_seed_low",
            "confirmation_seed_low",
            "seed_domain_size",
        ):
            n = getattr(self, name)
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not 1 <= self.max_trials <= 10:
            raise ValueError("max_trials must be in 1..10")
        for name in ("budget_usd", "max_hours", "train_hours", "evaluation_hours", "completion_hours"):
            n = getattr(self, name)
            if isinstance(n, bool) or not math.isfinite(n) or n <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("alpha", "min_win_gain", "max_loss_regression", "max_rejected_share", "max_failed_call_share"):
            n = getattr(self, name)
            if isinstance(n, bool) or not math.isfinite(n) or not 0 <= n <= 1:
                raise ValueError(f"{name} must be a finite fraction")
        if not 0 < self.alpha <= 0.05 or self.min_win_gain < 0.05:
            raise ValueError("promotion requires alpha <= .05 and at least .05 win gain")
        if not math.isfinite(self.evaluation_horizon_minutes) or self.evaluation_horizon_minutes != 45:
            raise ValueError("initial evaluation horizon must be 45 minutes")
        for n in (self.development_games, self.confirmation_games):
            if n < 32 or n % 16:
                raise ValueError("evaluation games must be >=32 and divisible by 16 for fixed quotas")
        if self.seed_domain_size < 2 * max(self.development_games, self.confirmation_games):
            raise ValueError("seed domain too small")
        a, b, size = self.development_seed_low, self.confirmation_seed_low, self.seed_domain_size
        if min(a, b) < 1000000 or abs(a - b) < size:
            raise ValueError("evaluation seed domains must be fresh and disjoint above training range")
        run = RunConfig.from_dict(self.template())
        if run.games.seed_high > 1000000 or run.games.interface != "v2" or run.games.seed_group != 4:
            raise ValueError("template needs v2, groups of four and training seeds below 1000000")
        if run.hard_states.enabled or run.transport.enabled or run.critic:
            raise ValueError("initial campaign template uses PPO without teacher labels, transport or reward critic")
        if run.credit.get("baseline") != "start_loo" or run.credit.get("group_size") != 4:
            raise ValueError("template needs start_loo credit in groups of four")
        if self.initial_adapter and not self.initial_adapter.is_dir():
            raise ValueError("initial_adapter directory is missing")
        if self.required_hours > self.max_hours:
            raise ValueError("max_hours must reserve all trials and final confirmation/completion")


def load_campaign(path: Path) -> CampaignConfig:
    return CampaignConfig.from_dict(tomllib.loads(path.read_text()), path.resolve().parent)


def panel_specs(cfg: CampaignConfig, name: str) -> list[GameSpec]:
    run = RunConfig.from_dict(cfg.template())
    n = cfg.development_games if name == "development" else cfg.confirmation_games
    start = cfg.development_seed_low if name == "development" else cfg.confirmation_seed_low
    specs = []
    pairs = (("rome", "pers"), ("athen", "cart"))
    for i in range(n):
        civ, other_civ = pairs[(i // 8) % 2]
        policy = llm_seat(run, civ, 0, run.servers.urls[0], trainable=True)
        opponent = i % 4
        other = SeatSpec(
            kind="bot" if opponent == 0 else "petra", civ=other_civ, difficulty=opponent or 3, behaviour="balanced"
        )
        seats = (policy, other) if (i // 4) % 2 == 0 else (other, policy)
        specs.append(
            GameSpec(
                game_id=f"{name}-{i:04d}",
                seats=seats,
                map="mainland",
                seed=start + i,
                ai_seed=start + cfg.seed_domain_size // 2 + i,
                size=run.games.size,
                biome=run.games.biome,
                placement=run.games.placement,
                latency_ms=run.games.latency_ms,
                time_cap_minutes=cfg.evaluation_horizon_minutes,
                score_rule="net_worth",
            )
        )
    return specs


def plan_campaign(cfg: CampaignConfig, caller_budget: float, output: Path | None = None) -> dict:
    cfg.validate()
    if not math.isfinite(caller_budget) or caller_budget < 0:
        raise ValueError("starting spend must be finite and nonnegative")
    cost = cfg.required_hours * cfg.rate + cfg.analyst.external_cap_usd
    if caller_budget + cost > cfg.budget_usd:
        raise ValueError(f"budget: ${caller_budget:.2f} spent + ${cost:.2f} reserved exceeds ${cfg.budget_usd:g}")
    manifests = {}
    for name in ("development", "confirmation"):
        specs = panel_specs(cfg, name)
        text = "".join(json.dumps(s.to_json(), sort_keys=True, separators=(",", ":")) + "\n" for s in specs)
        manifests[name] = hashlib.sha256(text.encode()).hexdigest()
        if output:
            from agentenv_zeroad.train.promotion import write_manifest

            write_manifest(output / f"{name}.jsonl", specs)
    plan = {
        "schema": 1,
        "fingerprint": cfg.fingerprint,
        "required_hours": cfg.required_hours,
        "final_reserve_hours": cfg.final_reserve_hours,
        "starting_total_usd": caller_budget,
        "projected_total_usd": caller_budget + cost,
        "budget_usd": cfg.budget_usd,
        "development_alpha": cfg.alpha / (2 * cfg.max_trials),
        "confirmation_alpha": cfg.alpha,
        "seeds": {"game": cfg.game_seed, "learner": cfg.learner_seed, "analyst": cfg.analyst_seed},
        "manifest_hashes": manifests,
        "quotas": "equal bot/Petra-1/2/3, seats and two civ pairs",
    }
    if output:
        immutable(output / "plan.json", json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return plan


def render_toml(value: Mapping) -> str:
    """Serialize generated run settings without a new deployment dependency."""
    lines = []

    def section(table, prefix):
        for key, v in table.items():
            if v is None or isinstance(v, dict) or (isinstance(v, list) and v and isinstance(v[0], dict)):
                continue
            lines.append(f"{json.dumps(key)} = {json.dumps(v)}")
        for key, v in table.items():
            name = ".".join(json.dumps(k) for k in (*prefix, key))
            if isinstance(v, dict):
                lines.append(f"\n[{name}]")
                section(v, (*prefix, key))
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                for item in v:
                    lines.append(f"\n[[{name}]]")
                    section(item, (*prefix, key))

    section(value, ())
    return "\n".join(lines) + "\n"
