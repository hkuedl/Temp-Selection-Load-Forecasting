"""Resolve shared backbone/discriminator cache identities for notebook and batch entry points."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from typing import Any


# Apply these settings before importing numerical libraries in both entry points.
# Fix the hash seed independently of the experiment training seed.
FIXED_PYTHONHASHSEED = "0"

REPRO_ENV = {
    "CUDA_VISIBLE_DEVICES": "0",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "NVIDIA_TF32_OVERRIDE": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "TZ": "UTC",
}
_FINGERPRINT_IGNORED_RUNTIME = ("gpu", "platform")
_MANUAL_IDENTITY_NAME = "_cache_manual_upstream_v1.json"
# Output locations and cache controls do not affect upstream training identity.
_UPSTREAM_IGNORED_FLAGS = {"--use_rulecosi", "--force_retrain", "--save_dir"}
_RUNTIME_PACKAGES = (
    "torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "lightgbm",  # Metadata only: preserve historical runtime fingerprints; no model import.
    "rulecosi",
)


def apply_repro_env() -> None:
    """Set deterministic environment variables before importing NumPy or torch.
    Already initialized BLAS/CUDA runtimes cannot be reconfigured through these variables."""
    for key, value in REPRO_ENV.items():
        os.environ[key] = value


def require_pythonhashseed(seed: int | None = None) -> None:
    """Allow an unset hash seed or the fixed value 0; the training seed is independent."""
    del seed
    actual = os.environ.get("PYTHONHASHSEED")
    if actual is None or actual == FIXED_PYTHONHASHSEED:
        return
    raise RuntimeError(
        f"PYTHONHASHSEED={actual!r}，应为 {FIXED_PYTHONHASHSEED!r}。"
        "训练种子用 SEED 单独设置，不必和哈希种子相同。"
    )


def format_arg_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def cache_fingerprint_token(fingerprint: str) -> str:
    """Use the same fingerprint truncation as notebook cache filenames."""
    return "".join(c for c in str(fingerprint) if c.isalnum())[:16] or "manual"


def _is_upstream_ignored(flag: str) -> bool:
    return flag in _UPSTREAM_IGNORED_FLAGS or flag.startswith("--rulecosi_")


def _canonicalize_hparam_text(flag: str, value: Any) -> str:
    """Normalize device aliases to cuda:0 so notebook and batch identities agree."""
    text = value if isinstance(value, str) else format_arg_value(value)
    if flag == "--device":
        return _normalize_device(text)
    return str(text)


# Historical defaults for cache identity only; never passed to model training.
_LEGACY_UNUSED_HPARAM_DEFAULTS = {
    "--disc_batch_size": "128",
    "--disc_dropout": "0.1",
    "--disc_hidden_size": "128",
    "--disc_layers": "2",
    "--disc_lr": "0.001",
    "--disc_num_epochs": "50",
    "--disc_weight_decay": "0.0001",
    "--lgbm_feature_fraction": "0.8",
    "--lgbm_learning_rate": "0.05",
    "--lgbm_max_depth": "-1",
    "--lgbm_min_child_samples": "20",
    "--lgbm_n_estimators": "500",
    "--lgbm_num_leaves": "31",
    "--lgbm_reg_lambda": "1.0",
    "--lgbm_subsample": "0.8",
}


def _legacy_compatible_hparams(hparams: dict[str, Any]) -> dict[str, Any]:
    """Preserve retained experiments' historical hashes after removing unused options.

    These fields are serialization compatibility data, not training options.
    Existing values in stored manifests are kept when reading old caches.
    """
    result = {flag: value for flag, value in hparams.items() if not flag.startswith("--dt_")}
    for flag, value in _LEGACY_UNUSED_HPARAM_DEFAULTS.items():
        result.setdefault(flag, value)
    return result


def upstream_hparams_from_args(args: Any) -> dict[str, str]:
    """Collect upstream training parameters with historical fingerprint compatibility."""
    return _legacy_compatible_hparams({
        f"--{name}": _canonicalize_hparam_text(f"--{name}", value)
        for name, value in vars(args).items()
        if not _is_upstream_ignored(f"--{name}")
    })


def _filtered_stored_hparams(stored: Any) -> dict[str, str] | None:
    """Normalize legacy sidecars and remove known non-training parameters."""
    if not isinstance(stored, dict):
        return None
    return _legacy_compatible_hparams({
        str(flag): _canonicalize_hparam_text(str(flag), value)
        for flag, value in stored.items()
        if not _is_upstream_ignored(str(flag))
    })


def runtime_signature() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for package in _RUNTIME_PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    return {"python": sys.version, "packages": packages}


def cache_files_exist(cache_dir: str | Path, fingerprint: str, model_tag: str, disc_tag: str) -> bool:
    root = Path(cache_dir)
    token = cache_fingerprint_token(fingerprint)
    return (
        (root / f"_cache_backbone_v2_{token}_{model_tag}.joblib").is_file()
        and (root / f"_cache_disc_v2_{token}_{disc_tag}.joblib").is_file()
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _runtime_matches(stored: Any) -> bool:
    """Require matching Python and dependency versions before reusing serialized models."""
    if not isinstance(stored, dict):
        return False
    current = runtime_signature()
    return (
        stored.get("python") == current["python"]
        and stored.get("packages") == current["packages"]
    )


def _manifest_matches_args(manifest: dict[str, Any], args: Any, seed: int) -> bool:
    """Compare upstream parameters in both directions so newly added options cannot be ignored."""
    if int(manifest.get("seed", -1)) != int(seed):
        return False
    if not _runtime_matches(manifest.get("runtime")):
        return False
    return _filtered_stored_hparams(manifest.get("hparams")) == upstream_hparams_from_args(args)


def find_batch_upstream_cache_fingerprint(
    cache_dir: str | Path,
    args: Any,
    seed: int,
    model_tag: str,
    disc_tag: str,
) -> str | None:
    """Find an existing upstream cache referenced by a compatible batch manifest."""
    root = Path(cache_dir)
    for path in sorted(root.glob("rulecosi_*/reproducibility.json")):
        manifest = _read_json(path)
        if not manifest or not _manifest_matches_args(manifest, args, seed):
            continue
        observed = manifest.get("runtime_observed")
        fingerprint = observed.get("upstream_cache_fingerprint") if isinstance(observed, dict) else None
        fingerprint = fingerprint or manifest.get("fingerprint")
        if isinstance(fingerprint, str) and cache_files_exist(
            root, fingerprint, model_tag, disc_tag
        ):
            return fingerprint
    return None


def _manual_identity_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / _MANUAL_IDENTITY_NAME


def write_manual_cache_identity(
    cache_dir: str | Path, args: Any, seed: int, model_tag: str, disc_tag: str
) -> None:
    """Record a verifiable identity for manual caches reused by batch runs."""
    path = _manual_identity_path(cache_dir)
    payload = {
        "schema": 1,
        "seed": int(seed),
        "model_tag": str(model_tag),
        "disc_tag": str(disc_tag),
        "hparams": upstream_hparams_from_args(args),
        "runtime": runtime_signature(),
    }
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


def find_manual_upstream_cache_fingerprint(
    cache_dir: str | Path,
    args: Any,
    seed: int,
    model_tag: str,
    disc_tag: str,
) -> str | None:
    """Return a manual cache only after verifying its identity."""
    path = _manual_identity_path(cache_dir)
    identity = _read_json(path)
    if not identity:
        return None
    if (
        identity.get("schema") != 1
        or identity.get("seed") != int(seed)
        or identity.get("model_tag") != str(model_tag)
        or identity.get("disc_tag") != str(disc_tag)
        or _filtered_stored_hparams(identity.get("hparams")) != upstream_hparams_from_args(args)
        or not _runtime_matches(identity.get("runtime"))
    ):
        return None
    return "manual" if cache_files_exist(cache_dir, "manual", model_tag, disc_tag) else None


def resolve_manual_upstream_cache_fingerprint(
    cache_dir: str | Path,
    args: Any,
    seed: int,
    model_tag: str,
    disc_tag: str,
    fallback: str = "manual",
) -> str:
    """Reuse manual caches only when parameters, seed, and runtime versions match."""
    if find_manual_upstream_cache_fingerprint(cache_dir, args, seed, model_tag, disc_tag):
        return "manual"
    return (
        find_batch_upstream_cache_fingerprint(cache_dir, args, seed, model_tag, disc_tag)
        or fallback
    )


def _normalize_device(value: Any) -> str:
    text = str(value)
    if text == "cuda" or not text.startswith("cuda"):
        return "cuda:0"
    return text


def _normalize_save_dir(value: Any) -> str:
    """Resolve relative paths against the working directory; preserve absolute path strings."""
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    return str((Path.cwd().resolve() / path).resolve())


def flag_map_from_any(run: Any) -> dict[str, Any]:
    """Normalize argparse namespaces and flag dictionaries into a common flag map."""
    if isinstance(run, dict):
        items = run.items()
    else:
        items = [(f"--{name}", value) for name, value in vars(run).items()]
    flags: dict[str, Any] = {}
    for key, value in items:
        flag = str(key)
        if not flag.startswith("--"):
            flag = f"--{flag}"
        if flag == "--device":
            value = _normalize_device(value)
        elif flag == "--save_dir":
            value = _normalize_save_dir(value)
        flags[flag] = value
    return flags


def _canonical_fingerprint_payload(manifest: dict[str, Any]) -> str:
    """Retain experiment-defining fields while excluding runtime observations and cache controls."""
    payload = {
        key: value
        for key, value in manifest.items()
        if key not in {"fingerprint", "upstream_fingerprint"}
    }
    hparams = dict(payload.get("hparams") or {})
    hparams.pop("--force_retrain", None)
    payload["hparams"] = _legacy_compatible_hparams(hparams)
    runtime = dict(payload.get("runtime") or {})
    for key in _FINGERPRINT_IGNORED_RUNTIME:
        runtime.pop(key, None)
    payload["runtime"] = runtime
    payload.pop("runtime_observed", None)
    payload.pop("sources", None)
    payload.pop("inputs", None)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _upstream_cache_canonical_payload(manifest: dict[str, Any]) -> str:
    payload = dict(manifest)
    hparams = dict(payload.get("hparams") or {})
    payload["hparams"] = {
        flag: value
        for flag, value in hparams.items()
        if not _is_upstream_ignored(str(flag))
    }
    return _canonical_fingerprint_payload(payload)


def build_reproducibility_manifest(run: Any, seed: int) -> dict[str, Any]:
    """Build experiment fingerprints from an argparse namespace or flag dictionary."""
    payload = {
        "schema": 1,
        "seed": int(seed),
        "hparams": {
            flag: format_arg_value(value)
            for flag, value in sorted(flag_map_from_any(run).items())
        },
        "runtime": {
            "python": sys.version,
            "packages": runtime_signature()["packages"],
            "deterministic_env": dict(REPRO_ENV),
        },
    }
    payload["fingerprint"] = hashlib.sha256(
        _canonical_fingerprint_payload(payload).encode("utf-8")
    ).hexdigest()
    payload["upstream_fingerprint"] = hashlib.sha256(
        _upstream_cache_canonical_payload(payload).encode("utf-8")
    ).hexdigest()
    return payload


def build_upstream_cache_identity(args: Any, seed: int) -> dict[str, Any]:
    """Identity stored with backbone/discriminator caches and checked before reuse."""
    normalized = flag_map_from_any(args)
    class _Args:
        pass

    holder = _Args()
    for flag, value in normalized.items():
        setattr(holder, flag[2:], value)
    return {
        "schema": 2,
        "seed": int(seed),
        "hparams": upstream_hparams_from_args(holder),
        "runtime": runtime_signature(),
    }


def cache_identity_matches(stored: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(stored, dict):
        return False
    if int(stored.get("schema", -1)) != int(expected.get("schema", -2)):
        return False
    if int(stored.get("seed", -1)) != int(expected["seed"]):
        return False
    if not _runtime_matches(stored.get("runtime")):
        return False
    return _filtered_stored_hparams(stored.get("hparams")) == expected["hparams"]


def _flag_is_true(value: Any, default: bool = False) -> bool:
    """Use argparse-compatible boolean parsing rather than bool("false")."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def _rulecosi_result_dirname(run: Any) -> str | None:
    """Match the rule-directory naming used by both experiment entry points."""
    flags = flag_map_from_any(run)
    if not _flag_is_true(flags.get("--use_rulecosi", False)):
        return None
    method = str(flags.get("--rulecosi_method", "original"))
    conf = float(flags.get("--rulecosi_conf_threshold", 0.5))
    cov = float(flags.get("--rulecosi_cov_threshold", 0.01))
    level = float(flags.get("--rulecosi_confidence_level", 0.25))
    if method == "sequence_consistent+pc":
        prune = _flag_is_true(flags.get("--rulecosi_sc_equivalent_prune", True), default=True)
        return (
            f"sc_pc_v1_a{conf:g}b{cov:g}c{level:g}"
            f"_sel{flags.get('--rulecosi_sc_select_order', 'supp')}"
            f"_eq{int(prune)}_strict_complexity"
        )
    if method == "utility_aware":
        prune = _flag_is_true(flags.get("--rulecosi_sc_equivalent_prune", True), default=True)
        return (
            f"ua_v1_a{conf:g}b{cov:g}c{level:g}"
            f"_sel{flags.get('--rulecosi_sc_select_order', 'supp')}"
            f"_eq{int(prune)}"
        )
    if method == "sequence_consistent":
        prune = _flag_is_true(flags.get("--rulecosi_sc_equivalent_prune", True), default=True)
        return (
            f"sc_v1_a{conf:g}b{cov:g}c{level:g}"
            f"_sel{flags.get('--rulecosi_sc_select_order', 'supp')}"
            f"_eq{int(prune)}"
        )
    return (
        f"rc_a{conf:g}b{cov:g}c{level:g}"
        f"_{flags.get('--rulecosi_rule_order', 'supp')}"
    )


def _stored_manifest_path(cache_dir: str | Path, run: Any) -> Path:
    root = Path(cache_dir)
    tag = _rulecosi_result_dirname(run)
    if tag is None:
        return root / "reproducibility.json"
    return root / f"rulecosi_{tag}" / "reproducibility.json"


def resolve_upstream_cache_fingerprint(
    cache_dir: str | Path,
    args: Any,
    seed: int,
    model_tag: str,
    disc_tag: str,
    manifest: dict[str, Any] | None = None,
) -> str:
    """Prefer compatible existing manual or hashed upstream caches over a new fingerprint.
    This keeps notebook and batch runs on the same trained models."""
    if manifest is None:
        manifest = build_reproducibility_manifest(args, seed)
    manual = find_manual_upstream_cache_fingerprint(
        cache_dir, args, int(seed), model_tag, disc_tag
    )
    if manual is not None:
        return manual

    root = Path(cache_dir)
    expected = _upstream_cache_canonical_payload(manifest)
    paths = [root / "reproducibility.json"]
    paths.extend(sorted(root.glob("rulecosi_*/reproducibility.json")))
    seen: set[Path] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        stored = _read_json(path)
        if not stored or _upstream_cache_canonical_payload(stored) != expected:
            continue
        observed = stored.get("runtime_observed")
        prior = observed.get("upstream_cache_fingerprint") if isinstance(observed, dict) else None
        prior = prior or stored.get("fingerprint")
        if isinstance(prior, str) and prior and cache_files_exist(root, prior, model_tag, disc_tag):
            return prior
    upstream = manifest.get("upstream_fingerprint")
    if isinstance(upstream, str) and upstream:
        return upstream
    return hashlib.sha256(expected.encode("utf-8")).hexdigest()


def resolve_experiment_cache_fingerprint(
    cache_dir: str | Path,
    args: Any,
    seed: int,
    manifest: dict[str, Any] | None = None,
) -> str:
    """Reuse the matching manifest's rule-cache key to avoid unnecessary rule extraction."""
    if manifest is None:
        manifest = build_reproducibility_manifest(args, seed)
    stored = _read_json(_stored_manifest_path(cache_dir, args))
    if stored and _canonical_fingerprint_payload(stored) == _canonical_fingerprint_payload(manifest):
        previous = stored.get("fingerprint")
        if isinstance(previous, str) and previous:
            return previous
    return str(manifest["fingerprint"])
