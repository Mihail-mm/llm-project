"""Свежий полный прогон и проверка происхождения артефактов сдачи.

python -m assistant.infra.submission --run
python -m assistant.infra.submission --check
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx

from assistant.infra.cli import MODES, Context, cmd_eval, cmd_eval_extraction
from assistant.infra.config import Settings
from assistant.infra.erp_client import ErpClient
from assistant.infra.indexing import build_index
from assistant.infra.llm import SEED, LLMClient

EXPECTED_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
EXPECTED_EMBED_MODEL = "bge-m3"
REQUIRED = ("graph.json", "communities.json", "index_stats.json", "eval_extraction.json",
            *(f"eval_{mode}.json" for mode in MODES))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_files(root: Path) -> dict[str, str]:
    """Включает код, тесты, зависимости и входные данные; исключает секреты и результаты."""
    paths = [root / name for name in ("pyproject.toml", "uv.lock", ".env.example")]
    for name, pattern in (("src", "*.py"), ("tests", "*.py"), ("erp", "*.py"), ("erp", "*.json"), ("data", "*")):
        paths.extend(path for path in (root / name).rglob(pattern) if path.is_file())
    # Git checkout может менять LF/CRLF; Python читает эти входы как текст.
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in sorted(set(paths)) if path.is_file()
    }


def fingerprint(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def git_revision(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def model_identity(settings: Settings) -> dict:
    if (settings.llm_model, settings.embed_model) != (EXPECTED_MODEL, EXPECTED_EMBED_MODEL):
        raise ValueError("Для финального прогона нужны полный тег Qwen из задания и bge-m3")
    origin = settings.llm_base_url.rstrip("/").removesuffix("/v1")
    with httpx.Client(timeout=10, trust_env=False) as client:
        version = client.get(origin + "/api/version")
        version.raise_for_status()
        tags = client.get(origin + "/api/tags")
        tags.raise_for_status()
    models = {}
    for requested in (settings.llm_model, settings.embed_model):
        matches = [row for row in tags.json()["models"] if row.get("name") in {requested, requested + ":latest"}]
        if len(matches) != 1 or not matches[0].get("digest"):
            raise ValueError(f"Не найдена точная модель с digest: {requested}")
        models[requested] = {key: matches[0].get(key) for key in ("name", "digest", "size", "details")}
    return {"ollama_version": version.json()["version"], "models": models}


def make_run_context(settings: Settings) -> Context:
    llm = LLMClient(
        settings.llm_base_url, settings.llm_model, settings.embed_model,
        cache_dir=settings.artifacts_dir / "llm_cache",
        http=httpx.Client(base_url=settings.llm_base_url.rstrip("/"), timeout=600, trust_env=False,
                          headers={"Authorization": f"Bearer {settings.llm_api_key}"}),
    )
    erp = ErpClient(settings.erp_url, http=httpx.Client(base_url=settings.erp_url, timeout=10, trust_env=False))
    return Context(settings, llm, erp)


def verify_run(root: Path, artifacts: Path) -> list[str]:
    manifest_path = artifacts / "run_manifest.json"
    if not manifest_path.exists():
        return ["Нет run_manifest.json: происхождение и свежесть результатов не подтверждены"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    if manifest.get("status") != "complete":
        errors.append("Полный прогон не завершён")
    if manifest.get("source_fingerprint") != fingerprint(source_files(root)):
        errors.append("Код, зависимости или данные изменились после прогона")
    recorded = manifest.get("artifacts", {})
    for name in REQUIRED:
        if name not in recorded:
            errors.append(f"Нет обязательного результата: {name}")
    if not any(name.startswith("llm_cache/") for name in recorded):
        errors.append("Нет сохранённого кеша модели")
    for name, expected in recorded.items():
        path = (artifacts / name).resolve()
        if not path.is_relative_to(artifacts.resolve()) or not path.is_file() or digest(path) != expected:
            errors.append(f"Артефакт отсутствует или изменён: {name}")
    for model in (EXPECTED_MODEL, EXPECTED_EMBED_MODEL):
        if not manifest.get("runtime", {}).get("models", {}).get(model, {}).get("digest"):
            errors.append(f"Не подтверждена фактическая модель: {model}")
    if manifest.get("response_models") != [EXPECTED_MODEL]:
        errors.append("Ответы генерации не подтверждают требуемую модель")
    return errors


def seed_chat_cache(source: Path, staging: Path, runtime: dict) -> dict:
    """Переносит только ответы той же модели; LLMClient сверяет точный ключ запроса."""
    manifest_bytes = (source / "run_manifest.json").read_bytes()
    previous = json.loads(manifest_bytes)
    if previous.get("runtime") != runtime:
        raise ValueError("Версия Ollama или digest моделей в кеше отличаются от текущих")
    if previous.get("parameters", {}).get("seed") != SEED or previous["parameters"].get("temperature") != 0:
        raise ValueError("Параметры генерации кеша отличаются от текущих")
    copied = {}
    for path in sorted((source / "llm_cache").glob("*.json")):
        if not re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
            raise ValueError(f"Некорректное имя файла кеша: {path.name}")
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        name = "llm_cache/" + path.name
        if previous.get("status") == "complete" and previous.get("artifacts", {}).get(name) != checksum:
            raise ValueError(f"Хеш исходного кеша не совпадает с manifest: {name}")
        response = json.loads(raw)
        if "choices" not in response:
            continue  # Эмбеддинги пересчитываются: в их кеше нет поля model.
        if response.get("model") != EXPECTED_MODEL:
            raise ValueError(f"В кеше ответ другой модели: {path.name}")
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        copied[name] = checksum
    if not copied:
        raise ValueError("В исходном запуске нет пригодных ответов генерации")
    ancestors = {}
    for path in [source / "cache_seed_manifest.json", *sorted(source.glob("cache_seed_ancestor_*.json"))]:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        name = f"cache_seed_ancestor_{checksum}.json"
        (staging / name).write_bytes(raw)
        ancestors[name] = checksum
    (staging / "cache_seed_manifest.json").write_bytes(manifest_bytes)
    return {
        "source_run_id": previous["run_id"], "source_revision": previous["source_revision"],
        "source_fingerprint": previous["source_fingerprint"],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "artifacts": copied,
        "ancestor_manifests": ancestors,
    }


def run_submission(root: Path, settings: Settings, reuse_chat_cache: Path | None = None) -> Path:
    root = root.resolve()
    destination = settings.artifacts_dir.resolve()
    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%dT%H%M%S%fZ")
    staging = destination / ".staging" / run_id
    staging.mkdir(parents=True, exist_ok=False)
    settings = replace(settings, data_dir=settings.data_dir.resolve(), artifacts_dir=staging)
    files = source_files(root)
    manifest = {
        "schema_version": 1, "run_id": run_id, "status": "running", "started_at": started.isoformat(),
        "source_revision": git_revision(root), "source_fingerprint": fingerprint(files), "source_files": files,
        "source_hashing": "text bytes with CRLF normalized to LF",
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {name: importlib.metadata.version(name) for name in
                         ("httpx", "networkx", "numpy", "pydantic", "markdown-it-py")},
        "parameters": {"temperature": 0, "seed": SEED, "confirm_orders": False},
        "cache_policy": "empty_at_run_start; shared_only_within_this_run", "stages": {},
    }
    write_json(staging / "run_manifest.json", manifest)
    try:
        manifest["runtime"] = model_identity(settings)
        if reuse_chat_cache is not None:
            manifest["cache_seed"] = seed_chat_cache(reuse_chat_cache.resolve(), staging, manifest["runtime"])
            manifest["cache_policy"] = "verified_chat_cache_seed; identical_requests_only; embeddings_fresh"
        write_json(staging / "run_manifest.json", manifest)
        with httpx.Client(timeout=10, trust_env=False) as client:
            response = client.get(settings.erp_url.rstrip("/") + "/health")
            response.raise_for_status()
        for stage in ("index", *MODES, "extraction"):
            print(f"Начало этапа: {stage}", flush=True)
            context = make_run_context(settings)
            stage_started = datetime.now(UTC)
            try:
                if stage == "index":
                    build_index(settings, context.llm, log=lambda line: print(line, flush=True))
                elif stage == "extraction":
                    cmd_eval_extraction(SimpleNamespace(), context)
                else:
                    cmd_eval(SimpleNamespace(mode=stage, questions=None, out=None), context)
            finally:
                context.llm._http.close()
                context.erp._http.close()
            manifest["stages"][stage] = {
                "started_at": stage_started.isoformat(), "finished_at": datetime.now(UTC).isoformat(),
                "llm": context.llm.stats.as_dict(),
            }
            write_json(staging / "run_manifest.json", manifest)
        if source_files(root) != files:
            raise ValueError("Исходники изменились во время прогона; результаты нельзя считать финальными")
        if model_identity(settings) != manifest["runtime"]:
            raise ValueError("Модели изменились во время прогона")
        response_models = set()
        for path in (staging / "llm_cache").glob("*.json"):
            cached = json.loads(path.read_text(encoding="utf-8"))
            if "choices" in cached:
                response_models.add(cached.get("model", "unknown"))
        manifest["response_models"] = sorted(response_models)
        for name in ("index_stats.json", "eval_extraction.json", *(f"eval_{mode}.json" for mode in MODES)):
            path = staging / name
            report = json.loads(path.read_text(encoding="utf-8"))
            report["provenance"] = {
                "run_id": run_id, "source_revision": manifest["source_revision"],
                "source_fingerprint": manifest["source_fingerprint"], "runtime": manifest["runtime"],
            }
            write_json(path, report)
        manifest["status"] = "complete"
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        manifest["artifacts"] = {
            path.relative_to(staging).as_posix(): digest(path)
            for path in sorted(staging.rglob("*.json")) if path.name != "run_manifest.json"
        }
        write_json(staging / "run_manifest.json", manifest)
        errors = verify_run(root, staging)
        if errors:
            raise ValueError("; ".join(errors))
        # Manifest публикуется последним: прерванное копирование обнаружится проверкой хешей.
        for name in manifest["artifacts"]:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staging / name, target)
        shutil.copy2(staging / "run_manifest.json", destination / "run_manifest.json")
        print(f"Полный прогон сохранён: {run_id}", flush=True)
        return destination / "run_manifest.json"
    except Exception as exc:
        manifest.update(status="failed", finished_at=datetime.now(UTC).isoformat(), error=type(exc).__name__)
        write_json(staging / "run_manifest.json", manifest)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true")
    action.add_argument("--check", action="store_true")
    parser.add_argument("--reuse-chat-cache", type=Path, metavar="RUN_DIR",
                        help="Кеш ответов из предыдущего запуска на той же модели; все этапы выполняются заново")
    args = parser.parse_args()
    if args.check and args.reuse_chat_cache:
        parser.error("--reuse-chat-cache применяется только с --run")
    settings = Settings.from_env()
    if args.run:
        run_submission(Path.cwd(), settings, args.reuse_chat_cache)
    else:
        errors = verify_run(Path.cwd(), settings.artifacts_dir)
        if errors:
            raise SystemExit("\n".join(errors))
        print("Артефакты полны, модели подтверждены, код и данные совпадают с прогоном.")


if __name__ == "__main__":
    main()
