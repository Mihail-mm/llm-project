import json

import pytest

from assistant.infra.submission import (
    EXPECTED_EMBED_MODEL,
    EXPECTED_MODEL,
    REQUIRED,
    digest,
    fingerprint,
    seed_chat_cache,
    source_files,
    verify_run,
    write_json,
)


@pytest.fixture
def completed_run(tmp_path):
    source = tmp_path / "src" / "assistant"
    source.mkdir(parents=True)
    (source / "app.py").write_text("version = 1\n")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    files = source_files(tmp_path)
    for name in (*REQUIRED, "llm_cache/response.json"):
        write_json(artifacts / name, {"test_fixture": True})
    manifest = {
        "status": "complete", "source_files": files, "source_fingerprint": fingerprint(files),
        "runtime": {"models": {name: {"digest": "test-digest"} for name in (EXPECTED_MODEL, EXPECTED_EMBED_MODEL)}},
        "response_models": [EXPECTED_MODEL],
        "artifacts": {name: digest(artifacts / name) for name in (*REQUIRED, "llm_cache/response.json")},
    }
    write_json(artifacts / "run_manifest.json", manifest)
    return tmp_path, artifacts


def test_complete_unchanged_run_is_verified(completed_run):
    root, artifacts = completed_run
    assert not verify_run(root, artifacts)


def test_source_change_invalidates_previous_run(completed_run):
    root, artifacts = completed_run
    (root / "src/assistant/app.py").write_text("version = 2\n")
    assert any("изменились после" in error for error in verify_run(root, artifacts))


@pytest.mark.parametrize("name", ["graph.json", "eval_agent.json", "llm_cache/response.json"])
def test_changed_or_missing_artifact_is_detected(completed_run, name):
    root, artifacts = completed_run
    (artifacts / name).write_text("{}")
    assert any(name in error for error in verify_run(root, artifacts))
    (artifacts / name).unlink()
    assert any(name in error for error in verify_run(root, artifacts))


@pytest.mark.parametrize("field,value", [("status", "failed"), ("response_models", ["qwen3:4b"])])
def test_incomplete_or_wrong_model_run_is_rejected(completed_run, field, value):
    root, artifacts = completed_run
    path = artifacts / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    write_json(path, manifest)
    assert verify_run(root, artifacts)


def test_secrets_are_not_collected_in_source_manifest(tmp_path):
    (tmp_path / ".env").write_text("LLM_API_KEY=do-not-publish")
    (tmp_path / ".env.example").write_text("LLM_MODEL=qwen3")
    assert set(source_files(tmp_path)) == {".env.example"}


def test_checkout_line_endings_do_not_invalidate_source_fingerprint(completed_run):
    root, artifacts = completed_run
    path = root / "src/assistant/app.py"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert not verify_run(root, artifacts)


@pytest.fixture
def partial_cache(tmp_path):
    source, target = tmp_path / "previous", tmp_path / "next"
    target.mkdir()
    runtime = {"ollama_version": "test", "models": {EXPECTED_MODEL: {"digest": "same-model"}}}
    manifest = {
        "status": "running", "run_id": "previous-run", "source_revision": "old-code",
        "source_fingerprint": "old-inputs", "runtime": runtime,
        "parameters": {"seed": 7, "temperature": 0},
    }
    write_json(source / "run_manifest.json", manifest)
    write_json(source / "llm_cache" / ("a" * 64 + ".json"), {
        "model": EXPECTED_MODEL, "choices": [{"message": {"content": "real saved response"}}],
    })
    write_json(source / "llm_cache" / ("b" * 64 + ".json"), {"embedding": [0.1, 0.2]})
    return source, target, runtime


def test_partial_run_seeds_only_identical_model_chat_responses(partial_cache):
    source, target, runtime = partial_cache
    seed = seed_chat_cache(source, target, runtime)
    name = "llm_cache/" + "a" * 64 + ".json"
    assert seed["source_run_id"] == "previous-run"
    assert seed["artifacts"] == {name: digest(source / name)}
    assert (target / name).read_bytes() == (source / name).read_bytes()
    assert not (target / "llm_cache" / ("b" * 64 + ".json")).exists()
    assert digest(target / "cache_seed_manifest.json") == digest(source / "run_manifest.json")


def test_cache_from_different_runtime_is_rejected(partial_cache):
    source, target, runtime = partial_cache
    with pytest.raises(ValueError, match="digest"):
        seed_chat_cache(source, target, {**runtime, "ollama_version": "other"})


@pytest.mark.parametrize("field,value", [("model", "other-model"), ("name", "not-a-cache-key.json")])
def test_wrong_model_or_invalid_cache_key_is_rejected(partial_cache, field, value):
    source, target, runtime = partial_cache
    path = source / "llm_cache" / ("a" * 64 + ".json")
    if field == "name":
        path.rename(path.with_name(value))
    else:
        response = json.loads(path.read_text())
        response[field] = value
        write_json(path, response)
    with pytest.raises(ValueError):
        seed_chat_cache(source, target, runtime)


def test_tampered_completed_cache_is_rejected(partial_cache):
    source, target, runtime = partial_cache
    path = source / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(status="complete", artifacts={"llm_cache/" + "a" * 64 + ".json": "wrong-hash"})
    write_json(path, manifest)
    with pytest.raises(ValueError, match="Хеш"):
        seed_chat_cache(source, target, runtime)


def test_different_generation_parameters_are_rejected(partial_cache):
    source, target, runtime = partial_cache
    path = source / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["parameters"]["seed"] = 42
    write_json(path, manifest)
    with pytest.raises(ValueError, match="Параметры"):
        seed_chat_cache(source, target, runtime)


def test_new_test_file_invalidates_previous_validation_fingerprint(completed_run):
    root, artifacts = completed_run
    (root / "tests").mkdir()
    (root / "tests/test_new_case.py").write_text("def test_new_case():\n    assert True\n")
    assert any("изменились после" in error for error in verify_run(root, artifacts))


def test_repeated_cache_reuse_keeps_ancestor_manifests(partial_cache):
    source, target, runtime = partial_cache
    ancestor = source / "cache_seed_manifest.json"
    write_json(ancestor, {"run_id": "original", "runtime_capture_note": "recorded explicitly"})
    seed = seed_chat_cache(source, target, runtime)
    checksum = digest(ancestor)
    name = f"cache_seed_ancestor_{checksum}.json"
    assert seed["ancestor_manifests"] == {name: checksum}
    assert (target / name).read_bytes() == ancestor.read_bytes()
