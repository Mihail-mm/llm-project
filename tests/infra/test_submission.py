import json

import pytest

from assistant.infra.submission import (
    EXPECTED_EMBED_MODEL,
    EXPECTED_MODEL,
    REQUIRED,
    digest,
    fingerprint,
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
