"""Sensitive path and secret detection tests (no real credentials used)."""

from __future__ import annotations

from backend.pipeline.sensitive import (
    find_secret_in_text,
    is_sensitive_path,
    safe_scan_summary,
)


def test_env_files_are_blocked():
    assert is_sensitive_path(".env")
    assert is_sensitive_path("config/.env.local")
    assert is_sensitive_path("deploy\\secrets.json")
    assert is_sensitive_path("certs/server.pem")


def test_example_env_is_not_blocked():
    assert is_sensitive_path(".env.example") is None
    assert is_sensitive_path(".env.sample") is None


def test_normal_source_files_are_allowed():
    assert is_sensitive_path("src/main.py") is None
    assert is_sensitive_path("README.md") is None
    assert is_sensitive_path("package.json") is None


def test_private_key_block_detected():
    text = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow...\n-----END RSA PRIVATE KEY-----"
    assert find_secret_in_text(text) == "private key block"


def test_aws_key_detected():
    # Assembled at runtime so no credential-shaped literal lives in the repo.
    fake = "AKIA" + "ABCDEFGHIJKLMNOP"
    assert find_secret_in_text(f"key = {fake}") == "AWS access key"


def test_github_token_detected():
    fake = "ghp_" + "a" * 36
    assert find_secret_in_text(fake) == "GitHub token"


def test_plain_text_is_clean():
    assert find_secret_in_text("def add(a, b):\n    return a + b\n") is None


def test_safe_scan_summary_drops_sensitive_names():
    summary = safe_scan_summary(
        {"name": "demo", "top_level": ["src", ".env", "README.md"], "entry_points": ["secrets.json", "main.py"]}
    )
    assert ".env" not in summary["top_level"]
    assert "secrets.json" not in summary["entry_points"]
    assert "src" in summary["top_level"]
    assert "main.py" in summary["entry_points"]
