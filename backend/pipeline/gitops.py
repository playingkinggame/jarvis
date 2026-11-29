"""Safe git operations using argument lists only.

Rules enforced here:

* no shell strings, every invocation is a fixed ``list[str]`` run with
  ``shell=False``;
* the token is supplied through git's environment configuration, never in the
  remote URL or in the process arguments;
* force pushes and force ref updates are not exposed;
* branch names, paths and remote URLs are validated before use.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from backend.security import redact_secrets

logger = logging.getLogger(__name__)

GIT_TIMEOUT_SECONDS = 180
_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")
_BAD_BRANCH_CHARS = set(" ~^:?*[\\")
_EMAIL_RE = re.compile(r"^[^@\s]{1,120}@[^@\s]{1,200}$")


class GitError(RuntimeError):
    """A git command failed or was rejected before running."""


@dataclass(frozen=True)
class GitResult:
    """Captured output of a git invocation."""

    returncode: int
    stdout: str
    stderr: str


def validate_branch_name(name: str) -> str:
    """Validate a branch name for local git operations."""
    cleaned = (name or "").strip()
    if not cleaned or cleaned.startswith(("-", "/")) or cleaned.endswith(("/", ".lock", "..")):
        raise GitError("Invalid git branch name")
    if ".." in cleaned or "@{" in cleaned or any(char in _BAD_BRANCH_CHARS for char in cleaned):
        raise GitError("Invalid git branch name")
    if not _BRANCH_RE.match(cleaned) or "//" in cleaned:
        raise GitError("Invalid git branch name")
    return cleaned


def _validate_relative_path(path: str) -> str:
    value = (path or "").replace("\\", "/").strip().lstrip("/")
    if not value or value in {".", ".."} or ".." in value.split("/") or "\x00" in value:
        raise GitError("Invalid repository path")
    return value


def _identity(name: str, email: str) -> tuple[str, str]:
    clean_name = " ".join((name or "").split())[:120]
    clean_email = (email or "").strip()
    if not clean_name:
        raise GitError("A git author name is required")
    if not _EMAIL_RE.match(clean_email):
        raise GitError("A valid git author email is required")
    return clean_name, clean_email


def _auth_env(token: str | None) -> dict[str, str]:
    """Build an environment carrying the token as a git HTTP header."""
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.pop("GIT_ASKPASS", None)
    env.pop("SSH_ASKPASS", None)
    if token:
        credential = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraHeader"
        env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {credential}"
    return env


def _command_name(args: list[str]) -> str:
    """Return the git subcommand, skipping global ``-c key=value`` options."""
    index = 0
    while index < len(args):
        value = args[index]
        if value == "-c" and index + 1 < len(args):
            index += 2
            continue
        if value.startswith("-"):
            index += 1
            continue
        return value
    return args[0] if args else "git"


def _readable_failure(result: GitResult) -> str:
    """Strip git hints and the token from a failed command's output."""
    source = result.stderr or result.stdout or ""
    lines = [
        line.strip().replace("\r", "")
        for line in source.splitlines()
        if line.strip() and not line.lstrip().lower().startswith(("hint:", "warning:"))
    ]
    message = redact_secrets(" ".join(lines[-3:]))[:600]
    return message or f"exit status {result.returncode}"


def run_git(
    args: list[str],
    cwd: Path | str,
    *,
    token: str | None = None,
    timeout: int = GIT_TIMEOUT_SECONDS,
    check: bool = True,
    input_text: str | None = None,
) -> GitResult:
    """Run git with a fixed argument list and no shell.

    Success is decided only by the process return code.  CRLF conversion
    warnings are silenced with ``core.safecrlf=false``; any remaining stderr on
    a successful command is logged at warning level instead of failing.
    """
    if not args or not all(isinstance(arg, str) for arg in args):
        raise GitError("Invalid git arguments")
    if any("\x00" in arg for arg in args):
        raise GitError("Invalid git arguments")
    working_dir = Path(cwd).resolve()
    if not working_dir.is_dir():
        raise GitError("Git working directory does not exist")
    try:
        completed = subprocess.run(
            ["git", "-c", "core.safecrlf=false", *args],
            cwd=str(working_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
            env=_auth_env(token),
            input=input_text,
        )
    except FileNotFoundError as exc:
        raise GitError("Git is not installed or not on PATH. Install Git for Windows and restart.") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {_command_name(args)} timed out after {timeout}s") from exc
    except OSError as exc:
        raise GitError(f"Could not run git: {exc}") from exc

    result = GitResult(completed.returncode, completed.stdout or "", completed.stderr or "")
    command = _command_name(args)
    if result.returncode == 0:
        if result.stderr.strip():
            logger.warning("git %s: %s", command, redact_secrets(result.stderr.strip())[:500])
        return result
    if check:
        raise GitError(f"git {command} failed: {_readable_failure(result)}")
    return result


def git_version() -> str:
    """Return the installed git version string."""
    return run_git(["--version"], Path(".")).stdout.strip()


def is_git_repo(path: Path | str) -> bool:
    """Return True only when ``path`` itself is the work-tree root.

    Checking ``--is-inside-work-tree`` also matches a folder nested inside an
    unrelated parent repository (for example GitPilot's own ``workspace/``
    copies).  Comparing the top level keeps file lists relative to the folder
    being published.
    """
    try:
        result = run_git(["rev-parse", "--show-toplevel"], path, check=False)
    except GitError:
        return False
    if result.returncode != 0 or not result.stdout.strip():
        return False
    try:
        return Path(result.stdout.strip()).resolve() == Path(path).resolve()
    except (OSError, RuntimeError):
        return False


def init_repo(path: Path | str, branch: str = "main") -> None:
    """Initialize a repository with the requested initial branch."""
    target = Path(path).resolve()
    target.mkdir(parents=True, exist_ok=True)
    branch_name = validate_branch_name(branch)
    result = run_git(["init", f"--initial-branch={branch_name}"], target, check=False)
    if result.returncode == 0:
        return
    run_git(["init"], target)
    run_git(["symbolic-ref", "HEAD", f"refs/heads/{branch_name}"], target)


def status_porcelain(path: Path | str) -> str:
    """Return ``git status --porcelain`` output."""
    return run_git(["status", "--porcelain"], path).stdout


def has_staged_changes(path: Path | str) -> bool:
    """Return True when the index differs from HEAD (or has files on an unborn branch)."""
    head = run_git(["rev-parse", "--verify", "HEAD"], path, check=False)
    if head.returncode != 0:
        return bool(run_git(["ls-files", "--cached"], path).stdout.strip())
    result = run_git(["diff", "--cached", "--quiet"], path, check=False)
    if result.returncode == 0:
        return False
    if result.returncode == 1:
        return True
    raise GitError("Could not inspect staged changes")


def has_uncommitted_changes(path: Path | str) -> bool:
    """Return True when the work tree or index has changes."""
    return bool(status_porcelain(path).strip())


def list_project_files(path: Path | str) -> list[str]:
    """Return tracked plus untracked non-ignored paths using git's own rules.

    ``git ls-files --cached --others --exclude-standard`` is the single source
    of truth for a repository, so files ignored by any ``.gitignore`` are never
    offered to the publisher.
    """
    result = run_git(
        ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        path,
        check=False,
    )
    if result.returncode != 0:
        return []
    return [item for item in result.stdout.split("\x00") if item]


def ignored_paths(path: Path | str, files: list[str]) -> set[str]:
    """Return the subset of ``files`` reported by ``git check-ignore``."""
    cleaned = [_validate_relative_path(rel) for rel in files]
    if not cleaned or not is_git_repo(path):
        return set()
    payload = "\x00".join(cleaned) + "\x00"
    result = run_git(
        ["check-ignore", "--stdin", "-z"],
        path,
        check=False,
        input_text=payload,
    )
    if result.returncode not in {0, 1}:
        return set()
    return {item for item in result.stdout.split("\x00") if item}


def stage_files(path: Path | str, files: list[str]) -> list[str]:
    """Stage relative files, dropping anything git ignores (never ``add -f``)."""
    cleaned = [_validate_relative_path(rel) for rel in files]
    if not cleaned:
        return []
    ignored = ignored_paths(path, cleaned)
    if ignored:
        logger.warning(
            "Skipping %d git-ignored path(s): %s",
            len(ignored),
            ", ".join(sorted(ignored)[:8]),
        )
    stageable = [rel for rel in cleaned if rel not in ignored]
    if not stageable:
        return []
    run_git(["add", "--", *stageable], path)
    return stageable


def ensure_gitattributes(path: Path | str) -> bool:
    """Add ``* text=auto`` when the project has no .gitattributes."""
    target = Path(path).resolve() / ".gitattributes"
    if target.exists():
        return False
    target.write_text("* text=auto\n", encoding="utf-8")
    return True


def stage_all(path: Path | str) -> None:
    """Stage every change, including deletions (still respects .gitignore)."""
    run_git(["add", "--all"], path)


def commit(
    path: Path | str,
    message: str,
    *,
    author_name: str,
    author_email: str,
) -> str:
    """Create a commit and return its SHA."""
    clean_message = (message or "").strip()
    if not clean_message or len(clean_message) > 2000:
        raise GitError("A commit message between 1 and 2000 characters is required")
    name, email = _identity(author_name, author_email)
    run_git(
        [
            "-c",
            f"user.name={name}",
            "-c",
            f"user.email={email}",
            "commit",
            "--no-gpg-sign",
            "-m",
            clean_message,
        ],
        path,
    )
    return run_git(["rev-parse", "HEAD"], path).stdout.strip()


def current_branch(path: Path | str) -> str:
    """Return the current branch name."""
    return run_git(["rev-parse", "--abbrev-ref", "HEAD"], path).stdout.strip()


def add_remote(path: Path | str, url: str, *, name: str = "origin") -> None:
    """Add or replace a remote (URL never contains credentials)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"https"} or parsed.hostname != "github.com" or "@" in parsed.netloc:
        raise GitError("Remote URL must be a credential-free https://github.com URL")
    existing = run_git(["remote"], path, check=False).stdout.split()
    if name in existing:
        run_git(["remote", "set-url", name, url], path)
    else:
        run_git(["remote", "add", name, url], path)


def push(
    path: Path | str,
    branch: str,
    *,
    token: str | None = None,
) -> None:
    """Push a branch upstream. Never uses ``--force``."""
    cleaned = validate_branch_name(branch)
    run_git(["push", "--set-upstream", "origin", cleaned], path, token=token)


def clone(
    url: str,
    destination: Path | str,
    *,
    token: str | None = None,
    branch: str | None = None,
) -> None:
    """Clone a GitHub repository into a new directory."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "github.com" or "@" in parsed.netloc:
        raise GitError("Clone URL must be a credential-free GitHub https URL")
    args = ["clone"]
    if branch:
        args.extend(["--branch", validate_branch_name(branch)])
    args.extend(["--", url, str(Path(destination).resolve())])
    run_git(args, Path.cwd(), token=token)


def fetch(path: Path | str, *, token: str | None = None) -> None:
    """Fetch and prune the origin remote."""
    run_git(["fetch", "--prune", "origin"], path, token=token)


def ahead_behind(path: Path | str, branch: str) -> tuple[int, int]:
    """Return ``(ahead, behind)`` relative to ``origin/<branch>``."""
    cleaned = validate_branch_name(branch)
    if not is_git_repo(path):
        return 0, 0
    remote_ref = f"origin/{cleaned}"
    check = run_git(["rev-parse", "--verify", remote_ref], path, check=False)
    if check.returncode != 0:
        return 0, 0
    output = run_git(["rev-list", "--left-right", "--count", f"HEAD...{remote_ref}"], path).stdout
    parts = output.split()
    if len(parts) != 2:
        return 0, 0
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 0, 0


def count_commits(path: Path | str, revision: str = "HEAD") -> int:
    """Return the number of commits reachable from ``revision``."""
    if revision.startswith("-") or ".." in revision:
        raise GitError("Invalid revision")
    output = run_git(["rev-list", "--count", revision], path).stdout.strip()
    try:
        return int(output)
    except ValueError:
        return 0


def repo_url(full_name: str) -> str:
    """Build the canonical HTTPS URL for an ``owner/repo`` pair."""
    owner, _, name = (full_name or "").partition("/")
    if not owner or not name or "/" in name:
        raise GitError("Invalid repository full name")
    return f"https://github.com/{owner}/{name}.git"
