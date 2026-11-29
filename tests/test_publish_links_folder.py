"""After a successful publish the attached folder must be linked to its repo."""

from __future__ import annotations

from backend.pipeline import project_links, publisher


def test_link_origin_folder_records_repo(tmp_path):
    folder = tmp_path / "jarvis"
    folder.mkdir()
    publisher._link_origin_folder(str(folder), "https://github.com/playingkinggame/jarvis", "main")
    link = project_links.get_link(folder)
    assert link and (link["owner"], link["repo"]) == ("playingkinggame", "jarvis")
    project_links.delete_link(path=folder)


def test_link_origin_folder_ignores_missing_path_or_url(tmp_path):
    publisher._link_origin_folder(None, "https://github.com/a/b", "main")
    publisher._link_origin_folder(str(tmp_path), "", "main")
    assert project_links.get_link(tmp_path) is None


def test_attach_git_creates_dot_git_and_keeps_files(tmp_path, monkeypatch):
    """A folder without .git gets one: init + origin + mixed reset, files untouched."""
    import subprocess

    from backend.pipeline import gitops

    # A "remote" with one commit, served through a local path instead of GitHub.
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    seed.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(seed)], check=True)
    (seed / "a.txt").write_text("hello")
    subprocess.run(["git", "-C", str(seed), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(seed), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        check=True,
    )
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(remote)], check=True)

    folder = tmp_path / "echo"
    folder.mkdir()
    (folder / "a.txt").write_text("hello")
    (folder / "local_only.txt").write_text("keep me")

    monkeypatch.setattr(gitops, "add_remote", lambda p, url, name="origin": gitops.run_git(
        ["remote", "add", name, str(remote)], p, check=False))
    monkeypatch.setattr(gitops, "repo_url", lambda full: "https://github.com/" + full)
    # conftest stubs fetch for every test; this one needs the real thing.
    monkeypatch.setattr(
        gitops, "fetch",
        lambda path, token=None: gitops.run_git(["fetch", "--prune", "origin"], path, token=token),
    )

    problem = publisher.attach_git_to_folder(
        str(folder), "https://github.com/me/echo-ml-web-app", "main", None
    )
    assert problem == ""
    assert (folder / ".git").is_dir()
    assert (folder / "local_only.txt").read_text() == "keep me"
    status = gitops.run_git(["status", "--porcelain"], folder).stdout
    assert "a.txt" not in status  # clean against the published commit
    assert "local_only.txt" in status  # untouched, just untracked
