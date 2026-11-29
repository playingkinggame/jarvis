"""GitHub Actions endpoints: workflows, runs, jobs, artifacts and dispatch."""

from __future__ import annotations

from typing import Any

from backend.github_api.client import GitHubClient, get_client, repo_api_path


def _client(client: GitHubClient | None) -> GitHubClient:
    return client or get_client()


def _id(value: Any, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer") from exc
    if number < 1:
        raise ValueError(f"{label} must be a positive integer")
    return number


def _run_path(full_name: str, run_id: Any | None = None, suffix: str = "") -> str:
    base = repo_api_path(full_name, "/actions/runs")
    return base if run_id is None else f"{base}/{_id(run_id, 'run_id')}{suffix}"


def _brief_workflow(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "path": item.get("path"),
        "state": item.get("state"),
        "html_url": item.get("html_url"),
    }


def _brief_run(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "workflow_id": item.get("workflow_id"),
        "event": item.get("event"),
        "status": item.get("status"),
        "conclusion": item.get("conclusion"),
        "head_branch": item.get("head_branch"),
        "head_sha": item.get("head_sha"),
        "run_number": item.get("run_number"),
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
        "html_url": item.get("html_url"),
    }


async def list_workflows(
    full_name: str, *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List workflows in a repository."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, "/actions/workflows")
    )
    if not isinstance(payload, dict):
        return []
    items = payload.get("workflows")
    if not isinstance(items, list):
        return []
    return [_brief_workflow(item) for item in items[: max(1, min(100, limit))] if isinstance(item, dict)]


async def get_workflow(
    full_name: str, workflow_id: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch one workflow (numeric id or file name)."""
    identifier = str(workflow_id or "").strip()
    if not identifier:
        raise ValueError("workflow_id is required")
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, f"/actions/workflows/{identifier}")
    )
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected workflow payload")
    return _brief_workflow(payload)


async def list_workflow_runs(
    full_name: str,
    *,
    workflow_id: Any | None = None,
    branch: str | None = None,
    status: str | None = None,
    event: str | None = None,
    limit: int = 30,
    client: GitHubClient | None = None,
) -> list[dict[str, Any]]:
    """List workflow runs, optionally for one workflow."""
    params: dict[str, Any] = {}
    if branch:
        params["branch"] = branch.strip()
    if status:
        params["status"] = status.strip()
    if event:
        params["event"] = event.strip()
    path = _run_path(full_name) if workflow_id is None else repo_api_path(
        full_name, f"/actions/workflows/{str(workflow_id).strip()}/runs"
    )
    payload = await _client(client).request("GET", path, params=params or None)
    if not isinstance(payload, dict):
        return []
    items = payload.get("workflow_runs")
    if not isinstance(items, list):
        return []
    return [_brief_run(item) for item in items[: max(1, min(100, limit))] if isinstance(item, dict)]


async def get_workflow_run(
    full_name: str, run_id: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Fetch one workflow run."""
    payload = await _client(client).request("GET", _run_path(full_name, run_id))
    if not isinstance(payload, dict):
        raise ValueError("GitHub returned an unexpected workflow run payload")
    return _brief_run(payload)


async def list_run_jobs(
    full_name: str, run_id: Any, *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List jobs for a workflow run."""
    payload = await _client(client).request("GET", _run_path(full_name, run_id, "/jobs"))
    if not isinstance(payload, dict):
        return []
    items = payload.get("jobs")
    if not isinstance(items, list):
        return []
    return [
        {
            "id": item.get("id"),
            "name": item.get("name"),
            "status": item.get("status"),
            "conclusion": item.get("conclusion"),
            "started_at": item.get("started_at"),
            "completed_at": item.get("completed_at"),
            "steps": [
                {"name": step.get("name"), "conclusion": step.get("conclusion")}
                for step in item.get("steps") or []
                if isinstance(step, dict)
            ][:20],
        }
        for item in items[: max(1, min(100, limit))]
        if isinstance(item, dict)
    ]


async def list_run_artifacts(
    full_name: str, run_id: Any, *, limit: int = 50, client: GitHubClient | None = None
) -> list[dict[str, Any]]:
    """List artifacts produced by a workflow run."""
    payload = await _client(client).request(
        "GET", _run_path(full_name, run_id, "/artifacts")
    )
    if not isinstance(payload, dict):
        return []
    items = payload.get("artifacts")
    if not isinstance(items, list):
        return []
    return [
        {
            "id": item.get("id"),
            "name": item.get("name"),
            "size_in_bytes": item.get("size_in_bytes"),
            "expired": item.get("expired"),
            "created_at": item.get("created_at"),
        }
        for item in items[: max(1, min(100, limit))]
        if isinstance(item, dict)
    ]


async def dispatch_workflow(
    full_name: str,
    workflow_id: Any,
    *,
    ref: str,
    inputs: dict[str, Any] | None = None,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Trigger a ``workflow_dispatch`` workflow (write: simulated in DRY_RUN)."""
    identifier = str(workflow_id or "").strip()
    branch = (ref or "").strip()
    if not identifier or not branch:
        raise ValueError("workflow_id and ref are required")
    payload: dict[str, Any] = {"ref": branch}
    if inputs:
        payload["inputs"] = {str(key): value for key, value in inputs.items()}
    await _client(client).request(
        "POST", repo_api_path(full_name, f"/actions/workflows/{identifier}/dispatches"), json=payload
    )
    return {"dispatched": identifier, "ref": branch}


async def cancel_run(
    full_name: str, run_id: Any, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Cancel an in-progress workflow run."""
    await _client(client).request("POST", _run_path(full_name, run_id, "/cancel"))
    return {"cancelled": _id(run_id, "run_id")}


async def rerun_run(
    full_name: str,
    run_id: Any,
    *,
    failed_only: bool = False,
    client: GitHubClient | None = None,
) -> dict[str, Any]:
    """Re-run a workflow run, or only its failed jobs."""
    suffix = "/rerun-failed-jobs" if failed_only else "/rerun"
    await _client(client).request("POST", _run_path(full_name, run_id, suffix))
    return {"rerun": _id(run_id, "run_id"), "failed_only": bool(failed_only)}


async def delete_run(
    full_name: str, run_id: Any, *, client: GitHubClient | None = None
) -> None:
    """Delete a workflow run (destructive: requires approval)."""
    await _client(client).request("DELETE", _run_path(full_name, run_id))


async def workflow_usage(
    full_name: str, *, client: GitHubClient | None = None
) -> dict[str, Any]:
    """Return the billing usage summary for Actions, when permission allows."""
    payload = await _client(client).request(
        "GET", repo_api_path(full_name, "/actions/runs")
    )
    if not isinstance(payload, dict):
        return {"total_count": 0}
    return {"total_count": int(payload.get("total_count") or 0)}
