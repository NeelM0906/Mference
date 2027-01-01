#!/usr/bin/env python3
"""Decide the one CI result that main can require.

The workflow's last job runs this whatever happened before it. It passes only
when every job the change's scope needs succeeded and the Mac jobs were skipped
only where the scope says so. Everything it does not recognise fails: a draft,
a missing or failed classifier, another scope, job or result.
"""
import json
import os
import sys

LINUX_ONLY = {"changes": "success", "docs": "success", "test": "skipped", "application": "skipped"}
EXPECTED = {
    "docs": LINUX_ONLY,
    "site": LINUX_ONLY,
    "full": dict.fromkeys(LINUX_ONLY, "success"),
}


def problems(event, draft, needs):
    """Return every reason this run may not count as a pass."""
    if event == "pull_request" and draft != "false":
        return ["this pull request is a draft, so CI has not run; mark it ready for review"
                if draft == "true" else f"unknown draft state {draft!r}"]
    classifier = needs.get("changes", {})
    if classifier.get("result") != "success":
        return [f"the change classifier is {classifier.get('result', 'missing')}"]
    scope = classifier.get("outputs", {}).get("scope")
    if scope not in EXPECTED:
        return [f"unknown scope {scope!r}"]
    found = []
    if event not in ("pull_request", "push") and scope != "full":
        found.append(f"{event!r} must check everything, not the {scope} scope")
    expected = EXPECTED[scope]
    for job in sorted(expected.keys() | needs.keys()):
        want, got = expected.get(job), needs.get(job, {}).get("result", "missing")
        if want is None:
            found.append(f"{job} is not a job this result knows")
        elif got != want:
            found.append(f"{job} is {got}; the {scope} scope needs {want}")
    return found


def main():
    try:
        needs = json.loads(os.environ["NEEDS"])
        found = problems(os.environ["EVENT"], os.environ["DRAFT"], needs)
    except (KeyError, ValueError, AttributeError, TypeError) as error:
        found = [f"unreadable job results: {error!r}"]
    if found:
        print(*(f"::error::{reason}" for reason in found), sep="\n")
        return 1
    print(f"passed, {needs['changes']['outputs']['scope']} scope: "
          + ", ".join(f"{job} {needs[job]['result']}" for job in sorted(needs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
