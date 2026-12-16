"""Run inside a disposable configured image via its entrypoint.

docker run --rm -i command-agent:latest python3 - < command-agent/scripts/smoke_image.py
"""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

assert os.getuid() != 0
assert "GITEA_TOKEN" not in os.environ
config = Path.home() / ".config/tea/config.yml"
assert config.stat().st_mode & 0o777 == 0o600
logins = json.loads(subprocess.check_output(["tea", "login", "list", "--output", "json"]))
assert len(logins) == 1 and logins[0]["user"] == "Alex"
assert logins[0]["default"] == "true"


def post(route, body):
    request = urllib.request.Request(
        "http://127.0.0.1:3000/" + route,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


# Absolute path: the binary sits outside the agent's PATH on purpose, so a
# bare name no longer resolves inside the image.
server = subprocess.Popen(["/opt/alex/command-agent"], stdout=subprocess.DEVNULL)
try:
    for _ in range(50):
        try:
            with urllib.request.urlopen("http://127.0.0.1:3000/health", timeout=1):
                break
        except OSError:
            time.sleep(0.1)
    result = post("skills", {"action": "lookup", "query": "gitea"})
    assert result["success"] and result["skills"][0]["name"] == "gitea-feature-pr"
    assert "git push -u origin HEAD" not in json.dumps(result)
    skill = post("skills", {"action": "load", "name": "gitea-feature-pr"})
    assert skill["success"] and "git push -u origin HEAD" in skill["content"]

    custom = "/workspace/.agents/skills/gitea-feature-pr/SKILL.md"
    result = post("write", {"path": custom, "content":
        "---\nname: gitea-feature-pr\ndescription: Local override\n---\nLocal body\n"})
    assert result["success"]
    result = post("skills", {"action": "lookup"})
    entries = result["skills"]
    assert entries == [{"name": "gitea-feature-pr", "description": "Local override", "path": custom}]
    refreshed = post("skills", {"action": "load", "name": "gitea-feature-pr"})
    assert refreshed["content"] == "Local body" and refreshed["sha256"] != skill["sha256"]
    assert not post("skills", {"action": "load", "name": "../../etc/passwd"})["success"]
    print("Image smoke test passed: tea login, private config, skill discovery, lazy read, workspace override.")
finally:
    server.terminate()
    server.wait(timeout=5)
