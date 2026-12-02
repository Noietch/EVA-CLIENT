"""Exercise the sandbox on its supported OS and the explicit error on other hosts."""

import os
import subprocess
import sys

import pytest

from tools.agent.core.sandbox import wrap

pytestmark = pytest.mark.integration


def test_external_sandbox_controls_workspace_files_and_environment(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("host only")
    env = {**os.environ, "EVA_AGENT_API_KEY": "model-key", "PRIVATE_TEST_VALUE": "host only"}
    command = [
        "/bin/sh",
        "-ec",
        'test ! -e "$1"; test -z "${PRIVATE_TEST_VALUE:-}"; '
        'test "$EVA_AGENT_API_KEY" = model-key; echo isolated > proof',
        "sandbox",
        str(outside),
    ]
    if sys.platform != "linux":
        with pytest.raises(RuntimeError, match="Linux and Bubblewrap"):
            wrap(command, env, workspace, {"enabled": True}, tmp_path)
        assert not (workspace / "proof").exists()
        return
    args, child_env = wrap(command, env, workspace, {"enabled": True}, tmp_path)
    subprocess.run(args, env=child_env, check=True, timeout=15)
    assert (workspace / "proof").read_text().strip() == "isolated"
    assert outside.read_text() == "host only"
