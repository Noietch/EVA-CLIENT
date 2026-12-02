"""Copy to agent.local.py and edit for your robot and chosen harness."""

_base_ = ["./_base.py"]

agent = dict(
    harness=dict(
        type="claudecode",  # claudecode | codex | pear
        binary="~/.local/bin/claude",  # Codex: ~/.local/bin/codex. PEAR runs in Python.
        # Codex: https://api.openai.com/v1. Local PEAR: http://127.0.0.1:8000/v1.
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-6",  # Use your provider's model ID. PEAR example: qwen3_8_27b.
        api_key="",  # Fill in the local copy. For unauthenticated local PEAR use "local".
        # For a local Codex login, comment out base_url and api_key and use:
        # auth_file="~/.codex/auth.json",
        # Optional PEAR settings:
        # max_steps=8,
        # max_tokens=4096,
    ),
    log_dir="work_dirs/agent",
    sandbox=dict(enabled=False),  # Linux Bubblewrap for external CLI harnesses.
)

console = dict(initial_tab="manual")

agent_mcp = dict(
    enabled=True,
    port=8765,
    allow_motion=False,
    # Example calibration for the dual YAM with a 0.50 m base spacing.
    pear=dict(
        robot="dual_yam",
        format="bimanual_pose",
        arms=dict(
            left_arm=dict(
                group="left_arm",
                base_xyz_m=[0.0, 0.25, 0.0],
                tool_xyz_m=[0.0, 0.0, -0.1347],
                tool_wxyz=[0.70710678, 0.0, 0.0, -0.70710678],
                gripper_width=[0.0, 9.5],
            ),
            right_arm=dict(
                group="right_arm",
                base_xyz_m=[0.0, -0.25, 0.0],
                tool_xyz_m=[0.0, 0.0, -0.1347],
                tool_wxyz=[0.70710678, 0.0, 0.0, -0.70710678],
                gripper_width=[0.0, 9.5],
            ),
        ),
        cameras=dict(head="cam_high", left_wrist="cam_left_wrist", right_wrist="cam_right_wrist"),
        environment="The origin is midway between the two arm bases. The head camera looks down "
        "at the workspace, and the wrist cameras look along the grippers.",
    ),
)
