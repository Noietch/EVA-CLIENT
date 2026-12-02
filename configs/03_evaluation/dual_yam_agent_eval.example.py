"""Dual YAM EEF evaluation with a read-only agent observer."""

_base_ = [
    "../01_deploy/dual_yam/agent.example.py",  # Use agent.local.py to reuse local credentials.
    "./dual_yam_eval.py",
]

agent_mcp = dict(enabled=True, allow_motion=False)
