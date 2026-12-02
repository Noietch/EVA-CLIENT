[← 返回 README](../../README_zh.md) ｜ [English](../en/agent.md)

# Agent、机器人 MCP 与 PEAR

EVA-CLIENT 提供本机 Streamable HTTP MCP。用 `eva agent` 可以选择 Codex、Claude Code，或直接运行 PEAR 训练出的模型。一次启动只使用 `agent.harness.type` 指定的运行方式。

## 下载与配置

在 EVA-CLIENT 仓库根目录执行。需要 Python 3.11 和 uv，已有 Python 3.11 的 `.venv` 时从第二行开始。[安装环境](installation.md)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[agent]'
cp -n configs/01_deploy/dual_yam/agent.example.py configs/01_deploy/dual_yam/agent.local.py
```

示例默认启用 Claude Code。在本机副本的 `agent.harness` 中填写 `api_key`，并核对 `base_url` 和 `model`。切换 Codex 或 PEAR 时，在同一处修改 `type` 和服务参数，文件中的注释给出了可选值。[部署配置示例](../../configs/01_deploy/dual_yam/agent.example.py)

按 `agent.harness.type` 选择下列一种。Codex 和 Claude Code 的二进制装在运行 EVA 的机器上。PEAR 使用本机 Python 客户端，模型权重下载到提供推理服务的 GPU 机器。

### Codex

以下命令按本机操作系统和 CPU 选择官方原生发行包，解压到 `~/.local/bin/codex` 并打印版本。[官方发行包](https://github.com/openai/codex/releases/latest)

```bash
(
  set -eu
  case "$(uname -s)/$(uname -m)" in
    Darwin/arm64)   target=aarch64-apple-darwin ;;
    Darwin/x86_64)  target=x86_64-apple-darwin ;;
    Linux/aarch64)  target=aarch64-unknown-linux-musl ;;
    Linux/x86_64)   target=x86_64-unknown-linux-musl ;;
    *) uname -sm >&2; exit 1 ;;
  esac
  download_dir=$(mktemp -d)
  trap 'rm -rf "$download_dir"' EXIT
  asset="codex-$target"
  curl -fL --retry 2 "https://github.com/openai/codex/releases/latest/download/$asset.tar.gz" -o "$download_dir/codex.tar.gz"
  tar -xzf "$download_dir/codex.tar.gz" -C "$download_dir" "$asset"
  mkdir -p "$HOME/.local/bin"
  install -m 755 "$download_dir/$asset" "$HOME/.local/bin/codex"
  "$HOME/.local/bin/codex" --version
)
```

使用 ChatGPT 账号时，在运行 EVA 的电脑上通过 Codex 登录并将凭据保存为文件。默认路径为 `~/.codex/auth.json`。如果设置过 `CODEX_HOME`，文件位于该目录。

```bash
~/.local/bin/codex -c 'cli_auth_credentials_store="file"' login
~/.local/bin/codex -c 'cli_auth_credentials_store="file"' login status
```

把本机配置中 `agent` 下的 `harness` 替换为以下内容，并将 `model` 改为你的账号可用的模型。

```python
harness=dict(
    type="codex",
    binary="~/.local/bin/codex",
    model="gpt-5.4",
    auth_file="~/.codex/auth.json",
),
```

配置里只填文件路径，支持绝对路径、以 `~` 开头的路径以及相对于当前配置文件的路径。每个任务开始时，EVA 都会读取最新的登录信息，为 Codex 内置的 OpenAI 服务创建私有临时会话。凭据续期由本机 Codex 管理。会话过期时，用 Codex 重新登录，再运行任务即可。

使用兼容 Responses 的模型服务时，将 `auth_file` 换成 `api_key` 和 `base_url`，填写服务商的模型 ID 和地址，例如 `https://api.openai.com/v1`。

### Claude Code

官方安装器会下载与本机匹配的稳定版。下列命令完成安装并显示版本。[官方安装说明](https://code.claude.com/docs/en/setup)

```bash
(
  set -eu
  installer=$(mktemp)
  trap 'rm -f "$installer"' EXIT
  curl -fsSL --retry 2 https://claude.ai/install.sh -o "$installer"
  bash "$installer" stable
  "$HOME/.local/bin/claude" --version
)
```

在已被 Git 忽略的 `configs/01_deploy/dual_yam/agent.local.py` 中编辑 `agent`。使用自建网关时，将下方地址替换为支持 Anthropic Messages 的服务根地址，CLI 会追加 `/v1/messages`。模型和 Key 填该网关提供的值。

```python
agent = dict(
    harness=dict(
        type="claudecode",
        binary="~/.local/bin/claude",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-6",
        api_key="YOUR_API_KEY",
    ),
)
```

`binary` 可以是 PATH 中的命令、绝对路径或相对配置文件的路径。一次运行只读取所选 harness 的模型连接参数。原生 PEAR 的权重下载与服务启动命令见下文“运行 PEAR 训练出的模型”。

## 启动和验证

示例使用 fake dual YAM，观测端口为 5555，动作端口为 5556。

在两个终端中，从仓库根目录分别运行：

```bash
.venv/bin/python -m examples.hardware.fake_common dual_yam \
  --dynamics-mode direct \
  --obs-endpoint tcp://127.0.0.1:5555 \
  --action-endpoint tcp://127.0.0.1:5556
```

```bash
EVA_WORKSTATION_PATH="$PWD/work_dirs/agent-fake-hardware.yaml" \
  .venv/bin/eva --config configs/01_deploy/dual_yam/agent.local.py --headless
```

在第三个终端检查工具列表，再运行只读任务：

```bash
.venv/bin/eva agent --config configs/01_deploy/dual_yam/agent.local.py --check
.venv/bin/eva agent --config configs/01_deploy/dual_yam/agent.local.py \
  "调用 get_info 和 get_observation，报告机器人类型、关节状态和可用相机。"
```

`--check` 检查 CLI 版本、MCP 工具列表以及已配置的 Codex 登录文件。正式运行任务时，EVA 才会向模型发送请求。

试跑运动时，在本机配置中将 `agent_mcp.allow_motion` 改为 `True`，重启 EVA，然后在下发任务前选择 MANUAL 模式。上述 headless 启动方式可执行以下命令：

```bash
.venv/bin/python examples/control_channel/eva_ctl.py cmd web:select_mode:manual
```

在界面运行时，也可通过 DEVICE 页的手动控制进入 MANUAL。MCP 使用 EVA 当前连接的通信层发送动作，fake 节点和物理机器人共用该路径。接真机时，按[快速开始](quick-start.md)配置设备和相机，并始终可以通过设备的物理急停停止运动。

## 在评测中查看机器人

评测示例沿用 `dual_yam_eval.py` 的策略、任务和评分设置，并开启只读 MCP。在一个终端启动评测，在另一个终端使用部署时填好的 `agent.local.py` 连接同一个 MCP 端口，即可在 EVAL 运行时查询状态和相机。[评测配置示例](../../configs/03_evaluation/dual_yam_agent_eval.example.py)

```bash
.venv/bin/eva --config configs/03_evaluation/dual_yam_agent_eval.example.py
.venv/bin/eva agent --config configs/01_deploy/dual_yam/agent.local.py --check
```

## 查看运行记录

任务启动时会打印日志目录。默认写入 `work_dirs/agent/<harness>/<UTC 时间>-<ID>/`，可在 `agent.log_dir` 修改：

| 文件 | 内容 |
| --- | --- |
| `run.json` | harness、模型、任务、开始和结束时间、退出状态 |
| `events.jsonl` | 按时间追加的 harness 原始事件、PEAR 请求及执行事件 |
| `trajectory.json` | 模型消息、调用及动作结果，供运行结束后复盘 |
| `usage.json` | 模型接口实际返回的 token 用量 |
| `observations/` | PEAR 每轮提交的 JPEG 和轨迹中的相对路径引用 |

启动器会对终端输出和运行日志中的 API Key、Codex 登录令牌做脱敏处理。任务文本、相机画面和模型响应会保存在本机日志目录。

## 用沙盒启动外部 harness

Linux 可为 Codex 和 Claude Code 启用 Bubblewrap。在 Ubuntu 或 Debian 运行以下命令。

```bash
sudo apt-get update
sudo apt-get install bubblewrap
bwrap --version
```

然后在所选本机配置的 `agent` 中启用沙盒。

```python
agent["sandbox"] = dict(enabled=True)
```

如果 CLI 从自定义目录加载 Node 或附属文件，将 `agent.sandbox.runtime_dir` 指向独立的运行时安装目录。优先用官方发行的原生可执行文件。启用后，`--check` 会在沙盒内运行当前 harness 的 `--version`，可提前发现主机禁用用户命名空间或运行时缺文件的问题。

Bubblewrap 提供独立的挂载、进程和 IPC 命名空间。子进程得到独立可写工作目录和只读系统运行时，并共享主机网络以连接本机 MCP 和模型端点。原生 `pear` 在 EVA Python 进程内运行。 [Bubblewrap 文档](https://manpages.debian.org/testing/bubblewrap/bwrap.1.en.html)

## MCP 工具

端点默认为 `http://127.0.0.1:8765/mcp`。其他支持 Streamable HTTP MCP 的客户端可直接连接此地址。端口只监听本机。模型服务认证使用所选 harness 的 API Key 或 Codex 登录文件。

| 工具 | 行为 |
| --- | --- |
| `get_info()` / `info()` | 返回机器人类型、模式、运动授权、完整关节顺序、MANUAL 目标范围及相机键。配置了 PEAR 时还返回动作格式和相机映射 |
| `get_observation(cameras=[], state_format="joint")` | 返回测量关节位置，指定相机时同时返回 JPEG。完成 PEAR 机型配置后支持 `state_format="pear"` |
| `move(actions=[qpos])` | 发布 1–32 行绝对关节目标。每行包含全部关节及夹爪，顺序和单位见 `get_info` |
| `move(pear_delta=...)` | 按当前机型的 PEAR 动作格式执行末端增量和夹爪指令 |
| `stop()` | 停止当前 MCP 运动的后续发布，保留最后下发的设定值 |

`move` 要求 MANUAL 空闲、遥操作停用且关节反馈新鲜。所有目标经过校验后，由 EVA 手动控制流程插值发布。`status="published"` 表示发布完成，响应同时附带测量关节状态供核对。`move` 使用关节插值，执行前应确认路径空间。

## 运行 PEAR 训练出的模型

PEAR 训练得到的模型使用相机图像和机器人状态生成一轮末端增量。EVA 的 `pear` 运行方式解析该 JSON 动作，通过当前机器人的运动学和 MCP 下发，再重新读取观测。支持单臂 `single_arm_pose` 和双臂 `bimanual_pose`。

在受支持的 Linux GPU 主机上，下面的 RTX 5090 示例下载官方 NVFP4 主模型和配套的 DFlash2 草稿模型，再启动 vLLM 服务。GB300 和 RTX PRO 6000 分别使用 `GPU=gb300` 和 `GPU=rtxpro6000`。两个下载合计约 25 GB，另需预留环境和缓存空间。[官方部署说明](https://github.com/mit-han-lab/pear/tree/main/examples/models/qwen3_8_27b_pear/deploy)

```bash
git clone https://github.com/mit-han-lab/pear.git
cd pear
export WORK_DIR="$PWD/work"
export MODEL="$WORK_DIR/models/pear-fast-nvfp4"
export DRAFT="$WORK_DIR/models/pear-dflash2"
export RUN="$WORK_DIR/runs/server"
export GPU=rtx5090
uvx --from huggingface-hub hf download mit-han-lab/Qwen3.8-27B-PEAR-Fast-NVFP4 --local-dir "$MODEL"
uvx --from huggingface-hub hf download mit-han-lab/Qwen3.8-27B-PEAR-DFlash2 --local-dir "$DRAFT"
bash scripts/install.sh server
bash examples/models/qwen3_8_27b_pear/deploy/run_server.sh
```

服务启动后，在 GPU 主机上用另一个终端查询模型 ID。EVA 与 GPU 分开部署时，从 EVA 访问时将 `127.0.0.1` 换成 GPU 主机地址。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

使用自己训练的 checkpoint 时，在原 PEAR 训练环境中设置训练时的 `WORK_DIR`，执行导出命令，再将上述 `MODEL` 指向导出目录，选择与模型及精度匹配的 GPU 预设和草稿模型。[训练与导出](https://github.com/mit-han-lab/pear/blob/main/docs/getting_started/quickstart.md)

```bash
bash scripts/export_checkpoint.sh /path/to/ckpt/global_step_100 /path/to/exported-model
```

1. 在 EVA 的本机配置中选择 PEAR。把 `base_url` 指向模型服务的 `/v1` 地址；开放的本地 vLLM 服务可填 `api_key="local"`。保留样例的 `agent_mcp.pear`，并按实际机型校准。把现有 `agent_mcp` 里的 `allow_motion` 改为 `True`。

   ```python
   agent = dict(
       harness=dict(
           type="pear",
           model="qwen3_8_27b", api_key="local",
           base_url="http://127.0.0.1:8000/v1", max_steps=8, max_tokens=4096,
       ),
   )
   ```

2. 启动 EVA、选择 MANUAL，再从同一配置提交任务：

   ```bash
   .venv/bin/eva agent --config configs/01_deploy/dual_yam/agent.local.py \
     "Move the left gripper a short distance upwards."
   ```

EVA 每轮传入实测末端位姿、夹爪开度和选中的 JPEG 相机图像。位置增量用厘米，角度用弧度。双臂使用固定轴 XYZ 角度，单臂使用 pitch 和 roll，保持第三个角度。夹爪 `width` 增量以正、负、零分别指定开、合、保持。模型输出全零、达到 `max_steps` 或出现请求及动作错误时结束。

### 配置其他机器人

将配置文件的 `_base_` 指向所选机器人的部署预设。然后替换 `agent_mcp.pear`。以下是单臂
UR5e 的字段示例，坐标旋转和夹爪开度需按实际工作站校准：

```python
agent_mcp = dict(
    enabled=True,
    allow_motion=True,
    pear=dict(
        robot="ur5e",
        format="single_arm_pose",
        arms=dict(arm=dict(group="arm", gripper_width=[0.0, 9.5])),
        cameras=dict(wrist="cam_wrist"),
        environment="The wrist camera moves with the gripper.",
    ),
)
```

- `robot` 必须与 EVA 当前运行的机器人类型一致。机型需有 EVA 的正逆运动学，列入映射的臂需启用。
- `arms` 用模型的部件名映射 EVA 的执行器组。单臂使用 `arm`；双臂使用 `left_arm` 和 `right_arm`。可通过 `get_info` 查询组名和相机键。
- 每臂的 `base_xyz_m` 和 `base_wxyz` 将 EVA FK 的参考系映射到模型工作站坐标系。`tool_xyz_m` 和 `tool_wxyz` 定义从 EVA 末端到模型工具帧的偏移，四元数顺序为 wxyz。省略时使用单位变换。双 YAM 样例的两臂基座偏移为 ±0.25 m，其他工作站请按实测或标定结果填写。单臂格式以工具帧 +Z 为指向轴。
- `gripper_width` 填模型看到的 [闭合, 打开] 标度，与设备的原生命令范围分别配置。`cameras` 从模型看到的标签映射到 EVA 相机键，至少保留一路有效相机。
