# Unitree G1：遥操作 → 训练 → 部署

用 PICO VR 遥操作 G1 录制演示数据，用这些数据微调 Ψ₀（Psi-0）模型，再把模型部署回 G1 自主执行任务。

```
1. 遥操作录数据            2. 训练                       3. 部署
PICO + teleop_console  →  转换数据 + 微调 Ψ₀       →    deploy_console
（在 Thor 上录制）         （在 GPU 服务器上）             （Ψ₀ 在 Thor 上控制 G1）
```

## 需要的设备

| 设备 | 作用 |
|---|---|
| Unitree G1 + Dex1 夹爪 | 机器人 |
| Jetson Thor | 运行 SONIC 全身控制器、相机、Ψ₀ 推理 |
| PICO 头显（装 XRoboToolkit） | 遥操作 |
| 你的电脑（Windows / Linux / macOS） | 运行两个图形界面控制台，通过 SSH 控制 Thor |
| GPU 服务器（80GB 显卡） | 训练 |

## 目录

| 文件夹 | 内容 |
|---|---|
| `GR00T-WholeBodyControl/` | SONIC 控制器、遥操作、录数据、**遥操作控制台** `teleop_console/` |
| `Psi0/` | Ψ₀ 模型、数据转换、训练、**部署控制台** `deploy_console/` |
| `Psi0/third_party/GR00T-WholeBodyControl/` | 部署时用的策略客户端 `psi_rtc_sonic_client.py` |

## 第 0 步：安装（只做一次）

把本仓库 clone 到 Thor 和 GPU 服务器上。

**Thor：**
```bash
cd GR00T-WholeBodyControl
python download_from_hf.py            # 下载 SONIC 控制器模型
# 再按 GR00T-WholeBodyControl/README.md 和 docs/ 安装 Docker 镜像、PICO 服务、相机环境
```

**GPU 服务器**（详见 `Psi0/README.md` 的 Installation 部分）：
```bash
cd Psi0
uv venv .venv-psi --python 3.11 && source .venv-psi/bin/activate
GIT_LFS_SKIP_SMUDGE=1 uv sync --group serve --group viz --group psi --index-strategy unsafe-best-match --active
uv pip install flash_attn==2.7.4.post1 --no-build-isolation
cp .env.sample .env                   # 填入你自己的 HF_TOKEN、WANDB_API_KEY、PSI_HOME
```

**你的电脑：** 安装 [uv](https://docs.astral.sh/uv/) 就够了。Windows 也可以直接双击 `run_console.bat`。

## 第 1 步：遥操作，录数据

在你的电脑上打开遥操作控制台：
```bash
uv run GR00T-WholeBodyControl/teleop_console/teleop_console.py
```
在界面里按顺序操作：**连接 Thor → 配置网络 → 启动 PICO → 启动控制器 → 启动夹爪和相机 → 录制**。
数据保存在 Thor 的 `~/sonic_recordings/<数据集名>/` 下。

详细说明：[`GR00T-WholeBodyControl/teleop_console/README.md`](GR00T-WholeBodyControl/teleop_console/README.md)

## 第 2 步：训练

把录好的数据从 Thor 拷到 GPU 服务器，然后在 `Psi0/` 目录下运行：

```bash
source .venv-psi/bin/activate && source .env
export task=<数据集名>

# 1) 转换成 Ψ₀ 的数据格式，并计算统计量
python scripts/data/raw_sonic_to_psi_lerobot.py --data-root=<录制数据目录> \
    --work-dir=data/sonic/lerobot --repo-id=$task --robot-type=g1
python scripts/data/calc_modality_stats.py --task-dir=data/sonic/lerobot/$task
cp data/sonic/lerobot/$task/meta/stats.json data/sonic/lerobot/$task/meta/stats_psi0.json

# 2) 下载预训练模型
python scripts/data/download.py --repo-id=USC-PSI-Lab/psi-model --repo-type=model \
    --remote-dir=psi0/postpre.sonic1.1.unifolm.2609181726.40k \
    --local-dir=.cache/checkpoint/postpre.sonic1.1.unifolm.2609181726.40k

# 3) 微调
DATA_ROOT=data/sonic/lerobot TRAIN_IDS=$task VAL_IDS=$task \
    bash scripts/train/psi0/finetune-real-sonic-psi0-2.8B-sonic1.1-robust.sh $task
```
想单独留出验证集，可以先用 `scripts/data/split_lerobot_train_val.py` 划分，再分别设置 `TRAIN_IDS` 和 `VAL_IDS`。

训练参数的说明：[`Psi0/examples/psi0_for_sonic.md`](Psi0/examples/psi0_for_sonic.md)

## 第 3 步：部署

1. 把训练输出的 run 目录拷到 Thor，保持下面的结构：
   ```
   <run 目录>/
   ├── argv.txt
   ├── run_config.json
   └── checkpoints/ckpt_40000/model.safetensors
   ```
2. 在你的电脑上打开部署控制台：
   ```bash
   uv run Psi0/deploy_console/deploy_console.py
   ```
3. 在 **Settings** 里填好 run 目录，然后按顺序操作：**连接 → 配置网络 → 启动夹爪 → 启动相机 → 启动 Ψ₀ 服务 → 启动控制器 → 输入任务指令 → Stand up → Start policy**。

详细说明：[`Psi0/deploy_console/README.md`](Psi0/deploy_console/README.md)。不用图形界面的手动流程见 [`Psi0/real/SONIC/DEPLOYMENT.md`](Psi0/real/SONIC/DEPLOYMENT.md)。

## 注意

- **安全：** 启动控制器前，机器人必须挂在吊架上。急停用 PICO 上的 A+B+X+Y 或硬件急停按钮。控制台里的 E-stop 只是备用。
- **路径：** 两个控制台的默认路径是原作者机器上的（例如 `/home/tracelab/Lly/...`、`~/Psi0`），第一次使用时请在 **Settings** 里改成你自己的路径。
- **部署设置要和录制时一致：** 部署时用的控制器模型、夹爪类型、相机型号和安装位置都要和录数据时一样。
- **本仓库不包含** checkpoint、数据集、录制数据和虚拟环境。另有一部分没有下载的 Git LFS 资源（机器人 mesh、x86_64 版 unitree_sdk2 等），清单见 [`MISSING_LFS_FILES.txt`](MISSING_LFS_FILES.txt)，需要时从上游 [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) 获取。

## 来源和许可证

本仓库基于 [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) 和 [physical-superintelligence-lab/Psi0](https://github.com/physical-superintelligence-lab/Psi0)。各文件夹沿用原项目的许可证：见 `GR00T-WholeBodyControl/LICENSE`、`GR00T-WholeBodyControl/legal/` 和 `Psi0/LICENSE`。
# Lilly_humanoid
