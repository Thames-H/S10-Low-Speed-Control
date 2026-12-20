# 山猫 S10 · se56pf 训练、导出与仿真复测

本目录可在 Linux 开发机上离线重建 se56pf。包括三轴最后一轮参数训练、起点数据、模型组合、正式权重、MuJoCo 评测与本地 SDK 回放。训练从保留的父策略开始。早期策略的训练历史另见 sd60af 完整开发包。直接运行本目录中的步骤无需另下该包。

[策略权重](models/se56pf.onnx) · [模型参数](models/se56pf.json) · [重建入口](experiments/reproduce.py) · [控制器](s10/control.py) · [指令切换](s10/transition.py) · [离线评测](run_checks.py) · [SDK 来源与版本](sources/sdk-manifest.json)

## 环境和检查

在解压后的目录根部执行。测试环境为 x86-64 Linux 和 Python 3.11。使用 g++、Eigen3 开发头文件、bash、系统解压及校验工具。依赖版本见 [requirements-training.txt](requirements-training.txt) 和 [requirements.txt](requirements.txt)。脚本只访问本地模拟器。构建使用随包的 SDK 运行库，Python 和编译后的 SDK 各自使用配套的 ONNX Runtime。不要把其中一份动态库覆盖到另一份上。

```bash
sha256sum --quiet -c SHA256SUMS
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
export PYTHON="$(command -v python)"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python -m experiments.reproduce build
python test_low_speed.py --policy models/se56pf.onnx -v
python run_checks.py
python run_checks.py --verify
```

如环境已装好依赖，可省略创建环境和安装步骤。只想运行 SDK 仿真时，可以在已装好依赖的干净副本中直接执行 `python run_checks.py --build`。默认在 4 ms 延时下测 10 秒。可用 `python run_checks.py --full` 测 0、4、8 ms 三档，每档 60 秒。复查已有长测使用 `python run_checks.py --full --verify`。

正式对照读取输出中的 `physical_x`、`physical_y`、`physical_yaw` 三行，分别是单独 +0.05 m/s、+0.05 m/s、+0.05 rad/s，另外两项均为零。保留了输入未缩放的 DDS 对照行。本包中的 SDK 将 DDS 输入按轴分别乘 1.5、0.5、0.6。要模拟三个单独的物理目标，输入分别是 (0.0333333, 0, 0)、(0, 0.1, 0)、(0, 0, 0.0833333)。若下游已接收物理单位，不要再做一次缩放。结果位于 `experiments/stage308/se56pf-10/comparison.csv` 或 `experiments/stage308/se56pf-60/comparison.csv`。扭矩是仿真输出，真机温升需另测。

## 从入选参数重新导出

```bash
python -m experiments.reproduce export
cmp rebuild/compact.onnx models/se56pf.onnx
python -m experiments.checkD34 se56pf --base sb75af --out equivalence.json
```

默认在新目录 `rebuild` 组合参数并导出。需要重复运行时用 `--out` 指定不同的空路径。第一条命令核对参数文件、分支压缩前后的动作、两个 ONNX 摘要。最终 ONNX 的 SHA-256 为 `1f7d282b9e676366413d548b73a5a43f3767c84272dba81dac580038da36745f`。最后一条命令单独验证变更范围和低速指令以外的动作。

## 重新训练三个分支

先运行一次上述 `build`，再按顺序执行以下命令。训练只需要 CPU。每条命令都使用独立进程，输出写入 experiments 下的新目录。不要加 Python 的 `-O`，复现步骤依赖数值断言。

```bash
python -m experiments.reproduce train --axis x
python -m experiments.reproduce train --axis y
python -m experiments.reproduce train --axis yaw
python -m experiments.reproduce check
```

每个分支均包含完整训练和短流程两种入口。在任一 `train` 命令后加 `--smoke --workers 2` 可检查短流程。短流程使用较少轨迹，输出不会替代正式参数。相同训练如需重复运行，请换一份干净解压目录，已有实验会保留。依赖版本、CPU 或编译器的浮点差异可能影响长时接触仿真。请以脚本给出的具体差异为准。

| 分支 | 训练源码 | 起点 | 复核行数 | 入选索引，从零开始 |
| --- | --- | --- | ---: | --- |
| 前进 | [corridorE37](experiments/corridorE37.py) | e16a 和三档 SDK 长轨迹 | 18 | e37a 第 10 行 |
| 横移 | [steadyE13](experiments/steadyE13.py) | d81a 和带扰动的 SDK 起步 | 20 | e13a 第 14 行，投影为 e13b 第 16 行 |
| 偏航 | [refineE42](experiments/refineE42.py) | e27a 和成对时序扰动 | 25 | e42a 第 21 行 |

训练使用父版本的切换逻辑，组合导出时在 `s10/transition.py` 中约束前进调整范围。原有的慢速横移、恢复和动作衔接参数从各自的参数文件组合。每个训练命令结束后将全部候选系数与 reference 逐行核对，横移还会检查压缩投影。导出读取已冻结的入选行，避免未完成的训练改写交付模型。若要验证训练结果与导出一致，先确保三轴 `check` 通过，再执行 `export`。

## 适用范围

这些命令不会发送硬件控制指令。仿真结果用于选择候选策略。真机同条件的速度轨迹、越障记录、步态录像和逐关节温度曲线仍是验收所需的证据。随包保留 [SDK 许可证](sources/LICENSE.sdk_deploy)。
