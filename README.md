# 山猫 S10 低速运动控制

**[第二版仿真候选 se56pf](v2/README.md)** · [三轴总表](v2/evidence/comparison/README.md) · [训练和权重](v2/training/README.md) · [编译版 v2 时序说明](v2/TIMING.md)

第二版申请真机复测。MuJoCo 独立单轴测试 960/960 组净方向正确，连续 1 秒窗口均正向。PhysX 偏航仍有短时反向，右后髋外展关节扭矩均方根最高比原厂高 1.327 N·m。尚无本版实机验收结果。

下面的说明和根目录复现命令对应[第一版 s392a](https://github.com/Thames-H/S10-Low-Speed-Control/tree/fd2e8f1e2a68dba1cd8618e755cbda3b635df6ad)。第二版复现请从 `v2/` 开始。

## 第一版 s392a

本仓库用于[云深处开源悬赏 1](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336)的仿真复核。模型在 MuJoCo 中能分别响应三条低速指令。横移 10 秒净移动 49.09 cm，最大偏航偏差 3.04°。尚无真机测试、人工步态评分或关节温度记录。

**[候选 ONNX](models/s392a.onnx) · [控制参数](models/s392a.json) · [三轴对照](recorded/comparison.csv) · [逐关节数据](recorded/motors.csv) · [越障汇总](obstacles/summary.json) · [步态与负载](obstacles/paired.csv)**

候选模型的 SHA-256 为 `9cdea394e1929a3d7784e43c022f7c97bef2fa3b22e2c933a093adebb0deb423`。对照模型在 `sources/policy.onnx`。二者都使用 `obs` 单精度 1×57 输入、`actions` 单精度 1×16 输出和 20 ms 控制周期。

![前进、横移、转向和横移偏航的 10 秒对照](response.png)

## 1. 先核对已有记录

在仓库根目录运行，第一条只依赖 Python 3.11 标准库。第二条适用于 Linux。

```bash
python3 verify_results.py
sha256sum -c SHA256SUMS
```

脚本用八条 CSV 的位姿重新计算三轴均速、净运动和短窗口读数。随后检查模型版本和逐场指令摘要，重算越障通过数及提速阶段的角速度指标。这个过程不启动物理仿真。完整复测请参照下文。

## 2. 指令响应

原厂策略和候选策略从相同初姿独立开始，先保持零指令 5 秒，再仅给一轴正向指令 10 秒，其余轴为零。另测零指令。物理步长 1 ms，控制频率 50 Hz。均速包含起步，每帧位移按该时刻的机体方向投影。净运动以给令时的方向为基准。均未扣除静置漂移。

| 物理指令 | 原厂均速 | s392a 均速 | s392a 净运动 | 最慢 1 秒均速 | 最慢 0.2 秒均速 |
|---|---:|---:|---:|---:|---:|
| 前进 0.05 m/s | 0.011518 | 0.049099 | +49.08 cm | 0.040560 | 0.010508 |
| 横移 0.05 m/s | 0.000060 | 0.049088 | +49.09 cm | 0.028098 | −0.004139 |
| 正偏航 0.05 rad/s | −0.004829 | 0.052694 | +30.19° | 0.038733 | −0.038727 |

各行速度单位与首列相同。三条轨迹的每个滑动 1 秒窗口都同向。横移和转向存在短时回摆。横移最大纵向偏移 1.14 cm，最大绝对偏航偏差 3.04°，终点偏航偏差 −0.66°。正转最大平移 3.37 cm。两版单独保持零指令的 10 秒中均后退 16.71 cm，独立静置与运动中撤令应分开评价。

### 策略接口

- 原厂策略与低速分支合并在同一 ONNX 中。低速前进主要控制轮速，横移和转向协调轮速与腿部支撑。控制器使用上帧动作中的轮速与腿部信息持续跟踪支撑相位。起步、停止与提速的切换由 `s10/transition.py` 和 `s10/handover.py` 处理。
- 保留 SDK 观测顺序、动作尺度和完整 float32 上一帧策略输出。将经过换算的关节目标写回动作历史会改变输入。
- 表中的 0.05 是策略收到的物理目标。所用 [SDK 头文件](sources/s10_policy_runner.hpp) 对三个原始通道的增益依次为 1.5、0.5、0.6。对应的归一化输入约为 0.033333、0.10、0.083333，每次只启用其一。直接使用物理单位的接口无需重复缩放。
- 用于确认复核对象的文件为 `models/s392a.onnx`。官方 SDK 代码中的原厂模型位置为 `src/S10_sdk_deploy/policy/policy.onnx`。本仓库只提供离线仿真与分析，无真机通信流程。

## 3. 在 CPU 上重新运行平地仿真

推荐 Linux x86-64 与 Python 3.11。记录环境为 MuJoCo 3.3.7、ONNX Runtime 1.32.0、NumPy 1.26.0。其余依赖锁定在 `requirements.txt`。从干净目录开始，确保 `run-flat` 尚不存在。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export S10_RUNTIME=python
python compare_s10.py --out run-flat
python compare_s10.py --out run-flat --verify
```

对照 `run-flat/comparison.csv` 与 `recorded/comparison.csv`。第一条仿真命令会生成新的 NPZ 和 CSV，第二条按新轨迹逐帧复核推理和指标。已存档的 `recorded/` 只含 CSV 和汇总 JSON，其中的 NPZ 校验值供追溯。不同处理器或推理库可能出现浮点差异。

## 4. 越障复测

下列场景已用于开发。每对试验使用相同的指令、障碍及初始化条件。固定组另有 2 条平地切换轨迹，均不计入 252 个障碍场景。提速组由 48 组工况、3 个单轴方向与 3 类障碍组合而成。同一组内的试验共享工况。

| 场景 | 原厂 | s392a | 丢失原厂通过项 |
|---|---:|---:|---:|
| [固定障碍](obstacles/stage392/s392a-terrain/summary.json) | 231/252 | 233/252 | 0 |
| [低速后提速](obstacles/stage392/s392a-approach/summary.json) | 357/432 | 432/432 | 0 |

使用同一虚拟环境及 Linux 下支持 C++17、OpenMP 的 g++。编译部分生成本地 MuJoCo 批处理库。以下命令从项目根目录执行，结果写入 `experiments/` 下的新目录，不要覆盖之前的复测结果。

```bash
export S10_RUNTIME=python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=python bash build.sh
python -m s10.protocol --policy models/s392a.onnx --workers 4 \
  --dense --transfers add --timing --recheck --spacing \
  --out experiments/stage392/s392a-terrain
python -m s10.approach --policy models/s392a.onnx --workers 4 \
  --blocks 48 --seed 359157 --out experiments/stage392/s392a-approach
python -m experiments.transfer310 --tag s392a --out run-paired
```

比较 `run-paired/summary.json` 的 `counts` 与已存档的 `obstacles/summary.json`。逐场通过判定见 `s10/protocol.py` 的 `rollout`，包括直立、末秒越线、横向界限和高度。脚本只评估仿真通过情况。

### 需要实机复核的差异

| 提速组对照口径 | 配对场次 | 提速首秒角速度指标变化 | 提速 7 秒角速度指标变化 |
|---|---:|---:|---:|
| 两版均通过 | 357 | +11.48% | −2.20% |
| 两版均保持直立 | 432 | +8.95% | +18.90% |

每场先计算横滚和俯仰角速度的平方和，按时间取平均后开平方，再比较场间均值。首秒包含在 7 秒中。75 场只有候选通过，两版经历的接触过程不同。单项角速度无法评价完整步态的平顺性和观感。

三条标准平地单轴试验中，各关节全段力矩均方根均未超过原厂。其他地形和短窗口内部分关节可能更高。请在同机、同载荷、相近初温和等时长下记录逐关节温升与峰温。另请重点复核横移时轮部是否拖地、偏航、短时回摆、静置漂移，以及提速瞬间的步态变化。

## 5. 权重导出与训练范围

复核本版本请从冻结的 [s392a 参数](models/s392a.json) 和 `models/prior/inverse7.pt` 开始。用上面的 Python 3.11 环境执行以下命令。两次基线脚本会生成导出校验用的观测。重建脚本检查输出哈希，要求 `rebuilt` 尚不存在。

```bash
python -m pip install -r requirements-training.txt
python baseline.py --extended --trace --out results/official-flat
python baseline.py --policy models/s392a.onnx --extended --trace --out results/final-flat
python rebuild.py --policy models/s392a.onnx --out rebuilt \
  --traces results/official-flat results/final-flat
```

训练相关代码包括 `s10/data.py` 的仿真数据生成、`s10/train_inverse.py` 的逆动力学先验拟合及 `s10/search.py` 的分轴参数搜索。导出使用 `s10/export.py` 和 `s10/branch.py`。本版保留控制器生成时实际采用的 `control.py`、`transition.py`、`handover.py` 和 `roll_support.py`。装配配置与候选表来源哈希见 `experiments/s392a.json`。

### 从候选表还原装配参数

安装训练依赖并完成上文的 `bash build.sh` 后，可用下列命令还原参数。这里的 `experiments/s302a.json` 是装配起点，评测统一使用 `models/s392a.onnx`。候选下标从零开始。

```bash
python -m s10.assemble --base experiments/s302a.json \
  --forward experiments/bench333.json 0 --lateral experiments/bench333.json 37 \
  --turn experiments/bench343.json 103 --recovery experiments/merge390.json 0 \
  --out reassembled/s392a.json
cmp reassembled/s392a.json experiments/s392a.json
```

### 可选的先验训练

先验重训需 1 张可见的 CUDA GPU。下面使用本机可见设备编号 0 举例。脚本中的 `S10_CARD=7` 用于选择宽度 96 和对应随机种子。训练集来自 131,072 个四腿构型，每条腿提供一个样本。共 524,288 个样本，491,520 个训练、32,768 个验证。重训输出单独保存。

```bash
python -m s10.data --samples 131072 --seed 6007 --out experiments/inverse.npz
CUDA_VISIBLE_DEVICES=0 S10_CARD=7 python -m s10.train_inverse \
  --data experiments/inverse.npz --steps 24000 --batch 8192 --out run-prior
```

本包提供冻结参数、先验、导出和复测路径。没有收录历次候选搜索的全部中间表、开发环境及人工筛选过程。先验重训本身无法重建最终控制器。这里的复核目标是固定版本的行为和对照记录。完整重新训练、重新导出和新环境端到端构建仍需复核。

## 6. 许可与来源

本项目的原创代码和候选权重按 [BSD-3-Clause](LICENSE) 发布。候选模型内含原厂策略，使用或再分发时请一并保留[原厂许可和版权声明](sources/LICENSE.sdk_deploy)。

原厂权重、模型网格与 SDK 参考代码来自 [DeepRoboticsLab/sdk_deploy](https://github.com/DeepRoboticsLab/sdk_deploy) 的 `aebe93a7db39ecfec01af40ba269b8456b733d94` 版本。参见 [SDK 资源清单](sources/sdk-manifest.json)、[赛道校验值](sources/track.sha256)及[第三方许可](sources/LICENSE.sdk_deploy)。这些许可说明随原始资源保留。
