# 山猫 S10 第二版仿真候选 se56pf

申请同机复测。尚无本版真机位姿、关节温度或步态录像，不能据此判断实机验收结果。第一版公开候选为 [s392a](https://github.com/Thames-H/S10-Low-Speed-Control/tree/fd2e8f1e2a68dba1cd8618e755cbda3b635df6ad)，本页的 sd60af 是开发过程中的对照策略。

**[三轴仿真总表](evidence/comparison/README.md) · [训练和导出](training/README.md) · [se56pf.onnx](training/models/se56pf.onnx) · [编译版 v2 时序说明](TIMING.md)**

| 工况 | 结果 | 复测重点 |
|---|---|---|
| MuJoCo 独立单轴，每轴 320 组 | 960/960 净方向正确，所有连续 1 秒窗口正向 | 随机横移出现非正向 200 ms 窗口的组数从 sd60af 的 2 组增至 4 组 |
| MuJoCo 横移 180 秒 | 三档延迟下最大前后偏移从 8.06 降到 6.41 mm | 对齐外部位姿，检查起步和短时回摆 |
| 配对越障 | 2,044/2,064，保留全部 1,604 组原厂通过项 | [20 组失败项](evidence/obstacles/exceptions.csv)仍需复查，同场地同接近条件对照步态 |
| PhysX 偏航 | 36/36 每个 1 秒窗口正向，36 次均有非正向 200 ms 窗口 | 最低短窗角速度 −0.072665 rad/s，右后髋外展关节扭矩均方根比原厂高 1.327 N·m |
| 20 ms 调度 | 两台开发机上编译版 v2 分别为 0/28,800 跳帧 | 记录机载推理、通信和动作生效时间，核对所有关节在同负载、同初温和同时长下的温升 |

## 如何复核

从当前目录执行以下命令。首条命令用 Python 标准库从汇总记录重建表格并校验模型。第二条检查训练包文件。重新训练、导出和 SDK 仿真另见训练说明。

```bash
python3 -B evidence/comparison/compare.py
(cd training && sha256sum --quiet -c SHA256SUMS)
```

训练从保留的父策略开始，前进、横移、偏航分支分别复核 18、20、25 组参数。仓库提供解包后的训练文件、模型和总表统计输入，未包含完整逐帧验证档案或独立编译运行包。原创部分及候选权重按仓库根目录 [BSD-3-Clause](../LICENSE) 发布。SDK 及依赖的许可见 [SDK 声明](training/sources/LICENSE.sdk_deploy) 和 [ONNX Runtime 目录](training/sources/sdk-ort/)。

模型 SHA-256 为 `1f7d282b9e676366413d548b73a5a43f3767c84272dba81dac580038da36745f`。
