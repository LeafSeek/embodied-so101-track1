# B · Lift 与抓取模块

**你负责的结果** 是右臂在随机初始区抓住边长 3 cm 的红块并使块底高于桌面至少 5 cm。读 docs/interfaces.md 中的区域、双侧接触判据和弧度接口。目录 tasks/lift/ 由你维护。

```sh
uv run --locked python -m project.evaluate --task lift --seed 0 --episodes 2
uv run --locked python -m project.evaluate --task lift --policy tasks.lift.expert:act --seed 1000 --episodes 20 --out runs/lift-expert.json
```

当前 main 已含 A 的校准适配器。初次开发可运行 `git switch -c lift/expert`，从已有环境开始写本任务的专家；先独立用 `uv run --locked python -m project.evaluate --task lift --visual-policy ridge --seed 1000 --episodes 1` 验证公共视觉链路。新视觉策略用 `--visual-policy tasks.lift.policy:Policy`；参数协议见 [交接页](../platform/local.md)。

第一条现在可运行。第二条在新建 expert.py 后验收。先用 seed 0 观测 env.data.body("red").xpos 和 right_gripper_frame_link，调通预抓取 → 对准 → 双侧夹持 → 垂直抬升。可从末端位置雅可比与阻尼最小二乘 IK 起步，位置目标经 joint range 限幅。在 step 推进物理，记录动作、接触和方块最低点；保存实际轨迹。

**12/3–9 首个 PR** 交 expert.py、可加载的最小轨迹、20 个独立种子的全部结果、典型成功/失败帧。检查空中无抓取、只顶起方块、未达高度均不计成功。目标 >10/20；遇到失败按夹空、打滑、不可达归类。把可用的抓取子程序交 C/D 复用；他们可先独立开发。

**12/10–16** 在相同初态比较专家与 A 提供的视觉策略，提交仅用 RGB、指令和本体的闭环结果；再测未见初始区扰动。真机时负责 Lift 的校准确认、实际次数和视频。

**共同项目** 你主笔自定义方向的综述，整理视觉模仿、双臂操作、分阶段控制，记录每篇的输入、监督、指标和对本项目的启示。独立贡献包括抓取实现、失败分析、文献综合与复现另一位同学的一组实验。
