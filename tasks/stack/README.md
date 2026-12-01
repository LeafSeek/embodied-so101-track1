# C · Stack 与稳定性分析

**你负责的结果** 是右臂把红块放在绿块中央，松爪后保持稳定。两块起于右区。目录 tasks/stack/ 由你维护。可以用人工设置的测试姿态验证计分器，同时从头实现完整轨迹。

```sh
uv run --locked python -m project.evaluate --task stack --seed 0 --episodes 2
uv run --locked python -m project.evaluate --task stack --policy tasks.stack.expert:act --seed 1000 --episodes 20 --out runs/stack-expert.json
```

当前 main 已含 A 的校准适配器。初次开发可运行 `git switch -c stack/expert`，从已有环境开始写本任务的专家；先独立用 `uv run --locked python -m project.evaluate --task stack --visual-policy ridge --seed 1000 --episodes 1` 验证公共视觉链路。新视觉策略用 `--visual-policy tasks.stack.policy:Policy`；参数协议见 [交接页](../platform/local.md)。

第一条现在可运行。第二条验收你新增的 expert.py。先为对齐叠放、横向偏移、红块悬空、绿块未落桌和夹爪未释放各做一个判例。实现抓红 → 抬高 → 在绿块正上方对准 → 缓慢下降 → 张爪撤离 → 等待稳定；记录 xy 偏差、接触和连续稳定步数。B 的抓取函数可后接，先用已知放置姿态调试后半段。

**12/3–9 首个 PR** 提交判例、完整专家、至少一份轨迹、20 个种子的原始结果和一个误差随时间图。目标 >10/20。报告至少区分抓取失败、落点偏差、撤离时碰倒，以明确下一轮改什么。

**12/10–16** 与 A 对接视觉策略，固定种子比较专家/视觉成功数，并对放置偏移或观察噪声做灵敏度实验。真机时负责 Stack 的实际事件记录与失败视频。自定义方向由你设计对照：同一起点、相同指令比较固定顺序与重规划，统计成功率、步数、碰撞率，给 D 一份可直接运行的评测配置。
