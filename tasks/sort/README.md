# D · Sort 与自定义任务

**你负责的结果** 是双臂从中央混合区取两块，按课程完成态绿左红右稳定放好。两臂动作左六维在前、右六维在后。目录 tasks/sort/ 由你维护。

```sh
uv run --locked python -m project.evaluate --task sort --seed 0 --episodes 2
uv run --locked python -m project.evaluate --task sort --policy tasks.sort.expert:act --seed 1000 --episodes 20 --out runs/sort-expert.json
```

当前 main 已含 A 的校准适配器。初次开发可运行 `git switch -c sort/expert`，从已有环境开始写本任务的专家；先独立用 `uv run --locked python -m project.evaluate --task sort --visual-policy ridge --seed 1000 --episodes 1` 验证公共视觉链路。新视觉策略用 `--visual-policy tasks.sort.policy:Policy`；参数协议见 [交接页](../platform/local.md)。

第一条现在可运行。第二条验收你新增的 expert.py。先用固定顺序让左右臂分别搬一块，记录两臂接触、避让与完整落区。实现协调时保留顺序版作对照。先测错色、只有一块落区、压线、仍在移动等判例；与助教核对课程图 6 的图例差异。

**12/3–9 首个 PR** 交双臂专家、至少一份轨迹、20 个种子的全部结果、一段两臂都参与的视频和失败分类。目标 >10/20。B 的抓取函数可后接。按抢占同一区、双臂碰撞、错区或夹空分类。

**12/10–16** 接 A 的双臂完整状态适配器，比较专家/部署策略相同初态下的闭环成功数。真机时负责 Sort 的实际尝试记录。与 C 一起在独立场景实现指令驱动的有障碍分拣：至少两种目标映射，改变障碍位置，比较固定顺序与重新规划。按未见指令组合、物体和障碍位置划测试集，记录成功率/时间/碰撞和代表失败。新增场景保留基准 Sort 的现有表现。
