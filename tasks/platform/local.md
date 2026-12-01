# A 的本地校准与策略接口

B、C、D 各自在自己的任务目录写代码。安装和快速验收只需私有仓库；课程图像和真机示范仅用于重新跑校准审计。作者为 A（Codex 辅助实现），本机已完成干净环境复测，另一位组员的跨机复核待记录。

## 按任务复现

```sh
uv sync --locked
uv run --locked python -m project.check --vision
uv run --locked python -m unittest discover -s tests
uv run --locked python -m project.evaluate --task lift  --visual-policy ridge --seed 1000 --episodes 20 --out runs/lift.json
uv run --locked python -m project.evaluate --task stack --visual-policy ridge --seed 1000 --episodes 20 --out runs/stack.json
uv run --locked python -m project.evaluate --task sort  --visual-policy ridge --seed 1000 --episodes 20 --out runs/sort.json
```

专家路径为 `--policy 模块:act`，可读物体状态做 IK。视觉路径为 `--visual-policy 模块:工厂`，工厂无参，每次预测传入 observation，执行完返回的序列后再采样。支持可选的无参 `reset()`。默认渲染任务的全部视角，可用策略属性 `image_keys = ("front",)` 只取所需相机。

| 队员 | 策略输入字段（另有 prompt） | 关节输出 |
|---|---|---|
| B、C | images.front / wrist；state.right_arm | (H,6)，右臂 |
| D | images.front / left_wrist / right_wrist；state.arm 或明确的 left_arm 与 right_arm | (H,12)，左臂后接右臂 |

所有图像均为 RGB uint8 (480,640,3)。示范和教具适配接口使用数据集原始关节单位，MuJoCo step 用弧度。接真实录制样例和仿真时可以复用同一个策略对象。以下示例在仓库根目录执行，`obs` 可替换为同格式的回放观测。

```python
from project.env import Bench
from project.policy import Policy
from project.visual import VisualRollout

env = Bench("sort")  # 单臂示例改成 "lift" 或 "stack"
env.reset(seed=1000)
runner = VisualRollout(env, Policy())
try:
    obs = runner.observation()
    course_targets = runner.bounded.get_action(obs)  # 数据集单位 (1,12)
    target_rad = runner.step_target()                # MuJoCo 关节目标 (12,)
    env.step(target_rad)
finally:
    runner.close()
```

## 关节和视角的依据

已逐帧核对课程数据共 67,343 帧的状态关节序、可逆换算以及编码器刻度。每关节的最大往返误差和与最近整数刻度的最大偏差，以及单／双臂第一个真实视频帧对应的输入和限幅输出，见 [audit.json](../../results/platform/audit.json)。Sort 采用参考包中 `eai-robot-bi-follower_left.json` 的范围。两份右臂表相同。该验证约束的是状态的单位和顺序，绝对零位与装配转向仍采用仿真假设。训练数据动作没有整刻度约束。[LeRobot follower 归一化定义](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py)

正面相机使用讲义的 K 和五项 Brown 畸变系数。先在较宽的针孔视角渲染，再按目标像素反查对应光线，仅对模拟正面图像加畸变。以附件 front_camera.png 为参考，在本组桌面坐标中手工标四个胶带中心交点拟合外参，再检查第五个外围交点。该点投影误差从 23.12 px 降到 7.83 px；四个拟合点误差 0.80–1.07 px。五张课程棋盘格照片固定内参、各自拟合棋盘位姿，角点 RMS 为 0.14–0.28 px。该棋盘格结果来自同组标定素材。腕相机按课程 robot.py 的 camera_link 安装，测试在两个关节姿态下独立核对两臂相机中心、光轴、图像向上方向。

[前后对照及三任务各视角](../../results/platform/views.jpg) 第一行为课程照片；绿色圈是人工标点，紫色十字是投影点。其余行左侧为课程各任务 episode 0 首帧，右侧在 seed 1000 的模拟桌面回放对应关节姿态。方块位置独立采样；腕部画面还受机械装配、近场遮挡、光照影响。评测从公共 reset 开始，使用 50 Hz 仿真控制；示范为 30 Hz。

要重做照片和全量数据核对，将公告 track1_details.zip 解压到 data/，让 data/track1_details/track1_reference_scripts/ 存在，再执行以下命令。

```sh
uv run --locked python scripts/prepare_data.py
uv run --locked python -m project.calibration_audit --out runs/calibration
```

## 结果与下一位接手者

团队评测种子 1000–1019，按任务保留每次真实结束原因可由 success 与 300 步上限判读。每份 JSON 含成功数、总数、逐种子结果及 CPU 策略推理耗时（含输入特征和输出限幅，排除渲染与物理步进）。本轮使用本地 Apple Silicon、NumPy CPU 推理，未测 RTX 4070 显存。[Lift](../../results/platform/ridge-lift.json) · [Stack](../../results/platform/ridge-stack.json) · [Sort](../../results/platform/ridge-sort.json)

| 任务 | 成功 / 尝试 | 代表失败 |
|---|---:|---|
| Lift | 0/20 | seed 1000 到达 300 步上限，未触发抓取举升判据 |
| Stack | 0/20 | seed 1000 到达 300 步上限，未触发稳定叠放判据 |
| Sort | 0/20 | seed 1000 到达 300 步上限，未触发双色稳定落区判据 |

B、C、D 可先用固定种子 1000 对照基线，优先用自己的专家收集有效抓取和放置轨迹。A 到现场后对应核对机械零位、转向和相机位置，确认正式双臂状态字段，再检查每关节限幅。跨机复测由首位拉取的队友记录系统、Python/MuJoCo 版本及 check --vision 输出。上述工作独立于三项专家开发。
