# 具身人工智能 · Track 1 · LeRobot SO-101

四人共享一个 MuJoCo 桌面场景和一套评测口径。Lift、Stack 用右臂，Sort 用双臂。中期已完成三个任务的环境、保持姿态的仿真对照，以及用课程真机示范训练和测试的动作回归基线。

**中期提交**　12 月 2 日 23:59（北京时间）。每组一份，建议一页、最多两页。当前 PDF 一页，姓名按约定暂用 A/B/C/D。换名后交网络学堂「Project Midterm Report」。[查看报告](reports/midterm.pdf) · [课程要求与评分](docs/course.md)

## 从新机器开工

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，用有权限的 GitHub 账号克隆私有库。在仓库根目录运行以下命令。仿真和已训练的模型都随仓库提供，首次同步需要联网，日常开发无需 GPU、数据集或机械臂。

```sh
git clone git@github.com:Liyikang626/embodied-so101-track1.git
cd embodied-so101-track1
uv sync --locked
uv run --locked python -m project.check
```

最后应看到三个任务分别输出 `(1, 6)`、`(1, 6)`、`(1, 12)`，以及 `OK`。环境使用 Python 3.12；依赖由 uv.lock 锁定。已在 Apple Silicon Mac 实测。Linux、Windows 使用相同命令，首次运行请把系统与验收输出贴到自己的 PR。

## 领任务

| 成员 | 负责到什么程度 | 从这里开始 |
|---|---|---|
| A（你） | 公用环境、数据与真机接口、统一评测、集成；让队友独立复现 | [A 的任务卡](tasks/platform.md) |
| B | Lift 从抓取到举升；产出轨迹、策略评测，同时负责抓取方法文献 | [B 的任务卡](tasks/lift/README.md) |
| C | Stack 从抓取到稳定放置；产出轨迹、误差分析，负责自定义任务消融设计 | [C 的任务卡](tasks/stack/README.md) |
| D | Sort 从双臂协调到分色归位；产出轨迹、策略评测和自定义场景原型 | [D 的任务卡](tasks/sort/README.md) |

把这句发给自己的 agent 即可启动：**「我是成员 B（替换为自己的字母）。读 AGENTS.md 和我的任务卡，从第一个可执行步骤开始，跑验收，提交我负责的代码和实验记录。」** A/B/C/D 在 PDF 中的顺序和此表一致。

## 复现中期

```sh
uv run --locked python scripts/prepare_data.py
uv run --locked python -m project.baseline
uv run --locked python -m project.evaluate --task lift --episodes 5 --seed 1000
uv run --locked python scripts/report.py --members 张三 李四 王五 赵六
```

第一条从课程清华云下载约 830 MiB，核对 SHA-256 后解压。已有 dataset.zip 可加 `--zip 路径`。第二条逐任务输出 `runs/{lift,stack,sort}.{json,npz}`，可加 `--task stack` 单独运行。第三条评估保持初始关节位置的控制器；替换任务名可复现其他两项。第四条使用仓库中已核对的结果生成 PDF，请用真实姓名替换示例；省略参数则生成 A/B/C/D 版。

| 测量 | Lift | Stack | Sort |
|---|---:|---:|---:|
| 真机示范训练 / 测试条数 | 40 / 10 | 80 / 20 | 80 / 20 |
| 保持姿态，离线 MAE ↓ | 2.988 | 2.589 | 2.926 |
| 仅本体状态，离线 MAE ↓ | **1.943** | 2.002 | 2.440 |
| 本体状态 + 正面 RGB，离线 MAE ↓ | 1.955 | **1.931** | **2.405** |
| 保持姿态，仿真成功次数 / 尝试次数 | 0/5 | 0/5 | 0/5 |

离线 MAE 采用数据集原始关节单位；数值度量示范动作拟合。闭环策略成功率和真机成功率仍待采集。每个测试 episode 的 ID、采样数和回归配置在 [results](results)，权重在 [checkpoints](checkpoints)。[仿真、数据与接口约定](docs/interfaces.md)
