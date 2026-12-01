# 从成员字母开始

先读 README.md、docs/course.md、docs/interfaces.md，再读自己的任务卡。A 读 tasks/platform.md，B 读 tasks/lift/README.md，C 读 tasks/stack/README.md，D 读 tasks/sort/README.md。每张卡列出第一条命令、自己维护的目录、首个 PR 的验收条件、依赖和后续交付。一次 PR 完成一个可复现实验。

1. 从 main 拉分支。A 用 platform/主题，B/C/D 用 lift/主题、stack/主题、sort/主题。先跑 `uv sync --locked` 和 `uv run --locked python -m project.check`。
2. 三个任务可以并行，首次实验只需仓库内的模型。实际观测、场景单位、成功判据、种子以接口文档为准。共享接口有改动时写清兼容影响，让 A 复测三项。
3. 首个专家写入 tasks/<task>/expert.py，导出 act(env, observation)，用 project.evaluate 的 --policy 参数加载。模型训练只用训练 episode；开发验证另从训练集按整轨迹划出。留出集首次基线结果已公开，选择新方法宜保留独立的最终评测。
4. 每个 PR 在自己任务目录记录复现命令、分子/分母、种子、失败例和下一位接手者；保留实际作者与复核人。专家、视觉策略和真机的实验记录分别命名。把离线回归误差标为 offline MAE。
5. 中期事实依据是 results/ 中的实际运行和 reports/midterm.pdf。新增结果经复现后更新报告；四位真名由本人给出。课程提交由组员操作。
