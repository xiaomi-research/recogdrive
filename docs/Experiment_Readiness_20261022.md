# ReCogDrive 实验准备改动与验收（2026-10-22）

本轮完成前次审查发现的问题及 Exp1–5 实验入口，使用现有 ReCogDrive 项目和执行者，没有修改 UniDriveVLA，没有提交、推送或发布。结论是本轮代码和配置通过 CPU 验证；正式模型训练、性能最优性和官方成绩仍未验收。

## 版本

- 基础提交：`dd6b4914be085c257d3de16bddd37036d9a09abd`，`update-cache`。
- 本轮受测源码版本：`b53a473b893501cf25be58a3d69e4e53ca4d11ed2fd055ba4814642033093ba7`，由规范化 LF 后的逐文件 SHA 清单计算，不是 Git commit。
- 受测清单：`.codex-tasks/20261022-recogdrive-experiments/raw/SOURCE_MANIFEST_v3.json`。
- 服务器隔离测试副本：`/data/yongkangli/rcdtest/iteration_20261022_3cb21a1be411`。目录后缀对应初始上传归档，不能用后缀或其 `source.tar.gz` 代替 v3 清单；初始版失败记录仍保留。
- v3 回归结束后核对服务器全部 646 个受测文件，无哈希差异。本地执行文件/配置与 v3 一致；之后仅补充使用说明和本报告。
- 数学对照仍固定于 main `d54404796de7a44ca418b96057e3f8c3de3e8c0d`；最新 main 的引用更新不构成新的数学基线。

## 改动和验证对应

| 改动 | 实现 | 本轮检查 |
| --- | --- | --- |
| 认知 VQA 接入训练 | loader 接受 flat JSONL 和 human/gpt conversations；每个自包含问答展开为独立样本，保留共享图片和明确 turn ID | 调用真实生成函数、模拟 VLM 答案，再用真实 VQADataset 读取；检查非法角色、缺失答案、残缺轮次和图片根目录越界 |
| 缓存隔离 | 数据源/划分/视角/提示配置确定缓存目录；VLM 答案额外使用图片内容、问题、模型 ID 和 endpoint 标识；输出时间戳不影响复用 | 更换问题、图片、模型、endpoint 必须重新调用；相同输入复用；不同视角隔离，共用缓存时仅输出时间戳变化不会失效 |
| 数据输出保护 | 写唯一 partial；成功且非空后原子替换 JSONL | VLM 异常或零条有效结果均保留旧数据，并返回失败 |
| Exp4 图片数量 | InternVL 可选精确 front=3、side=1；3 包含两块图和一张全局缩略图；默认 null 继续动态切图 | 横图、竖图、方图实际预处理；planning/VQA 数量一致；缺失选中相机报错，避免使用旧单视角 cache |
| Qwen 输入尺寸 | 实际传递各视角的 resized_height/width；支持文件和内存图片；超过 VLM token 上限时报错 | 消息尺寸、相机顺序、过长输入错误路径；真实本地 Qwen processor 与真实 mini 图片 CPU 检查 |
| Exp1–5 固定入口 | 在线 VLM、Muon、EMA；Exp1 DDIM/100 轮，Exp2 Flow/100 轮，Exp3–5 LoRA 128/30 轮；Exp3+ 必须明确选择采样方法 | 两棵树捕获真实脚本参数并完成 Hydra 配置组合；覆盖 Exp4 RL、Waymo/PhysicalAI 5s，以及非法配置提前失败 |

Exp5 使用 Qwen 原生视觉分词及 960/480 图片尺寸，不把 InternVL 的 3/1 tile 计数伪装成 Qwen patch 计数。该输入差异已写入 [使用说明](Experiment_Recipes.md)，不能作为相同视觉 token 数的纯骨干消融。

## 当前源码的实际结果

| 检查 | 结果 | 范围 |
| --- | --- | --- |
| 定向功能与配置 | 44 passed，0 failed，0 skipped | 新增认知数据、缓存、图片预算、实验脚本及已有 VQA 训练检查；是完整回归的子集 |
| NAVSIM 1.1 全部 tests | 166 passed，0 failed，0 skipped | 包括原有 main 数值兼容、RL、状态恢复、闭环错误传播/清理及新增检查 |
| NAVSIM 2.0 全部 tests | 166 passed，0 failed，0 skipped | 同一 v3 源码，使用 2.0 devkit |
| 两树 nuScenes-mini 集成 | 每树 59 个验证 token | 模板策略 CPU fit、checkpoint 导出、重载推理、完整 token 和有限 8×3 轨迹检查；不是 ReCogDrive 模型效果 |
| 真实 Qwen processor CPU | 通过 | 同一真实 CAM_FRONT 帧作为两个尺寸输入；grid 为 `[1,60,106]` 与 `[1,30,52]`，2024 tokens、6 个答案监督 token；未运行真实模型前向 |
| 文件一致性 | 服务器 646 文件匹配；本地执行/config 文件无差异 | 受测源码版本见上；之后文档改动不扩大功能测试覆盖范围 |

原始 JSON、XML 和完整日志位于 `.codex-tasks/20261022-recogdrive-experiments/raw/`，主要文件为 `ACCEPTANCE.json`、`acceptance_v3.json`、`targeted_v3.xml`、`1.1_pytest.xml`、`2.0_pytest.xml`、`qwen_processor.json` 和 `REMOTE_SOURCE_AUDIT.json`。没有用 10 月 4 日的 129 项替代本轮回归。

首次检查曾出现 29 passed / 14 failed：新实验脚本的错误提示中有未匹配的单引号。已修复并完成上述 v3 检查，原日志保留于 `targeted_initial.log`。中间 v2 的 43 定向及两树各 165 项结果属于 v2，未用于覆盖之后的缓存/长度检查修改。

## 正式实验仍需的条件

2026-10-22 14:39 UTC 的两机只读检查显示，GPU 上仍有其他任务：2027 各卡约 15 GiB 已用，2031 各卡约 4.9 GiB 已用，多数卡利用率 87–100%。没有启动 GPU 训练或停止他人任务。见 `RESOURCE_READINESS.json`。

1. 确认 Exp1–4 的匹配驾驶预训练 VLM 路径，以及 Exp5 的 UniDriveVLA Base Stage1 路径。检查过的 2027 权重/输出目录中未发现后者；这是有限目录检查，不是全盘不存在的声明。通用 InternVL/Qwen 权重不能代替正式配方要求的驾驶预训练权重。
2. 准备匹配的在线图像 cache，Exp4/5 必须多视角；核对实际 NAVSIM 地图、metric cache 和评估 split 路径。检查时给定的 `dataset/maps` 和 `navsim_logs/test` 路径不存在，但 trainval 日志存在，不能直接沿用占位路径。
3. 认知自动标注需要可用 VLM endpoint。检查过的 SSH 环境没有相关 API 变量，本轮没有产生真实自动标注数据。生成后的原始图片路径需要设置正确的 `VQA_IMAGE_ROOT`。
4. 卡空闲后先跑 Exp1/2 小规模真实模型训练、保存与重载，再按相同数据划分、初始化和预算做 100 轮对照。选择采样方法后再执行 Exp3/4/5；单独记录 1.1 PDMS 和 2.0 EPDMS。
5. Waymo RL 继续使用 training ADE 或独立训练标签 RFS。文档要求的“473 个 val 做 RL”尚未启用，必须先定义训练反馈子集和独立评估集。PhysicalAI 仍需真实数据和合法访问条件；HUGSIM 仍需真实场景资产、官方环境及聚合程序。

本轮未运行完整 Exp1–5、真实 VQA/GRPO GPU 训练、Waymo/PhysicalAI 正式模型实验、官方 HUGSIM/NeuroNCAP/AlpaSim 仿真评分及端到端性能对照。没有这些结果就不能声称正式实验完成或性能最优。
