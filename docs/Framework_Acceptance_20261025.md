# ReCogDrive 总体进度与阶段验收（2026-10-25）

**当前结论：受测版本的核心框架功能、完整 CPU 回归、12 项 GPU 清单和一个官方 HUGSIM 场景已通过。最初全部数据集的正式评测、训练质量及“性能最优”尚未验收。**

这批 GPU/闭环任务实际于北京时间 2026-10-24 20:57 完成；2026-10-25 已逐项复核、保存回执并确认清理。当前没有仍在执行的本轮后台测试。

## 版本与证据规则

- 本地分支 `update-cache`，HEAD `dd6b4914be085c257d3de16bddd37036d9a09abd`。本轮工作区改动尚未 commit、push 或发布。
- 当前完整运行快照：`0ce069529741ebfb29adae3018aeb01b9bf5330e8277adfe3fc6de26dd174dd2`，647 文件。
- 2031 运行子集：`1bdd7b91e37112ce5ca1cafbe9514a69d3293aa5566ca7f03427e309c9876d92`，626 文件；差异包含非运行文档/资源排除项，逐文件清单留存。
- 本次另核对本地 519 个运行代码、配置及测试文件，与受测快照一致。文档另记哈希。
- main 数学基线固定为 `d54404796de7a44ca418b96057e3f8c3de3e8c0d`。
- 下文 `raw/` 指 [本轮证据目录](../.codex-tasks/20261023-recogdrive-smoke/raw/)。旧版本结果只用于相应历史范围，不替代当前新增改动的检查。

## 四层框架状态

| 层次 | 现有实现 | 当前验证和边界 |
| --- | --- | --- |
| 整体框架 | canonical 模型、NAVSIM adapter、loader/evaluator 注册、pipeline、统一 Trainer 分开；两棵 NAVSIM 树共用核心实现 | 包、接口、配置、默认数学对照和完整 CPU 回归通过；新增模型/依赖仍需适配与回归 |
| 数据 loader | 统一 planning/VQA 样本、多源配比、同任务 global batch、worker 预处理、相机顺序及图像预算 | nuScenes mini 实际数据链路、受控多源更新、转换/奖励/接口检查通过；各数据源正式全量训练并未完成 |
| 训练框架 | 共享 VLM、planning/VQA 交替、IL/GRPO/PPO、DDP、FSDP2、AC、compile、Muon、EMA、梯度累积、异步保存/恢复 | 已测 Qwen GPU 策略组合和 InternVL GPU 组件通过；当前 PPO/VQA 与优化器恢复为 CPU 功能证据；完整 InternVL Trainer/FSDP、GPU GRPO、收敛未验证 |
| 评估线 | 训练/推理解耦、注册评估器、配置继承、官方单/多场景命令和聚合命令、产物新鲜性、错误传播、超时和自有进程组清理 | 当前官方 HUGSIM 单场景完整通过；NeuroNCAP/AlpaSim 原生运行和正式 NAVSIM/Waymo 聚合成绩仍未验收 |

## 原始七项目标对照

| 原始目标 | 当前结论 |
| --- | --- |
| 1. 模型、数据、训练、pipeline、评估解耦，多源混训 | 实现具备，当前 CPU/GPU 和受控混合更新通过；各源全量混训质量另验 |
| 2. 训练高效、参考先进仓库、性能最优 | DDP/FSDP2/AC/compile 已测组合通过，规划头 main 数值/速度/显存对照通过；没有完成与 LoongForge/LingbotVLA 等同设置的全链路最优性比较 |
| 3. 多数据集训练评估与多种闭环 | 接入状态见下表；HUGSIM 原生最小场景通过，其余正式运行范围明确保留未验收 |
| 4. repo 规整 | 共用实现、配置/脚本入口和包布局检查通过；当前改动未提交，历史测试资料保留以便追溯 |
| 5. 其他特性、后续可扩展 | 保存恢复、失败传播、清理及注册扩展机制已有检查；不承诺未来依赖/数据集变化永远无需优化 |
| 6. VQA/planning 混合迭代 | 共享 VLM 的交替更新通过；CPU PPO/VQA 五次更新和实际梯度通过；GPU IL/VQA smoke 通过；GPU GRPO 与正式 VQA 成绩未验 |
| 7. 训练评估逻辑与 main 一致 | 默认配置的 loss、梯度、轨迹、LR 和原提示对照通过；四项 GPU 规划头数值对照通过。完整 VLM 的正式 NAVSIM 成绩等价尚无实测 |

## 各数据源和协议

| 数据源/协议 | 已实现及已有证据 | 尚未完成 |
| --- | --- | --- |
| NAVSIM 1.1 / 2.0 | 原生入口、特征/metric cache、统一训练与原评分接口；当前两树各 184 项 CPU 检查通过 | 当前完整 VLM 的正式 PDM/EPDMS 评测；1.1/2.0 分数不可直接混比 |
| nuScenes | 原生日志/图像/轨迹、缓存、统一 IL 与开放式预测；每棵树真实 mini 235 训练/59 验证样本的 TemplateAgent 训练、导出、DCP、重载和 59 个预测通过 | 全量训练、完整 VLM 的正式数据成绩与收敛 |
| Waymo E2E | 转换、loader、5s ADE/PPO、可选独立训练 RFS 标签奖励、验证评分；当前受控真实 Qwen PPO/VQA 更新通过；历史实际 TFRecord 片段证据保留 | 当前版本的实际数据整链复验、独立 training RFS 标签训练实验、官方类别聚合成绩 |
| PhysicalAI-AV | 原始/缓存读取、样本契约、planning adapter 和 AlpaSim 服务接口；受控检查通过 | 官方大规模数据训练与原生仿真 |
| VQA | JSONL、多图输入、answer-only loss、共享 VLM、按任务交替；Qwen/InternVL 实际梯度与参数更新通过 | 正式 VQA benchmark、GPU GRPO/VQA 交替质量 |
| HUGSIM | 官方独立环境与场景；真实渲染 → 实际 Qwen CUDA FIFO 策略 → 原生评分，完整任务退出 0 | 全套官方场景聚合、驾驶预训练权重的正式质量 |
| NeuroNCAP | HTTP alive/reset/infer、图像编码、官方命令/聚合编排，当前 CPU 接口与失败路径检查 | 原生 NeurAD 环境、场景及官方评分；上次环境盘点的部署前置仍需补齐/复核 |
| AlpaSim | Egodriver gRPC、编译 stubs、wizard 命令和官方指标解析，当前 CPU 接口/编排检查 | Docker/运行权限及 NuRec 资产条件、原生完整运行与评分 |

公开 Waymo train 的 future logs 用于负 ADE 代理奖励；这是研究代理奖励。RFS 训练必须有独立 training split 的 rater 标签，禁止用 val/test 反馈训练。历史 `actual_waymo_acceptance_v2/RESULT.json` 的 source_version 标识其实际数据证据所属版本；不把它改称为当前版本的新运行。

## 本轮已核验的当前版本结果

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| 完整两树 CPU | 每树 184 passed，0 failed/error/skipped；每树真实 mini 模板训练/导出/DCP/新进程推理 59 个预测；外层退出 0 | [CPU 回执](../.codex-tasks/20261023-recogdrive-smoke/raw/QWENIMAGE_FULL_CPU_EVIDENCE.json) |
| 实际渲染观测与图像入口 | 27 项定向检查通过；真实官方观测经实际 Qwen checkpoint 在 CPU 产生有限 10×2 策略轨迹 | [图像入口证据](../.codex-tasks/20261023-recogdrive-smoke/raw/CURRENT_QWEN_IMAGE_EVIDENCE.json) |
| PPO/VQA 与恢复 | 当前 2031 子集的五次 PP→VQA→PP 更新，共享 LoRA 梯度非零、VQA 规划头梯度为 0；恢复 718 个 AdamW 状态和 scheduler 后 step3→4 | [PPO/恢复证据](../.codex-tasks/20261023-recogdrive-smoke/raw/QWENIMAGE_PPO_RESUME_EVIDENCE.json) |
| GPU 策略与组件清单 | 12/12，全部实际命令/SSH/退出标记为 0，rank 数及导入源码哈希核对 | [GPU 证据](../.codex-tasks/20261023-recogdrive-smoke/raw/QWENIMAGE_GPU_MATRIX_EVIDENCE.json) |
| 官方 HUGSIM 完整复跑 | 当前完整快照、2027、一个原始 scene0071 easy00、20 帧；实际 Qwen CUDA、原生模拟器和评分器、外层任务均退出 0，无清理错误 | [官方闭环证据](../.codex-tasks/20261023-recogdrive-smoke/raw/QWENIMAGE_HUGSIM_OFFICIAL_EVIDENCE.json) |

GPU 12 项包括：双卡 DDP；若干单/双卡 FSDP2 + AC/compile 训练/导出/重载组合；普通编译 Trainer 终评前资源释放；FP32/BF16 eager/compile 四项 planner/main 对照；真实 InternVL GPU 规划、VQA backward 和 LoRA 更新组件。编译路径终评前 allocated 为 **17,040,384 字节（16.25 MiB）**。它们不覆盖所有精度/策略组合、完整 InternVL Trainer、多数据源吞吐最优或 GPU GRPO。

恢复检查的消费者使用当前代码，生产者是既有成功 checkpoint（SHA `ff11f1752ea8e3a5810e143fe38a3a1b29603bfbb47064e9d274e3535e019bb3`）；该项不是不中断训练的逐位一致性证明。PPO/VQA 监督为受控数据，正式 Waymo RFS 和收敛不在通过范围。

本轮 HUGSIM 原始指标为 HD-Score **0.0103351778**、路线完成率 **4.1341%**、PDMS **0.25**，逐项等于原始 `eval.json`。通用测试权重存在碰撞/不舒适行为，驾驶质量和“性能最优”没有通过验收。

## 修复与失败保留

- 修复 CPU Tensor storage 被错误清理、FSDP DCP 名称缓存持有模型、非默认规划时长提示、InternVL Torch2.6 mask 构建、HUGSIM FIFO 错误通知/类型检查，以及 Qwen 单内存图像入口。
- 新增/保留默认数学、图像预算、实际 FIFO、子进程失败/超时/清理、配置继承、优化器恢复和真实模型检查。当前 184 项不是旧 68/173/180 项结果的重命名。
- 原 HUGSIM v3 原生运行内部成功，但外层核验把官方列表及全局轨迹误认为 10×2 数组而退出 1；第一次 CPU 补核验仍因维度假设失败，均保留。官方转换实际将 10 个二维点变为 9 个 `(x,y,yaw)` 点。核验修复、CPU 补验和新 v4 完整复跑已分别通过；没有把旧退出 1 改写成 0。
- 原 InternVL 编译失败、FSDP 显存审计失败、环境安装与传输失败、误用旧源码清单及检查脚本错误均保留在过程记录和原始日志。最终新版本通过不抹去历史失败。
- 2027 原 stock glibc2.27 组合曾发生真实模型退出 139；成功的当前模型检查使用私有匹配 glibc2.31 加载器，未升级系统或共享 Conda。直接原 stock 组合不计通过。HUGSIM 使用独立 Torch2.4.1+cu118 环境，策略使用 navsim 的 Torch2.6.0+cu124；2027 子进程显式保留匹配加载器。

## 后续验收与使用入口

1. 补齐 NeuroNCAP/AlpaSim 的可用原生环境和资产，执行官方最小场景及聚合路径。
2. 在当前版本补实际 Waymo/PhysicalAI 数据整链与正式 NAVSIM 评分；如验收 RFS 训练，需要独立训练标签。
3. 对正式驾驶权重做训练收敛、完整 benchmark 和同设置端到端吞吐/显存比较，才可讨论性能目标达成。
4. 若有新的代码改动，重新冻结版本并重跑受影响检查；本文件只覆盖上述快照和范围。

配置及使用入口见 [训练评估说明](Train_Eval.md)、[实验配方](Experiment_Recipes.md)、[Waymo RL 边界](Waymo_RL.md)、[闭环评估说明](Closedloop_Evaluation.md)。实际服务器目录、命令、解释器、SHA 和退出码保存在各次 `RUN.json` / `RESULT.json` 中，可据此复现。当前尚未提交或发布，不涉及他人任务和全局环境改动。
