# ReCogDrive 分层验收进度（2026-10-24）

> 本页保留2026-10-24的过程记录；当前汇总、已通过范围及剩余缺项见 [2026-10-25总体验收](Framework_Acceptance_20261025.md)。
当前结论：真实渲染检查暴露的Qwen单相机内存图像入口异常已修复，定向、真实观测CPU、完整两树CPU及PPO/VQA恢复检查均已通过；官方单场景原生功能产物已确认，但首轮外层核验错误退出1后仅补核验通过；整轮复跑与新版本GPU12尚未完成，整体验收仍未完成。当前完整源码快照为 `0ce069529741ebfb29adae3018aeb01b9bf5330e8277adfe3fc6de26dd174dd2`（647文件），2031子集为 `1bdd7b91e37112ce5ca1cafbe9514a69d3293aa5566ca7f03427e309c9876d92`（626文件）。分支 `update-cache`，基础提交 `dd6b4914be085c257d3de16bddd37036d9a09abd`，main数学基线固定为 `d54404796de7a44ca418b96057e3f8c3de3e8c0d`。没有commit、push或发布。

运行源码与报告分别记录哈希。`raw/` 指 `.codex-tasks/20261023-recogdrive-smoke/raw/`；当前清单为 `SOURCE_MANIFEST_qwenimagefix.json` 与 `SOURCE_MANIFEST_2031_qwenimagefix.json`。运行快照的文档保持原快照版本，当前报告的哈希另存检查点。父版本 `9e7d...`/`91d...` 及更早结果是历史证据，不覆盖本次新增改动。

## 原始需求逐项对应

| 原始目标 | 现有实现 | 验收范围与边界 |
| --- | --- | --- |
| 模型、数据、训练、pipeline、评估解耦；多源混训 | `models/recogdrive`、`adapters`、`data/registry.py`、`data/mixture.py`、`train/trainer.py`、`eval/registry.py` | 统一样本契约、同任务 global batch、多源采样、共享 VLM；当前完整CPU回归与实际受控混合更新通过；GPU及官方运行单独验收 |
| 高效训练、参考先进实现 | DDP、FSDP2、AC、block compile、prefetch、梯度累积、Muon、EMA、异步 DCP | 父版真Qwen GPU组合通过；新版本GPU清单已准备、尚未启动。规划头有同条件 main 数值/速度/显存对照；不能从单组测试宣称全框架最优 |
| 多数据集训练评估、多种闭环 | 下表各独立 loader、converter、reward、evaluator、协议服务 | 接入与受控功能、实际数据片段、官方运行分开记录；未跑官方场景不算通过 |
| repo 规整 | canonical 实现、两树兼容入口、包/配置/资源/CLI 检查 | 无另建并行训练系统；源码/接口/包检查进入完整回归 |
| 恢复、异常、清理、扩展特性 | `distributed/checkpoint.py`、Trainer、推理、评估器生命周期 | CPU/真实模型状态恢复、错误传播、自有进程组回收；本轮补 FSDP 缓存释放和 HUGSIM 客户端异常通知。不能保证未来依赖升级永远无需优化 |
| VQA/planning IL/GRPO 交替 | `data/vqa.py`、task batch sampler、共享 backbone、Agent、answer-only loss | 当前真实Qwen CPU PP→VQA→PP五次更新及独立恢复通过；不是GPU GRPO或收敛证明 |
| 默认 NAVSIM 与 main 一致 | main model/GRPO/recipe 对照、固定源码基线 | 原 4s 提示原文、默认 loss/梯度/轨迹/LR/评分路径；5s、PPO、Flow 等显式启用。新 attention 修复只改变 mask 构建方式，保留因果/padding/offset 定义 |

## 数据接入与评估线

| 数据/协议 | 训练和评估接入 | 已有证据与未完成项 |
| --- | --- | --- |
| NAVSIM 1.1 / 2.0 | 原生数据/特征缓存、统一训练与原评分入口 | 当前0ce两树各184通过、0失败、0跳过；各以真实nuScenes mini的模板训练/导出/DCP/重载产生59个验证预测。这个跨树 smoke 不等于真实 NAVSIM 模型正式评分 |
| nuScenes | 原生日志、图像/轨迹、cache、统一 IL 与开放式轨迹评估 | mini 实际数据与 GPU 图像输入经过检查；GPU真 VLM smoke 的规划监督为合成，未证明全量收敛或正式驾驶质量 |
| Waymo E2E | TFRecord 转换、统一 loader、5s ADE/PPO、带独立训练标签的 RFS reward、验证评分 | `actual_waymo_acceptance_v2` 为历史实际 train/val 各一帧的转换→更新→独立重载评分；仅逐帧 RFS/ADE，不是官方类别聚合。公开 train 默认未来日志负 ADE 代理奖励；RFS 训练必须有独立 training split 的 rater 标签，禁止 val/test 反馈训练；实际训练 RFS 标签实验未跑 |
| PhysicalAI-AV | 原始/缓存读取、样本契约、规划适配与 AlpaSim 服务接口 | 控制数据和接口检查；大规模官方数据训练与原生仿真分数未跑 |
| VQA | JSONL/多图像、答案监督、同任务交替、共享 VLM | 实际 Qwen/InternVL 有 loss、梯度与参数更新检查；答案为合成 smoke，正式 VQA benchmark 评分未跑 |
| HUGSIM | FIFO、run-local base/agent 配置、原生单/多场景命令和评分产物解析 | 官方环境、场景、真实六相机渲染及一步物理检查通过；当前源码真实观测→实际checkpoint→有限轨迹的CPU检查通过；完整原生闭环/官方评分仍未运行 |
| NeuroNCAP | HTTP alive/reset/infer、NeurAD 图像编码、官方命令/聚合器接入 | CPU 请求与错误路径；原生 renderer/官方场景未跑，没有现成 Docker/Singularity 环境 |
| AlpaSim | Egodriver gRPC、现有编译 stubs、官方 wizard 和 metrics parser | CPU protobuf/服务/编排检查；原生运行另需 Docker 权限和 NuRec 资产访问，现有访问未确认 |

## 本轮修复、版本和证据

1. `9706...` 修复 Torch2.6 DCP 的 `_get_fqns` 缓存持有模型：普通 FSDP 在最终评估前残留 8,682,716,160 字节，修复后 17,040,384 字节（16.25 MiB）。26 项定向检查和原生 Trainer 显存审计退出0。证据 `FSDP_CACHE_FIX_EVIDENCE.json`，失败原件 `native_fsdp_memory_audit` 保留。
2. 同版本完整重跑：两树各 **174 passed、0 skipped**，各59个mini验证预测，外层退出0；`cachefix_full_regression`。真实 Qwen CPU PPO/VQA 五次更新及718个优化器状态恢复、step3→4均退出0；`cachefix_real_ppo_resume`。这些都是父版结果。
3. 同版本 GPU 六项 DDP/FSDP/AC/compile、编译后原生显存检查、四组 FP32/BF16 eager/compile planner/main 对照均通过。第12项 InternVL VQA 在1087 tokens触发 Flex 动态mask编译异常，整个清单退出1；`GPU_CACHEFIX_MATRIX_RESULT.json`。没有把11项通过当作整组通过。
4. 静态mask元数据原型仍失败，`internvl_static_mask_prototype` 保留。仅将mask构建改为eager、保留Flex内核和上游causal/padding/offset规则的 GPU 原型退出0，含真实 LoRA 更新；`internvl_eager_mask_prototype`。不是通过升级共享环境或全局 suppress_errors 绕过。
5. 上一版 `9e7d...` 正式加入 Torch2.6 mask兼容函数及3个mask语义用例；HUGSIM客户端在规划/解析异常时向官方FIFO发送None并非零退出，异常通知不阻塞，拒绝已有非FIFO路径。另有3个真实子进程/文件边界检查。`maskprotocol_target_validation_v2`：6项新检查通过，真实 InternVL GPU 规划、VQA backward、LoRA optimizer update 均退出0。首个定向脚本因漏设NAVSIM路径而收集失败2，保留在 `maskprotocol_target_validation`；该次不计通过。

上一版 `91d...` 真实 Qwen CPU PPO/VQA 五次 PP→VQA→PP 更新及718个优化器状态恢复、step3→4已重新通过，命令/进程退出0，导入源码哈希逐项匹配；VQA规划头梯度为0、共享LoRA梯度非零。证据 `maskprotocol_real_ppo_resume`。监督仍为受控合成数据，不是正式分数或收敛证明。

上一版 `9e7d...` 已完成新一轮完整两树回归：各 **180 passed、0 failed、0 skipped**，各以真实nuScenes mini模板训练/导出/重载生成59个验证预测，外层进程退出0，647文件哈希匹配。证据 `maskprotocol_full_regression`，XML已逐项核对。连接前首次SSH banner失败已重试，原日志保留，不是跳过测试。

上一版 `9e7d...` 的 **12项GPU清单全部通过、外层退出0**，逐项真实退出码/产物/导入源码均已核对：DDP2、FSDP1、FSDP1+AC、FSDP2+AC、FSDP1+AC+compile、FSDP2+AC+compile、普通Trainer编译后终评前显存释放、四组FP32/BF16 eager/compile规划头main数值对照，以及真实InternVL GPU规划/VQA backward/LoRA更新。编译后终评前allocated为17,040,384字节（16.25MiB）。证据 `GPU_MASKPROTOCOL_MATRIX_RESULT.json`、`CURRENT_GPU_MATRIX_EVIDENCE.json` 及各独立运行目录。

这仍是通用权重和受控监督的功能回归，不等于正式驾驶质量、完整InternVL Trainer/FSDP组合、数据吞吐最优或官方仿真分数。官方闭环单独继续验证。

## 官方 HUGSIM 最小测试准备

私有目录 `/data/yongkangli/rcd_hugsim_acceptance_8a80aecf`。`hugsim_git_graph_setup_v7` 真正退出0：9个锁定Git依赖和3个gitlink子模块，共12个仓库；bundle SHA、Git对象、固定提交、仅file协议下的真实递归checkout均通过。原官方lock `128328d5...4608e` 保留，派生lock `b5d0b59c...ff777` 只改下载URL，包哈希/版本/Git提交未改。私有 Torch2.4.1+cu118，未修改共享navsim。

`hugsim_runtime_preflight` 退出0：Open3D0.18、Gym注册、官方scorer导入、FFmpeg7.0.2可用；环境约8.6GB且无外部符号链接。source archive `d6c97d69...d707`；场景0071 ZIP `5bc4c688...cb5e`，场景配置仅本地化 model_path，原配置/哈希保留。CPU导入不是CUDA渲染或评分通过。

最小运行链已准备：空闲卡连续两次复查→当前626文件校验→官方6相机渲染/物理step→真实渲染帧经ReCogDrive产生计划→标准standalone闭环runner→原官方 `eval.json`→有限指标直接映射校对。当前使用通用权重功能检查，不要求用户提供驾驶预训练权重；不表示驾驶质量或完整多场景聚合达标。2031在17:29UTC复查仍有4个外部GPU进程，未占用其卡。

## 专项边界和交付规则

- 完整闭环编排支持独立场景产物、显式官方aggregate command、新鲜性/唯一性/非有限值/非零退出/超时校验；HUGSIM只有单场景官方得分时不发明全套均值。
- 继承训练agent target、VLM/LoRA/horizon/normalization与simulator配置，推理只关闭训练/GRPO/cache状态；旧权重缺失配置须显式提供。
- 失败传播和清理有真实子进程用例；只处理自己创建的进程组，不操作他人作业或外部服务。HUGSIM policy错误日志 `output.txt` 也进入证据收集。
- 已知兼容限制：2027原glibc2.27真实Qwen的历史CPU退出139未被宣布已修复；已验证的单进程/GPU检查使用私有匹配glibc2.31，不改系统/Conda。2031使用原环境。
- 未完成：官方渲染/闭环得分、其余原生NeuroNCAP/AlpaSim环境、正式Waymo类别聚合/训练RFS标签实验、全量训练收敛与全框架最优性。正式Exp1–5和完整InternVL Trainer/FSDP组合不由组件smoke替代。

使用入口、配方与配置参见 [Train/Eval](Train_Eval.md)、[Experiment Recipes](Experiment_Recipes.md)、[Waymo RL](Waymo_RL.md)、[Closedloop Evaluation](Closedloop_Evaluation.md)。历史过程与旧版本结果见 [2026-10-23记录](Framework_Acceptance_20261023.md)。所有后续结论须对应新源码、实际退出码和原生结果文件。

为利用2027资源，已完成私有HUGSIM环境迁移：只复制独立环境/公开场景和已验证checkpoint，校验archive SHA与所有路径/链接，保留空间余量，使用私有匹配loader；未修改共享navsim或当前受测源码。迁移只验CPU导入，不能当作GPU渲染/评分通过。原2031等待任务已在新鲜占用样本、无READY、无RUN的条件下停止；远端确认两台均无该官方仿真进程，改由同一个控制流程选择任一空闲主机，禁止重复竞跑。

迁移首轮在约33MiB处因SFTP流水写入与控制读取共用通道而超时，退出1，原日志 `portable_transfer_v1` 保留。源归档生成退出0、SHA已记录；已分离控制通道，实际4MiB数据/8次交错查询及目标SHA检查通过（`PORTABLE_CHANNEL_CHECK.json`）。继续做无损更高压缩并重传，尚不表示运行环境迁移或官方评分通过。源码功能证据不受此传输失败影响。

迁移第二轮使用无损XZ归档（3,079,062,724字节，SHA `750eb712...3211`），传到2,614,231,040字节后源端SFTP读取超时，原失败 `portable_transfer_v2` 保留，尚未解包/导入。已确认目标前缀并保留，剩余464,831,684字节；连接保活与有界重连仅处理传输中断，完整SHA/路径/运行导入校验仍必须通过。此传输失败不改变已验证的源码功能状态，也不被算作官方评分通过。

迁移第三轮实际退出0（`raw/portable_transfer_v3`）：完整归档SHA `750eb712868dee349f3b0e53feaa5b7826651fab75d5eb79b4dd6e16e3ad3211`、checkpoint SHA `e6344ef74a438f94be5c0d48883d5047dcdbc3c1aec34db20d4a9f9dc5793416`、解包路径/链接校验通过；2027私有 Torch2.4.1+cu118、Open3D0.18和官方评分模块CPU导入通过。完成通知已留存并确认、清理。

随后2027当前647文件、2031当前626文件的源码/配置/checkpoint检查均退出0，确认Qwen LoRA4、5秒规划、112图像尺寸在评估配置中继承，并关闭推理GRPO。2027用既有公开JSON runner显式保留私有loader解释器，避免子进程丢失隔离环境；未修改仓库运行逻辑。两台最新资源检查均为他人任务占用，实际渲染、策略交互与官方评分仍未运行。保留两项检查脚本失败：首次资源检查误用旧版本清单；2031首次配置检查误用仅在2027存在的迁移checkpoint路径，修正后各自重新检查，不能将失败记录算作通过。

首次官方执行尝试（`raw/hugsim_native_either`）实际退出1：等待器在05:49:52 UTC发现2027 GPU0空闲，但05:50:18执行前复查发现他人PID17614已占用，当前647文件校验通过后拒绝启动。未初始化渲染器、模型或模拟器，未产生官方分数。该失败完整保留；等待流程现仅对有明确产物证明“启动前被占用”、且尚未开始任何渲染/策略/评估阶段的退出75重新等卡。其余运行错误直接传播。真实子进程检查覆盖占用75、空闲0、源码不符1，以及重试判定对缺产物、版本不符、已启动渲染和普通失败的拒绝；这些是检查流程证据，不能替代官方运行。


## 当前Qwen内存图像入口修复与证据

官方尝试f2365实际退出1：2027六个450×800 RGB视图、reset和0→0.25秒物理一步通过，观测SHA `0cedb648ac9498b64e81de41ed971e832bf3c12ce556a096295ff8b961c8347c`；模型前GPU被他人PID40244占用，检查停止。远端无遗留官方仿真进程（`HUGSIM_CURRENT_RENDER_EVIDENCE.json`、`HUGSIM_AFTER_RENDER_CLEANUP_CHECK.json`）。未运行完整闭环和评分。

随后同一可信观测的CPU检查在9e7的Qwen入口失败：单PIL图像被误当作多图列表展开（`hugsim_real_render_cpu_policy`，实际退出1）。当前0ce/1bdd修复共用backbone入口识别单PIL图像，保留原路径、多图及数值处理。五种输入形式（单路径、路径列表、单内存图、内存图列表、混合多图）及预算/顺序检查随之补齐。

当前0ce的 `qwenimage_render_cpu_policy` 实际退出0：27项定向检查、0失败、0跳过；同一官方渲染观测经实际Qwen checkpoint产生有限10×2轨迹，设备CPU。两台当前源码/配置/checkpoint检查均退出0（`qwenimage_portable_config_2027`、`qwenimage_portable_config_2031`）。当前两树完整CPU回归已确认各184通过、0失败、0跳过，详见下文；新版本GPU与原生闭环结果仍须确认。当前版本PPO/VQA与恢复结果如下；旧180/tree、GPU12不能覆盖本次改动。通用smoke权重未训练驾驶能力，有限轨迹不代表合理驾驶或性能最优。


当前2031子集 `1bdd7b91...` 的 `qwenimage_real_ppo_resume` 已通过，实际命令/SSH/唯一退出标记及外层退出均为0，626文件与9个导入文件哈希匹配。真实Qwen完成PP→VQA→PP五次更新，共享LoRA梯度非零，VQA阶段规划头梯度为0，规划头与LoRA参数均实际变化。独立进程中的当前代码恢复既有先前成功checkpoint的718个AdamW状态及scheduler，step3→4并实际更新参数。恢复生产者为既有旧版checkpoint（SHA `ff11f175...19bb3`），该项证明当前消费者恢复/继续训练，不是不中断训练的逐位一致证明。仍为CPU、受控Waymo ADE与合成VQA监督，不是GPU GRPO、官方RFS或收敛证明。证据 `QWENIMAGE_PPO_RESUME_EVIDENCE.json`。

收集器先前会对不存在的GPU回执留下空本地占位；这些空文件从未计入CPU或GPU通过证据。本轮仅调整任务辅助收集器，先成功读取远端回执再写本地；真实函数的“存在/不存在”两条受控SFTP路径已验证（`REMOTE_RECEIPT_COLLECTION_SELFCHECK.json`），未改变仓库运行源码。


当前完整快照 `0ce069529741ebfb29adae3018aeb01b9bf5330e8277adfe3fc6de26dd174dd2` 的 `qwenimage_full_regression` 已完成：647文件哈希审计，实际命令、SSH、唯一退出标记、控制器和defer均退出0；NAVSIM1.1与2.0各184项通过、0失败、0错误、0跳过，包含五种图像输入形式。每棵树用真实nuScenes mini的235个训练/59个验证样本完成TemplateAgent训练、权重导出、DCP保存和新进程重载推理，各59个预测。XML、训练与推理日志已核对，证据 `QWENIMAGE_FULL_CPU_EVIDENCE.json`。这是当前源码CPU功能证据；TemplateAgent检查不等于完整VLM的NAVSIM官方驾驶评分。当前GPU12项清单仅准备，尚未启动；唯一官方原生闭环任务v3仍待终态证据，不能据CPU结果判整体验收通过。


## 官方HUGSIM原生运行与核验修复（最新）

当前0ce在2027实际执行官方场景0071 easy00，原生模拟器、实际Qwen CUDA策略、原生评分器均返回0并完成22帧（至5.5秒，自然终止；未改官方目标/上限），`closedloop_run_status.success=true`且无清理错误，远端确认无残留官方进程。原生分数HD-Score **0.0269478661**、路线完成率 **0.0922215862**、PDMS **0.2922077922**；数值逐项等于原始eval.json，不是替代评分。这是通用smoke权重的功能证据，日志存在碰撞和不舒适行为，不能据此称驾驶质量或性能最优通过。

原外层任务88d7仍保留退出1：核验脚本错误假设原生轨迹是10×2数组。官方 `traj_transform_to_global` 实际用相邻点计算朝向，把10个二维策略点变成9个全局(x,y,yaw)点，以Python列表保存。第一次只兼容列表后的CPU复核仍因维度假设失败，保留在 `hugsim_native_v3_reverify`；对照官方转换函数修正后，`hugsim_native_v3_reverify_v2`实际退出0，验证22帧9×3有限值、0.5秒间隔、唯一官方产物和精确指标映射。原始eval SHA `6eb911125f0621fe145bf788db14bd1784dc830919cf60e03a59e3163362fde2`，原data.pkl SHA `683fa7527c8c51c28c16ec18527f773a26350cf2a31ebf72c398ed0a0950b93e`。证据 `HUGSIM_NATIVE_RECHECK_EVIDENCE.json`。

该CPU补核验不会把原外层退出1改写为0。已修复任务核验器，官方转换函数的列表/数组正例、错误维度/非有限值/错误间隔反例均检查通过；接下来完整复跑v4，成功后同一执行流程顺序运行当前源码12项GPU矩阵。每项先等待相应数量的空闲卡并执行新鲜资源/源码检查，支持非相邻物理卡；仅启动前明确占用的75重新等卡，任何实际训练/仿真/评分失败直接终止。检查流程自身的语法与受控错误路径不算GPU通过。
