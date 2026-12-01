# ReCogDrive 分层功能验收（2026-10-23）

> 历史记录；当前源码、已知失败和重跑状态以 [2026-10-24 分层验收进度](Framework_Acceptance_20261024.md) 为准。

当前阶段按用户要求使用通用权重做功能测试，不以驾驶预训练权重或完整实验成绩为前提。本文区分代码接入、受控功能检查和正式 benchmark；未运行的项目不算通过。

**当前结论：验收进行中。新增普通 FSDP 显存释放检查发现最终评估前仍保留约 8 GiB，已修复 Torch 2.6 DCP 名称缓存持有模型的问题，正在对修复版本重新验证。下文 `c527...` 的 CPU 和 GPU 结果均为修复前证据，不覆盖新改动。官方 benchmark 与性能最优性仍未验收通过。2027 真 Qwen 使用匹配运行库的结果不能当作原系统环境已修复。**

2026-10-24（北京时间）新增 GPU 证据：当前源的 FP32 eager 规划头与固定 main 数值对照通过，真实进程退出 0；这只覆盖规划头，真 VLM、多卡、其他精度/编译模式和官方闭环仍分别验收。

2026-10-23 继续验收：用户要求完整验收通过，任务仍在原会话执行。新补的真实 Waymo TFRecord 转换、训练未来轨迹 ADE/PPO、独立验证帧评分和独立进程重载已通过；GPU 和官方仿真门槛保持开放，不能把此前 CPU 阶段收尾当作完整任务完成。

## 版本和证据

- 分支 `update-cache`，基础提交 `dd6b4914be085c257d3de16bddd37036d9a09abd`；工作区改动未提交、未推送。
- 新修复运行源 `9706facadfbd6838f05bd2526045fee15e9a61f308e653acd89df189a01e42a0`，647 文件，清单 `raw/SOURCE_MANIFEST_fsdpcachefix.json`；由修复前 `c527...` 只更新 checkpoint、Trainer 和失败/清理回归测试三个文件，运行快照内文档保持原快照版本，当前报告单独记录文档哈希。
- 2031 新运行子集 `c0ed0d881db38df29d50f33067539aeda7d7e73295ac50726cee19b07c58577e`，626 文件，清单 `raw/SOURCE_MANIFEST_2031_fsdpcachefix.json`；对应运行文件与完整源一致。旧 `c527...`/`a82...` 快照及关键改动前文件保留。
- 本文的 `raw/` 均指 `.codex-tasks/20261023-recogdrive-smoke/raw/`。每次运行有独立目录，`RUN.json` 固定版本/命令，`RESULT.json` 固定远端退出码，原始日志和 XML 保留。
- 前版的 167/169/170 项及旧真模型结果均保留为历史。下表全部使用新增 horizon 修改后的当前版本；没有用前版结果替代。
- main 数学基线仍为 `d54404796de7a44ca418b96057e3f8c3de3e8c0d`，不因分支更新而偷偷更换基线。

## 原始目标逐项对应

| 目标 | 实现位置和入口 | 功能验收边界 |
| --- | --- | --- |
| 1. 模型、数据、训练、pipeline、评估解耦；多源混训 | `models/recogdrive`、`adapters`、`data/registry.py`、`data/mixture.py`、`train/trainer.py`、`eval/registry.py` | 注册式 loader/evaluator、统一样本契约、同任务 global batch、跨源采样和实际共享 VLM 更新均有检查；全量数据收敛另验 |
| 2. 高效训练 | DDP/FSDP2、block compile、activation checkpoint、prefetch、梯度累积、Muon、EMA、异步 DCP | 能力和受控数值/状态检查已接入；当前真模型 GPU/FSDP/compile、吞吐和显存对照未运行，不能称性能最优 |
| 3. 多数据集训练与评估 | 下表；各数据源转换、loader、reward、evaluator 和闭环协议独立 | CPU/合成资产检查证明接口和控制路径；官方数据、资产和评分结果独立验收 |
| 4. 仓库规整 | canonical 模型、两树兼容导入、wheel/资源/配置/CLI、统一 tests | 包布局与资源检查纳入完整回归；没有另建并行训练系统 |
| 5. 保存恢复、错误传播、清理和扩展 | `distributed/checkpoint.py`、`train/trainer.py`、`infer.py`、`eval/registry.py` | 实际 optimizer/scheduler 恢复、RNG/游标、尾批累积、EMA、导出、评测失败和自有进程回收有证据；不能承诺未来永不需要优化 |
| 6. VQA/planning 交替训练 | `data/vqa.py`、`data/mixture.py`、`adapters/navsim/agent.py`、`utils/vqa_preprocess.py` | 当前真 Qwen CPU 五次 PPO/VQA 更新通过；共享 VLM，规划 rollout 复用，VQA 每批只更新一次；受控数据不能证明收敛或驾驶质量 |
| 7. main 兼容 | `test_main_model_compat.py`、`test_main_grpo_compat.py`、`test_recipe_compat.py` | 默认 4s/8 pose/DDIM 的 CPU eager loss/梯度/轨迹和 LR 对照；当前源新增 FP32 eager 规划头 GPU 对照通过。新增 Flow、Waymo 5s 和 PPO 为显式扩展；其他 GPU 模式不能沿用旧 DiT 哈希结果 |

## 数据 loader、训练与评估接入

| 数据/benchmark | 训练接入 | 评估接入 | 当前验证范围与缺项 |
| --- | --- | --- | --- |
| NAVSIM 1.1 | 缓存/在线特征、IL、PDM GRPO、VQA 混合 | 1.1 PDM 官方入口 | 两树配置/奖励/模型兼容检查；nuScenes-mini 模板集成用于训练基础设施。完整 NAVSIM 真模型 PDMS 未跑 |
| NAVSIM 2.0 | 同一 Trainer/模型；2.0 cache/奖励适配 | 两阶段 EPDMS 与合并编排 | 两树回归和配置继承；当前完整官方 2.0 真模型 EPDMS 未跑，不能与 1.1 PDMS 直接比较 |
| nuScenes | 原始 mini/full 索引、相机/ego/目标、IL、多源混训 | 开环 ADE/FDE 等及评估信息 | 真实 mini 的模板 fit/export/reload/59 token 检查；真实图像 Qwen/InternVL 功能测试。完整真模型 nuScenes 指标未跑 |
| Waymo E2E | TFRecord 转 cache、4/5s IL、显式 ADE/RFS GRPO | 逐帧 rater feedback 与输出接口 | converter/loader/reward/guard/梯度回归；真实 Qwen+受控 Waymo cache/ADE+VQA PPO 测试。真实 TFRecord 全量训练及官方类别聚合未跑 |
| PhysicalAI-AV | 转换/本地 cache、统一 ego/相机/目标、IL/混合 | 开环轨迹 evaluator | CPU 转换/loader/坐标/horizon/配置回归；完整真实模型实验未跑 |
| NeuroNCAP | 策略服务，复用训练 checkpoint | 官方仿真命令及逐场景产物/官方聚合编排 | 协议、配置、受控子进程和失败路径检查；官方场景、NeuRAD 资产与出分未跑 |
| HUGSIM | 同上 | 官方 simulator/结果映射/聚合命令 | CPU 协议、Python/devkit/config 继承、CUDA 可见索引与退出清理检查；官方 3DGS 仿真及成绩未跑 |
| AlpaSim | 同上 | gRPC 策略、官方场景和评分命令 | 本机 stub 的 CPU/gRPC 接口、episode/aggregate 控制检查；NuRec/官方完整仿真及成绩未跑 |

## 专项支持边界

1. **Waymo 奖励**：公开 train 只有未来日志时默认 5s 负 ADE，作为研究代理奖励。RFS 只允许独立训练 split 的 `eval.gz` 标签，拒绝验证/测试集反馈；没有使用公开 val473 奖励训练。逐帧 RFS 不等于官方 cluster average score，缺少官方元数据/聚合器时不自造公式。
2. **闭环完整计划**：支持单任务或多个串行场景、逐场景独立新鲜产物、独立官方 aggregate command、阶段日志和运行状态。缺产物、旧产物、重复产物、非有限指标、非零退出和超时均失败。只有官方资产运行出分后，才算该 benchmark 正式通过。
3. **配置继承**：保留 agent target、LoRA、horizon、归一化、VLM 与 simulator Python/devkit/config。旧 checkpoint 未保存的完整训练配置由调用者提供，不能自动推断。
4. **失败和清理**：训练在资源释放和其他最终评测清理后报告请求的评测失败；standalone CLI 非零。仅 TERM/kill/reap 自己创建的进程组，不处理他人任务、外部远程服务或不属于该 runner 的容器。
5. **交替更新**：同任务 global batch 保持各 rank 一致；PPO 的两次 inner update 只复用规划 rollout，VQA 不调用奖励、只更新共享 VLM。当前受控测试的规划状态/标签和答案是合成的，不是驾驶质量证据。

## 本轮新增修复

- CPU 参数和 buffer 在 `Trainer.finish` 后保留正常存储；外部引用不再被清空。
- 移除 DiT 导入时的两处隐式 `torch.compile`；统一配置决定是否编译 block，数学表达式不变。
- InternVL 按模型所在设备选择 attention：CPU 使用 SDPA，CUDA 保留已有 flex/SDPA 选择。
- 非默认 horizon 的在线规划系统提示由 `trajectory_sampling.time_horizon` 派生，5s 任务不再收到 4s/PDM 提示。默认 4s 原文与 pinned main 的 SHA-256 完全一致；VQA 提示不变。新增数据源的已验证配方使用原始 feature cache 和在线 VLM，不表示任意旧隐藏特征缓存可直接复用。
- 测试侧 SSH 收集使用 channel 退出状态和匹配的 shell 状态，不等待可能被子进程继承的输出 EOF。成功 0、失败 7、继承输出和超时 124 均已实测，超时的自有父子进程已回收。

## 修复前 `c527...` 已通过的证据

机器可读汇总为 `raw/CLOSEOUT_RESULTS.json`，源码和进程审计为 `raw/CLOSEOUT_AUDIT.json`。每个下列目录均保留完整命令、真实退出码、JSON、日志；完整回归另有两树 XML。

本节记录 `c527...` 的历史范围，新增 DCP 缓存释放的完整回归与真模型 GPU 结果单独验收，不用本节旧结果代替。

| 证据目录（raw 下） | 实际结果 | 范围 |
| --- | --- | --- |
| `horizon_full_regression` | 两树各 **173 passed，0 failed，0 skipped**；各 59 个 mini 验证 token；外层退出 0 | 当前完整源的 pytest、真实 mini 模板 fit/export/reload/infer；包含奖励、配置、评分编排、子进程错误、超时、OS 信号及清理检查 |
| `horizon_glibc_qwen` | train=0、reload=0、控制器=0；三次有限 loss，独立重载得到有限 `1×8×3` | 2027；通用 Qwen3-VL-2B、LoRA4、实际缩小图像和合成标签、IL/VQA/IL；保留异步 DCP；使用私有匹配 glibc2.31 |
| `horizon_qwen_ppo` | 5 次有限 loss；PP→VQA→PP；5 次非零 LoRA 梯度、VQA 规划头梯度 0；奖励调用 2 次、各 2 candidates；保存、清理、退出 0 | 2031 原环境；生产 Waymo cache/ADE reward/VQA loader、5s 系统提示、PPO mu2；规划状态和标签、VQA 答案为受控合成数据 |
| `horizon_qwen_resume` | 原 718 个 AdamW 状态恢复；加载权重与原导出逐元素一致；global step 3→4；规划头与 LoRA 真更新；新 DCP、退出 0 | 2031 原环境；独立进程恢复 optimizer/scheduler 后继续训练；不是与不中断训练逐位轨迹相等的证明 |
| `actual_waymo_acceptance_v2` | 当前 converter 从现有真实 TFRecord 字节片段生成训练/验证 cache；实际训练未来轨迹驱动 PPO/VQA 五次更新；训练、验证和独立重载退出均为 0 | 2027 匹配运行库；每个 split 一帧，输入图像缩小；VQA 答案仍为合成。训练帧无 rater 标签，验证反馈只用于评分。逐帧 RFS=4.0 为未收敛通用权重的有效输出，不是官方类别聚合或驾驶质量达标 |
| `horizon_internvl31` | 实际 3/1 tiles，`4×3×448×448`；有限 `1×10×3`；VQA loss 3.090832，7 个答案 token、2,580,480 个非零 LoRA 梯度元素；退出 0 | 2027 原环境；通用 InternVL3-2B 的 5s 前向、答案监督 backward；两张真实但不同步的图像，不是多相机 benchmark 或 optimizer 更新验证 |
| `MAIN_PROMPT_PARITY.json` | 与 pinned main 系统提示 SHA `0283b83f...762c0ce2` 相同 | 默认 4s 提示的真实 Git blob 对照；5s 为显式扩展 |
| `auto_planner_fp32_none_v2` | command/channel/shell/controller/defer 均 0；loss 和预测 max abs=0，34,329,219 个梯度元素 max abs=2.3842e-7，均满足阈值 | 2027 私有匹配 glibc2.31；3090，当前 647 文件全部哈希匹配；固定 main `d544...`，FP32、无 compile、batch4/tokens256、warmup10/iterations50。仅合成输入的规划头推理和 IL 更新，不含 VLM、数据吞吐、DDP/FSDP 或官方分数 |
| `TRANSPORT_ACCEPTANCE.json` | 0、7、继承输出后 0、超时 124；自有父子进程均消失 | SSH 控制器状态与回收检查，独立于 benchmark 分数 |

最后审计：2027 的 647 文件、2031 的 626 文件无哈希差异，两个测试目录均无残留 Python/编译工作进程。最终文档更新不改变受测执行/config 文件；交付文件清单另存 `raw/DELIVERY_MANIFEST_closeout.json`。

## 已知失败、历史修复与未运行项

- **原环境兼容性仍有限制**：2027 的 glibc2.27 真 Qwen CPU 退出 139 已在 `fe9548...`/`48438567...` 记录；CPU 存储修复、libgcc 预加载、FP32、同步保存都没有解决它。当前 `c527...` 在 2027 使用成套 glibc2.31 的单进程对照完成正常退出，没有把原环境判为通过。GDB 的 OpenMP 线程栈和所有旧失败保留，未宣称某一个库是唯一根因。
- **代码修复已验证**：CPU 外部引用存储、导入隐式编译、CPU flex attention、5s 提示、SSH 回收问题均有当前源或对应独立组件证据。PPO 观察器的 BatchSampler/namespace/Mapping 错误属于测试夹具，修正后完整实际更新通过；旧失败目录保留。
- **仍待完成**：当前源真 VLM GPU、多 rank DDP、FSDP/AC/compile、其余精度/编译模式的 GPU 数值与吞吐/显存对照、完整 Exp1–5、全量数据收敛、官方 Waymo 类别聚合与独立训练 RFS 标签实验、官方 NeuroNCAP/HUGSIM/AlpaSim 仿真评分、正式 VQA benchmark 评分。FP32 eager 规划头对照已通过，不扩展解释为这些未完成项通过。
- **其他限制**：随机 persistent worker 增强跨进程恢复不保证 bitwise；旧 checkpoint 未内嵌的模型配置需要显式提供。当前结果不能证明性能最优或未来无需任何优化。

最新资源记录为 `final_resources2027`/`final_resources2031`（2026-10-22 17:44 UTC）：两机八卡均有他人高负载进程。本轮没有占卡、停任务、重装 mmcv、混用 navsim20、修改 UniDriveVLA、commit、push 或发布。

继续验收资源更新：`acceptance_resources2027`/`acceptance_resources2031`（2026-10-23 05:50 UTC）仍有八个外部 GPU 作业。`actual_data2031_v2` 记录 Docker socket 权限不足；2027 无 Docker。HUGSIM 官方源码和可校验的独立工具已放入 2031 的 `/data/yongkangli/rcd_hugsim_acceptance_8a80aecf`，随后在该目录内准备独立环境，不修改现有 `navsim`。源文件和工具包 SHA 分别见 `raw/HUGSIM_SOURCE_REVIEW.json`、`raw/HUGSIM_BOOTSTRAP_INPUTS.json`。

后台续跑计划见 `raw/GPU_ACCEPTANCE_PLAN.json`：空闲卡稳定两次后回到同一会话，先复查资源及源码，再跑单卡 FSDP/AC/compile、两卡 DDP 和当前 planner/main 对照。后台等待与环境安装的实际注册信息保存在任务 raw 目录；资源就绪或安装失败均不直接表示模型验收通过。官方 AlpaSim 另要求 Docker 权限和受控 NuRec 资产访问，现有访问尚未确认；[官方前置要求](https://github.com/NVlabs/alpasim/blob/main/docs/ONBOARDING.md)。

HUGSIM 安装第二次尝试仍失败：本地收集器超过等待时限，随后从服务器恢复到真实 shell 退出码 1，原因是锁定的 `open3d==0.18.0` 下载期间 TLS 连接中断。证据保存在 `raw/hugsim_environment_install_v2` 和 `raw/hugsim_install_v2_recovery`，没有算作环境通过。此前 Git 代理故障已不再出现；2031 无该次残留安装进程。后续仅在 HUGSIM 私有目录配置官方 PyPI 文件镜像和较低下载并发，原 `pixi.lock` SHA `128328d5...4608e` 及包哈希校验保持不变，入口连通证据为 `raw/hugsim_official_pypi_mirror`。该设置依据 [Pixi 官方镜像配置](https://pixi.prefix.dev/v0.73.0/reference/pixi_configuration/#mirrors-for-pypi-resolving-and-pypi-package-downloading)。

测试侧收集器补充使用每次运行唯一的 shell 完成标记，防止 SSH channel 不结束时遗漏真实退出码；缺失、空白、格式错误或冲突的标记均不能被当作通过。新增本地错误路径检查和远端成功 0、失败 7、继承输出 0、超时 124 检查通过，证据为 `raw/TRANSPORT_ACCEPTANCE_marker.json`，超时自有父子进程已回收。此变更限于 `.codex-tasks` 测试工具，未改动受测产品源码，不替代官方仿真或 GPU 验证。

第三次准备在资产下载阶段退出 1，尚未进入环境安装：2031 直连 Hugging Face 连续三次连接失败，证据为 `raw/hugsim_minimal_setup_v3`。已改用本机网络下载公开场景再上传；场景包 325,116,002 字节、SHA `5bc4c688...cb5e` 校验通过，服务器端仍须重新校验和解包。配置预检 `raw/hugsim_policy_config_preflight` 退出 0，确认真实已有测试 checkpoint、Qwen/LoRA4/5s/112 图像配置继承以及评估时关闭 GRPO；该检查没有实例化策略、渲染或评分。预检发现系统无 zsh，后续在私有工具环境安装真实 zsh5.9，保持共享环境和 HUGSIM 原锁文件不变。场景压缩包保留原始 SHA，解包后仅将 `cfg.yaml` 的 `model_path` 指向本地场景目录，并保存原配置及前后哈希。

第四次准备已完成上传、服务器端资产哈希校验/解包、本地场景路径配置和真实私有 zsh5.9 安装；上传器退出 0，资产证据为 `raw/hugsim_minimal_setup_v4/artifacts/asset_manifest.json`。后续 HUGSIM 依赖安装退出 1，原因是镜像把 URL 中的 `#sha256` 编码进文件名，导致 NVIDIA wheel 下载 404，仍未算作环境通过。已停止使用该镜像，将 255 个 wheel 的下载地址直接改到官方文件主机并移除 URL 哈希片段，**独立的 SHA256 字段、所有版本、Git 提交及其他字段逐项比较完全不变**。原官方锁文件保留为 `pixi.official.lock`（SHA `128328d5...4608e`），私有安装使用派生锁文件（SHA `b5d0b59c...ff777`），没有修改共享 `navsim`。变换及官方地址连通检查退出 0，见 `raw/hugsim_dependency_transport_lock`。第二次配置预检 `raw/hugsim_policy_config_preflight_v2` 退出 0，另确认私有 zsh 的 PATH 传递和场景模型路径正确；仿真、策略实例化及官方评分仍未运行。

第五次安装退出 1，失败在 PyTorch3D 固定提交 `75ebeeae...2db47` 的 GitHub 下载，错误为 GnuTLS 连接中断。已改为本机获取相同提交并生成包含完整历史的 Git bundle（49,309,051 字节，SHA `7f34e3b3...06623`），上传器退出 0；下一次安装只为该进程将官方 Git URL 映射到服务器私有副本，不改提交或全局 Git 设置，相关证据保存在 `raw/PYTORCH3D_BUNDLE_INPUT.json` 和 `raw/hugsim_pinned_git_mirror`。依赖构建和完整环境仍待运行通过。

该私有 Git 副本已在服务器通过 bundle SHA256、固定提交、`git fsck` 和重定向后的 Git 查询检查，外层退出 0；这些结果只验证依赖来源与传输，不能代替构建、渲染或评分。第六次安装将复用该副本及既定 wheel 哈希。随后 GPU 等待改为：连续两次稳定空闲、核对源码、启动前再次检查，随后直接运行一项 planner/main FP32 GPU 对照，减少空闲信号在会话恢复前过期的机会。自动选择与执行顺序的本地检查通过；实际 GPU 结果仍须以新运行的真实退出码和产物为准。

GPU 等待器曾在 2026-10-23 11:51 UTC 发现 2027 空闲并退出 0，但 **15:43 UTC 的启动前复查已无空闲卡**，四张卡分别有新计算进程 25125–25128；未启动模型作业。此次同时核对当前测试副本全部 647 文件哈希一致，证据为 `raw/gpu_current_gate_2027`。此前空闲信号不能当作当前资源可用或 GPU 验收通过，后续重新等待并在分配前复查。

第六次安装仍退出 1，新的失败点是 tiny-cuda-nn 固定提交 `48d6989c...a19f9` 的 GitHub 传输中断，证据为 `raw/hugsim_environment_bundle_v6`；此前 PyTorch3D 的私有副本校验成功，未判定整个环境通过。下一步统一准备原锁文件的 9 个 Git 依赖，并按父提交的 gitlink 递归固定子模块，不采用浮动分支。服务器端将逐包核对 SHA256、Git 对象、提交及子模块指针，再在仅允许本地 Git 协议的条件下执行真实递归 checkout 检查。下载来源检查和本机自有超时进程回收自检已通过，完整依赖传输、构建和渲染仍待验收。

GPU 自动首项在 2026-10-23 16:12 UTC 再次检测到 2027 空闲，复核当前全部 647 文件和资源后实际运行，并于 16:16 UTC 正常结束。规划头本次中位耗时：main/当前推理 151.41/142.38 ms，训练更新 108.72/88.37 ms；对应吞吐 26.42/28.09 与 36.79/45.26 samples/s，分别提高约 6.34% 和 23.03%。训练峰值 allocated 为 696.85/698.91 MiB，reserved 均为 742 MiB；推理峰值 allocated 为 157.05/164.99 MiB，reserved 均为 178 MiB。这是一次相同合成输入/精度/批量的规划头测量，不能证明全框架最优、整体显存下降或驾驶质量。16:18 UTC 再次核对资源和源文件通过，随后分别在 0/1 卡和 2 卡开始真 Qwen DDP2、FSDP1 基线训练/导出/重载检查，结果待收集。

随后 `c527...` 的真 Qwen DDP2、FSDP1、FSDP1+AC、FSDP2+AC 四项受控训练/导出/DCP/重载检查均返回 0，所有 rank 的有限 loss、非零梯度、实际参数更新和 `1×8×3` 重载轨迹检查通过；AC 两项实际包装 28 层。证据为 `raw/GPU_BASELINE_AC_RESULTS.json` 及对应目录，规划状态和 VQA 答案仍为合成，不是收敛或官方分数。

普通 Trainer 的独立检查 `raw/native_fsdp_memory_audit` 进一步发现真实失败：最终评估前仍 allocated 8,682,716,160 字节，原始 shell 退出 1；初始收集器还触发退出标记创建与 channel 状态的竞争，原始失败及恢复日志均保留。收集器补充在 channel 已结束后重读标记，新增竞争检查通过。Torch 2.6 安装源和独立 CPU 弱引用实验确认，DCP 的 `_get_fqns` 无界缓存保留模型，清缓存即可回收；证据为 `raw/FSDP_STATE_CACHE_SOURCE.json` 和 `raw/dcp_model_cache_repro`。

新 `9706...` 修复在最终评估前及训练收尾清理该可选名称缓存，不清空 DTensor 的底层存储，不改 forward/loss/评分数学。新增单元检查要求检查点缓存的模型在最终 evaluator 开始前已回收，同时保留原有 CPU 外部引用存储检查。新版本定向测试、普通 FSDP 显存检查、完整两树回归及 GPU 组合检查分别收集证据，待全部通过后再更新结论。

## 2027 的已验证 CPU 运行方式

原 Conda Python/包保持不变。测试仅把匹配的 loader/libc 库放在独立目录 `runtime_20261023_glibc231_75aa89b4`，源路径和逐库 SHA 在 `raw/ISOLATED_GLIBC.json`。下面函数只影响调用的 CPU Python 进程：

```bash
rcd_cpu_python() {
  local rcd_cpu_libc=/data/yongkangli/rcdtest/runtime_20261023_glibc231_75aa89b4
  CUDA_VISIBLE_DEVICES="" "$rcd_cpu_libc/ld-linux-x86-64.so.2" \
    --library-path "$rcd_cpu_libc" \
    /data/yongkangli/miniconda3/envs/navsim/bin/python "$@"
}
```

在当前代码目录，将单进程 CPU 命令的 `python` 换成 `rcd_cpu_python` 并保留原环境变量和参数即可。这个对照只验证了当前单进程 CPU 路径，不代表多进程、GPU 或子进程自动继承了该运行库；2031 本轮使用原环境即可通过。

## 使用和后续正式验收

通用入口、stage/数据集配方见 [Train/Eval](Train_Eval.md) 和 [Experiment Recipes](Experiment_Recipes.md)；Waymo 的标签与划分要求见 [Waymo RL](Waymo_RL.md)；闭环场景与官方评分命令见 [Closedloop Evaluation](Closedloop_Evaluation.md)。原始失败和前版结果见 [Functional Test](Functional_Test_20261023.md)，不能替代当前版检查。

GPU 空闲后先运行当前源 `check_gpu_training.py` 的单卡、多 rank DDP、FSDP/AC/compile 保存重载检查，再做相同数据/精度/批量/更新预算的吞吐、显存和 main 数值对照。之后在独立训练/验证划分上跑完整数据集和官方仿真评分；缺失资产须先补齐。已有通用权重可用于这些 smoke 检查，正式模型质量另验。
