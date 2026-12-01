# 通用权重功能测试早期记录（2026-10-23）

> 以下保留本日 `fe9548...`/`716ce1...` 的早期结果。后续已完成新的真实 PPO/恢复/InternVL 检查和 2027 匹配运行库对照；当前源、全部 173 项新回归及仍存在的原环境限制见 [最新分层验收](Framework_Acceptance_20261023.md)。本页“未运行”只描述当时状态。

用户明确本阶段只需功能测试，没有驾驶预训练权重。本轮直接使用现有通用 `Qwen3-VL-2B-Instruct`，不再把 ReCogDrive/UniDriveVLA Stage1 权重作为功能测试前提。正式模型质量、性能和 benchmark 对比仍须另行实验。

**结果：2031 的真实模型 CPU 训练、保存和独立重载通过；2027 的真实模型退出崩溃仍未解决，不能标记为两机全面通过。**

## 源码和本轮修复

- 分支及基础提交：`update-cache / dd6b4914be085c257d3de16bddd37036d9a09abd`，当前改动未提交或推送。
- 本轮完整受测源码标识：`fe9548b7a47870ab15bc9e8c6c86e8739966d2033eb579b90bcb6e755e9991f6`，清单在 `.codex-tasks/20261023-recogdrive-smoke/raw/SOURCE_MANIFEST.json`。
- 2031 使用同版本的 625 文件运行副本，只排除了文档、资源图片和 notebook；运行子集标识为 `716ce1a4bdedfd8274d96b2b513dd792798a81857d77a29d564a5bf46edcf66f`。对应文件逐一与父清单一致，没有另外实现模型或 Trainer。
- 最终检查：2027 的 646 个受测文件、2031 的 625 个运行文件均无哈希差异；两处测试目录中均无残留 Python 测试进程。

本轮发现并修复一个独立的 CPU 存储问题：`Trainer.finish()` 原先也会把 CPU 参数/buffer 的底层存储清空。现在只有 CUDA 的非 DTensor 存储执行显式释放，CPU 使用正常对象生命周期，保留外部引用的参数与 buffer 不再被变成空张量。新增回归实际保留模型引用并比较 finish 前后的参数/buffer。

**这项修复没有消除 2027 的退出崩溃。** 不把存储问题当作已经确证的唯一崩溃原因；GPU 数值路径没有修改，本轮也没有运行 GPU 验证。

## 2031：真实通用 Qwen 功能测试通过

使用标准 Trainer，仅在测试子类中固定三个任务批次；没有替换优化器 step，没有强制成功退出。观察 loss 和梯度使用不持有 Trainer 的独立回调。训练进程正常退出后，另一个进程从 checkpoint 加载并推理。

| 项目 | 结果与范围 |
| --- | --- |
| 模型 | 本地通用 Qwen3-VL-2B-Instruct，LoRA rank 4；单进程 CPU。配置的 ddp 在 world_size=1 时不构成多卡 DDP 验证 |
| 输入 | 同一张真实 nuScenes-mini CAM_FRONT 图像，缩小到 112×112；规划状态/目标和 VQA 问答标签为合成夹具 |
| 更新顺序 | planning → VQA → planning，3 次优化器更新 |
| loss | 1.238722 → 3.200987 → 0.900653，均有限 |
| 真实梯度 | 三批都有非零 LoRA 梯度；VQA 批 planner 梯度为 0，确认任务路由 |
| 权重变化 | VLM LoRA 约 436 万个元素、planner 约 3449 万个元素发生变化 |
| 保存 | `last.ckpt` 与完成标记的 DCP 恢复状态均生成 |
| 独立重载 | 从导出 checkpoint 加载，输出有限 `1×8×3` 轨迹 |
| 进程退出 | train=0、reload=0，两个退出码均由远端 shell 等待子进程后写出，再由本地收集 |

服务器结果目录：

```text
/data/yongkangli/rcdtest_20261023_59e9a2a3/exp/standard_cpu_20261023_bf69ca12
```

本地证据在 `.codex-tasks/20261023-recogdrive-smoke/raw/standard_2031/`：`RESULT.json`、`train.exit`、`reload.exit`、`acceptance.json`、`train.log`、`reload.log`。模型权重重载通过不等于已测试从 optimizer 状态恢复后继续训练。

## 当前源码的回归与控制器边界

| 检查 | 结果 |
| --- | --- |
| CPU 清理及评估错误传播定向检查 | 10 passed |
| NAVSIM 1.1 全部 pytest 子进程 | 167 passed，0 failed，0 skipped |
| NAVSIM 2.0 全部 pytest 子进程 | 167 passed，0 failed，0 skipped |
| 两树 mini 模板策略集成 | 每树完成 fit、导出、重载、59 个验证 token 的有限轨迹检查 |

上表均属于本轮 `fe9548...`，没有用昨日 166 项替代 Trainer 修改后的检查。完整日志、XML 与产物已取回。

另有一个必须单独记录的控制器问题：旧 SSH 辅助函数先读取 stdout 至 EOF，收集外层完整回归状态时发生 900 秒读取超时。远端所有子进程检查和最终组件清单已完成，但**该次外层控制器的退出码未确认**，因此不能写为“控制器正常退出通过”。后续真实模型测试改用远端退出状态文件和 channel 状态读取，2031 的两个退出码已明确验证。

## 2027：真实模型退出仍失败

2027 上，三次真实模型更新、非零梯度与 checkpoint 写入均能完成；初始同进程试验甚至完成了有限轨迹重载，但随后退出码为 139。整体仍记失败，内层 `success: true` JSON 不作为通过依据。

已经保留的对照包括：

- 原始诊断夹具：完成更新与重载后 SIGSEGV。
- 修复 CPU 存储后：仍 SIGSEGV。
- 去掉 GPU 测试器继承和优化器监测包装，改用标准 Trainer：仍 SIGSEGV。
- 预加载 Conda 或系统的 `libgcc_s`：均未解决。
- 把 CPU VLM 全部转换为 FP32：计算更快但仍 SIGSEGV，不能把 BF16 认定为唯一原因。
- 另一次试跑为定位问题而主动中断，退出码 130，单独标记为取消，没有算作代码通过或代码失败。

GDB 选中的实际故障线程在 `elf_machine_rela → dlopen(libgcc_s.so.1) → pthread_cancel_init`；主线程的 GC 栈只是当时的线程状态。2027 为 glibc 2.27、2031 为 glibc 2.31；两机 Python 3.9.25、torch 2.6.0+cu124、Transformers 4.57.6、PEFT 0.17.1。跨机对照提示存在宿主运行环境差异，但**没有唯一归因到某个库版本或硬件因素**，没有全局替换运行库或重装环境。

失败记录和完整 native 堆栈位于该任务 `raw/` 中，包括 `RESULT_initial.json`、各 `standard_*` 目录、`native_backtrace.log`、`GDB_RESULT.json` 和 `NATIVE_RUNTIME.json`。机器可读汇总为 `FINAL_RESULTS.json`，状态明确保留 `OPEN_2027_RUNTIME_FAILURE`。

## 未运行项

最后资源检查时两机 8 张 GPU 均有其他进程，本轮未占用 GPU，也未停止他人任务。未运行：GPU、多 rank DDP、FSDP、compile、真实模型 GRPO、真实模型 optimizer-resume 继续训练、完整 Exp1–5、Waymo/PhysicalAI 正式实验以及官方闭环仿真评分。

因此当前可以继续使用 2031 验证通用权重的模型功能；2027 的 CPU 退出兼容性和 GPU 路径仍是开放验收项。本轮结果不代表模型质量、正式驾驶指标或性能最优。
