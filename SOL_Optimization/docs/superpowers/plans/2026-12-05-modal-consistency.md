# 保存复场的模态一致性诊断计划

> 在当前会话按 executing-plans 逐项执行。用户已经给定同场双分解、逐阶投影和多深度频谱检查的具体路线；沿用已授权的小规模排查，不新增求解或审批。

**Goal:** 用原始保存场区分 E/H 方向分解残差、采样投影误差与真实返回波。

**Architecture:** 增加独立诊断工具，读取已有 NPZ；仅对显著阶在原 MPH 上新建内存中的 Cut Plane/IntSurface，不改模型物理、不调用 solve、不保存回原模型。零阶继续用原入射审计，全部频谱和0.5%门槛不变。

**Tech Stack:** Python/NumPy、现有模态与 RCWA、mph/COMSOL Java API。

**Spec:** 本轮用户给定判据及 docs/task_specification.md。

## Global constraints / review focus

- 保留 exp(+iωt)、exp(-iq·r)、被动 n-iκ 和物理总复 E/H。
- 纯 E 单面分解只识别非零 TM；不得当作 TE、零阶或整体源验收的替代。
- 合成扰动与 RCWA 明确标记；原始 MPH/NPZ 只读且记录 hash。
- 深度相移只沿衰减方向预测，避免把倏逝噪声反向放大；固定入射尺度，不拟合幅相。
- Cut Plane 积分要核验面积、增加积分阶次和分辨率，并与同解采样系数比较；不可把单次积分当作精确参考。
- 本机不新增 FEM 求解，积分子进程最多5.5GB/预留1.5GB/20分钟；失败保留。

## Tasks

- [x] 用解析斜向/倏逝/双向 TM 及 H-only 扰动写失败测试；实现非零 TM 的 E-only 分解和稳定多面预测。
- [x] 新增只读 NPZ 逐阶诊断入口：64/128条带空气面、圆盘多深度，保存贡献排序、完整系数、理论相移残差及图表。
- [x] 对条带主导阶做有限 COMSOL Cut Plane 面积分，保存面积、积分收敛与原模型 hash；不启动新求解。
- [x] 核对用户所述等效电流路线的理论与适用范围；不能把未复现数值写为本机测量。
- [x] 跑项目/父目录测试、检查真实图表，更新中文报告/状态/接手记录和新交付包。

Ruling: 不实现尚未定义/验证的生产全局耦合替代器。本轮取得足够诊断证据后停止本机扩展；保持旧局部库与正式优化关闭。保留现有脏工作区及历史日志，不切换/重置本地分支。

Evidence: docs/MODAL_CURRENT_DIAGNOSTICS.md; independent review corrected physical strip width and request scope. Full delivery verification is stored separately with the generated archive. No production acceptance upgraded.
