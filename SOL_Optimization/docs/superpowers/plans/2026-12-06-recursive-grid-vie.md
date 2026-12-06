# Recursive axial Green and bounded compression Implementation Plan

> Use superpowers:executing-plans inline, test-driven-development and verification-before-completion. 用户已指定实现/验证顺序，直接执行；复用独立项目子树，不切换dirty父分支。本轮新增FEM=0。

**Goal:** 去掉稠密轴向核，量化同网格等价与压缩误差，打通大周期CZT。

**Architecture:** `axial_green.py`保留可独立测试的前后递推/反射秩一；`grid_vie.py`保留dense参考选项并新增递推、材料/镜像未知量、轴向Galerkin基和可选均匀层预条件；`spectral_grid.py`按整数级填谱并复用CZT。CLI和监测工具明确记录变体，不改写任何保存预测。

**Inputs:** 用户本轮三项要求；docs/task_specification.md、configs/output_acceptance.json和现有GridVIE/FEM/radial保存数据。

**Constraints:** exp(+iwt)、n−iκ、−z传播、固定Pin；保留同一离散下的自项和sign(z−z')；共同相位跨全E/H/全部级；未知量压缩与网格加密分开；5.5GB进程树峰值、可用内存≥1.5GB、单任务串行。160μm先解析谱验证，不据此宣称真实器件通过。

## Tasks

- [x] T1 写40模态/多Nz/近掠射/高倏逝/随机复输入的dense独立积分对照，观察RED。实现D/S/R的O(nz)递推并保留exact diagonal。GridVIE增加dense/recursive选项和应用时间/内存记录，测试响应及同输入输出等价。
- [x] T2 在新目录复现200nm圆盘48/32和2.3μm A/B96/24的同网格出射谱/350μm图/eta。dense与recursive串行，外层采样实际峰值与耗时；不把旧完成后RSS当峰值。
- [x] T3 浮雕格点压缩、偶数网格的镜像奇偶性、轴向正交基的编解码分别RED/GREEN。全阶材料+镜像应与full未知量等价；4/8/12轴向基是近似，独立报告全方程残差和输出误差。测试可选均匀层/循环预条件，保持原精度。
- [x] T4 A/B及留出C用96网格比较压缩，再用最可靠配置做128加密；资源支持则4.6μm/256同横向步长。先小单胞检查，再放大。任何不收敛/资源停止写失败证据，不放宽误差或冒充结果。
- [x] T5 sparse整数衍射级填二维谱、sequential CZT，解析160μm复谱对直接解析场/相位/两盘积分，偶/奇网格及非零原点。大谱不构建modes×target数组；原直接入口继续支持非整数波矢。
- [x] T6 完整测试、一次独立审查、峰值/耗时/加密图中文报告、状态/接手提示、包与搬移、既有GitHub分支源码更新。

## Rulings / progress

- 递推验收为同一离散算子的等价性，目标接近浮点精度；独立迭代的终止误差另报，不用调整相位逐阶掩盖差异。
- x偏振镜像：Px偶x偶y、Py奇x奇y、Pz奇x偶y；只有材料也镜像且网格为偶数时启用。非对称输入拒绝镜像，不静默改几何。
- 轴向基采用相同nz格点上离散正交Legendre基。Galerkin残差通过不代表完整电流通过，只按输出比较判定可用性。
- 不直接跑160μm结构，直到放大与资源证据足够；解析160μm谱明确标注synthetic，不标COMSOL或设计。
- T1/T2 complete: recursive_equivalence_20261206_150309_27a5ad87 retained six frozen-code serial predictions. Same-grid raw output differences <=2.98e-14; no general speedup claim. Original tests used independent stable analytic integrals, including grazing modes.
- T3 complete: material coordinate elimination exact. Ruling: even-grid legacy Nyquist does not commute with reflection, so mirror requires an explicit symmetric discretization; A/B/C output changes measured separately (<0.032%). No silent legacy change. Cost if wrong is output bias, bounded only in measured cases, not full160um.
- T3 Ruling: test local axial column-Jacobi instead of claiming the paper's circulant implementation. Same-A control showed column1559 iterations vs diagonal612; retain diagonal. Full circulant remains future work. A_basis12 intentionally stopped after 4/8 already bracketed useful output accuracy; preserve stop record rather than spend another slow solve. Cost is unmeasured12-rank performance, no claim made.
- T4 partially complete: A/B/C at96 show8-rank image change <0.000514%; A/B128 complete (1.509/1.792% image change from96). Actual4.6um conditional run is ongoing under900s guard. Newcampaign reuses compatible completed cases with originalpreconditioner/time; WinError5 partial campaign preserved.
- Final independent review: recursive_vie_review checked recurrence/codec/complex basis/Nyquist/origin. Important mixed-dimension CZT memory-estimate omission reproduced RED, fixed GREEN; regression rejects before allocation. No further Critical/Important reported. Full suite and campaign/relocation replay pending.

- Final T4/T5 complete within bounded scope: actual conditional4.6um success/stops retained; analytic160um spectrum validated only as propagation. T6 report/handoff/source/package checks are finalized via release receipts; no real160um acceptance.
