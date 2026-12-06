# 出射与设计面验收 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline. 用户已给出执行顺序和本机范围；不派并行计算，不重复审批。保持独立SOL_Optimization子目录，保留父项目dirty状态，不切换/重置旧分支。

**Goal:** 把资源转向传播级、350μm设计面与候选排序，同时明确160μm出射模型的适用范围。

**Architecture:** 新增稀疏模态列表、通用观测误差和排序工具，复用矢量FFT/CZT与真实盘权重；先读保存预测，再算参考。新协议与旧库验收隔离。200nm圆盘只做有限串行mph验证。

**Tech Stack:** NumPy/SciPy, matplotlib, Python mph/COMSOL Java client-server.

**Spec:** docs/superpowers/specs/2026-12-06-output-observables-design.md

## Global Constraints / Review Focus

- 同一个全局相位乘全部E/H；相对衍射级相位不可拟合。
- 传播距离=350μm−提取深度，不能重复传播100nm。
- 5%只是工程目标，零参考图/无参考/未收敛不能误判通过。
- 排名靠近或误差界未知要保留“不确定”，不将实测差当严格上界。
- 200nm小单胞和1D条带结果均不能自动签发160μm三维模型通过。

## Tasks

- [x] T1 新建tests/test_output_observables.py，验证斜波E/H/功率、公共相位、相对相位破坏干涉、固定Pin、零参考和未知排名界、提取面距离。观察RED，再在solopt/propagation/observables.py实现DownwardOrders、compare_outputs、rank_candidates，GREEN。
- [x] T2 tools/check_output_observables.py复用冻结A/B/C/D多精度预测，用RCWA321/401独立参考；输出传播级、二维设计面图、盘效率、目标网格64/128/256收敛、参考变化和排序JSON/HTML。0新增FEM，新目录/资源监测/所有源hash保留。
- [x] T3 新建configs/output_disk_200nm.json（阶2、radius50nm、深度500nm、保留1.5GB）。复用run_small_comsol_case入口串行跑一档，有资源再跑单变量加密；保存全复场/MPH，输出协议单独后处理，不由旧全谱失败阻断诊断。
- [x] T4 固定160μm种子快照、可重复成本基准和独立可调接口；薄元件探索模型必须先在已有数据上审视并标明未验证。可信3D出射模型仍缺时，禁止搜索或宣传图为已验证SOL。
- [x] T4a 若薄元件不合格，优先补一个输入独立的三维FFT/分层Green体积分小原型，空白/均匀/旋转对称测试后对200nm圆盘传播级交叉验证；仅小网格，不运行160μm体积分。实测其收敛与成本，再记录大口径模型缺口。
- [x] T5 更新最新协议/报告/日志/状态/接手提示、完整测试与审查；本地包及搬移校验、已授权分支源码更新。保留此前所有误差报告和旧失败库。

## Ledger

- Ruling: 用户本轮明确允许继续焦面计算，内部TM电流工作预算不再阻断。其数值仍原样保留。
- Ruling: 完整160μm可信三维求解属于独立模型能力，不能因验收改为5%就假定已具备。先用小参考检验低成本模型。
- Ruling: 复用既有独立子树，父分支存在未提交历史内容，另建worktree将丢失必要数据；不改变本地Git结构。
- Ruling: 薄元件TM C设计面误差98.5%，圆盘约113.8%，不能充当可信筛选器；不浪费资源把它画成正式160μm结果。转向小三维全局耦合原型。


Completion scope: boundedlocaloutputvalidation anddelivery done; formal160umreducedmodel/designplane remains unfinished. T4 delivered fixedinput andpreflight, not a simulatedformaldevice. Finalarchive/source receipts are external to immutablepackage.
