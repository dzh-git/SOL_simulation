# 从GitHub源码开始

GitHub版本包含COMSOL mph/Java建模、矢量传播、局部响应库、五种优化算法、配置、测试、诊断工具、文字结果报告及agent接手流程。原始MPH、复场NPZ、HDF5/SQLite研究数据、运行目录和大型ZIP保留在本地完整交付包，不写入Git历史。

## 在另一台电脑验证代码

1. 克隆并切换到提供的最新分支，进入`SOL_Optimization`目录。
2. 读取`AGENTS.md`、`AGENT_START_HERE.md`、`docs/task_specification.md`和最新诊断报告。物理参数已确认，不需要重新询问。
3. 安装64位Python3.12；运行`setup.bat`安装项目依赖。真实FEM还需要COMSOL6.4及有效Wave Optics许可证。
4. 运行`python -X utf8 -m pytest -q`，再用`python tools/agent_preflight.py`检查机器资源。不启动大模型。
5. 从已通过的均匀控制开始创建新任务：

```powershell
python tools/run_small_comsol_case.py --config configs/nonzero3d_uniform_0p2_control.json --pattern 11
python tools/run_small_comsol_case.py --config configs/nonzero3d_uniform_control.json --pattern 111
```

这些命令会调用COMSOL并创建新的结果目录。先根据新机器资源审视配置，不在原小内存电脑重复三阶非均匀任务。

源码副本测试结果为177项通过、1项跳过；跳过项检查本地保留的真实旧任务，完整交付包中该项可运行。父目录旧项目另有38项测试。两套测试分别在对应目录运行。

仅从源码克隆时没有`DELIVERY_MANIFEST.json`，不要执行`tools/verify_delivery.py`。文档中的历史结果链接只在完整交付包内可用；不要将缺失数据伪造成COMSOL结果。`tools/build_package.py`需要既有真实8码库和证据目录，不能直接对没有数据的新克隆执行。

## 当前科学状态

- 0.2/0.3μm均匀非零三维控制通过原0.5%精度门槛。
- 非均匀条带与二维TM、独立RCWA的场对照通过，但128网格的两个空气面入射审计失败，完整条带基准未验收。
- 圆盘域深250/500/1000nm及深移提取面仍未修复完整复场误差。
- K1/K2/K4局部总场拼接近似失败。源码完整不授权正式优化，尚无经验证的160μm器件或350μm焦点。

后续流程与可复制提示词见`AGENT_START_HERE.md`、`AGENT_PROMPT.txt`。修改焦深、材料或几何使用`run.py configure`或新JSON；修改后新建任务，不覆盖历史快照。


12/6新增：源码克隆可直接运行 `python tools/check_self_consistent.py --task configs/self_consistent_strip_task.json`，只需Python依赖，不需COMSOL或历史场数据。输入模板只含结构/材料/入射；RCWA仅在全部预测冻结后用于独立参考。二维TE真实源验证另用tools/check_2d_te_source.py，需本机COMSOL有效许可证。详见SELF_CONSISTENT_STRIP.md。
