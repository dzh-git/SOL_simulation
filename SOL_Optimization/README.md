# 周期方形 SOL：近场仿真与衬底内部聚焦

最新直接投影阶段（优先于下文历史）：先读docs/PROJECTED_VIE.md和PROJECT_STATUS/projected_vie_validation。本轮0新增FEM，整个RHS/GMRES/流式完整残差/出射积分已在8基坐标实现。A/B/C同网格复谱差<=1.295e-13，新鲜A128/restart30为203.89→47.094秒（4.329倍），峰值308.63→184.35MB；4.6μm256已用192初值收敛，222.375秒/373.28MB，192→256图变化2.001738%。不要重复已完成的投影核、圆盘FEM、旧内部电流或4.6μm超时任务。

先校验包、pytest，用run_projected_validation.bat --campaign results/projected_vie_20261206_204546_9dca98de重绘，0新求解。无参数会重新跑小基准。单模型用tools/run_grid_vie.py显式--execution projected --basis-size 8 --material-only --mirror --nyquist-policy symmetric --gmres-restart 30；同物理/samenz/Q横向加密可--initial-state旧current_coefficients.npz，改物理或Q会拒绝。当前κ=0限定。

接下来应实现并验证横向环带矢量/角向基及方边/角部自由度，保留方形周期的全局耦合；从作用到出射均直接投影/分块，不能只减少Krylov却再次展开全XYrank网格。用已保存A/B/C96/128与4.6μm192/256检查出射复E/H、350μm图、eta500/1000、独立基/网格误差与成本。2012²/1132位当前仍有14160408复未知量，restart+4=7.703GB、保守+7=8.383GB，另有FFT与1.717GB缓存；短重启本身不足以支持本机160μm。资源/输出校准前不启动真实1132位或正式优化，不用旧K拼接、薄屏或m0代替。正式350μm图/焦点/FWHM仍没有。

保留全部原MPH、复场、系数、失败与配置。默认仍只有限Python；本轮0新增FEM，5.5GB峰值/至少1.5GB系统可用、单任务串行。下文为历史阶段，冲突时本段与最新用户范围优先。


最新（12/6，0新增FEM）：[递推核与压缩报告](docs/RECURSIVE_VIE.md)。同网格dense/recursive出射差<=2.98e−14，A/B峰值约970→579MB；8轴向基的A/B/C图变化<0.000514%，2.3μm A/B的96→128图变化1.509%/1.792%。新增 `run_recursive_validation.bat` 串行一键Python验证，支持保存数据重绘及hash检查恢复。4.6μm实测与解析160μm谱验证见专门报告；解析谱不是器件图。**真实160μm仍受完整物理工作区内存限制，尚无正式350μm图或优化结果。** 下一步先投影/流式算子或径向/边角基，不直接启动全口径。以下“最新/本轮”段落保留历史阶段，以本段与PROJECT_STATUS最新条目为准。

最新输出验收（12/6）：[出射传播级与设计面](docs/OUTPUT_OBSERVABLES.md)取代完整内部电流作为推进前置条件。新增2个二阶200nm圆盘FEM：两网格350μm图变化0.2645%；新输入独立全局3D Python原型对FEM图误差0.2674%。2.3μm三维径向A/B的64→96网格图变化4.05%/3.25%，两目标排序稳定，仅为自收敛。160μm确定1132位输入已保存，但可信快速全口径模型和正式设计面仍未完成；下一步优先降阶/压缩全局3D求解，不回到完整TM电流预算，不用失败薄元件或旧K拼接补结果。

以下为历史阶段记录，遇到冲突以最新用户输出协议和PROJECT_STATUS.json/output_observable_validation为准。

最新内部核验（12/6）：[浮雕电流与固定网格预检](docs/INTERNAL_CURRENT_VALIDATION.md)已完成，0新增FEM。同241谐波/128轴向平均下，A/B中央九位ΔJ误差TE0.02216%、TM0.50523%，目标位0.02096%/0.31020%；但不截输出频谱时TM C差异1.00054%、RCWA参考自身仍变0.37177%，完整TM电流未验收。保存50nm TE解内部J对RCWA0.000129%，VIE对FEM0.004800%；内部E/H也已核验。真实500/1000nm三维上部网格节点/连接一致，只有mesh-only证据；本轮未启动三维场求解。先解决完整TM参考/表示收敛，再决定3D；160μm/350μm/FWHM仍未验证。

以下为此前各阶段记录，以本段和PROJECT_STATUS.json的新internal_current_validation范围为准。

最新本机阶段（12/6）：[自洽条带与二维TE验证](docs/SELF_CONSISTENT_STRIP.md)已通过指定前两项。输入独立VIE对A/B及两个留出编码的TE/TM外部复E/H最坏0.106%、非零谱0.07331%，通过1%阶段目标；新增显式二维TE端口入口的平界面/条带源审计0.01264%/0.009005%，通过0.5%。仅2个新二维TE求解，无3D任务。原型仅全局1D，不是已验证的三维分块模型；完整高频TM电流、旧默认源/库、径向3D与160um/350um正式设计不自动验收。

最新12/6：[同场双分解、原MPH逐阶积分与极化电流复核](docs/MODAL_CURRENT_DIAGNOSTICS.md)已完成，无新FEM求解。128网格原源审计仍失败，纯E非零TM残差约0.01%仅作诊断；11阶积分仍见E/H不一致，不代替全谱验收。独立RCWA复现中央九位电流变化的TE27.4747%、TM13.7129% E0贡献；这不是自洽全局耦合求解器。先复现这些诊断，再在高内存机器固定界面块网格做参考；不扩失败局部库或正式优化。

通过GitHub克隆得到的是代码、配置、测试和文字报告。原始MPH、复场、数据库与交付ZIP保留在独立完整交付包中，未纳入Git历史。源码克隆的安装和验证步骤见[GitHub源码使用说明](docs/GITHUB_CHECKOUT.md)；`verify_delivery.py`仅用于带交付清单的解压包。

本项目与父目录旧的有限圆片程序独立。正式配置为：160 μm方形周期、100 nm径向编码、150 nm GaN浮雕、405 nm均匀x偏振平面波从空气向下入射，在GaN内距上表面350 μm的固定平面计算直径500/1000 nm圆盘的净功率。

**交付状态：全部软件模块、统一参数接口、有限真实数据及接手流程已准备。0.2/0.3μm均匀非零三维基准现已修复，均通过0.5%；非均匀三维与K=1/2/4局部模型仍未验收。** 请先读[简明结果报告](RESULTS_REPORT.html)、[本轮修复证据](docs/NONZERO3D_REPAIR.md)和[接手流程](AGENT_START_HERE.md)，可复制[接手提示词](AGENT_PROMPT.txt)。没有正式优化或350μm有效焦点。

GaN采用已确认的标量理想透明模型 n=2.544217266837、κ=0。只对界面附近建立COMSOL全波模型，随后由Python在均匀GaN半空间内传播；本版忽略背面反射。**旧400 nm薄膜不是本项目的聚焦衬底。**

最新[二维等价、衬底加深与深移切面验证](docs/DIMENSIONAL_DEPTH_DIAGNOSTICS.md)：非均匀条带三维二阶扫掠与二维TM、独立RCWA的场对照通过0.5%，实际传播E/H0.0832%/0.1060%，但128网格源审计两个面失败、完整条带基准仍未验收；圆盘加深到0.5/1μm并深移切面仍未通过。条带结果不覆盖径向曲率或正式器件，局部模型/正式优化继续关闭。

12/5新增[密采样、反射、固定邻域及RCWA诊断](docs/DIAGNOSTIC_FOLLOWUP.md)：已排除把0.3/0.2μm误当采样步长，严格周期面闭合通过；非零3D仍失败。固定K4远处编码影响由COMSOL与独立RCWA一致重现，当前局部输出场近似不能用于正式优化。新增诊断入口和原始数据随包保留，不自动替换生产验收。

该段为修复前历史。最新已通过控制用全场周期端口与独立实际入射E/H审计，命令为`python tools/run_small_comsol_case.py --config configs/nonzero3d_uniform_control.json --pattern 111`；0.2μm用`configs/nonzero3d_uniform_0p2_control.json --pattern 11`。均匀专用扫掠网格拒绝非均匀编码。三阶非均匀参考受本机RAM限制停止，不应反复启动；新机器须先按接手流程配置资源。

## 在另一台电脑运行

1. 将交付包解压到较短路径（如 D:\SOL），安装COMSOL6.4和有效Wave Optics许可证，以及Python3.12。代码自动发现COMSOL，不需要修改安装路径，也不修改许可证或DLL。
2. 编辑 `configs/production.json` 的波长、材料、浮雕高度、周期、编码宽度、焦深和计算预算。无需修改Python代码。
3. 双击 `run_full_project.bat`。如缺少Python依赖，脚本先在本项目`.venv`中安装；首次安装需要联网。

结果写入新的 `results/full_<时间>_<随机号>/`，终端打印简单中文 `report/report.html` 的路径。流程依次执行背景验证、数值收敛、局部性、真实小三维周期结构对照，再决定是否建完整库和优化。**物理门槛不通过时输出失败/不确定报告并停止后续阶段，一键运行不保证该物理近似必然成立。**

本机只使用 `run_local_validation.bat`：小周期原型、最多20个验证模型、有限响应库。原型保留405 nm、100 nm结构和150 nm高度，但周期/目标区另有明确的小测试设置，不能被当作160 μm器件结果。该有限验证永远不签发生产优化通过状态。

## 最常修改的参数

| JSON位置 | 作用 | 缓存影响 |
|---|---|---|
| `target.focal_depth_um` | 从基底上表面向下的焦深 | 可复用兼容响应库，重建传播/贡献缓存 |
| `physics.wavelength_nm` | 真空波长 | 新响应库与传播缓存 |
| `physics.ring_n/ring_kappa`、`substrate_n/substrate_kappa` | 浮雕/基底光学常数 | 新响应库并重新验证 |
| `geometry.ring_height_nm`、`cell_width_nm` | 浮雕高度、径向位宽 | 新响应库并重新验证 |
| `geometry.period_um` | 周期方形边长 | 可复用兼容平面响应，重新做周期结构适用域验证 |
| `database.half_width` | 单侧局部编码数K，窗口2K+1 | 重新检查局部性与数据库覆盖 |
| `optimization.algorithm` | dbs / sa / ga / bpso / nsga2 | 新优化任务或相同签名检查点 |
| `resources` | RAM、系统保留量、数组及数据库预算 | 只结束本任务子进程，保留检查点 |

`eta_500`与`eta_1000`分别选择第一个/第二个圆盘目标；`weighted`的两权重需明确指定。NSGA-II同时优化两个效率，不使用加权和冒充Pareto。加权和aη500+bη1000等价于中心盘权重a+b、外围环权重b。

## 文件结构

```text
SOL_Optimization/
  configs/                    本机测试与另一台电脑正式配置
  solopt/
    comsol_backend/           mph建模、求解、复场导出、独立进程和资源保护
    coupling/                 局部耦合、网格/PML、远端完成和3D验证
    response_database/        HDF5复场、SQLite索引、版本和缺失队列
    geometry/                 径向编码及方形周期几何
    nearfield/                相干TE/TM矢量重构、增量目标场和贡献缓存
    propagation/              周期矢量角谱和小目标区CZT
    objectives/               真正E/H能流与圆/像素交面积积分
    initialization/           符号一致的菲涅尔种子
    optimization/             五算法、去重、随机种子、检查点
    reporting/                中文HTML/Markdown与真实图像
  tests/                      独立数值与工程测试
  docs/                       约定、开发证据和已知限制
  run.py                      命令入口
  run_local_validation.bat    本机有限验证
  run_full_project.bat        高性能电脑完整受门槛控制的流程
```

## 命令与恢复

```powershell
python -X utf8 run.py check --config configs/production.json
python -X utf8 run.py all --config configs/local_validation.json
python -X utf8 run.py full --config configs/production.json
python -X utf8 run.py report --run-dir results/<原运行目录>
python -X utf8 run.py full --run-dir results/<未完成运行目录>
python -X utf8 -m pytest -q
```

统一参数接口（创建新配置，不覆盖现有配置）：

```powershell
python run.py configure --config configs/production.json --output configs/my_design.json --focal-depth-um 400 --cell-width-nm 80
python tools/agent_preflight.py
python tools/run_small_comsol_case.py --config configs/local_validation.json --pattern 000
python run.py propagate --nearfield results/<真实3D提取目录>/fields_TM.npz --fine-source
```

材料可通过 --ring-n/--ring-kappa/--substrate-n/--substrate-kappa 修改；波长、介质块高度、周期也有同名带单位选项。其他数值/优化参数编辑输出JSON。run_full_project.bat可接收这个配置文件作为第一个参数。独立propagate不会启动COMSOL，也不要求局部响应库成立；会验证原始任务、材料/几何/提取面契约与源模型校验和，并在数据解压前检查源、CZT和目标内存。

省略`--run-dir`会新建目录。显式恢复要求配置快照完全匹配；修改物理或优化设置后使用新目录。不要覆盖旧快照。数据库与传播缓存分别检查签名；不会把旧数据重命名为新材料结果。

程序只保存选中候选的目标面复场，优化循环不为每个候选绘制整幅XY/XZ图、不调用COMSOL。缺码收集为离线补算队列。原始.mph和复杂场数据与配置/版本对应保留。

## 如何理解结果

- `COMSOL`近场是实际求解结果；`Python`目标面是矢量传播/重构预测，二者分别标注。
- 功率使用向下 `.5 Re(E×H*)`；分母是固定平面波每周期入射功率。没有使用随候选变化的总透射功率作分母。
- 周期侧面分别记录并检查相反面的通量抵消。κ=0吸收是解析零，不能写成已做非零损耗体积分。
- 目标盘固定在设计深度；没有验证有效焦区时，焦点/FWHM保持null。盘功率仍可计算。
- 三维周期对照检查平面库的曲率、拼接缝和角部误差。小结构通过仍不等于160 μm完整器件已经全波验证。
- 完整场增量重算的一致性只证明缓存算法正确，不证明局部电磁近似正确。

本机实际结果与尚未验证部分见随项目交付的简明报告及 `docs/` 中的执行记录。

交付包保留8码HDF5/SQLite小数据库及真实求解记录。旧结果中的绝对路径保留为原始来源；运行时优先本地attempt相对目录。新导出用模型/任务/参数签名校验；旧导出搬移时必须保留交付清单以校验原始NPZ、MPH与task.json。修改配置后新建运行；严格相同的配置可显式resume。物理兼容HDF5数据按响应签名读取，旧物理验收关口不会自动升级为新验证协议的通过状态。


最新密采样补充：条带三维与二维TM/RCWA场对照通过，但同一MPH的128网格空气面源审计z225/275/350nm为0.543/0.301/0.910%，两个面失败，完整条带基准仍未验收。128网格传播E/H0.0869/0.1216%仍过0.5%。不要把64网格源审计通过当作采样收敛。先查非零倏逝级中的有限元导数/插值残差；零阶源幅相与功率误差很小，与旧零阶照明错误区分。新提取用tools/check_dimensional_depth.py --source-job <实际attempt目录> --dense-grid，不增加FEM求解。详见docs/DIMENSIONAL_DEPTH_DIAGNOSTICS.md。
