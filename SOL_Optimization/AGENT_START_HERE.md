# 另一台电脑的 agent 从这里开始

最新直接投影阶段（优先于下文历史）：先读docs/PROJECTED_VIE.md和PROJECT_STATUS/projected_vie_validation。本轮0新增FEM，整个RHS/GMRES/流式完整残差/出射积分已在8基坐标实现。A/B/C同网格复谱差<=1.295e-13，新鲜A128/restart30为203.89→47.094秒（4.329倍），峰值308.63→184.35MB；4.6μm256已用192初值收敛，222.375秒/373.28MB，192→256图变化2.001738%。不要重复已完成的投影核、圆盘FEM、旧内部电流或4.6μm超时任务。

先校验包、pytest，用run_projected_validation.bat --campaign results/projected_vie_20261206_204546_9dca98de重绘，0新求解。无参数会重新跑小基准。单模型用tools/run_grid_vie.py显式--execution projected --basis-size 8 --material-only --mirror --nyquist-policy symmetric --gmres-restart 30；同物理/samenz/Q横向加密可--initial-state旧current_coefficients.npz，改物理或Q会拒绝。当前κ=0限定。

接下来应实现并验证横向环带矢量/角向基及方边/角部自由度，保留方形周期的全局耦合；从作用到出射均直接投影/分块，不能只减少Krylov却再次展开全XYrank网格。用已保存A/B/C96/128与4.6μm192/256检查出射复E/H、350μm图、eta500/1000、独立基/网格误差与成本。2012²/1132位当前仍有14160408复未知量，restart+4=7.703GB、保守+7=8.383GB，另有FFT与1.717GB缓存；短重启本身不足以支持本机160μm。资源/输出校准前不启动真实1132位或正式优化，不用旧K拼接、薄屏或m0代替。正式350μm图/焦点/FWHM仍没有。

保留全部原MPH、复场、系数、失败与配置。默认仍只有限Python；本轮0新增FEM，5.5GB峰值/至少1.5GB系统可用、单任务串行。下文为历史阶段，冲突时本段与最新用户范围优先。


## 当前接手顺序：复用递推与8基，解决完整工作区

先读 docs/RECURSIVE_VIE.md 与 PROJECT_STATUS.json/recursive_vie_validation。本轮0新增FEM：同网格递推等价；材料裁剪/镜像/轴向基已分开测；8基在A/B/C图上的变化<0.000514%，2.3μm A/B96→128图变化1.509%/1.792%。4.6μm实测及解析160μm谱CZT验证由独立目录保存，完成/停止见报告，不要重复完成的工况。解析谱不是器件数据。

先验证包与pytest，再用 `run_recursive_validation.bat --equivalence <本地已保存目录> --compression <目录> --spectrum <目录>` 重绘，无新增VIE或FEM；路径见PROJECT_STATUS。无参数会重新串行跑全部小Python基准，可加 `--skip-4p6`。`--run-dir`只用于明确恢复campaign，阶段hash变化会拒绝。当前GridVIE仍只支持κ=0。

下一项模型工作：使压缩算子的应用也不展开完整nz物理工作区，先验证直接投影/流式轴向递推；若仍不可放大，再试径向环带基并在方边/角部补自由度，保留方形周期全局耦合。用A/B和留出径向编码分开检验压缩、横向加密、轴向加密的输出图/eta/排序，记录实测峰值和成本。完整向量在160μm最低采样仍6.21GB，不能只按8基Krylov估RAM。目的电脑预算明确可承受且输出有校准后，才解已保存1132位确定结构、生成第一张正式350μm图，再用DBS筛选并精算领先候选。未提供严格误差界时不认证接近候选的排序。

镜像必须显式 `--nyquist-policy symmetric`；legacy保持原离散，二者变化单列。8基是输出校准的近似，Galerkin残差不代表完整电流。column块Jacobi在同A上慢于diagonal；已完成参考不要重跑，不回到旧K库、失败薄元件或完整TM前置。当前原电脑只做有限Python验证，0新增FEM。以下段落为历史，冲突时本节和最新用户指令优先。

最新输出验收（12/6）：[出射传播级与设计面](docs/OUTPUT_OBSERVABLES.md)取代完整内部电流作为推进前置条件。新增2个二阶200nm圆盘FEM：两网格350μm图变化0.2645%；新输入独立全局3D Python原型对FEM图误差0.2674%。2.3μm三维径向A/B的64→96网格图变化4.05%/3.25%，两目标排序稳定，仅为自收敛。160μm确定1132位输入已保存，但可信快速全口径模型和正式设计面仍未完成；下一步优先降阶/压缩全局3D求解，不回到完整TM电流预算，不用失败薄元件或旧K拼接补结果。

以下为历史阶段记录，遇到冲突以最新用户输出协议和PROJECT_STATUS.json/output_observable_validation为准。

最新内部核验（12/6）：[浮雕电流与固定网格预检](docs/INTERNAL_CURRENT_VALIDATION.md)已完成，0新增FEM。同241谐波/128轴向平均下，A/B中央九位ΔJ误差TE0.02216%、TM0.50523%，目标位0.02096%/0.31020%；但不截输出频谱时TM C差异1.00054%、RCWA参考自身仍变0.37177%，完整TM电流未验收。保存50nm TE解内部J对RCWA0.000129%，VIE对FEM0.004800%；内部E/H也已核验。真实500/1000nm三维上部网格节点/连接一致，只有mesh-only证据；本轮未启动三维场求解。先解决完整TM参考/表示收敛，再决定3D；160μm/350μm/FWHM仍未验证。

以下为此前各阶段记录，以本段和PROJECT_STATUS.json的新internal_current_validation范围为准。

最新本机阶段（12/6）：[自洽条带与二维TE验证](docs/SELF_CONSISTENT_STRIP.md)已通过指定前两项。输入独立VIE对A/B及两个留出编码的TE/TM外部复E/H最坏0.106%、非零谱0.07331%，通过1%阶段目标；新增显式二维TE端口入口的平界面/条带源审计0.01264%/0.009005%，通过0.5%。仅2个新二维TE求解，无3D任务。原型仅全局1D，不是已验证的三维分块模型；完整高频TM电流、旧默认源/库、径向3D与160um/350um正式设计不自动验收。

最新12/6：[同场双分解、原MPH逐阶积分与极化电流复核](docs/MODAL_CURRENT_DIAGNOSTICS.md)已完成，无新FEM求解。128网格原源审计仍失败，纯E非零TM残差约0.01%仅作诊断；11阶积分仍见E/H不一致，不代替全谱验收。独立RCWA复现中央九位电流变化的TE27.4747%、TM13.7129% E0贡献；这不是自洽全局耦合求解器。先复现这些诊断，再在高内存机器固定界面块网格做参考；不扩失败局部库或正式优化。

若从GitHub克隆，请先读[源码使用说明](docs/GITHUB_CHECKOUT.md)：源码不含原始求解结果和8码研究数据库，不能直接恢复本文的历史任务；先运行测试、预检和新建的小控制。只有完整交付包包含`DELIVERY_MANIFEST.json`并适用`tools/verify_delivery.py`。

**最新补充：** [二维等价与衬底深度诊断](docs/DIMENSIONAL_DEPTH_DIAGNOSTICS.md)已完成。200nm周期/50nm条带的真实三维二阶扫掠模型与二维TM、独立RCWA均过0.5%，三维面传播E/H0.0832%/0.1060%。追加128网格两个空气面源审计失败，完整条带基准仍未验收；这只验证所测平移不变条带场对照。150nm周期小圆盘底部250→500→1000nm、源面深移至900nm后，完整复场仍约1.5%–2.4%，未修复；新二维TE实际照明也失败，不能替TE库签字。先读这份报告，不在本机继续扩大加深/三阶任务。新诊断种类extruded3d只供条带，不是径向SOL。

**最新修复优先：** 先读[NONZERO3D_REPAIR.md](docs/NONZERO3D_REPAIR.md)。两个原失败的0.2/0.3μm均匀覆盖三维基准已修复：E约0.000080%、H0.1267%、独立面传播约0.0639%，实际入射与功率均过0.5%。根因定位到旧实现实际入射复幅/功率不符设定；采用官方全场周期端口替换。非均匀三维二阶仍失败，三阶受RAM限制；K4远端影响仍由RCWA确认，禁止直接优化。下面修复前待查项作为历史，不应重复。

本项目代码已经覆盖 COMSOL 自动建模/求解/复场提取、独立矢量衍射、真实响应数据库、近场重构、五种二进制优化算法、参数接口、验证关口和结果报告。**软件交付完成与物理验收通过是两件事：目前局部响应路线未通过，不能直接产生可信的正式优化 SOL。**

直接可复制的委托文字见 AGENT_PROMPT.txt；机器可读状态见 PROJECT_STATUS.json。

**12/5修复前诊断（历史）：** [小模型诊断结果](docs/DIAGNOSTIC_FOLLOWUP.md)保留同解密采样、严格相对面闭合与PML审计。0.3/0.2μm是周期，不是采样；此前仅换侧边界或网格未修复，最新全场端口已修复均匀控制。固定K4远端影响由RCWA重现，仍需保留全局相互作用的替代近似。

## 0. 先读与安装

依次读取 AGENTS.md、docs/task_specification.md、README.md、PROJECT_STATUS.json、RESULTS_REPORT.html 和 docs/DEVELOPMENT_LOG.md。本文件和新配置描述的是空气向下入射、GaN半空间内部聚焦；历史父项目的400nm薄膜、+z有限光束不适用。

将项目完整解压到短路径，例如 D:\SOL\SOL_Optimization。安装 COMSOL6.4/Wave Optics有效许可证及64位Python3.12。运行 setup.bat 安装锁定依赖。所有命令在本项目根目录执行；优先使用 .venv\Scripts\python.exe（下文简写python）。不修改COMSOL安装文件、DLL或许可证。

首次编辑前运行：

```powershell
python tools/verify_delivery.py
python tools/agent_preflight.py
python -X utf8 -m pytest -q
python -X utf8 run.py check --config configs/production.json
```

preflight不启动求解，可加 --prepare-config 生成只改变CPU/RAM预算的新目的电脑配置，不会签发物理通过状态。交付清单在代码/配置修改后出现相应校验变化是正常的；不要更新原始求解文件以伪装成新结果。

## 1. 修改设计参数

统一输入是JSON配置。保留 configs/local_validation.json 为小测试，configs/production.json 为160um正式目标模板。不要编辑派生si字段。

```powershell
python -X utf8 run.py configure --config configs/production.json --output configs/my_design.json --focal-depth-um 400 --cell-width-nm 80
```

还支持 --wavelength-nm、--ring-n、--ring-kappa、--substrate-n、--substrate-kappa、--ring-height-nm、--period-um。已有显式编码而几何改变时，可明确加 --clear-pattern 重新生成种子；程序不会静默截短旧编码。输出文件不得已存在。

其他网格、PML、算法、K窗口、采样、目标和预算直接编辑该JSON。改焦深可以复用物理兼容响应，但传播缓存及目标验证失效；改材料、波长或结构必须新建响应签名。默认eta_500是可编辑示例，两个目标的优先级未由用户指定。

## 2. 先复现已修复均匀基准，再收敛非均匀三维

```powershell
python tools/run_small_comsol_case.py --config configs/nonzero3d_uniform_0p2_control.json --pattern 11
python tools/run_small_comsol_case.py --config configs/nonzero3d_uniform_control.json --pattern 111
```

新三维配置显式使用`reference3d_excitation=periodic_ports`，自动核验两侧全部传播级/偏振。历史缺字段文件按`scattered_legacy`保留解释；验证协议3阻止旧关口自动继承。`reference3d_mesh=uniform_swept`仅适用于全零/全一控制，非均匀必须standard。实际入射复E/H、独立反射功率、侧流和闭合余额都要通过，不能用假定Pin补出反射率。

高性能机器复制`configs/nonzero3d_patterned_lowmem.json`，先预检并明确提高到本机可承担的资源预算，然后单独执行一个三阶100小圆盘工况。当前150nm周期/50nm径向步长只是数值原型；二阶传播1.77%/2.12%失败，三阶多种内存策略在本机终止。不要在本机再重复这些任务。通过后再扩到原100nm位宽、真实曲率/缝/角部，分别检查网格、端口距离、倏逝尾和功率收敛。`reference3d_max_port_modes`显式控制模式数；不要运行160μm全波参考。

以下为修复前记录，原模型保留。

当前已通过：二维TE/TM背景、010/101网格/PML检查、真实2D近场到两个COMSOL面150/200nm的矢量传播（最大0.151%），以及三维空白界面的解析和75nm进一步传播检查（最大0.00563%）。

当前未通过：0.3um三维全覆盖浮雕与解析解E约5.57%；0.2um二阶小模型E约40.6%；三阶在本机5.5GB预算中止。相同网格改为整块浮雕、分开物理域/PML周期条件均未解决误差。不要重复这两个试验并指望硬件自动修复。

实际对照与日志在PROJECT_STATUS.json列出的evidence中。periodic_settings.json内的meshSimilarity='fail'是属性取值，不能写成已测网格失败。旧近边界抽样差约3.4–4.4%，已由严格相对面配对复核：切向闭合约1e-14；不能再用该旧值断言周期条件失效。

在更强电脑建立新的小基准配置，保持物理量与误差阈值；可增加reference3d_order、网格和PML精度，逐项改变。先验证全零、全覆盖，再测非均匀结构。每个新配置调用一个小模型即可：

```powershell
python tools/run_small_comsol_case.py --config configs/local_validation.json --pattern 000
python tools/run_small_comsol_case.py --config configs/backend_review.json --pattern 111
```

第二条的backend_review.json由agent从小配置复制，按本机preflight信息明确修改资源和离散参数；不要把160um生产配置传给该助手。它只接受不大于validation_period_um的三维单胞，或不超固定supercell的二维条带，保留全部原始状态。已有已知解析解必须满足0.5% numerical_tolerance，不能用3%重构阈值放行。所有实际响应入库均检查绝对功率、侧面配对、被动性和闭合余额。

## 3. 独立衍射计算可先用，不依赖局部库成立

```powershell
python -X utf8 run.py propagate --nearfield results/single_small_case_20261205_094222_5fea360a/job/attempt_20261205_094222_c80f59df/fields_TM.npz --fine-source
```

这条示例仅传播已验证的空白界面，不是SOL聚焦结果。改目标深度时，从该来源任务的配置生成新目标JSON后传 --config；材料、孔径和提取面必须与原始求解一致。保留相邻task.json、原始MPH与交付清单。新导出绑定模型hash和完整任务/参数签名；旧数据搬移时用清单校验，不改写原路径。输出propagated_fields.npz、postprocessing.json和propagation_report.html，不启动COMSOL。

二维非均匀交叉验证可用保留的模型再次提取，不重求解：

```powershell
python tools/check_saved_diffraction.py --source-job results/all_20261204_225919_63a01058/validation/jobs/numerical_010_b911bec202/attempt_20261204_225943_bf6856eb
```

它是沿y不变的2D条带嵌入，不能将重复的y行当作真实3D径向SOL。

## 4. 再判断快速局部响应路线

本机只建了全部8个三位码研究库。K1最坏80.89%，补充K2最坏90.38%、K4最坏70.68%，均未达到1%；已测参考固定17单元，远端完成和超胞加倍也未通过。不要宣称K越大误差必然单调下降，也不要把小范围结果当成160um验证。

目的电脑应在数值误差地板已合格后扩大参考长度、固定超胞并独立检查周期敏感性、多背景、中央翻转、远端完成、真实曲率及缝/角部误差。选定数据库K本身必须通过；不能用更大K的结果替小K签字。若仍失败，先设计并验证包含全局耦合的三维散射矩阵/Green函数/多重散射模型；现已实现全局1D VIE原型，三维替代模型尚未实现。禁止继续用已失效的局部近似优化。

本轮新增tools/check_fixed_neighborhood.py和tools/check_rcwa_reference.py。固定中央九位、只改更远八位，两套完整2.3μm周期条带的TE/TM中央复E差约32.2%/11.6%；独立全局1D RCWA以81/121/161总谐波收敛重现。证明当前输出平面局部预测遗漏远处贡献，不单独证明全由结构间多重散射引起。应区分局部等效源和全局自由辐射；不能将已含远处辐射的局部总场再次拼接。

tools/probe_vertical_pml.py默认只读PML坐标；--solve和--variant是研究对照，不能放入生产循环。structured_mesh只支持全零/全一，实际已测800六面体仍失败，不应自动重试或用于非均匀环。

## 5. 合格后才扩库与优化

```powershell
python -X utf8 run.py full --config configs/my_design.json
```

也可调用 run_full_project.bat configs/my_design.json。流程验证、扩库、优化、报告依次运行；验证失败或缺失只输出发现并停止。数据库规模超过max_codes/存储预算会拒绝，不会假装完整。候选评估只在Python执行，缺码进入离线队列。

algorithm支持dbs/sa/ga/bpso/nsga2，objective支持eta_500/eta_1000/weighted/pareto；先以DBS为基准。五算法代码与随机状态恢复已做独立测试，当前未在失败的真实近似上执行正式优化。使用相同预算、种子与数据库比较算法，并对选中候选做独立数值检查。功率是实际E/H能流与固定入射分母。

同一配置可用 --run-dir 明确恢复。运行时优先本地attempt相对路径，保留历史绝对来源；修改配置后新建目录。正式焦点、FWHM和焦深需要有效焦区扫描；当前为null，不要自行补上数字。

## 6. 每次工作后的交付

更新PROJECT_STATUS.json、docs/DEVELOPMENT_LOG.md、简明结果报告，写清实际通过、失败和未测部分；保留原始MPH、复场、配置与失败日志。跑完整pytest和必要真实小验证，检查图像，再用tools/build_package.py重新生成项目包/校验清单。最后重新解压到短路径核验。不要把“已有代码”写成“物理精度已通过”。


最新密采样补充：条带三维与二维TM/RCWA场对照通过，但同一MPH的128网格空气面源审计z225/275/350nm为0.543/0.301/0.910%，两个面失败，完整条带基准仍未验收。128网格传播E/H0.0869/0.1216%仍过0.5%。不要把64网格源审计通过当作采样收敛。先查非零倏逝级中的有限元导数/插值残差；零阶源幅相与功率误差很小，与旧零阶照明错误区分。新提取用tools/check_dimensional_depth.py --source-job <实际attempt目录> --dense-grid，不增加FEM求解。详见docs/DIMENSIONAL_DEPTH_DIAGNOSTICS.md。


## 本轮之后的明确优先级（内部电流）

先读docs/INTERNAL_CURRENT_VALIDATION.md和schema2结果。复现同带A/B差分、材料Gram未截带结果及原TE解的内部J/E/H比较，不重新FEM求解。先改善完整TM参考及横向/轴向表示收敛；0.1%参考预算未通过前，不把1.0005%当真实误差界，不因外场通过验收完整电流。当前1%/0.1%是工作目标，正式内部阈值需与使用目的明确对应。

三维预检已生成common_seed.mph、depth_500_mesh_only.mph和depth_1000_mesh_only.mph，见docs/FIXED_MESH_PREFLIGHT.md；节点/连接通过，不需重复预检。后续选择启动时，复制到新目录且不重网格，先验证500nm内部端口active-side装配行为和实际内存，再做串行场对照。继续遵守二阶、周期≤0.3μm、深度≤1μm、峰值≤5.5GB、可用内存≥1.5GB的本机范围。该任务尚无study/solver和E/H结果；只有后续实测才能判定原0.5%门槛。当前轮次不启动它。


## 最新接手重点：补全160μm快速可信模型

先读docs/OUTPUT_OBSERVABLES.md、configs/output_acceptance.json及最新output_goal_summary。当前3D GridVIE在200nm圆盘对独立FEM的设计面图误差0.2674%，在2.3μm径向A/B已能纯Python反复评估；full160um仍未完成。复用这些冻结小参考和出射/设计面指标，优先实现并验证保留全局耦合的降阶块散射/等效电流压缩及预条件。参考QR递归压缩/循环预条件论文，不能仅把RAM预算提高或把网格粗化到不解析传播级。

确定的160μm/1132位种子在configs/output_baseline_160um.json；先资源预检，现有直接3D原型无法在本机跑它。薄元件对条带/圆盘的图误差约99%/114%，不可作为可信筛选器。不要回头把内部TM1%或RCWA0.1%当阻塞项，亦不要恢复旧失败K拼接。完成受控输出校准后，先算该确定结构的350μm二维下向功率图与eta500/eta1000，再用现有DBS做筛选及前几名精算。未知严格误差界时标记“实测排序稳定”，不声称认证最优。

新统一小3D接口tools/run_grid_vie.py读取JSON；当前明确只支持κ=0。有损材料需另实现验证，禁止丢κ。所有E/H、所有模态共用一个相位；非零级误差复用同一相位。复用保存结果必须核对完整物理/目标/Pin与实际离散身份，迁移优先本地结果路径。两档FEM圆盘已完成，无需重跑；150nm深度固定网格任务后置。
