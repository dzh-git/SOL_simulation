# Periodic substrate SOL implementation rules

最新直接投影阶段（优先于下文历史）：先读docs/PROJECTED_VIE.md和PROJECT_STATUS/projected_vie_validation。本轮0新增FEM，整个RHS/GMRES/流式完整残差/出射积分已在8基坐标实现。A/B/C同网格复谱差<=1.295e-13，新鲜A128/restart30为203.89→47.094秒（4.329倍），峰值308.63→184.35MB；4.6μm256已用192初值收敛，222.375秒/373.28MB，192→256图变化2.001738%。不要重复已完成的投影核、圆盘FEM、旧内部电流或4.6μm超时任务。

先校验包、pytest，用run_projected_validation.bat --campaign results/projected_vie_20261206_204546_9dca98de重绘，0新求解。无参数会重新跑小基准。单模型用tools/run_grid_vie.py显式--execution projected --basis-size 8 --material-only --mirror --nyquist-policy symmetric --gmres-restart 30；同物理/samenz/Q横向加密可--initial-state旧current_coefficients.npz，改物理或Q会拒绝。当前κ=0限定。

接下来应实现并验证横向环带矢量/角向基及方边/角部自由度，保留方形周期的全局耦合；从作用到出射均直接投影/分块，不能只减少Krylov却再次展开全XYrank网格。用已保存A/B/C96/128与4.6μm192/256检查出射复E/H、350μm图、eta500/1000、独立基/网格误差与成本。2012²/1132位当前仍有14160408复未知量，restart+4=7.703GB、保守+7=8.383GB，另有FFT与1.717GB缓存；短重启本身不足以支持本机160μm。资源/输出校准前不启动真实1132位或正式优化，不用旧K拼接、薄屏或m0代替。正式350μm图/焦点/FWHM仍没有。

保留全部原MPH、复场、系数、失败与配置。默认仍只有限Python；本轮0新增FEM，5.5GB峰值/至少1.5GB系统可用、单任务串行。下文为历史阶段，冲突时本段与最新用户范围优先。


最新递推/压缩（12/6）：先读 docs/RECURSIVE_VIE.md 与 PROJECT_STATUS.json/recursive_vie_validation。本轮0新增FEM；递推与dense同网格输出差<=2.98e-14，A/B峰值约970→579MB，但无普遍加速。材料裁剪等价；镜像要求显式symmetric Nyquist，其离散变化单列；Legendre8基在A/B/C图上变化<0.000514%。2.3μm A/B96→128图变化1.509%/1.792%，仅自收敛/实测排序。4.6μm实际完成/停止情况见最新报告。160μm只做解析复谱CZT验证，不是真实器件；当前仍展开完整轴向工作区，单向量6.21GB，不启动真实1132位。下一步直接投影/流式轴向作用，或径向环带+边角基，先用留出小编码检验。使用run_recursive_validation.bat复现/保存数据重绘，遵守5.5GB/1.5GB、单任务串行；不要退回旧K拼接或重新收敛完整TM作为前置。以下内容是历史阶段，冲突时以本段及最新用户范围为准。

最新输出验收（12/6）：[出射传播级与设计面](docs/OUTPUT_OBSERVABLES.md)取代完整内部电流作为推进前置条件。新增2个二阶200nm圆盘FEM：两网格350μm图变化0.2645%；新输入独立全局3D Python原型对FEM图误差0.2674%。2.3μm三维径向A/B的64→96网格图变化4.05%/3.25%，两目标排序稳定，仅为自收敛。160μm确定1132位输入已保存，但可信快速全口径模型和正式设计面仍未完成；下一步优先降阶/压缩全局3D求解，不回到完整TM电流预算，不用失败薄元件或旧K拼接补结果。

以下为历史阶段记录，遇到冲突以最新用户输出协议和PROJECT_STATUS.json/output_observable_validation为准。

最新内部核验（12/6）：[浮雕电流与固定网格预检](docs/INTERNAL_CURRENT_VALIDATION.md)已完成，0新增FEM。同241谐波/128轴向平均下，A/B中央九位ΔJ误差TE0.02216%、TM0.50523%，目标位0.02096%/0.31020%；但不截输出频谱时TM C差异1.00054%、RCWA参考自身仍变0.37177%，完整TM电流未验收。保存50nm TE解内部J对RCWA0.000129%，VIE对FEM0.004800%；内部E/H也已核验。真实500/1000nm三维上部网格节点/连接一致，只有mesh-only证据；本轮未启动三维场求解。先解决完整TM参考/表示收敛，再决定3D；160μm/350μm/FWHM仍未验证。

以下为此前各阶段记录，以本段和PROJECT_STATUS.json的新internal_current_validation范围为准。

最新本机阶段（12/6）：[自洽条带与二维TE验证](docs/SELF_CONSISTENT_STRIP.md)已通过指定前两项。输入独立VIE对A/B及两个留出编码的TE/TM外部复E/H最坏0.106%、非零谱0.07331%，通过1%阶段目标；新增显式二维TE端口入口的平界面/条带源审计0.01264%/0.009005%，通过0.5%。仅2个新二维TE求解，无3D任务。原型仅全局1D，不是已验证的三维分块模型；完整高频TM电流、旧默认源/库、径向3D与160um/350um正式设计不自动验收。

最新12/6：[同场双分解、原MPH逐阶积分与极化电流复核](docs/MODAL_CURRENT_DIAGNOSTICS.md)已完成，无新FEM求解。128网格原源审计仍失败，纯E非零TM残差约0.01%仅作诊断；11阶积分仍见E/H不一致，不代替全谱验收。独立RCWA复现中央九位电流变化的TE27.4747%、TM13.7129% E0贡献；这不是自洽全局耦合求解器。先复现这些诊断，再在高内存机器固定界面块网格做参考；不扩失败局部库或正式优化。

- Begin with AGENT_START_HERE.md, docs/task_specification.md, PROJECT_STATUS.json, the chosen configs profile, README.md and docs/DEVELOPMENT_LOG.md. These confirmed parameters supersede historical parent-project inputs. AGENT_PROMPT.txt is the portable task brief.
- Latest dimensional/depth diagnostics: read docs/DIMENSIONAL_DEPTH_DIAGNOSTICS.md. A y-invariant nonuniform strip passes specific field cross-checks using diagnostic extruded3d swept mesh,2D TM and independent RCWA, but128-grid incident audits fail at two air planes, so the complete benchmark remains unaccepted; this does not validate radial curvature or local stitching. Disk depth250/500/1000nm and deeper planes still fail full-field0.5%; do not repeat unchanged. Historical2D TE source audit failed; new opt-in planar_ports controls pass. extruded3d requires periodic_ports, no uniform override, and cannot be used as a radial source.
- All software modules are implemented. Uniform nonzero3D controls are repaired; nonuniform3D precision and K1/K2/K4 locality remain failed/incomplete. Source-code completion does not authorize production optimization. Use tools/run_small_comsol_case.py for individual bounded API/baseline checks; run.py configure is the design-parameter interface and run.py propagate works independently from saved3D source fields.

- Latest repair supersedes historical uniform failures: read docs/NONZERO3D_REPAIR.md. The0.2/0.3um uniformly covered controls pass0.5% using full-field periodic ports and independent actual incoming E/H checks. Nonuniform3D remains unaccepted and higher-order local runs hit RAM limits; do not repeat them on this computer. uniform_swept is restricted to all-zero/all-one controls. Keep full propagating diffraction orders, input power and global phase; preserve legacy scattered snapshots. Validation protocol3 invalidates old gates. Locality still fails and production remains blocked.

- The latest user physics is normal uniform illumination from air toward -z, square periodic G2 cells, and focusing inside GaN. z=0 is the substrate top/relief bottom. Propagation depth d=-z.
- Use mph and the COMSOL Java API for all FEM modeling/solving/extraction. No MATLAB, GUI, or fabricated solver output.
- This version uses homogeneous outgoing GaN below the near-field plane and omits backside reflection. Do not restore the old400nm film as the350um focusing medium.
- Keep exp(+i omega t), passive n-i*kappa, downward exp(-i beta d). Native2D coordinates map to physical(r,z,-phi); full3D is Cartesian. Cartesian/planar solvers are not m=0 substitutes. Any axisymmetric solver must retain coherent half-amplitude m=+1/-1.
- Default to the small local-validation profile. Do not run production160um FEM or exhaustive large-window databases on this computer.
- Strip studies use a fixed-width periodic supercell and top/bottom PML. The lateral-PML/in-plane-background combination failed actual baseline tests and is not an accepted backend.
- Preserve immutable snapshots, solved .mph files, full complex E/H, failed jobs, measured side flux, absorption source and closed balance. Zero bits retain the entire substrate.
- The database contains central spatially sampled TE/TM E/H, not scalar t0/t1. Missing data is unavailable, never a fabricated field or penalty.
- Gate production on actual background/numerical/locality/reconstruction evidence with matching response and geometry signatures. Limited local scope never authorizes production. Failed tolerances are findings, not invitations to weaken targets.
- A periodic seam is a two-cell/four-cell connection; rotating planar responses is an approximation requiring3D comparison. Sampling/CZT/cache accuracy does not validate that approximation.
- Power is negative physical Sz, .5Re(E cross H*) dot(-z), integrated with true area. Fixed-plane disk power exists without a valid focus; do not invent focus/FWHM.
- Use fresh directories except explicit resume, preserve original solver snapshots, and invalidate target caches when focal depth changes. Material changes require new response signatures.
- Run Python tests plus real limited solver validation and inspect figures/reports. Update the project documentation and parent DEVELOPMENT_LOG.md with failures and limitations.


最新密采样补充：条带三维与二维TM/RCWA场对照通过，但同一MPH的128网格空气面源审计z225/275/350nm为0.543/0.301/0.910%，两个面失败，完整条带基准仍未验收。128网格传播E/H0.0869/0.1216%仍过0.5%。不要把64网格源审计通过当作采样收敛。先查非零倏逝级中的有限元导数/插值残差；零阶源幅相与功率误差很小，与旧零阶照明错误区分。新提取用tools/check_dimensional_depth.py --source-job <实际attempt目录> --dense-grid，不增加FEM求解。详见docs/DIMENSIONAL_DEPTH_DIAGNOSTICS.md。
