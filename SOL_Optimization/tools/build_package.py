"""Test, render the current status, check real sources, and build a portable ZIP."""
from pathlib import Path,PureWindowsPath
import datetime
import json
import re
import subprocess
import sys
import zipfile
from html import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solopt.response_database.store import ResponseStore,file_hash
from solopt.configuration import load_config,response_signature
from solopt.cli import database_namespace


def render(root,status):
    m=status['measured']
    output=status.get('output_observable_validation')
    recursive=status.get('recursive_vie_validation')
    projected=status.get('projected_vie_validation')
    text='''# SOL 项目简明交付报告

2026-12-06，北京时间。软件模块、参数接口、独立衍射入口、有限真实数据及另一台电脑agent接手流程已完成。**内部电流已核验：同频带结果良好，完整TM参考仍未收敛；三维仅完成真实固定网格预检，本轮0新增FEM。正式径向器件及350μm焦点仍未验收。**

正式配置：160μm方形周期，405nm均匀x偏振平面波从空气向下入射；150nm GaN浮雕，100nm径向编码至方形角部（1132位）；GaN n=2.544217266837、κ=0。焦深350μm从衬底上表面量起。COMSOL只求近场，Python在均匀GaN半空间传播，忽略背面反射。小验证周期/目标盘/深度与正式器件不同。

## 已完成的软件

| 部分 | 实现与状态 |
|---|---|
| COMSOL | mph/Java建模、TE/TM条带、3D周期单胞、求解/复E/H提取、原始MPH、资源保护；2D与空白3D已测通过，非零3D精度未过 |
| 衍射 | 完整矢量正反向分离、周期FFT/CZT、小目标面、真实圆盘能流积分、保存近场独立传播 |
| 数据库/正向模型 | 8码真实研究库、HDF5/SQLite、签名/校验、离线缺码队列、局部重构/贡献缓存/增量与完整重算 |
| 优化 | DBS、SA、GA、BPSO、NSGA-II、随机种子/恢复/去重；独立测试通过，真实正式优化受失败物理关口阻止 |
| 参数与交付 | configure命令和JSON、可改焦深/材料/位宽/高度/波长/周期、CLI/批处理、机器预检、接手流程与提示词 |

'''
    text+=f"完整新项目测试：**{status['source_tests_passed']}项通过**。独立审查发现的搬移路径、解压前内存、3D解析容差、入库功率关口和任务来源问题均已修复。旧模型与失败证据没有覆盖。\n\n"
    if output:
        text=text.replace('**内部电流已核验：同频带结果良好，完整TM参考仍未收敛；三维仅完成真实固定网格预检，本轮0新增FEM。正式径向器件及350μm焦点仍未验收。**',
            '**已按用户要求转向出射传播级、350μm设计面与排序验收。小三维原型已有独立FEM对照；可信快速160μm模型及正式设计面仍未完成。**')
        text=text.replace('非零3D精度未过','200nm非均匀圆盘按输出指标已测；旧全谱检查另保留')
        text=text.replace('真实正式优化受失败物理关口阻止','正式优化等待可信快速160μm出射模型')
        text+='''## 最新：输出观测量验证与输入独立三维Python原型

本轮新增2个二阶200nm圆盘COMSOL求解，GaN中包含四个非零传播级。两档网格的出射复E/H变化0.232%、350μm功率密度图变化0.264%。独立全局3D FFT/分层Green体积分原型对细FEM图误差0.267%、非零传播级复E/H误差1.343%，所有模态共用同一相位。48×48/32z小原型约2.44秒；材料κ非零时明确拒绝。实际照明、R/T、侧流、吸收和闭合全部保留。

保存A/B/C/D条带0新增FEM输出对照：设计面图最坏0.0570%，RCWA参考图变化0.0132%，两个目标排序一致。进一步实际求解2.3μm方形裁切径向A/B：64→96网格图变化4.05%/3.25%，eta500始终A更高，eta1000始终B更高。后者是数值自收敛，缺少该尺寸独立FEM参考；未知严格误差界，不宣称认证排序。

**160μm确定的1132位输入已准备，可信快速全口径出射模型和正式350μm图仍未完成。** 当前未压缩原型直接放大时单向量约6.21GB、核约331GB、32个Krylov向量约199GB，不能在本机反复评估。薄元件对条带/圆盘图误差约99%/114%，不能用它补图或筛选。下一步优先降阶/压缩全局三维耦合，再算这套确定结构并启动搜索。

用户新协议明确把完整内部TM电流、倏逝/全谱近场误差降为诊断，旧K窗口失败不作为新模型前置条件；输入物理、传播级相对幅相、固定Pin和目标坐标不可放宽。5%图像目标为工程起点，eta误差及参考/采样变化单列。以下保留此前各阶段报告，其中“本轮”均指对应历史阶段。

'''
        text+=f"[本轮易读结果和复现入口](docs/OUTPUT_OBSERVABLES.md) · [组合图表]({output['summary_directory']}/report.html) · [输出验收协议](configs/output_acceptance.json) · [确定的160μm输入](configs/output_baseline_160um.json)\n\n"
    internal=status.get('internal_current_validation')
    if internal:
        text+='''## 本轮：浮雕内部电流与实际固定网格预检

复用冻结VIE预测，以独立RCWA321/401/501内部模态计算真实材料电流，再投影到同241谐波、128轴向单元平均。A/B外圈改码引起的中央九位ΔJ误差：TE0.02216%、TM0.50523%；目标位0.02096%/0.31020%。相同频带结果达到暂用1%工作目标，最后两档同带参考变化低于0.1%。用户本轮未指定新的正式内部电流阈值；工作目标不自动签发正式验收。

补充精确材料Gram范数，不截材料掩膜生成的输出电流频谱：TM留出C全浮雕差异1.00054%，RCWA401→501自身仍变0.37177%；TM A/B中央ΔJ差异0.88262%，参考变化0.40789%。完整TM电流及其参考尚未验收，不能用同带通过替代，也不能把尚未收敛的参考当作真值。最新schema2同时记录同带true、完整false。

只读提取原50nm条带TE保存MPH，FEM内部J对RCWA501误差0.000129%、VIE保存J对FEM0.004800%；FEM H对RCWA0.005530%、VIE implied H对FEM0.014260%。保存完整六分量复E/H、积分权重与原解功率审计，MPH前后hash不变。所有数字限于所述投影和单元平均，不是边角点值。

实际500/1000nm二阶三维公共网格上部33396节点及连接完全相同、周期面对齐通过；500nm额外下域inactive，实际端口/物理域已审计。只有mesh-only模型，无study/solver/方程装配，原0.5%完整E/H门槛仍未测。**本轮0新增FEM/3D场求解，先解决完整TM参考与表示收敛，再决定三维对照。**

'''
        text+=f"[完整误差定义、结果与复现命令](docs/INTERNAL_CURRENT_VALIDATION.md) · [本轮组合图表]({internal['summary_directory']}/report.html) · [网格预检](docs/FIXED_MESH_PREFLIGHT.md)\n\n以下依次保留此前阶段的验证记录，不扩大到本轮未通过的范围。\n\n"
    prototype=status.get('self_consistent_te_validation')
    if prototype:
        text+='''## 最新：输入独立自洽条带与二维TE源通过小规模验证

新Python体积分原型仅输入编码、材料和入射，自洽求解TE的Py或TM的Px/Pz。原A/B及两个预先固定的留出编码共32个预测，先冻结全部预测再计算RCWA参考；最终8个工况的完整E/H最坏0.106%、非零谱0.07331%，通过1%阶段目标。独立参考收敛、谐波/轴向收敛及R/T/闭合均检查；Python峰值约0.846GB。该阶段只核验外场；内部电流本轮按上节单独量化，完整TM参考仍未通过。

新的显式二维TE全场周期端口入口按平界面000→50nm条带010串行实测，完整源最坏0.01264%/0.009005%，均过原0.5%；参考复E/H、实际功率及面传播也通过。仅新增2个二维TE求解，无三维任务。历史默认源/旧库不自动升级。非均匀径向三维、旧局部近似、正式160μm优化及350μm焦点/FWHM仍未验收。

'''
        text+=f"[完整方法、适用范围与命令](docs/SELF_CONSISTENT_STRIP.md) · [本轮图表]({prototype['summary_directory']}/report.html) · [二维TE修复](docs/TE_SOURCE_REPAIR_20261206.md)\n\n"
    modal=status.get('modal_current_diagnostics')
    if modal:
        text+='''## 最新：原解双分解、逐阶积分与电流分区复核

没有新增FEM求解。同一128网格条带空气场原E/H源审计为0.5432/0.3005/0.9101%，纯E非零TM分解为0.0108/0.0122/0.0104%。原MPH的11阶CutPlane积分仍显示E/H与纯E不一致，积分阶8/16/24稳定；原文件hash未变。有限阶积分和纯E诊断均不替代完整0.5%源门槛。圆盘深处约1.6%的非零谱范数平台分散于多个衍射级，不能仅靠移深提取面消除。

独立RCWA241/321复现中央九位电流变化的场贡献：TE27.4747%、TM13.7129% E0；两结构完整总场差32.2113%/11.6238%。源分区相干闭合，说明块响应必须随全局激励更新。新增的是已知电流诊断，不是自洽耦合替代器。非均匀三维、局部模型、正式数据库/优化和350μm焦点继续未验收。

'''
        text+=f"[详细方法、数值和复现命令](docs/MODAL_CURRENT_DIAGNOSTICS.md) · [实际图表]({modal['summary_directory']}/report.html)\n\n"
    depth=status.get('dimensional_depth_diagnostics')
    if depth:
        text+='''## 最新：二维等价与衬底加深已实际验证

200nm周期/50nm条带沿y挤出，三维二阶扫掠加密后，100→175nm完整复场传播E/H误差0.0832%/0.1060%，与二维TM和独立RCWA对照均低于0.5%；闭合功率通过，含非零传播衍射级。但追加128网格源审计在两个空气面为0.543%/0.910%，失败；完整条带基准仍未验收。场对照只覆盖平移不变条带，不能代替源采样收敛、圆环曲率或局部模型。

圆盘保持原二阶与绝对网格尺寸规则，衬底加深250/500/1000nm，固定100→175nm误差E1.760/1.547/1.610%、H2.137/1.945/2.082%；同解深移源面仍未过0.5%。自动重网格使域深差异不能唯一归因于底部端口。新二维TE实际源仍失败，未用于签发响应库验收。没有继续扩大本机模型或正式优化。

'''
        text+=f"[简明诊断与接手步骤](docs/DIMENSIONAL_DEPTH_DIAGNOSTICS.md) · [实际数据和图像]({depth['summary_directory']}/report.html)\n\n"
    repair=status.get('nonzero3d_repair')
    if repair:
        text=text.replace('非零3D精度未过','均匀非零3D已修复；非均匀仍未过')
        text+='''## 最新：两个已知均匀非零三维基准已修复

原0.2μm/0.3μm全覆盖基准的40.58%/5.57%误差，定位到旧实现实际入射幅相/功率不符设定。使用官方全场周期端口，保持正确Pin与z0相位，核验全部传播级；原同网格对照直接恢复正确电场，再加密轴向使磁场收敛。

| 修复后实际检查 | 0.2μm | 0.3μm |
|---|---:|---:|
| 解析复E误差 | 0.000080% | 0.000080% |
| 解析复H误差 | 0.12672% | 0.12672% |
| 实际第二面传播最坏E/H | 0.06336% | 0.06390% |
| 实际入射场误差 | 0.00738% | 0.00708% |
| 闭合功率残差/Pin | 0.08667% | 0.08667% |

上述均通过原0.5%，未拟合输出幅相。已加入完整空气面E/H及独立入射/反射功率审计，原假定Pin补出反射的方法仅保留作诊断。**非均匀三维仍未验收：二阶小圆盘传播1.77%/2.12%失败，三阶多种资源策略触发RAM保护。局部K1/K2/K4仍失败，不运行正式优化。**

'''
        text+=f"[修复原因、论文与复现命令](docs/NONZERO3D_REPAIR.md) · [实际场和误差图]({repair['summary_directory']}/report.html)\n\n"
    followup=status.get('diagnostic_followup')
    if followup:
        text+='''## 修复前诊断记录（历史）

0.3/0.2μm是周期，不是导出步长。同一真实解按约60/40/25/10nm重提取三个面后，非零3D误差未消失。严格周期面对齐后切向闭合约1e-14，PML实际只沿z拉伸。等价侧面PEC/PMC和800六面体均匀网格也未修复；后者解析E43.51%、第二面传播0.556%，仍未过0.5%。没有找到唯一根因。

固定中央九位(K=4)，只翻转更远八位：COMSOL中央复E差TE32.226%、TM11.617%；独立RCWA分别32.201%、11.628%，N121→161差分变化小于入射尺度0.09个百分点。这支持拒绝当前局部输出场模型；三维和生产适用性没有因此通过。

详细过程、全部E/H与误差定义、失败审计、文献及复现命令见[新增诊断报告](docs/DIAGNOSTIC_FOLLOWUP.md)。下一步优先用COMSOL官方全场周期端口对照背景/激励链路，再研究局部等效源加全局辐射或迭代域耦合。当前生产数据库/正式优化仍关闭。

'''
        text+=f"- [密采样/反射诊断图与完整数值]({followup['summary_directory']}/report.html)\n- [固定邻域全波对照]({followup['fixed_neighborhood_directory']}/fixed_neighborhood_difference.png)\n- [独立RCWA外圈对照]({followup['rcwa_directory']}/fixed_K4_rcwa_pair.json)\n\n以下表格为前次交付保留的原指标，新采样L2等指标见新增报告，不能混作同一个误差。\n\n"
    text+='| 有限实际检查 | 结果 | 判断 |\n|---|---:|---|\n'
    rows=[('2D背景最大误差',m['planar_background_max_error'], '通过'),
          ('2D网格/PML最大变化',max(m['planar_mesh_max_change'],m['planar_pml_max_change']),'通过0.5%'),
          ('真实2D两平面独立衍射',m['independent_2d_diffraction_max_error'],'通过0.5%'),
          ('三维空白界面第二平面衍射',m['blank3d_plane_max_error'],'通过0.5%'),
          ('K1有限窗口',m['locality_K1_max_error'],'未通过1%'),
          ('K2有限窗口',m['locality_K2_max_error'],'未通过1%'),
          ('K4有限窗口',m['locality_K4_max_error'],'未通过1%'),
          ('0.3um非零3D全覆盖基准E',m['nonzero3d_uniform_0p3um_E_error'],'修复后通过0.5%' if repair else '未通过0.5%'),
          ('0.2um非零3D全覆盖基准E',m['nonzero3d_uniform_0p2um_E_error'],'修复后通过0.5%' if repair else '未通过0.5%')]
    for name,value,state in rows:text+=f'| {name} | {value*100:.6g}% | {state} |\n'
    text+='''
二维传播使用保存的010 TE/TM模型，提取100nm源面与150/200nm两个真实FEM比较面，最大复E/H差0.151%。三维空白单胞提取100nm和175nm两个面，最大差0.00563%；只证明该基准，不能替非零结构或160μm器件验收。目标面始终标为Python传播，不冒充COMSOL焦平面解。

前次交付新增8个小模型/对照，未超当时10模型预算，3D周期不超过0.3μm。三阶0.2μm试验触及5.5GB保护线。等价整块几何和物理/PML周期分组都没有解决非零3D误差；原因未确定。旧近边界3.4–4.4%差异不是严格周期面闭合检验，新增配对检验约1e-14。K2/K4使用固定17单元参考，不能外推到全范围，K增大也没有显示单调收敛。

功率采用负Sz=−0.5Re(E×H*)z及完整面积权重；每个真实响应入库都检查侧通量配对、被动性、吸收来源和闭合余额。κ=0吸收为解析零。三维空白基准R=18.983894%、T=81.016797%、侧净通量/入射约−3.574e−6、闭合残差/入射3.332e−6。能量闭合不等于复场精度已验收。其他逐例审计保留在原始JSON中。

## 另一台电脑如何继续

首先读[接手流程](AGENT_START_HERE.md)，或将[完整接手提示词](AGENT_PROMPT.txt)直接交给agent。[机器可读状态](PROJECT_STATUS.json)逐项区分8个原计划任务的软件实现、已测通过、失败和未测内容。

参数例子：python run.py configure --config configs/production.json --output configs/my_design.json --focal-depth-um 400 --cell-width-nm 80。材料/波长/高度/周期也有选项；其他参数直接编辑JSON。run_full_project.bat可接收新配置路径。

独立衍射用run.py propagate读取完整3D源NPZ及相邻原始task.json/MPH，不启动COMSOL；改焦深允许复用源，改材料/孔径/提取面会拒绝错用。解压前从数组头检查源、CZT和目标内存。新导出绑定模型、任务和参数；旧数据搬移需交付清单校验，历史来源路径保留。

接手后先改善完整TM内部电流参考与表示收敛，再决定是否从保存的固定网格模型启动受限三维场对照。全局1D VIE已经实现并核验所述范围；全局耦合三维分块替代模型、真实曲率和缝/角部尚未验证。只有相同契约的全量验证通过，才扩库和运行正式优化；穷举超预算会拒绝。完整160μm设计、正式数据库、候选高精度复算及有效焦区纵向扫描仍是目的电脑的后续工作。当前有效焦点/FWHM/焦深为null，未声称正式聚焦效率。

请解压到短路径。COMSOL6.4/WaveOptics有效许可证及Python3.12由目的电脑提供，项目不含商业软件或许可证。首次可运行tools/verify_delivery.py、tools/agent_preflight.py及pytest。所有原始模型、复场、失败与配置均保留，正式新运行写入新目录。

## 证据图像与文件

- [二维独立衍射误差图](results/diffraction_check_20261205_092956_c31e976c/diffraction_errors.png)
- [原有限验证与8码库证据](results/all_20261204_225919_63a01058/report/report.html)
- [三维重构失败对照](results/bounded_3d_completion_20261205_081137_9b83da81/report/report.html)
- [新增K2/K4记录](results/small_K_sweep_20261205_092428_4c12020a/results.json)
- [单模型入口与3D空白验收](results/single_small_case_20261205_094222_5fea360a/simulation_summary.json)
- [独立近场传播示例](results/propagate_20261205_094728_e4f05fdf/propagation_report.html)
'''
    if recursive:
        current='''## 最新交付：等价递推、压缩与设计面加密（0新增FEM）

五组稠密轴向核已改为前后递推及反射秩一计算。200nm圆盘和2.3μm径向A/B的同网格出射谱、350μm图差异接近浮点精度；A/B采样峰值约970→579MB。递推主要节省核内存，并未普遍加速。材料裁剪等价，镜像兼容Nyquist离散改变和轴向降阶分别报告；8个轴向基在A/B/C图上的变化最大0.000514%，4基的A/B约4%，本轮选8基。

2.3μm A/B的96→128网格图变化进一步降至1.509%/1.792%，128网格分别约197/240秒、316/326MB。eta500仍A更高，eta1000仍B更高，只是实测排序，不是严格误差界或160μm器件结果。4.6μm放大及解析160μm谱的实际完成/停止情况见下方专门报告，原始请求、完整复E/H、电流、耗时和资源记录随包保留。

整数出射级已接二维CZT，160μm周期只作解析构造复谱验证；它不是COMSOL或真实SOL。**当前算子仍展开完整物理轴向工作区，160μm最低采样单向量约6.21GB，多工作区仍超本机预算；真实1132位结构、正式350μm图与优化尚未完成。** 下一步应先直接投影/流式处理轴向作用，或验证径向环带基和方形边角自由度；不直接启动全口径或以失败薄元件补图。

'''
        current+=f"[本轮简明报告、耗时与复现](docs/RECURSIVE_VIE.md) · [实测图表]({recursive['summary_directory']}/report.html) · 一键入口：run_recursive_validation.bat。以下为此前阶段记录，其中“本轮”只指对应历史阶段。\n\n"
        text=text.replace('# SOL 项目简明交付报告\n\n','# SOL 项目简明交付报告\n\n'+current,1)
    if projected:
        current=f'''## 最新：全流程直接投影与重启长度（0新增FEM）

右端项、GMRES、完整方程残差和出射积分已改为轴向基系数模式；完整残差逐层累积，不生成完整物理z电流。A/B/C同网格出射复谱最坏相对差{projected['same_grid_outgoing_max_relative']:.4g}。8基与原expanded模式是同一离散的代数变换，压缩和网格误差仍沿用独立检查。

128网格同restart30的新鲜控制实测加速比{projected['fresh_A128_speedup']:.3f}；重启长度、暖初值、实际峰值、构造/迭代/诊断/导出总耗时和4.6μm结果见本轮专门报告。保存的是压缩系数初值，物理/几何/基/坐标身份不符会拒绝，求解精度没有放宽。

160μm仍只预检。2012²、保存1132位、材料+镜像+8基计数得到14160408复未知量；restart+4约7.703GB，保守辅助估计8.383GB，尚需FFT和投影缓存。**直接投影并不使当前全横向网格成为本机可信160μm求解器；真实器件、正式350μm图和优化仍未完成。** 下一步需进一步降低横向未知量，优先检验保留方形周期耦合的环带矢量基与边角自由度。

[本轮简明报告](docs/PROJECTED_VIE.md) · [实测图表]({projected['summary_directory']}/report.html) · 一键入口：run_projected_validation.bat（无参数重新计算小Python基准；--campaign复用保存数据，无新增求解）。以下为此前阶段记录。

'''
        text=text.replace('# SOL 项目简明交付报告\n\n','# SOL 项目简明交付报告\n\n'+current,1)
    (root/'RESULTS_REPORT.md').write_text(text,encoding='utf8')
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SOL交付报告</title><style>body{max-width:1100px;margin:28px auto;padding:18px;font:16px/1.6 system-ui}table{border-collapse:collapse;font-size:14px}td,th{border:1px solid #bbb;padding:7px}img{max-width:100%}</style>']
    table=False
    for line in text.splitlines():
        if line.startswith('|'):
            if set(line.replace('|','').replace(':','').replace(' ',''))=={'-'}:continue
            if not table:parts.append('<table>');table=True
            parts.append('<tr>'+''.join('<td>'+escape(cell.strip())+'</td>' for cell in line.strip('|').split('|'))+'</tr>');continue
        if table:parts.append('</table>');table=False
        if line.startswith('## '):parts.append('<h2>'+escape(line[3:])+'</h2>')
        elif line.startswith('# '):parts.append('<h1>'+escape(line[2:])+'</h1>')
        elif line.strip():
            value=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',escape(line).replace('**',''))
            parts.append('<p>'+value+'</p>')
    latest=f'<img src="{repair["summary_directory"]}/repaired_uniform_errors.png" alt="已修复的均匀非零三维基准">' if repair else ''
    if depth:latest=f'<img src="{depth["summary_directory"]}/comparison.png" alt="二维等价与衬底深度实际对照">'+latest
    if modal:latest=f'<img src="{modal["summary_directory"]}/diagnostics.png" alt="保存场的双分解与圆盘频谱平台">'+latest
    if prototype:latest=f'<img src="{prototype["summary_directory"]}/validation.png" alt="自洽条带和实际二维TE验证">'+latest
    if internal:latest=f'<img src="{internal["summary_directory"]}/validation.png" alt="同带电流、完整TM参考限制和保存TE内部核验">'+latest
    if output:latest=f'<img src="{output["summary_directory"]}/radial_design_planes.png" alt="2.3μm三维径向小模型350μm设计面；不是160μmSOL">'+latest
    if recursive:latest=f'<img src="{recursive["summary_directory"]}/refined_design_planes.png" alt="本轮2.3μm径向96与128网格设计面；不是160μmSOL">'+latest
    if projected:latest=f'<img src="{projected["summary_directory"]}/resources.png" alt="直接投影完整运行的实测内存和耗时">'+latest
    parts.append(latest+'<img src="results/diffraction_check_20261205_092956_c31e976c/diffraction_errors.png" alt="实际独立衍射误差"><img src="results/bounded_3d_completion_20261205_081137_9b83da81/report/comparison_010_nearfield.png" alt="历史COMSOL非均匀近场，精度仍待验收"></html>')
    (root/'RESULTS_REPORT.html').write_text('\n'.join(parts),encoding='utf8')


def main():
    root=Path(__file__).resolve().parents[1]
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    test=subprocess.run([sys.executable,'-X','utf8','-m','pytest','-q'],cwd=root,capture_output=True,text=True,encoding='utf8')
    (root/'docs/release_tests.log').write_text(test.stdout+test.stderr,encoding='utf8')
    if test.returncode:print(test.stdout+test.stderr);raise SystemExit(test.returncode)
    status=json.loads((root/'PROJECT_STATUS.json').read_text(encoding='utf8'))
    status['source_tests_passed']=int(re.search(r'(\d+) passed',test.stdout)[1])
    for task in status.get('original_plan_tasks',[]):
        if task['id']==8:
            task['verification']='full_source_suite_passed; independent_review_fixes_accepted; archive_verified_separately'
    (root/'PROJECT_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    render(root,status)
    cfg=load_config(root/'results/all_20261204_225919_63a01058/config_snapshot.json')
    store=ResponseStore(database_namespace(cfg),response_signature(cfg))
    original_root=str(root)
    if (root/'DELIVERY_MANIFEST.json').is_file():original_root=json.loads((root/'DELIVERY_MANIFEST.json').read_text())['original_project_root']
    for code in store.codes:
        entry=store.get(code)
        for name,digest in entry['metadata']['model_hashes'].items():
            path=Path(name)
            if not path.is_file():path=root.joinpath(*PureWindowsPath(name).relative_to(PureWindowsPath(original_root)).parts)
            if file_hash(path)!=digest:raise ValueError('Original real response model changed: '+str(path))
    if not {format(i,'03b') for i in range(8)}.issubset(store.codes):raise ValueError('Original8-code finite research sample is incomplete')
    files=[]
    for name in ['configs','solopt','tests','docs','tools']+status.get('database_directories',['database_local']):
        if not (root/name).resolve().is_relative_to(root):raise ValueError('Package directory must stay inside the project')
        files.extend(p for p in (root/name).rglob('*') if p.is_file() and not set(p.parts)&{'__pycache__','.pytest_cache'})
    for name in ('DEVELOPMENT_LOG.md','AGENTS.md','AGENT_START_HERE.md','AGENT_PROMPT.txt','PROJECT_STATUS.json','README.md','requirements.txt','pytest.ini','run.py','setup.bat','run_full_project.bat','run_local_validation.bat','run_recursive_validation.bat','run_projected_validation.bat','RESULTS_REPORT.md','RESULTS_REPORT.html'):
        files.append(root/name)
    for name in status['evidence']:
        files.extend(p for p in (root/name).rglob('*') if p.is_file())
    for name in ('complete_local_evidence.py','check_full_cover_block.py','small_completion_probe.py','inspect_periodic_state.py','small_k_sweep.py','probe_split_periodicity.py'):
        path=root/'results'/name
        if path.is_file():files.append(path)
    files=sorted(set(files))
    manifest={'created_at':now.isoformat(),'original_project_root':str(root),'project':'SOL_Optimization',
              'status':'software_complete_physics_gates_failed','real_response_codes':list(store.codes),
              'files':[{'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in files]}
    destination=root.parent/'delivery';destination.mkdir(exist_ok=True)
    archive=destination/f'SOL_Complete_Agent_{now:%Y%m%d_%H%M%S}.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as zipped:
        for path in files:zipped.write(path,'SOL_Optimization/'+path.relative_to(root).as_posix())
        zipped.writestr('SOL_Optimization/DELIVERY_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    digest=file_hash(archive)
    archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
    result={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':digest,'files':len(files),
            'source_tests_passed':status['source_tests_passed'],'real_response_codes_checked':len(store.codes)}
    (destination/'latest_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
