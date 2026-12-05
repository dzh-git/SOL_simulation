# 非零三维基准修复：结论与复现

**原来0.2μm/0.3μm全覆盖浮雕的40.58%/5.57%基准问题已修复，两种宽度均通过原0.5%门槛。非均匀三维结构尚未通过，局部响应模型和正式优化继续保持关闭。**

## 实际定位到的问题

先检查原始MPH中实际求值的材料、频率、总场/背景/相对场和所有数据集：GaN介电常数6.47304150087、材料分区正确，频率正确，E=Eb+Erel，没有读错旧数据集。因此没有修改折射率、几何高度、相位符号或导出坐标来凑结果。

在均匀空气面用切向总E/H分离入射与反射，恢复到z0的统一相位后，同一0.2μm、800六面体模型得到：

| 激励方案 | 实际入射复幅/E0 | 实际入射功率/设定Pin | 实际入射场误差 |
|---|---:|---:|---:|
| 原散射场+PML链路 | 0.773524+0.371839i | 0.736604 | 43.5429% |
| 保持同一网格，仅改全场周期端口 | 1.000261+0.0000946i | 1.000521 | 0.02772% |

这证明原实现没有维持指定的均匀平面波照明。原来的R=(顶部净通量+假定Pin)/Pin会把缺失的入射功率计入“反射”：该例旧算法给R40.3337%，独立上向模态功率仅13.9941%/设定Pin。闭合控制面余额良好不能发现这种源归一化错误。

定位范围是**本实现的激励/背景/PML链路**，不是材料或Python传播。尚未将底层原因认定为COMSOL产品缺陷，也没有证明所有正确实现的散射场方法都会失败。参考官方支持的全场周期端口，直接替换这条不合格激励链路，提供了独立且可验证的修复。

## 实现的修正

- 三维参考可显式选`comsol.reference3d_excitation=periodic_ports`，当前新配置采用该值。历史文件缺少此字段时仍按`scattered_legacy`解释，原始快照和MPH不改写。
- 只在物理域求全场；顶/底周期端口放在物理空气/基底截面，横向Floquet面选择也只覆盖活动物理域。原外层几何可以保留，但不参与波动求解。
- 输入电场方向为x，端口Pin按实际E0、介质阻抗和周期面积设定；源相位使用+k0·na·z_top，恢复z0入射复幅为1，不对输出场拟合幅相或重新归一化。
- 自动添加两端全部可传播衍射级及两种偏振，检查级次集合和全局端口编号唯一性。0.3μm单胞：空气零阶，GaN零阶及八个非零横向级；保留每级设置。`reference3d_max_port_modes`约束参考计算规模，超预算明确拒绝。
- 完整空气面的实际复E/H写入NPZ。功率报告新增入射复幅/功率/非零入射级审计，反射率改为独立上向模态Poynting功率/设定Pin；原差额算法单列为历史诊断，不能覆盖失败的入射检查。
- 验证协议升级为3，激励和参考网格方式参与验证签名。二维求解仍用原先已验证的散射场条带，不用全零模态替代线偏振。新三维专用开关不会改变旧二维响应的物理定义。

## 两个原基准的真实结果

均匀覆盖用专用映射/扫掠网格，每个叠层域80层、二阶矢量场，整个几何1600六面体；该助手明确拒绝非均匀编码。电场与磁场均为实际COMSOL总复场。传播源深100nm，独立COMSOL目标面深175nm。

| 指标 | 0.2μm，11 | 0.3μm，111 |
|---|---:|---:|
| 解析复E误差 | 0.00008006% | 0.00008006% |
| 解析复H误差 | 0.126723% | 0.126716% |
| Python→实际第二面E | 0.063357% | 0.063361% |
| Python→实际第二面H | 0.063281% | 0.063898% |
| 实际入射场误差 | 0.007379% | 0.007077% |
| 闭合功率余额/Pin | 0.086672% | 0.086672% |
| 独立反射率R | 18.981003% | 18.980780% |
| 透射率T | 81.119045% | 81.119045% |
| 采样峰值进程树RSS | 1.66GB | 2.23GB |

表中场误差、实际入射误差和闭合余额残差均低于0.5%。κ=0吸收为解析零；侧通量和配对残差仍单独保存，没有用强制R+T=1替代实际测量。理论界面T约81.02%，当前数值功率差也在门槛内。

同一个0.2μm全场控制中，每域40→80层后H解析误差由0.50595%降至0.12672%；40层结果按原门槛保留为失败，没有把0.5%改成更宽阈值。E原本已精确，进一步加密保持幅相一致。端口与有限元插值的导数精度是另一个数值误差来源，区别于先前43%的错误照明。

## 非均匀结构的边界仍然明确

额外测试150nm周期、50nm径向步长、编码100的小圆盘原型。它不是正式160μm/100nm位宽器件。二阶普通三维网格已求解，但第二面E/H误差1.771%/2.119%，入射全频谱审计也未过；保留为失败，不能将均匀控制的通过替它签字。

三阶非均匀参考分别尝试普通存储、PARDISO磁盘因子存储、128MB因子内存预算、单核及`-memoptassem all`低内存装配，均触发本机保护。最后一个相同小模型将工程进程上限设为6.0GB、系统保留提高至1.5GB；采样RSS短暂到6.410GB后被保护终止。更早的5.5GB保护也有采样瞬时超限，日志记录实测值，不能描述成“全过程未超过5.5GB”。没有修改物理门槛或用未求得的高阶场替换失败数据；此后不再本机重复这些三阶任务。

0.2μm圆盘恰好触及周期面的一例出现实际“源和目标网格不兼容”错误；它区别于此前仅有`meshSimilarity='fail'`设置值的猜测。周期切面范围已限制在活动域；相切几何/匹配网格仍是非均匀参考需要独立核验的项目。

完整非均匀三维数值收敛、端口距离/倏逝尾收敛、真实方形缝角和350μm性能均未因此通过。当前K1/K2/K4局部近似继续失败，独立RCWA确认的远端影响结论没有改变。

## 另一台电脑怎么继续

先复现两个已经通过的控制，不用重走旧的相对面闭合、PML方向和材料猜测：

```powershell
python tools/run_small_comsol_case.py --config configs/nonzero3d_uniform_0p2_control.json --pattern 11
python tools/run_small_comsol_case.py --config configs/nonzero3d_uniform_control.json --pattern 111
```

修改参数仍用`run.py configure`或JSON。非均匀结构必须使用`reference3d_mesh=standard`；`uniform_swept`不能用于圆盘/圆环码。高性能机器先预检资源，复制`configs/nonzero3d_patterned_lowmem.json`为新的资源配置，给出足够RAM后只跑一个三阶非均匀案例；随后固定源/目标面，逐项收敛网格和端口距离。保存空气面的`incident_E/H`并检查实际照明，不能只看总透射和闭合余额。

`out_of_core`、`solver_memory_mb`、`assembly_memory_mode`为计算资源选项；不改变物理响应定义。`reference3d_max_port_modes`为显式端口数量预算；自动补传播级不等于倏逝场已收敛。没有接近有效焦区的轴向扫描时，焦距/FWHM仍为null。

## 查阅的一手资料与采用方式

- [COMSOL6.4 Scatterer on Substrate](https://doc.comsol.com/6.4/doc/com.comsol.help.models.woptics.scatterer_on_substrate/scatterer_on_substrate.html)：官方全场周期结构/端口提供独立激励基准。本轮据此使用直接周期Port，保留当前以相对介电常数定义的材料。
- [Port](https://doc.comsol.com/6.4/doc/com.comsol.help.woptics/woptics_ug_optics.6.20.html)、[Diffraction Order](https://doc.comsol.com/6.4/doc/com.comsol.help.woptics/woptics_ug_optics.6.22.html)、[Orthogonal Polarization](https://doc.comsol.com/6.4/doc/com.comsol.help.woptics/woptics_ug_optics.6.23.html)：输入功率、偏振、相位和自动衍射级。API另与本机安装的官方fresnel_equations/circular_polarization/hexagonal_grating/metasurface_beam_deflector模型XML核对，均通过mph/Java执行，无GUI。
- [COMSOL Scattered Field Formulation](https://doc.comsol.com/6.4/doc/com.comsol.help.rf/rf_ug_modeling.05.11.html)：总/背景/相对场的含义及端口替代路径。没有把“散射场理论”本身宣告无效。
- Buntin等，2023，[Improved accuracy of plane-wave electromagnetic modelling by application of the total and scattered field decomposition and perfectly matched layers](https://doi.org/10.1093/gji/ggad264)：研究平面波激励、总/散射区域及开放边界的相容性。应用领域不同，本项目取其诊断原则，不把论文结果当作本器件精度证明。
- Bérenger，1994，[A Perfectly Matched Layer for the Absorption of Electromagnetic Waves](https://web.stanford.edu/class/ee256/Berenger1994.pdf)：PML吸收理论；理论无反射不能替代离散场与实际入射源检查。
- [COMSOL6.4 Linear solver API](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_solver.51.31.html)：磁盘因子存储和内存选项。本轮仅使用支持的接口，不修改许可证、DLL或安装文件。

原始失败状态、已求解MPH、六分量近场、空气入射面、配置、资源曲线与简明图表均随项目保留。路径见PROJECT_STATUS.json.nonzero3d_repair。
