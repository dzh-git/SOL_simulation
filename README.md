# SOL 自动化电磁仿真

Python `mph` + COMSOL Java API 二维轴对称 EWFD → 复数 E/H → Python 矢量角谱 → 光学分析。默认 `1011` 是小尺寸程序测试工况，**不是经过设计或优化的超振荡透镜**。实际验证结论见 `results/validation_002/validation_report.md`，开发过程与未完成事项见 `DEVELOPMENT_LOG.md`。`validation_001` 为保留的早期调试结果。

用户新增的三组 GaN / 405 nm 工况见 [配置说明](cases/gan405/README.md) 和 [比较报告](GAN405_REPORT.md)。前两组已真实求解并验证；第三组完整模型受本机 RAM 限制，尚未得到场数据。

新的 160 μm 周期方形 SOL / GaN 内部 350 μm 聚焦项目独立存放于 [SOL_Optimization](SOL_Optimization/README.md)。它采用空气向下入射、COMSOL 近场加 Python 内部传播，物理设定与本页旧圆片程序不同。有限验证结果与未通过项见 [简明报告](SOL_Optimization/RESULTS_REPORT.html)。

## 环境与运行

本机已发现 COMSOL 6.4.0.293、Wave Optics、Python 3.12.4、mph 1.4.0、JPype 1.8.0、NumPy 1.26.4、SciPy 1.13.1。COMSOL 及 Wave Optics 有效许可证需要自行具备；本程序不修改安装文件或许可证。

```powershell
python -m pip install -r requirements.txt
python -X utf8 -m pytest -q
python -X utf8 main.py --stage check
python -X utf8 main.py --stage validate --validation-level full
python -X utf8 main.py --stage all
```

`check` 包括真实均匀介质 EWFD 双模态求解、复数数据导出与 .mph 保存。`validate` 独立执行基准及收敛研究。`all` 完成当前配置的 check（启动与许可证）、build、solve、export、propagate、analyze；详细基准套件须用 validate 执行。建议先完成 validate 再扩大结构。

```powershell
python -X utf8 main.py --stage build --config config.json
python -X utf8 main.py --stage solve --run-dir results/<run_directory>
python -X utf8 main.py --stage export --run-dir results/<run_directory>
python -X utf8 main.py --stage propagate --run-dir results/<run_directory>
python -X utf8 main.py --stage analyze --run-dir results/<run_directory>
python -X utf8 main.py --stage validate --run-dir results/<validation_directory> --validation-level baseline
python -X utf8 main.py --stage validate --validation-level offline
```

省略 `--run-dir` 时，新建 build/all/check/validate 目录；solve/export/propagate/analyze 使用上一次 build/all 目录。显式指定已有目录表示恢复工作。每次新建目录包含北京时间、随机后缀，避免覆盖历史。

已求解目录以 `config_snapshot.json` 为物理参数依据。仅更改 propagation/validation/case_label 可复用求解模型；通过 `--config another.json` 传入并保存 `postprocess_config.json`。修改几何、材料、照明或 simulation 参数需要新目录及重新求解。收敛工具针对提取设置变化直接重用已保存解，不重复求解。

## 物理定义

- 长度内部为 m；配置中的 `_nm` 为 nm，CSV/NPZ 坐标为 m。
- 时间因子 `exp(+i ωt)`；模态因子 `exp(-i m φ)`；+z 传播为 `exp(-i kz z)`；被动复折射率 `n-iκ`。
- x 线偏振在平面波极限：两个模态的 Er 均为 E0/2，Eφ 分别为 -iE0/2、+iE0/2。相干重构后才转换为 Cartesian 分量。y 偏振通过模态旋转相位实现。
- 有限光束为 `A(q) (I-k̂k̂) x̂` 的传播平面波谱，`A(q)=exp[-(w0 q/2)^2]`。方位积分解析化为 J0/J1/J2，径向 Gauss–Legendre 积分。每个谱分量都满足 Maxwell 方程；这是带角谱截断的有限光束，不是近轴高斯近似。w0 是角谱高斯参数，对应宽束情况下的 1/e 场半径。
- E0 是束腰中心 Cartesian 线偏振分量振幅。入射功率通过同一光束的 E/H 实际积分计算，不以 E0² 直接当功率。
- 有限半径衬底和圆环均作为真实介电散射体，放在均匀背景中；背景光束在整个模型解析定义，衬底透反射和多次反射由 COMSOL 求解。提取使用 COMSOL 的**总场**，不再次叠加背景。
- 版本 1 要求入射/出射背景折射率相同、正常 +z 入射、x/y 线偏振、各向同性非磁性材料。不同半空间、斜入射及其他偏振会明确拒绝。完整分层背景的推广须增加相容的谱域背景和 PML，不可只改常数。
- 衬底之外的场保留到提取半径；只在提取盘最外侧做可配置余弦渐消，盘外置零用于数值 FFT。此边界不是 SOL 的真实孔径。边缘场和渐消前后功率差必须检查。
- 圆柱 PML 包括侧边、上下端及角部，均为相同背景介质，远离有限衬底边缘。PML 使用映射网格；物理域三角网格，衬底/圆环按有效波长和最小特征尺寸细化。
- ASM 同时使用切向 E/H 分离正反向谱，并用 k·E=0 重建纵向场，以 k×E/(ωμ) 计算 H。`forward` 适用于提取面以上无源均匀半空间。`both` 加入反向传播谱；向 +z 指数增长的反向倏逝谱被排除。禁止负 dz 放大倏逝噪声。

## config.json 参数

所有列出的数值都是默认测试值；修改默认值不会自动证明新工况收敛。

| 分组/参数 | 默认值 | 单位与含义 |
|---|---:|---|
| case_label | SMALL_TEST_NOT_A_DESIGNED_SOL | 工况标记 |
| geometry.binary_pattern | 1011 | 从中心向外，1 覆盖介质，0 仅无覆盖；连续 1 合并 |
| cell_width_nm | 200 | nm，每位径向宽度；SOL 半径=位数×宽度 |
| ring_height_nm | 150 | nm，圆环高度，衬底出射面 z=0 |
| substrate_thickness_nm | 400 | nm，衬底占据 -d<z<0 |
| substrate_radius_nm | 2400 | nm，实际有限衬底半径，必须覆盖 SOL |
| materials.ring_n / ring_k | 2 / 0 | 折射率实部/非负消光系数 |
| substrate_n / substrate_k | 1.5 / 0 | 衬底光学常数 |
| incident_n / exit_n | 1 / 1 | 均匀入射/出射背景，本版必须相等 |
| illumination.wavelength_nm | 633 | nm，真空波长 |
| direction | +z | 正常入射，从衬底侧入射 |
| amplitude_V_per_m | 1 | V/m，束腰中心主要 Cartesian 电场分量 |
| polarization | x | x 或 y 线偏振 |
| beam_type | projected_gaussian_spectrum | 精确横向投影的有限传播角谱 |
| waist_radius_nm | 750 | nm，角谱高斯参数 w0 |
| waist_z_nm | -400 | nm，束腰平面相对 z=0 |
| quadrature_order | 24 | 径向谱积分点数；应做独立收敛检查 |
| spectrum_tail_amplitude | 1e-9 | 未受角度限幅时的谱振幅截断目标 |
| max_sin_theta | 0.98 | q/k 上限，排除掠射奇异和入射倏逝波 |
| simulation.radial_air_extension_nm | 600 | nm，物理空气域超出衬底的宽度 |
| input_air_nm | 600 | nm，衬底入射面下的空气域 |
| output_air_nm | 1000 | nm，z=0 至上 PML 内边界 |
| pml_thickness_nm | 500 | nm，径向和轴向 PML 厚度 |
| pml_layers | 8 | PML 最大单元边长受厚度/层数约束 |
| extraction_z_nm | 300 | nm，均匀出射介质内的近场提取位置 |
| extraction_radius_nm | 2850 | nm，覆盖 SOL 外衍射场且不进入 PML |
| nearfield_step_nm | 15 | nm，最大径向采样步长，实际均匀网格见 NPZ |
| elements_per_wavelength | 8 | 每材料有效波长目标单元数，二阶电场离散 |
| min_feature_elements | 4 | 每最小圆环宽度/高度目标单元数；间隙至少 cell_width |
| mesh_scale | 0.5 | 网格尺度倍率，小于 1 加密；已依据实际误差加密 |
| solver | PARDISO | PARDISO 或 MUMPS 直接解算器 |
| cores | 2 | COMSOL 使用的 CPU 核心数 |
| comsol_version | 6.4 | mph 选择的已安装 COMSOL 版本 |
| session | client-server | 无界面本地服务器模式 |
| map_step_nm | 35 | nm，近结构 r-z 绘图和体场采样最大步长 |
| electric_field_order | 2 | 电场有限元阶次，支持 1–4；改变后须重新验证 |
| mesh_order_factor | 1 | 有效波长网格尺度倍率；最小特征网格约束仍保留 |
| out_of_core / solver_memory_mb | automatic / 0 | 直接解算器磁盘因子存储及内存额度 MB，0 使用自动值；不能消除组装矩阵的内存需求 |
| assembly_memory_mode | default | COMSOL 启动选项 memoptassem，可选 default/off/matrix/vector/all |
| constraint_elimination | auto | auto 或 sparse；sparse 使用 flspnull 精确消元，保留全部约束 |
| propagation.z_min_nm / z_max_nm | 350 / 3500 | nm，相对衬底出射面的绝对观察 z 范围 |
| z_step_nm | 75 | nm，轴向采样间隔 |
| observation_half_width_nm | 1300 | nm，焦面显示范围及验证比较盘半径 |
| grid_size | 256 | 未补零 Cartesian 网格边长点数，必须偶数 |
| grid_step_nm | 23 | nm，焦面/传播横向采样间隔；完整覆盖提取盘 |
| zero_padding_factor | 4 | FFT 边长补零倍数，依据实际敏感性测试提高 |
| evanescent | decay | decay 按物理衰减；discard 删除倏逝谱 |
| directions | forward | forward 或 both（反向传播部分） |
| edge_taper_fraction | 0.08 | 提取半径最外侧余弦渐消比例，0 为直接截断 |
| signal_radius_nm | 300 | nm，信号功率积分盘半径 |
| background_inner_radius_nm / background_outer_radius_nm | 700 / 1200 | nm，背景统计环的内外半径 |
| focus_min_enhancement | 1.15 | 峰值/入射束腰 E0² 最低阈值 |
| focus_min_prominence | 0.05 | 轴向局部峰显著性/扫描最大值阈值 |
| focus_axis_dominance | 0.9 | 轴上峰/该平面最大值最低比例 |
| method | fft | fft 或 hankel；Hankel 保留完整径向源，仅为显示平面生成小 Cartesian 网格 |
| hankel_spectral_samples | 0 | 0 自动，或指定解析源半径所需的均匀 q 基础采样数；不足会拒绝 |
| hankel_qmax_over_k | 0 | 0 沿用 Cartesian Nyquist 截止；正值指定 qmax/k，仍受原始径向采样约束 |
| hankel_spectral_oversampling / hankel_phase_oversampling | 4 / 4 | 径向源及最大传播距离的谱采样倍率，均至少 2 |
| hankel_radial_step_nm | 10 | nm，逆变换径向最大步长，程序同时限制到 Nyquist 步长 |
| hankel_chunk_size / hankel_inverse_cache_mb | 256 / 512 | Bessel 核分块行数 / 逆变换核缓存上限 MB |
| validation.observation_z_nm | 450,650,850 | nm，全波与 ASM 对比的物理坐标 |
| power_relative_tolerance | 0.01 | 衬底基准透射功率相对误差目标 |
| field_relative_tolerance | 0.05 | 复场相对 L2 误差参考目标 |
| intensity_relative_tolerance | 0.05 | 归一化强度分布相对 L2 目标 |
| focus_relative_tolerance | 0.02 | 有效焦距相对误差目标 |
| fwhm_relative_tolerance | 0.05 | 有效焦点 FWHM 相对误差目标 |
| sidelobe_relative_tolerance | 0.10 | 最大旁瓣相对误差目标 |
| mesh_refinement_scale | 0.8 | 收敛研究网格尺度倍率 |
| pml_thickness_scale | 1.3 | 收敛研究 PML 厚度倍率 |
| domain_radius_scale | 1.15 | 收敛研究物理域半径倍率，衬底实际半径不变 |
| extraction_shift_nm | 60 | nm，收敛研究提取面移动量 |

`geometry` 以外分组的表格行在各自组内；未知键会报错，避免参数拼写错误被静默忽略。其他收敛变体目前在 validation.py 明确使用：提取半径×0.9、采样间隔÷2、补零倍数加1、网格边长点数×2且 dx÷2，均保持其他物理参数不变。移动提取面时，绘图扫描起点自动限制在该平面之后；共同的 COMSOL 观察坐标不变。

## 输出与指标

- `SOL_built.mph`、`SOL_pre_solve.mph`、`SOL_pre_m±1.mph`、`SOL_m±1.mph`、`SOL.mph`：实际建模及求解状态。`SOL.mph` 为最后一个模态的解；完整线偏振需两个模态或 near_field.npz。
- `geometry.csv`、`mesh_info.json`、`solver_info.json`：几何、实际网格/自由度/耗时/可用资源。
- `near_field.npz`：`r_m`, `z_m`, `modes=[1,-1]`, `E/H` 形状 `(2,3,Nr)`，柱坐标分量 r/phi/z；`metadata_json` 保存单位、相位、归一化、来源。`near_field.csv` 提供每个分量实部与虚部。
- `mode_±1.npz`：每个真实解的近场、上下/侧面能流采样、r-z 体场及多个观察面，用于复核。
- `flux_summary.json`：Pin、Ptop、Pbottom、Pside、吸收、T、R、能量平衡。
- `propagated.npz`：实际 z 坐标、x/y-z 强度、轴线、纵向分量、所选平面的完整 Cartesian E/H。
- `propagation_diagnostics.json`：提取边缘场、径向/渐消后功率、反向谱污染、纵向一致性、FFT 尺寸。
- `metrics.json` 与 `figures/`：几何图、真实 COMSOL 近场、近场幅相/Sz、x-z/y-z、x-y、轴线、x/y 截面及 Ez。

`|E|²` 单位 V²/m²，不能当成实际功率密度。能流用 `S=.5 Re(E×H*)`，Cartesian 积分用 dxdy；模态方位积分用 `π∫r Σm Re(Er Hφ*−Eφ Hr*)dr`。能流闭合圆柱面固定在衬底外径向空气带、下方空气带、圆环上方空气带的中点，包围全部材料且避开 PML 接口。默认半径 2.7 um，下平面 -0.7 um，上平面 0.575 um。T 是这个有限口径顶面的净通量/Pin，**不是无限平面总透射率的外推**；净侧向通量另列。背景光束自身的顶面/侧面通量也单独计算，以判断有限口径效应。R=(Pin−Pbottom)/Pin，在背景侧向通量和有限孔径干涉可忽略时近似反射率。闭合面总场净外流加体吸收应为零。

焦距以衬底 z=0 为基准。焦点必须是满足配置显著性、增强和轴线优势的内部局部峰；扫描边界最大值不算焦点。无有效焦点时焦距、FWHM、焦深、聚焦效率、旁瓣指标输出 null，图中明确标为诊断平面。信号区聚焦效率=信号盘的 Sz 积分/Pin；信背比使用信号盘/背景环的平均 |E|²。旁瓣由 x/y 方向首个极小值定义的主瓣椭圆之外、观察盘之内搜索；若极小值不存在则 null。焦深为轴线峰半高全宽，扫描未包围两侧半高点时 null。

## 验证及限制

测试依次为真实均匀介质、仅衬底（有限光束 TE/TM 传输矩阵）、小圆环、延长出射域全波/FFT 多观察面复场比较，最后一次只改变一个控制量的敏感性研究。未达指标必须查阅实际数值和原因；不能因图像好看就认定收敛。有限衬底与无限平板解析参考之间仍有边缘衍射差异。

单次变参是敏感性检查，不是自动证明渐近收敛。有限 FFT 域在长距离传播会发生截断/周期卷绕；检查提取边缘能量、补零和观察区，不应把默认 3.5 um 范围用于任意大尺寸设计。改变 beam quadrature、光束角谱截断、频率/材料模型也需要验证。

第一版面向均匀背景、有限圆盘衬底、非磁性各向同性材料和线性频域。生产 SOL 需要实际结构及适用的色散光学常数。二维 FFT 基准验证后，增加了 `vector_hankel.py` 的矢量模态汉克尔积分：对 Cartesian 圆分量分别使用 1−m、−1−m、−m 阶变换，在谱域分离正反向 E/H，按 Maxwell 重建纵向场。自动谱合并解析径向源的均匀 q 点、解析到 z_max 的均匀 kz 点及倏逝衰减采样点，使用非均匀梯形权重。超出已采样距离会报错。正逆变换按块计算并共享 Bessel 核，无需全口径二维 FFT；仍须检查谱截止、源采样、径向步长和长距离相位收敛。Hankel 模式的 grid_size/grid_step 仅控制 Cartesian 显示网格，近场源盘不会被显示窗口截断。

```powershell
python -X utf8 vector_hankel.py --run-dir results/<solved_run_directory>
```

生成 `hankel_observations.npz` 和 `hankel_comparison.json`，直接加载已有真实近场，逐观察面比较 FFT。分析可单独修改信号/背景/显示窗口；更改焦点判据、传播网格、z 范围等必须先重新执行 propagate，程序会检查 `propagation_config.json` 防止沿用旧焦点判定。恢复 validate 时检查两份实际模态 NPZ 内的观察坐标，不依靠原配置推断缓存状态。

## 常见问题

- 服务器端口/日志目录访问拒绝：受限执行环境需要允许本地 COMSOL 子进程、本地端口以及其偏好/临时目录；使用任务批准的本地终端。
- Anaconda 独立模式本机崩溃：使用配置默认 client-server；不要随意替换 COMSOL 安装 DLL。
- 自定义 prefsdir 后“用户名或密码错误”：mph 客户端和服务器登录文件位置不一致，使用一致的标准配置；不在日志输出凭据。
- `Ambiguous overload ... boolean/int`：API 数值维度使用 JPype JInt；用户配置无需更改。
- Interp 返回 `(nexpr,1,0)`：COMSOL 6.4 属性顺序会重置选择，最后调用 selection().all()。
- 提取面在圆环内、进入 PML、采样不足或拼错参数：配置检查会拒绝。
- pytest 临时目录权限问题：pytest.ini 已将临时目录设在项目 results 内。
- 没找到焦点：这是允许的物理结果；先看扫描范围、轴线曲线和测试结构，不强制拟合。

本地 API 依据：COMSOL 安装目录 `doc/help/wtpwebapps/ROOT/doc/`，EWFD `com.comsol.help.woptics/woptics_ug_optics.6.02.html`、相位/协变场 `woptics_ug_optics.6.87.html`、Interp `com.comsol.help.comsol/comsol_api_results.52.082.html`、PML `comsol_ref_definitions.21.139.html`。
