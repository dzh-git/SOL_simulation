# 实际工作流接口与验证范围

本说明对应 `solopt/coupling/experiments.py`、`solopt/reporting/report.py` 和 `solopt/cli.py`。这些模块只通过 `comsol_backend.worker.run_task` 请求真实模型；没有标注伪COMSOL数据的回退路线。底部纯测试段记录早期模块开发，随后真实求解证据以项目简明报告为准。本机最终原型周期为 0.3 um。

## 命令

在 `SOL_Optimization` 目录执行：

```powershell
python -X utf8 run.py check
python -X utf8 run.py validate --config configs/local_validation.json
python -X utf8 run.py all --config configs/local_validation.json
python -X utf8 run.py report --run-dir results/<existing-run>
python -X utf8 run.py database --config configs/<validated-config>.json
python -X utf8 run.py optimize --config configs/<validated-config>.json --algorithm dbs
```

`check` 仅读环境和软件发现信息，不启动许可证服务器。`validate` 完成已配置的粗关口、P1和小3D对比。`all` 在本机配置下进行有限研究验证和最多8码研究库，不启动优化；目的电脑的 `full_sweep=true` 且关口全过后才扩充完整库并优化。`full` 是要求显式全量配置的 `all`；有限配置会报错，避免把命令名当作通过证据。

默认配置是 `configs/local_validation.json`。没有 `--run-dir` 时用时间戳加UUID新建运行目录。`--run-dir` 明确表示恢复或后处理，配置默认读取该目录已保存快照；若另给 `--config`，必须与快照完全一致。任何目标、物理或数值配置改变均拒绝恢复，不覆盖旧快照。`report` 必须指定目录，不能悄悄创建新计算。

退出码：0为命令完成；1为异常/预算拒绝；2为验证关口未通过（包含正常的本机有限范围）；3为优化所需离线响应缺失。失败目录仍生成中文HTML、Markdown和JSON报告。

## 数据与函数

- `workflow_snapshot(cfg, directory, resume=False)`：不可覆盖的完整规范化配置快照；恢复检查完整签名。
- `enumerate_codes(cfg)`：先检查 `2^(2K+1)`、`max_codes` 及HDF响应存储估算，后生成字符串。原始 `.mph` 的实际资源由独立worker监控；估算不保证MPH磁盘足够。
- `build_responses(cfg, store, codes, jobs_dir, resume=False)`：只请求缺失码；每码真实 `planar` TE/TM任务。要求 `fields_TE/TM.npz`、原始 `solved_TE/TM.mph`、COMSOL来源、完整复E/H及实际功率审计。字段缺失即停止，不放入数据库。存在时一并存 `upper_E_TE/upper_H_TE/upper_E_TM/upper_H_TM`，以供两提取面功率自洽审计。原始文件路径和模型hash由ResponseStore保留。
- `run_validation(cfg, out, store, resume=False)`：返回并保存 `validation_gate.json`；异常也记录原始类型、信息和已完成阶段。局部任务队列以完整任务签名去重，最多20个不同模型；本机默认计划通常19个，按实际去重而定，遇失败提前停止。
- `run_optimization`：必须通过COMSOL生产关口、完整生产几何签名和full_sweep检查；预先检查完整所需码，缺失则输出 `missing_responses.json`，候选评估绝不触发COMSOL。冻结数据库version及target签名，采用多相位/阈值Fresnel种子，调用已有DBS/SA/GA/BPSO/NSGA-II。只有选中候选调用 `LocalForwardModel.finalize` 强制完整重算后保存 `target_fields.npz`，不保存每个候选的场。

## 关口与计算范围

1. 全零条带首先与解析Fresnel参考比较TE/TM复E/H、可用的完整横向scan、R/T、侧净通量及闭合残差。参考明确标注analytic，不能作为COMSOL数据入库。错误超过未改动数值容差，立即停止后续模型。
2. 数值误差地板使用非均匀 `010` 和 `101` 拓扑，各做名义网格、mesh_scale乘0.7、上下PML加厚1.5倍并增加4层，共6个模型；比较中央完整复E/H以及R/T/能量残差变化。全量另测0011001、1110111、1000001。未过则停止昂贵阶段。本机为控制预算，零界面只做解析硬门槛，mesh/PML对照移至更有区分力的非均匀拓扑（root明确批准）；此前零界面的实际求解证据保存在既有运行和开发日志。默认本机K=[1]，局部周期已由root配置为0.3um。
3. P1使用真实长条带参考，比较不同K的中央复E/H；多个背景包括确定随机序列、全1，全量模式另含全0、交替、0011、Fresnel切片、宽块、窄gap及中央bit翻转。数据库所选K必须通过，不能因更大K通过就降低标准；较小K失败继续保留。远端试验固定的是 `database.half_width` 中央窗口，**不是最大实验K**；有限模式测反码完成，全量测试全0/全1/0011周期/独立随机四种远端完成。另独立把supercell_cells加倍比较中央场。结果保存每条曲线、每个偏振误差、最坏值和coverage。有限coverage明确不完整，即使全部样本通过production gate仍为false。
4. 小3D使用 `locality.validation_period_um` 的全0、全1、含真实圆环截断的非均匀径向码。目标圆直径必要时缩小到该单胞和ROI内，并在验证配置中记录，不能冒充原始500/1000nm效率。近场是实际COMSOL；目标面参考是对实际COMSOL近场作Python周期角谱传播，**并非独立COMSOL焦平面求解**。与LocalForwardModel重构近场和预测目标场比较完整复E/H，分别满足3%场误差；每盘效率额外要求相对误差≤5%。参考效率≤1e-8时相对误差记null并采用绝对误差≤1e-8的明确规则，不能用3%绝对效率放行低效率的大相对偏差。全1额外以解析空气/浮雕/基底传输公式校对包含高度的复相位。源网格偶/奇点数不一致时作保留cell-center相位的周期Fourier重采样，相关平面波测试覆盖其相位。

固定周期supercell是本轮后端已实测修正：原横向PML加解析背景的TM空白界面约43%复场偏差，新建模型和均匀介质仍失败；改成周期侧面后TE/TM界面基线通过。因此本工作流不再把局部条带描述为横向开放PML。不同K保持相同supercell周期，另测周期加倍敏感性，不能混用周期改变解释K收敛。具体求解证据由后端验证目录和开发日志记录。

`validation_gate.json` 的production passed仅在full_sweep和四阶段checks全部为true且每阶段存在通过结果时为true；签名仍对应生产L，即使小3D实际另用了局部L。小周期对比不构成160um整个器件的全波证明。未执行有效聚焦区域纵向扫描，valid_focus/focal_depth/FWHM保持null。最终Python两平面能量自洽审计与真实COMSOL闭合盒审计分别标注，不能相互替代。

CLI数据库自动定位到 `database.directory/<完整response_signature>/`。材料或数值配置改变自动使用新命名空间，无需改目录名称；全局周期改变仍可复用同一平面响应库。生产门槛另存为 `validation_gate_<完整validation_signature>.json`，保留不同周期scope。每次运行自己的 `validation/validation_gate.json` 原始证据也保留。

## 报告

`report/report.html`、`report/report.md`、`report/summary.json` 记录失败/未完成内容、真实侧通量/吸收/闭合残差或明确unavailable/null。主报告开头给本次/生产尺寸、4阶段结果、最坏复场误差%、有限库数、简洁能量表、可行性结论和目的电脑命令。物理阈值失败与有限范围导致production=false分开说明；完整JSON只链接或HTML折叠。存在数据才生成matplotlib图：实际验证误差、P1收敛、COMSOL近场、Python目标面Sz、优化历史。COMSOL近场图必须有原始NPZ来源及保存的MPH文件；无数据不会生成伪图。

## 本次纯测试证据

本节是早期开发记录。最新测试数量和真实求解结论见项目简明报告。验证门槛的最终文件名使用完整 `validation_signature`，包括 K、实验范围及容差、目标深度、传播设置；同时检查实际 HDF5 内容清单。替换已验证码会使证据失效。

每次重试使用独立 attempt 目录，保留旧模型与复场。3D 源采样和目标积分各做 2 倍采样检查，门槛 0.5%；全量配置另做 3D 网格/PML 对照。缝和角部 E/H 分别验收。输入的 binary_pattern 作为首个种子；reference_cells 必须为奇数且覆盖最大实验和数据库窗口，supercell_cells 必须容纳 reference。

先新增工作流测试并运行，观察6个测试因缺少待实现模块失败；实现后通过。再新增全量无阶段证据禁止通过及偶到奇cell-center复平面波重采样两项测试，观察2个预期失败，再实现并通过。

随后按TDD新增非均匀拓扑数值关口、5%效率/近零规则、full背景和远端固定窗口、数据库物理命名空间及几何scope门槛测试，均观察预期缺失失败后实现。已运行 `python -X utf8 -m pytest -q`，完整测试82 passed（其中新增工作流测试12项）。另运行 `python -X utf8 run.py --help` 验证入口可导入。没有真实solver测试声明；实际模型验证由root负责执行并评估。

