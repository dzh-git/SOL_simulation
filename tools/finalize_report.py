"""Verify delivered artifacts and summarize measured results, without COMSOL."""
from pathlib import Path
import sys
import json
import hashlib
import subprocess
import datetime
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from configuration import write_json

root=Path(__file__).resolve().parents[1]
out=root/'results'/'run_001'
validation=root/'results'/'validation_002'
check=subprocess.run([sys.executable,'-X','utf8','-m','pytest','-q'],cwd=root,capture_output=True,text=True)
(root/'results'/'environment'/'pytest_final.log').write_text(check.stdout+check.stderr,encoding='utf-8')
if check.returncode:
    raise RuntimeError(check.stdout+check.stderr)
with np.load(out/'near_field.npz',allow_pickle=False) as data:
    assert data['E'].shape==data['H'].shape
    assert data['E'].shape[:2]==(2,3)
    assert np.array_equal(data['modes'],[1,-1])
    assert np.iscomplexobj(data['E']) and np.iscomplexobj(data['H'])
    assert np.isfinite(data['E']).all() and np.isfinite(data['H']).all()
    assert np.max(abs(data['E'].imag))>0
    nr=len(data['r_m'])
for file in ['SOL_built.mph','SOL_pre_solve.mph','SOL_m+1.mph','SOL_m-1.mph','SOL.mph','near_field.csv','metrics.json','propagated.npz']:
    assert (out/file).stat().st_size>0,file
report=json.loads((validation/'validation_results.json').read_text(encoding='utf-8'))
assert not report['failures'],report['failures']
tests=report['tests']; cross=tests['5_COMSOL_vs_vector_ASM']
assert cross['intensity_target_pass'] and cross['complex_E_target_pass'] and cross['complex_H_target_pass']
assert tests['3_substrate_transfer_matrix']['power_target_pass']
integration=json.loads((root/'results'/'integration_summary.json').read_text(encoding='utf-8'))
assert all(r['status'].startswith(('completed','passed')) for r in integration['stages'])
mesh=json.loads((out/'mesh_info.json').read_text(encoding='utf-8'))
solver=json.loads((out/'solver_info.json').read_text(encoding='utf-8'))
flux=json.loads((out/'flux_summary.json').read_text(encoding='utf-8'))
metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
manifest={'verified_at_Asia_Shanghai':now.isoformat(),'tests':check.stdout.strip(),'nearfield_radial_samples':nr,
          'artifact_directory':str(out),'validation_directory':str(validation),
          'source_sha256':{str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.glob('*.py'))},
          'config_sha256':hashlib.sha256((root/'config.json').read_bytes()).hexdigest()}
write_json(root/'results'/'verification_manifest.json',manifest)
lines=[
    '# SOL 自动化程序交付与实际验证报告',
    '',f'北京时间：{now:%Y-%m-%d %H:%M:%S}。工作目录：`{root}`。',
    '', '## 已实现并实际运行',
    '', '已建立从二进制几何到 mph/Java COMSOL EWFD 双模态求解、复数总 E/H 导出、二维 FFT 矢量传播和分析的完整程序。check/build/solve/export/propagate/analyze/all/validate 入口均执行过。未使用 MATLAB 或 GUI 自动化。',
    '', '实际环境为 COMSOL 6.4.0.293 + Wave Optics、Python 3.12.4、mph 1.4.0、JPype 1.8.0。采用无界面 client-server 模式。',
    '', '默认测试结构：`1011`、径向单元 200 nm、介质高 150 nm、衬底厚 400 nm/半径 2400 nm、λ=633 nm、x 线偏振有限角谱光束。它是程序测试工况，尚无实际生产 SOL 设计参数。',
    '',f'小圆环模型实际网格：{mesh["mesh_elements"]:,} 单元；每模态 {solver[0]["degrees_of_freedom"]:,} 自由度。交付运行 m=+1/-1 求解时间分别 {solver[0]["solve_seconds"]:.2f}/{solver[1]["solve_seconds"]:.2f} s。服务器求解后 RSS 约 {max(v["comsol_process_tree_rss_bytes_after_solve"] or 0 for v in solver)/1e9:.2f} GB（不是峰值内存测量）。',
    '', f'当前单元测试：`{check.stdout.strip().splitlines()[-1]}`。覆盖几何、配置、场/相位约定、TE/TM 平板多反射、Maxwell 旋度、正反向/倏逝波、轴线、焦点、FWHM、配置持久性及缓存恢复。独立审阅发现的持久性、观察面缓存、采样和 Hankel 掠射分支问题均已用回归测试修正。',
    '', '## 基准实测误差',
    '', '| 验证 | 实测结果 |', '|---|---:|',
    f'| 均匀介质近场复 E 相对 L2 | {tests["2_uniform_medium"]["complex_E"]["relative"]*100:.6f}% |',
    f'| 均匀介质近场复 H 相对 L2 | {tests["2_uniform_medium"]["complex_H"]["relative"]*100:.6f}% |',
    f'| 仅衬底透射功率 vs 同一有限光束 TE/TM 传输矩阵 | {tests["3_substrate_transfer_matrix"]["power_relative_error"]*100:.6f}% |',
    f'| 仅衬底复 E / H 相对 L2 | {tests["3_substrate_transfer_matrix"]["complex_E"]["relative"]*100:.3f}% / {tests["3_substrate_transfer_matrix"]["complex_H"]["relative"]*100:.3f}% |',
    f'| 小圆环闭合面能量残差 | {flux["energy_conservation_relative_error"]*100:.3f}% |',
    f'| 有损材料闭合面能量残差（含真实体吸收积分） | {integration["lossy_flux"]["energy_conservation_relative_error"]*100:.3f}% |',
    '', '| 观察 z（相对衬底） | COMSOL/ASM 复 E | 复 H | 强度分布相对 L2 |', '|---:|---:|---:|---:|']
for plane in cross['planes']:
    lines.append(f'| {plane["z_m"]*1e9:.0f} nm | {plane["complex_E_relative_error"]*100:.3f}% | {plane["complex_H_relative_error"]*100:.3f}% | {plane["normalized_intensity_relative_l2_error"]*100:.3f}% |')
lines += ['', '比较区域为半径 1.3 um 的观察盘，复场比较保留绝对相位，未做任意相位对齐。当前有限工况的功率与复场/强度基准满足配置中的 1%/5% 工程目标。',
          '', '## 单因素敏感性', '', '| 变参 | 三观察面最大强度相对变化 |', '|---|---:|']
for variant in tests['6_convergence']:
    lines.append(f'| `{variant["parameter"]}` | {max(v["intensity_relative_l2_change"] for v in variant["sensitivity_to_nominal"])*100:.3f}% |')
lines += ['', '这是当前参数附近的直接敏感性检查，不是无限加密极限的证明。两倍补零曾有约 6.5% 复场误差；实测补零提高后，最终默认采用四倍，并继续比较五倍。原始结果见 `results/validation_001/` 与 `results/validation_002/padding_audit.json`。',
          '', '## 实际光学结果与定义',
          '', f'交付运行的有限口径净顶面透射比例为 {flux["transmission"]*100:.3f}%，净底面亏损比例为 {flux["reflection"]*100:.3f}%，净侧向通量比例为 {flux["side_fraction"]*100:.3f}%。Pin={flux["incident_power_W"]:.6e} W，入射束腰中心电场分量为 1 V/m。',
          '', '功率积分面为半径 2.7 um、下表面 z=-0.7 um、上表面 z=0.575 um 的闭合圆柱，位于均匀空气内，包围全部材料。T 是该有限口径平面的净透射比例；无限平面总透射率尚未外推。侧面记录净总场通量，背景光束自身侧向通量也单列检查。',
          '', f'在 z=0.35–3.5 um 扫描内，满足增强、显著性和轴线优势条件的有效焦点：**{str(metrics["valid_focus"])}**。焦距、FWHM、FWHM/λ、焦深和聚焦效率相应保持 null。扫描中最大轴上 |E|²={metrics["maximum_scanned_axis_E2_V2_per_m2"]:.6f} V²/m²；图中的选中平面明确标为诊断平面。',
          '', '## 近似、限制与尚未验证的范围',
          '', '- 使用有限传播角谱构造严格横向的光束，并对谱作角度截断和数值积分；没有采用近轴传播替代 Maxwell 全波。',
          '- 版本 1 限正常 +z 入射、x/y 线偏振、各向同性非磁性材料和相同的入射/出射背景折射率。不同半空间背景、斜入射及其他偏振明确拒绝，尚未实现。',
          '- 实际 COMSOL 验证采用 x 偏振/PARDISO；y 偏振和反向传播有数值解析单元验证，MUMPS 未实际运行。弱有损材料已实际测试；强吸收材料的网格考虑场衰减长度，但尚无强吸收基准。',
          '- 提取盘边缘采用渐消并补零；有限提取范围、周期 FFT 和长距离传播仍需针对实际设计复核。本次 COMSOL 直接交叉比较覆盖 450/650/850 nm，3.5 um 整段扫描不等于全部距离都已全波交叉验证。',
          '- 当前测试结构未产生有效焦点，因此焦距/FWHM/旁瓣相对误差阈值不适用，尚未用一个有效聚焦的真实 SOL 验证这些指标。',
          '- 已实现矢量模态直接 Hankel 积分，真实近场与 FFT 比较结果在 `7_vector_modal_Hankel`；小圆环复 E/H 最大差异约 '+f'{max(v["complex_E_relative_to_FFT"] for v in tests["7_vector_modal_Hankel"]["rings"]["planes"])*100:.2f}%'+ '。大尺寸计算效率和 Hankel 专项收敛尚未验证。',
          '', '## 文件入口',
          '', '- 使用说明和全部参数：`README.md`；物理输入：`config.json`。',
          '- 可直接查看的完整运行：`results/run_001/`（含 .mph、NPZ、CSV、metrics、13 张图）。',
          '- 基准、延长域、网格/PML/域范围及提取敏感性：`results/validation_002/validation_report.md` 和同目录 JSON。',
          '- 独立阶段实测：`'+integration['independent_stage_directory']+'`。',
          '- 有损材料实测：`'+integration['lossy_directory']+'`。',
          '- 程序/配置 SHA256 与最终检查：`results/verification_manifest.json`；完整问题过程：`DEVELOPMENT_LOG.md`。',
          '', '后续优先级：提供真实 SOL 结构及材料色散；用一个有效焦点设计验证焦距/FWHM/效率；针对实际口径与传播范围加密提取和 FFT；再研究更高效的离散 Hankel/FFTLog 与非均匀背景。']
(root/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'tests':check.stdout.strip(),'report':str(root/'FINAL_REPORT.md'),'artifacts':str(out),'status':'verified'},ensure_ascii=False,indent=2))
