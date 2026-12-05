"""Simple portable Chinese HTML/Markdown/JSON reports; no placeholder plots."""
from pathlib import Path
from html import escape
import json
import numpy as np
from ..configuration import write_json


def _read(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except (ValueError, OSError) as error:
        return {'status':'unreadable','error':str(error)}


def write_report(run_directory):
    run = Path(run_directory).resolve()
    out = run/'report'
    out.mkdir(parents=True, exist_ok=True)
    gate = _read(run/'validation/validation_gate.json') or _read(run/'validation_gate.json')
    optimization = _read(run/'optimization.json')
    failure = _read(run/'workflow_failure.json')
    summary = {'run':str(run), 'validation':gate, 'optimization':optimization, 'failure':failure,
               'valid_focus':None, 'focal_depth_m':None, 'fwhm_x_m':None, 'fwhm_y_m':None,
               'focus_status':'未验证有效聚焦区域，焦点和FWHM均为null',
               'field_sources':{'nearfield':'实际COMSOL复E/H，仅在存在原始数据时绘制',
                                'target':'Python周期角谱预测；即使源于COMSOL近场也不是COMSOL焦平面解'},
               'limitation':'小周期全波验证不构成160um器件全波证明。有限研究模式不允许production passed。',
               'planar_boundary':'固定周期supercell局部条带，上下PML；不同K保持周期不变，另测supercell加倍敏感性。横向PML+解析背景曾在TM空白界面产生约43%复场错误，已停用该组合。',
               'power_audits':[], 'figures':[]}
    if gate:
        background = gate.get('results',{}).get('background',{})
        for pol,row in background.get('polarizations',{}).items():
            if row.get('power_audit'):
                summary['power_audits'].append({'case':'background','polarization':pol,**row['power_audit']})
        for row in gate.get('results',{}).get('reconstruction',{}).get('cases',[]):
            for pol,audit in row.get('power_audits',{}).items():
                summary['power_audits'].append({'case':row['pattern'],'polarization':pol,**audit})
    selected = _read(run/'selected_metrics.json')
    if selected:
        summary['selected_prediction'] = selected
        summary['power_audits'].append({'case':'selected_python_prediction',**selected.get('power_audit',{})})

    def figure(name, title, draw):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7,4.2))
        try:
            draw(fig,ax)
            fig.tight_layout()
            fig.savefig(out/name,dpi=140)
            summary['figures'].append({'file':name,'caption':title})
        finally:
            plt.close(fig)

    if gate:
        rows = gate.get('results',{}).get('background',{}).get('polarizations',{})
        values = [(pol+' '+key, value) for pol,row in rows.items() for key,value in row.items()
                  if key in ('complex_E','complex_H','R_absolute','T_absolute','balance_relative') and isinstance(value,(int,float))]
        if values:
            def draw_errors(fig,ax):
                ax.bar([key for key,_ in values],[max(value,1e-16) for _,value in values])
                ax.set_yscale('log');ax.tick_params(axis='x',rotation=60);ax.set_ylabel('Measured absolute / relative error')
            figure('validation_errors.png','实际COMSOL全零界面与解析Fresnel参考的误差',draw_errors)
        curves = gate.get('results',{}).get('locality',{}).get('curves',[])
        if curves:
            def draw_curves(fig,ax):
                for name in sorted({row['background'] for row in curves}):
                    series = sorted([row for row in curves if row['background']==name],key=lambda row:row['half_width'])
                    ax.semilogy([row['half_width'] for row in series],[max(row['error'],1e-16) for row in series],'o-',label=name)
                ax.set_xlabel('Window half width K');ax.set_ylabel('Complex E/H relative error');ax.legend()
            figure('locality.png','P1实际COMSOL中央窗口误差随K变化；失败值保留',draw_curves)
    # Baseline failures still deserve an actual-field figure when a saved
    # export and its original solved model exist. Never fabricate a curve.
    plotted=0
    for path in sorted(run.rglob('fields_*.npz')):
        if plotted >= 2:
            break
        try:
            with np.load(path,allow_pickle=False) as data:
                if not {'metadata_json','scan_x_m','scan_E','scan_H'}.issubset(data.files):
                    continue
                provenance=json.loads(str(data['metadata_json']))
                if provenance.get('source') != 'COMSOL' or not Path(provenance.get('source_model','')).is_file():
                    continue
                x=data['scan_x_m']*1e9
                intensity=np.sum(abs(data['scan_E'])**2,axis=0)
                from ..objectives.power import downward_poynting
                flux=downward_poynting(data['scan_E'],data['scan_H'])
            def draw_scan(fig,ax):
                ax.plot(x,intensity,label='|E|²')
                ax.set_xlabel('x (nm)');ax.set_ylabel('|E|² (V²/m²)')
                other=ax.twinx();other.plot(x,flux,color='tab:orange',label='downward Sz')
                other.set_ylabel('Downward Sz (W/m²)')
            figure(f'comsol_scan_{plotted}.png',f'实际COMSOL提取面：{path.relative_to(run)}',draw_scan)
            plotted+=1
        except (ValueError,OSError,KeyError):
            continue
    for path in sorted(run.rglob('comparison_*.npz'))[:3]:
        with np.load(path,allow_pickle=False) as data:
            required = {'comsol_source_E','comsol_source_H','python_target_E','python_target_H','x_m','y_m','target_axis_m'}
            if not required.issubset(data.files):
                continue
            source_e, source_h = data['comsol_source_E'],data['comsol_source_H']
            target_e,target_h=data['python_target_E'],data['python_target_H']
            x,y,axis = data['x_m']*1e9,data['y_m']*1e9,data['target_axis_m']*1e9
            from ..objectives.power import downward_poynting
            def draw_source(fig,ax):
                image=ax.pcolormesh(x,y,np.sum(abs(source_e)**2,axis=0),shading='nearest')
                ax.set_xlabel('x (nm)');ax.set_ylabel('y (nm)');fig.colorbar(image,ax=ax,label='|E|² (V²/m²)')
            figure(path.stem+'_nearfield.png',path.stem+'：实际COMSOL近场|E|²',draw_source)
            def draw_target(fig,ax):
                image=ax.pcolormesh(axis,axis,downward_poynting(target_e,target_h),shading='nearest')
                ax.set_xlabel('x (nm)');ax.set_ylabel('y (nm)');fig.colorbar(image,ax=ax,label='Downward Sz (W/m²)')
            figure(path.stem+'_target.png',path.stem+'：Python重构目标面Sz预测，无有效焦点声明',draw_target)
    if optimization and optimization.get('history'):
        history = [row for row in optimization['history'] if row.get('best_score') is not None]
        if history:
            def draw_optimization(fig,ax):
                ax.plot([row['evaluations'] for row in history],[row['best_score'] for row in history],'o-')
                ax.set_xlabel('Evaluations');ax.set_ylabel('Best predicted score')
            figure('optimization.png','Python模型优化收敛，不代表实测聚焦效率',draw_optimization)
    status = gate.get('status','unknown') if gate else '未运行验证'
    passed = gate.get('passed',False) if gate else False
    scope=gate.get('tested_scope',{}) if gate else {}
    stages=gate.get('results',{}) if gate else {}
    stage_rows=[]
    for key,label in [('background','界面背景'),('numerical','网格/PML误差地板'),('locality','P1局部性'),('reconstruction','小3D重构')]:
        present=key in stages or status=='stopped_'+key
        state=('通过' if gate and gate.get('checks',{}).get(key,False) else '失败') if present else '未测'
        stage_rows.append((label,state))
    physical_failed=any(state=='失败' for _,state in stage_rows)
    all_measured=all(state=='通过' for _,state in stage_rows)
    if passed:
        conclusion='已配置全量验证关口通过；允许在该已验证响应模型范围内优化，仍不能宣称160um器件已做完整全波验证。'
    elif physical_failed:
        conclusion='物理或数值阈值未通过，当前不能宣称方案可行。有限范围限制另外成立，二者不是同一个失败原因。'
    elif all_measured:
        conclusion='已测有限范围通过；production gate=false的原因是full_sweep范围未完成，当前不授权生产优化。'
    else:
        conclusion='验证尚未完成，当前不能宣称方案可行；未测阶段不作通过判断。'
    errors=[]
    for row in stages.get('background',{}).get('polarizations',{}).values():
        errors.extend(v for k,v in row.items() if k in ('complex_E','complex_H','scan_complex_E','scan_complex_H'))
    for key in ('locality','reconstruction'):
        if isinstance(stages.get(key,{}).get('worst_error'),(float,int)):
            errors.append(stages[key]['worst_error'])
    for case in stages.get('numerical',{}).get('cases',[]):
        for variant in case.get('variants',[]):
            for row in variant.get('complex_field_change',{}).values():
                errors.extend(value for value in row.values() if isinstance(value,(int,float)))
    worst=f'{100*max(errors):.3g}%' if errors else '不可得'
    dimensions=f"本次小周期 {scope.get('validation_period_um','不可得')} um；配置生产周期 {scope.get('production_period_um','不可得')} um（正式目标160 um）"
    summary.update(conclusion=conclusion,stage_summary=dict(stage_rows),worst_complex_field_error=worst,
                   finite_library_codes=scope.get('database_codes_count'))
    findings = gate.get('findings',[]) if gate else ['验证数据不可得。']
    def fmt(value):
        return f'{value:.4g}' if isinstance(value,(int,float)) else '不可得'
    audit_rows=[]
    for row in summary['power_audits'][:10]:
        audit_rows.append([str(row.get('case',''))+' '+str(row.get('polarization','')),
                           fmt(row.get('reflection')),fmt(row.get('transmission')),fmt(row.get('side_net',row.get('side_flux'))),
                           fmt(row.get('absorption')),fmt(row.get('closed_box_residual',row.get('closed_box_balance'))),str(row.get('unit','不可得'))])
    if not audit_rows:
        audit_rows=[['尚无实际审计']+['不可得']*6]
    next_step='在目的电脑使用显式full_sweep=true配置运行：python -X utf8 run.py all --config configs/<destination-config>.json；失败阈值保持不变。'
    lines = ['# SOL仿真工作流报告','',conclusion,'',dimensions,'',
             f'最坏复场误差：{worst}；有限库码数：{scope.get("database_codes_count","不可得")}；状态：{status}。','',
             '| 阶段 | 结果 |','|---|---|']
    lines.extend(f'| {label} | {state} |' for label,state in stage_rows)
    lines.extend(['',summary['focus_status'],'', '## 能量审计','',
                  '| 场景 | R | T | 侧净通量 | 吸收 | 闭合残差 | 功率单位 |','|---|---:|---:|---:|---:|---:|---|'])
    lines.extend('| '+' | '.join(row)+' |' for row in audit_rows)
    lines.extend(['','## 发现',''])
    lines.extend('- '+str(item) for item in findings[:12])
    if failure:
        lines.append('- 工作流异常：'+str(failure.get('error',failure)))
    lines.extend(['',summary['planar_boundary'],'',summary['limitation'],'',next_step,'',
                  '实际COMSOL近场与Python目标面预测分别标注。完整逐条数据见[summary.json](summary.json)。','',
                  '## 真实数据图像',''])
    for row in summary['figures']:
        lines.extend([row['caption'],'',f'![{row["caption"]}]({row["file"]})',''])
    markdown='\n'.join(lines)+'\n'
    (out/'report.md').write_text(markdown,encoding='utf8')
    # Dependency-free readable HTML; JSON is escaped, figures remain local.
    content=''.join(f'<figure><img src="{escape(row["file"])}" alt="{escape(row["caption"])}"><figcaption>{escape(row["caption"])}</figcaption></figure>' for row in summary['figures'])
    stage_html='<table><tr><th>阶段</th><th>结果</th></tr>'+''.join('<tr><td>'+escape(a)+'</td><td>'+escape(b)+'</td></tr>' for a,b in stage_rows)+'</table>'
    audit_html='<table><tr>'+''.join('<th>'+a+'</th>' for a in ('场景','R','T','侧净通量','吸收','闭合残差','功率单位'))+'</tr>'+''.join('<tr>'+''.join('<td>'+escape(a)+'</td>' for a in row)+'</tr>' for row in audit_rows)+'</table>'
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SOL仿真报告</title><style>body{max-width:1100px;margin:24px auto;padding:16px;font:16px/1.5 system-ui}pre{white-space:pre-wrap;background:#f4f5f7;padding:16px}img{max-width:100%}figure{margin:24px 0}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px 14px}</style><h1>SOL仿真工作流报告</h1><p><b>'+escape(conclusion)+'</b></p><p>'+escape(dimensions)+'</p><p>最坏复场误差：'+escape(worst)+'；有限库码数：'+str(scope.get('database_codes_count','不可得'))+'</p>'+stage_html+'<p>'+escape(summary['focus_status'])+'</p><h2>能量审计</h2>'+audit_html+'<h2>发现与下一步</h2><ul>'+''.join('<li>'+escape(str(item))+'</li>' for item in findings[:12])+'</ul><p>'+escape(next_step)+'</p><p>'+escape(summary['planar_boundary'])+'</p>'+content+'<p><a href="summary.json">完整JSON记录</a></p><details><summary>展开逐条证据</summary><pre>'+escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre></details></html>'
    (out/'report.html').write_text(html,encoding='utf8')
    write_json(out/'summary.json',summary)
    return {'html':str(out/'report.html'),'markdown':str(out/'report.md'),'json':str(out/'summary.json')}
