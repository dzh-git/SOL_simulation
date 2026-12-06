# 2026-12-06 TE 浮雕内部只读复场提取

本任务只读取已修复实际源的 50 nm 条带 TE 原解，不新增 FEM、不改物理、不另存 MPH。独立电流/RCWA/VIE 比较由后续工具处理，本文不据此签发内部电流精度或生产验收。

原解为 `results/te_source_repair_20261206_091449_2350f05b/solved_TE.mph`，其原始 task、配置、mesh、端口、功率及通过的源审计均有 SHA256 绑定。工具仅创建并移除临时 Interp 结果节点，使用 mph client-server；没有 `solve`、study/mesh run 或 model save 调用。

原 MPH 实读证据：`ring0` 是 Rectangle，native pos=(-25 nm,0)、size=(50 nm,150 nm)，浮雕选择为域 5，物理活动域为 2/3/5。9 个严格内部探针 x=-24/0/24 nm、z=1/75/149 nm 全在域 5，epsilon xx/yy/zz 均为 `6.473041500871533+0i`，频率 `740228291358024.6 Hz`，`SolveFor=fullField`，原网格 2298 元素。衬底选择仍完整保留。

成功目录：`results/te_internal_extraction_20261206_105856_21a8aa89`。

| 文件 | x Gauss 点 | 每轴向单元 z Gauss 点 | E/H 各自形状 | 内部总点数 |
|---|---:|---:|---|---:|
| `internal_coarse.npz` | 128 | 2 | `(3,128,2,128)` | 32768 |
| `internal_fine.npz` | 256 | 4 | `(3,128,4,256)` | 131072 |

两档均有 128 个等宽 z 单元，z_edges 从 0 到 150 nm，x 全局积分区间为 -25 到 +25 nm。全部采样点位于材料内部，无界面端点。coarse/fine 的最外 x 为 ±24.9956222/±24.99890125 nm，z 范围为 0.2476463..149.7523537/0.0813654..149.9186346 nm。没有跨设置的插值、平滑、幅相拟合或分量删除。

NPZ 字段契约：

- `x_quad_m (Nx)`、`weights_x_m (Nx)`：全条带 Gauss-Legendre 节点/权重，权重和 50 nm。
- `z_edges_m (129)`、`z_quad_m (128,Nq)`、`weights_z_m (128,Nq)`：每单元独立 Gauss-Legendre，逐单元权重和等于对应 dz。
- `COMSOL_E/COMSOL_H (3,128,Nq,Nx)`：complex128，轴顺序为物理分量 x/y/z、轴向单元、单元内 z Gauss 点、x Gauss 点，单位 V/m 与 A/m。全部六复分量保留，非有限值为 0 个。
- `metadata_json`：COMSOL 保存解来源、时间/坐标约定、原 MPH/task/config/mesh/power/port/diagnostic 哈希、实际网格指纹、求解计数 0 和积分设置。

原生二维轴指向物理 `(x,z,-y)`，所以物理分量为 `(F_native_x,-F_native_z,F_native_y)`，特别是 `Ey=-ewfd.Ez`。保持 `exp(+i omega t)`、无源 `n-i*kappa`，向下出射以 depth=-z 的 `exp(-i beta depth)` 解释。导出为实际完整总 E/H，背景不再手工叠加。

原 MPH 前后 SHA256 均为 `c9a5cd5288aedd49894812ee810be7f119e4342286d0be6637b5504fc9daba4b`。实际保存网格指纹为 `a5d3a356bfab37c6edb5227160c1171b6ced4572c0d81337fc6eafc143d40472`，由读取的 1420 个顶点、tri/quad/edg/vtx 连通性及对应实体编号共同计算；它不同于 `mesh_info.json` 文件哈希。元数据同时保存这两种身份。

成功运行 20.421 秒，采样峰值进程树 RSS `1,101,758,464 bytes`，最低系统可用 `3,710,627,840 bytes`，退出码 0、无资源中止、结束后未发现 COMSOL 进程。护栏为 RSS 5.5 GB、可用 RAM 1.5 GB、20 分钟；每批最多 8192 点，.5 秒监测一次。`execution.json`、`resources.csv`、`console.log`、`model_integrity.json`、`geometry_material_mesh.json`、`extraction.json` 保留详细证据。

功率不在本次内部积分中重新定义：`source_power_TE.json` 是原源审计的逐字节副本，`extraction.json.source_power_audit` 明确保留原闭合框的侧通量、吸收来源与余额。原左右侧外向通量为 `-4.657854791e-15/2.458490660e-14 W/m`，无损材料解析吸收为 0，闭合有符号余额 `2.039095520e-14 W/m`、相对指定 Pin `0.007681890948%`；这些是同一原解已有的外部审计，不能代替内部电流误差检查。

实际命令：

```powershell
python -X utf8 tools/extract_te_internal.py
python -X utf8 -m pytest -q tests/test_te_internal_extraction.py --basetemp=results/pytest_te_internal_green
python -X utf8 -m pytest -q --basetemp=results/pytest_te_internal_full_20261206
python -X utf8 -m pytest -q --basetemp=results/pytest_te_internal_full_retry_20261206
```

四个专门测试先因工具缺失观察到 RED，随后全部通过；它们核验独立多项式积分、逐单元权重、界面回避、复杂六分量映射和源身份拒绝。完整测试首次因并行开发中尚未创建的 `solopt.comsol_backend.mesh_identity` 导致 `tests/test_mesh_identity.py` 收集失败。待模块出现后重跑，实际 `234 passed in 7.99s`、退出码 0；初次失败仍保留，不被后来的通过覆盖。

保留失败目录 `results/te_internal_extraction_20261206_105738_f8829e72`：实读几何/介电常数已成功，在网格指纹调用不存在的 `getElemTypes` 时退出。查本机 COMSOL 6.4 官方 API 文档后改为 `getTypes`，新目录重试成功。失败运行同样 0 求解、原 MPH 哈希未变，耗时 17.829 秒、峰值 0.983 GB。未更改安装 DLL、许可证或任何历史结果。

本工具不包含更密积分自动重试，也没有新增场解。两档之间的同频带/轴向平均电流差异和独立参考一致性必须单独报告；积分设置变密不构成 FEM 收敛证据。


后续同频带电流及内部E/H独立比较已完成，见[内部电流核验](INTERNAL_CURRENT_VALIDATION.md)。提取本身不提供完整TM参考的收敛证据。
