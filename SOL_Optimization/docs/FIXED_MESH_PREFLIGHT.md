# 150nm 周期 disk100：固定网格实际预检

2026-12-06，北京时间。**实际 mesh-only 预检通过，新增 FEM 求解为 0。** 两个有效衬底深度使用同一个已锁定的真实 COMSOL 网格，上部二阶物理节点与单元连接完全相同；不能据此宣称场精度、源审计、域深或功率已经收敛。

## 实际采用的受控方案

保持 405nm、空气法向向 -z、x 偏振、GaN n=2.544217266837、κ=0，150nm 方形周期、50nm 径向位宽的编码100（半径50nm圆盘）、150nm浮雕和二阶 EWFD 设置。

只生成一次公共1000nm几何，在 z=-250/-500nm 保留内部边界。空气、圆盘和 -250nm 以上 GaN 使用四面体；下面两个均匀 GaN 方块分别以10/20层直线棱柱扫掠，步长25nm。先运行上部 FreeTet，再追加下部 Sweep，检查上部角点和连接没有变化。之后锁定并保存 `common_seed.mph`，分别重新加载为500/1000nm变体；**两个变体不调用 mesh.run，也没有 study/solver sequence**。

500nm变体实际 EWFD 域选择排除 -1000~-500nm 的下部域，并把输出端口放在 z=-500nm；1000nm变体启用这个域，端口移至 z=-1000nm。公共部分的材料、几何、单元和步长相同。inactive 域虽然保留在 CAD 和公共网格中，却不属于500nm的物理衬底、物理侧面或 EWFD 域选择。这隔离了有效域深/端口距离与重新划分近界面单元的影响。

## 实际证据

成功目录：[fixed_mesh_preflight_20261206_111524_8cc3edf0](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/)。主要入口为 [preflight_result.json](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/preflight_result.json)、[geometry_plan.json](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/geometry_plan.json) 和 [execution.json](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/execution.json)。

| 检查 | 实测结果 |
|---|---|
| 公共几何 | 5域；5692个角点 |
| 三维单元 | 24124四面体 + 2040棱柱 |
| 其他网格单元 | 2608三角形、600四边形、400边、28顶点 |
| Sweep前后上部角点/连接 | 4342角点，最大坐标差0，类型/连接/重复次数一致 |
| 原生二阶导出 | 42816物理节点；tet2=10节点、prism2=18、tri2=6、quad2=9、edg2=3 |
| z≥-250nm二阶公共部分 | 33396节点、24124 tet2、2472 tri2、240 edg2、20 vtx |
| 种子→500、种子→1000、500→1000上部 | 全部一致，最大坐标差0 |
| 完整原生二阶 MPHTXT/MPHBIN | 三份分别逐字节相同 |
| 实际下部轴向层距 | 31个角点层面，-1000~-250nm，每层25nm；竖向柱最大横移7.28e-23m |
| 二阶周期面 x/y | 两深度均通过；最大配对坐标差7.87e-20m，绝对容差1e-15m |
| 资源 | 26.969秒；采样进程树峰值1.385234432GB；最低系统可用3.752570880GB |
| 求解 | 0；没有 study/solver sequence，原有解均未加载或修改 |

二阶证据来自 `nativequadratic=on` 的 COMSOL 原生网格导出，并解析全部实际节点和连接，不以 `getVertex()/getElem()` 的角点数据代替。`mesh_identity.py` 用物理坐标双射及单元连接图比较，允许编号置换，拒绝重合/模糊节点、节点移动、扭曲连接及二阶边节点错配；高阶四边形还检查中心和边节点角色。跨分割面的单元会使筛选失败，不按质心挑选。完整导出的相同哈希进一步覆盖本轮未单独构造拓扑比较器的18节点棱柱。

实际选择和相邻域来自 [depth_500_audit.json](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/depth_500_audit.json) 与 [depth_1000_audit.json](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/depth_1000_audit.json)：

| 项目 | 500nm | 1000nm |
|---|---|---|
| EWFD实际物理域 | 2,3,4,5 | 1,2,3,4,5 |
| inactive域 | 1（-1000~-500nm） | 无 |
| 输出端口边界 | face6，z=-500nm | face3，z=-1000nm |
| 端口相邻域 | 1,2；仅2启用 | 1；启用 |
| 空气材料域 | 4 | 4 |
| GaN材料域 | 1,2,3,5 | 1,2,3,5 |
| 场阶次 | 2 | 2 |
| x/y有效侧面数（每侧） | 3/3 | 4/4 |

500nm的域1仍有 GaN 材料定义，但不激活 EWFD；不把其1360个棱柱计入500nm物理域。500nm实际体单元为24124+680，1000nm为24124+2040。端口和周期条件的实际选择、相邻域以及全部传播阶/正交偏振配置已写入审计。这里只验证 API 配置与网格，尚未装配方程核验该内边界端口的 active-side 数值行为。

![真实COMSOL二阶网格侧面；500nm额外下部为inactive](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/mesh_boundary.png)

图从实际原生二阶导出绘制并已检查。截面为 y=-75nm 单胞侧面，圆盘位于单胞内部；蓝色为启用区域，灰色为inactive，没有场值或合成求解结果。

## 哈希和原始模型

公共种子 [common_seed.mph](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/common_seed.mph) 在两次加载前后 SHA256 不变：

`7fa17731629100b9557c3729e94481ff40853b96268607a9b78a93578fde217f`

500nm模型 [depth_500_mesh_only.mph](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/depth_500_mesh_only.mph)：

`f42166c34f50e66557b075e97e7aab951dde31a7497c0dedb37070f908097f81`

1000nm模型 [depth_1000_mesh_only.mph](../results/fixed_mesh_preflight_20261206_111524_8cc3edf0/depth_1000_mesh_only.mph)：

`5b320be71a7c78c0505a19c2e45f31df312a8a951692a3e74f0d029ef6f7729a`

三份二阶MPHTXT共同 SHA256：

`14e62074292ddb432050f6236646b7086fe8c02eeb0bfd172ec37a66a02bbbb7`

三份二阶MPHBIN共同 SHA256：

`10711ce854893a56c6c4dff622b7e9536fd38bc6251a4bf2a188486bf702e7b0`

## 失败、修复及复现

首次 [fixed_mesh_preflight_20261206_111227_64242221](../results/fixed_mesh_preflight_20261206_111227_64242221/) 在划网格前设置 CAD Sweep 属性时失败：`remeshsourceface` 未知。官方文档限定该属性用于网格自带几何；工具误用于 CAD 序列。失败请求、源码、异常、控制台和资源记录保留；此轮没有保存到 MPH，也没有真实网格。耗时13.234秒，峰值0.809893888GB，最低可用4.354539520GB。

收到明确重试授权后，按CAD/mesh-owned几何分别设置属性，增加先失败后通过的回归；worker提前持有模型引用，并先保存 `geometry_checkpoint.mph`。新目录只重试同一几何/网格计划，成功后未再启动 COMSOL。

工具：[tools/check_fixed_mesh_preflight.py](../tools/check_fixed_mesh_preflight.py)。它只接受本固定工况；外层监控进程树RSS≤5.5GB、系统可用≥1.5GB、20分钟，并拒绝与已有COMSOL会话并行。未调用任何 solve/run-study/装配接口。

```powershell
# 创建一组新mesh-only证据；不求解
python -X utf8 tools/check_fixed_mesh_preflight.py

# 对显式保存目录重新检查轴向步长并绘图；不启动COMSOL
python -X utf8 tools/check_fixed_mesh_preflight.py --inspect-dir results/fixed_mesh_preflight_20261206_111524_8cc3edf0

python -X utf8 -m pytest -q
```

本轮网格门槛通过，具备后续独立受限二阶串行求解的网格前置证据。**此工具仅负责网格预检；根据本轮完整TM参考尚未收敛的结果，决定暂不启动场求解。实际求解RAM、自由度、端口装配、源/全复E/H、侧通量、吸收和闭合余额仍未测。** 二阶几何节点一致不等于已经验证EWFD的H(curl)自由度/约束矩阵一致；深模型多出的下部物理自由度本来应不同。下一步应在新求解目录复制这些源MPH/配置，保留公共部分不重网格，再逐项验证这些量。没有新focus/FWHM或生产验收结论。

## API依据

核对本机 COMSOL6.4 安装文档根目录 `D:/Program Files/COMSOL/COMSOL64/Multiphysics/doc/help/wtpwebapps/ROOT/doc/com.comsol.help.comsol/`，对应官方页面：

- [Sweep](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_mesh.49.102.html)、[Distribution](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_mesh.49.074.html)：源/目标面、直线扫掠、CAD平滑与网格自带几何的条件属性。
- [角点及元素提取](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_mesh.49.036.html)、[局部编号](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_mesh.49.039.html)、[二阶原生导出](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_mesh.49.047.html)、[Mesh格式](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_fileformats.53.36.html)。
- [网格锁定](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_mesh.49.014.html)。Copy跨序列方案有API依据，但本轮未执行跨模型Copy；采用实际可检验的公共网格/物理域激活方案。
