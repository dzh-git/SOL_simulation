# 用户的三组 GaN / 405 nm 工况

正式入口是 `case_1_50nm.json`、`case_2_500nm.json`、`case_3_80um_random.json`。其余带 cubic / memory_optimized 后缀的文件记录实验过程。前两组编码均为 `11111001011111000`；第三组从圆心到半径 80 μm，共 800 个 100 nm 单元，PCG64 seed=405，等概率二进制。

共同参数：GaN 圆环高 150 nm、衬底厚 400 nm、标量 n=2.544217266837、κ=0，空气背景，+z 正入射 x 线偏振，E0=1 V/m。折射率来源与近似见 `assumptions.json`；κ=0 不代表实测无吸收。有限光束腰半径随 SOL 半径变化，衬底半径为束腰三倍，保留 SOL 外背景透射场。

| 工况 | SOL 半径 | 方法及本机状态 |
|---|---:|---|
| 50 nm 单元 | 0.85 μm | 真实双模态全波 + FFT，完成；扫描未找到满足判据的轴上焦点 |
| 500 nm 单元 | 8.5 μm | 真实双模态全波 + 矢量模态 Hankel，完成；另做网格/采样复核 |
| 100 nm 随机单元 | 80 μm | 完整模型/网格已保存；7,761,871 DOF，受本机 16.89 GB RAM 限制未解出场 |

大口径正式配置已使用 Hankel，不能把小显示窗口当作截断源孔径。第三组应在具备更多可用 RAM 的计算机恢复同一检查点；磁盘因子存储不能解除矩阵组装内存限制。当前机器重复运行同一大模型不会自动解决资源问题。

第一组实际目录是 `results/gan405/case_1_50nm`。第二组原网格广域扫描在 `results/gan405/case_2_500nm_cubic`，加密网格双模态解在 `case_2_mesh_refined`，最终 25 nm 步长焦区结果在 `case_2_mesh_refined_focus`；正式第二组入口使用该加密网格。第三组的原始网格在 `results/gan405/case_3_80um_random_cubic/SOL_pre_solve.mph`，最后一次受保护尝试在 `results/gan405/case_3_80um_memory_optimized_sparse`。这些实际结果和 .mph 不纳入 Git，必须保留本地结果目录。报告见项目根目录 `GAN405_REPORT.md`。

新计算可使用主程序的分阶段入口。已有结果后处理示例：

```powershell
python -X utf8 main.py --stage analyze --run-dir results/gan405/case_1_50nm
python -X utf8 main.py --stage analyze --run-dir results/gan405/case_2_500nm_cubic
python -X utf8 main.py --stage analyze --run-dir results/gan405/case_2_mesh_refined_focus
```

恢复已有目录时使用其配置快照；正式入口用于新运行。不要把不一致的 simulation 参数写回原求解目录。更换 CPU 数、矩阵内存选项或网格时，新建运行目录并保留原始快照。
