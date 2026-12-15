# CELLTRACE · 动力电池健康管理与预警工作台

[运行与验收手册](PHM.md) · [实验指标](reports/phm/research.json) · [数据库设计](sql/phm.sql) · [V1.3.1 验证方法](VALIDATION.md)

![车队监控与告警](reports/phm/dashboard.png)

## V3.2 高干扰挑战集

原仿真挑战集检出率从 70% 提升至 100%（30/30），误报率从 0.83% 降至 0%（0/120）。微内短路和自放电各检出 12/12。另 10 组留出测试共检出 300/300，误报 0/1,200。跨日回放最早第 3 天报警，常规测试首报延迟 P90 从 1 天增至 2 天。

[方法、置信区间与复现](CHALLENGE.md) · [下载交互报告](reports/challenge/index.html) · [本机报告](http://127.0.0.1:8310/challenge)

## 快速入口

完成初始化后运行 `python server.py`，访问 [本机工作台](http://127.0.0.1:8310/) 和 [Swagger 接口文档](http://127.0.0.1:8310/docs)。首次从 GitHub 下载请按照 [PHM.md](PHM.md) 准备原始数据、浏览器资源和现有 MySQL 8.0 数据库。

| 版本 | 功能 |
|---|---|
| V2.0 | 50 辆车五年仿真、636 次 NASA 实测放电、SOH 与剩余寿命估算 |
| V2.1 | 复核状态、案例证据、历史审计、人工结论与版本回放对照 |
| V2.2 | FastAPI、批量写入、断点恢复、迟到重算、告警升级与恢复 |
| V3.0 | Vue 3 与 ECharts，车队、单车、案例、算法、寿命、研究六个页面 |
| V3.1 | DLinear 与 PatchTST 方法迁移、LSTM 对照及四折留一测试 |
| V3.2 | 跨日电量缺口评分、分组回测与漏检复盘 |

NASA 数据只用于实验室电芯容量与寿命分析。工作台中的内短路和自放电案例为合成数据。在线检测是独立的窗口规则，不使用离线成绩作为性能保证。项目仅用于研究和工程验证。

## 既有算法项目
通过 50 辆合成车的七天时序数据，演示内短路、自放电和传感器漂移的区分、异常电芯定位、分车回测与告警归因。项目参考 L600 短刀 LFP 规格，所有车辆和故障均为模拟，与厂商无隶属关系。

[离线 HTML 报告](reports/final_warning_report.html) · [算法与接口](ALGORITHM.md) · [建表脚本](sql/init_schema.sql) · [测试](tests/test_pipeline.py)

![仿真车队回测](reports/charts/fleet.png)

## 基线验证实验 · 1.3.1

[下载交互报告](reports/validation/index.html) · [实验设计与复现](VALIDATION.md) · [模型与案例 JSON](reports/validation/results.json)

新增 1,000 辆合成车，分别用于训练、调参、独立测试和挑战测试。另对原有 50 辆车进行历史回放，保留原有七张表和旧模型结果。

| 同一批新车 | 首轮冻结模型 | 新版融合 | 新版对照误报 |
|---|---:|---:|---:|
| 常规测试检出 | 38/40 | 40/40 | 0/160 |
| 高干扰挑战检出 | 10/30 | 21/30 | 1/120 |

挑战组仍漏检 6 辆微内短路车和 3 辆自放电车。报告可按车号、场景和告警结果筛选，查看逐日评分和特征贡献。仅用于仿真验证。

```powershell
python validate.py --offline
python validate.py
python -m unittest discover -s tests -p test_validation.py -v
```

离线命令只依赖 NumPy。第二条命令连接原有 MySQL 3306，读取旧版窗口并追加独立实验记录。完整运行说明见 [VALIDATION.md](VALIDATION.md)。

## 旧版七阶段仿真 · 50 辆车

原始 3,027,250 帧，脏帧占 2.994%。清洗后保留 3,021,184 帧，生成 350 个行车、200 个快充、150 个慢充、350 个充电末端和 350 个长时静置片段。每个片段对应一条特征和一条评分记录。

| 指标 | 结果 | 仿真目标 |
|---|---:|---:|
| 故障检出率 | 13 / 13 | ≥ 95% |
| 健康车及漂移车误报率 | 0 / 37 | ≤ 2% |
| 首报电芯定位准确率 | 13 / 13 | ≥ 98% |
| 相对模拟恶化时点的平均提前量 | 92.30 小时 | 观察项 |

[第一版回测](reports/initial_evaluation.json) 仅检出 12 辆。整包 SOC 高于漏电电芯 SOC，二者可能处于开路电压曲线的不同区间。改为温度修正后按单体电压反查局部斜率，重新计算全车队特征后检出 13 辆。修正使用了这批车的回测反馈，最终成绩是同批样本的开发验证结果。样本小、工况规律且故障模式由程序设定，不能外推至真实车辆或据此作安全决策。

## 使用现有 MySQL

项目直接连接本机 MySQL 8.0+，默认地址为 127.0.0.1，端口为 3306。数据库名为 battery_cloud_warning。无需启动其他实例或修改 MySQL 全局配置。使用 PyMySQL 批量写入，兼容关闭 LOCAL INFILE 的环境。

在已具备项目依赖的 Python 环境中运行下列命令。完整算法依赖见 requirements.txt，查询已入库的结果只需 PyMySQL、pandas 和 PyYAML。默认账号见 config/db_config.yaml，可用 BATTERY_USER 覆盖。密码在终端隐藏输入，非交互任务从进程环境变量 BATTERY_PASSWORD 读取。不要将密码写入仓库。

```powershell
python main_pipeline.py
python -m unittest discover -s tests
python warning_query.py --vin SVOLT_L600_044 --minimum 1
Start-Process .\reports\final_warning_report.html
```

首次初始化需要在本机创建专用库和表的权限，建议仅为项目库授权。已完成的阶段自动跳过。只读查询无需建表权限。全量数据占用数 GB，实际生成速度受磁盘与数据库配置影响。

## 工程入口

- main_pipeline.py 自动建表并按序执行。--until 3 运行到工况切片，默认复用已完成阶段。--from-stage 4 重算特征并刷新模型、评估和报告，--from-stage 7 仅重建报告。修改仿真参数需要使用新的空库。验收不达标时仍生成诊断报告，进程退出码非零。
- src/stage1 至 stage4 负责二阶 RC 仿真、故障注入、清洗、工况切片和特征提取。各阶段之间通过 MySQL 传递数据。
- src/stage5 至 stage7 融合机理规则、COPOD、孤立森林与 LightGBM，按车辆分层回测并生成可搜索的离线报告。报告图片内嵌，下载 HTML 即可在浏览器中打开。
- warning_query.py 输出片段级 JSON。风险 0 表示未触发，1 至 3 表示关注、严重、高危。模型分数未经实车概率校准。

![自放电诊断](reports/charts/discharge.png)
