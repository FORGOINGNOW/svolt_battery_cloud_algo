# 动力电池云端预警 · Battery Cloud Warning

通过 50 辆合成车的七天时序数据，演示内短路、自放电和传感器漂移的区分、异常电芯定位、分车回测与告警归因。项目参考 L600 短刀 LFP 规格，所有车辆和故障均为模拟，与厂商无隶属关系。

[离线 HTML 报告](reports/final_warning_report.html) · [算法与接口](ALGORITHM.md) · [建表脚本](sql/init_schema.sql) · [测试](tests/test_pipeline.py)

![仿真车队回测](reports/charts/fleet.png)

## 本次运行

原始 3,027,250 帧，脏帧占 2.994%。清洗后保留 3,021,184 帧，生成 350 个行车、200 个快充、150 个慢充、350 个充电末端和 350 个长时静置片段。每个片段对应一条特征和一条评分记录。

| 指标 | 结果 | 仿真目标 |
|---|---:|---:|
| 故障检出率 | 13 / 13 | ≥ 95% |
| 健康车及漂移车误报率 | 0 / 37 | ≤ 2% |
| 首报电芯定位准确率 | 13 / 13 | ≥ 98% |
| 相对模拟恶化时点的平均提前量 | 92.30 小时 | 观察项 |

[第一版回测](reports/initial_evaluation.json) 仅检出 12 辆。整包 SOC 高于漏电电芯 SOC，二者可能处于开路电压曲线的不同区间。改为温度修正后按单体电压反查局部斜率，重新计算全车队特征后检出 13 辆。修正使用了这批车的回测反馈，最终成绩是同批样本的开发验证结果。样本小、工况规律且故障模式由程序设定，不能外推至真实车辆或据此作安全决策。

首次串行仿真和入库含校验用时 217.93 秒。改为双进程和较大的 InnoDB 日志后，独立临时库全量复测用时 138.50 秒，仍超过 120 秒目标。采用 LOAD DATA LOCAL INFILE 批量写入。复测与部分特征计算同时运行，硬件和磁盘负载会影响结果。

## Windows 本地运行

建议 Python 3.12、PowerShell 7、MySQL 8.0，安装微软雅黑或思源黑体，预留至少 10 GB。当前机器已完成初始化。下载仓库后，先在项目根目录建立环境。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

如需独立 MySQL 实例，将下面的 Bin 参数替换为本机 MySQL 的 bin 目录。已有独立实例正在运行时跳过启动命令。

```powershell
.\local_mysql.ps1 -Bin "C:\Program Files\MySQL\MySQL Server 8.0\bin"
.venv\Scripts\python main_pipeline.py
.venv\Scripts\python -m unittest discover -s tests
.venv\Scripts\python warning_query.py --vin SVOLT_L600_044 --minimum 1
Start-Process .\reports\final_warning_report.html
```

独立实例仅监听 127.0.0.1 的 13306 端口。数据在项目 .local/mysql 下，使用用户目录中的 NTFS 目录联接兼容中文路径。配置和随机口令保留在当前用户 LocalAppData 下的 BatteryCloudAlgo 目录，请勿提交或分享。实例不注册为系统服务。拔出移动盘或移动项目前请先在项目目录关闭独立实例。

```powershell
.venv\Scripts\python -c "from src.db import connect; c=connect(); c.cursor().execute('SHUTDOWN')"
```

如果使用自行管理的本机 MySQL，请调整 config/db_config.yaml 的端口和用户，并通过 BATTERY_PASSWORD 环境变量提供密码。需允许本地文件批量加载，使用专用的 battery_cloud_warning 库，避免与其他项目共用同名表。requirements-extra.txt 列出扩展分析依赖，基础流程无需安装。

## 工程入口

- main_pipeline.py 自动建表并按序执行。--until 3 运行到工况切片，默认复用已完成阶段。--from-stage 4 重算特征并刷新模型、评估和报告，--from-stage 7 仅重建报告。修改仿真参数需要使用新的空库。验收不达标时仍生成诊断报告，进程退出码非零。
- src/stage1 至 stage4 负责二阶 RC 仿真、故障注入、清洗、工况切片和特征提取。各阶段之间通过 MySQL 传递数据。
- src/stage5 至 stage7 融合机理规则、COPOD、孤立森林与 LightGBM，按车辆分层回测并生成可搜索的离线报告。报告图片内嵌，下载 HTML 即可在浏览器中打开。
- warning_query.py 输出片段级 JSON。风险 0 表示未触发，1 至 3 表示关注、严重、高危。模型分数未经实车概率校准。

![自放电诊断](reports/charts/discharge.png)
