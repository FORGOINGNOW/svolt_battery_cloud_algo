# CELLTRACE 3.2 · 本机运行与算法验收

[车队总览](http://127.0.0.1:8310/) · [本机 Swagger](http://127.0.0.1:8310/docs) · [实验指标](reports/phm/research.json) · [数据库表](sql/phm.sql)

## 当前机器

本地 MySQL80 使用 127.0.0.1 的 3306 端口，项目库为 battery_cloud_warning。已初始化并导入数据。服务只监听本机 8310 端口。关闭后在项目目录运行以下命令，按提示输入 MySQL 密码。

```powershell
python server.py
```

浏览器打开首页，按 Ctrl+C 可停止前台服务。后台运行时按端口核对进程身份后停止本项目 Python 进程即可。无需停止 MySQL80。默认账号取自 config/db_config.yaml。可设置 BATTERY_USER 和 BATTERY_PASSWORD 进程环境变量。密码不要写入配置或提交至仓库。

已有 V3.1 环境执行一次 `python challenge.py` 并重启服务即可启用 [V3.2 回放](CHALLENGE.md)。

## 新环境复现

需要 Python 3.12、MySQL 8.0、现代浏览器。完整依赖见 requirements.txt 和 requirements-phm.txt。建议使用已有的兼容环境。数据库初次建立时按以下顺序运行。已有原七张表且完成 V1.3.1 验证的环境可以跳过前两条。

```powershell
python main_pipeline.py
python validate.py
python prepare_data.py
python research.py
python frontend/assets.py
python setup_phm.py
python challenge.py
python server.py
```

- prepare_data.py 需要可用的 NumPy 和 scipy.io。在本机用已安装的独立 Python 读取 MATLAB 文件，研究、服务与测试用原有 Anaconda Python。两者通过 data/cycles.csv 交换数据。若默认 Python 的 SciPy 依赖不兼容，可在另一个已有兼容环境执行此步骤。
- frontend/assets.py 首次联网获取固定版 Vue 3.5.22、ECharts 5.6.0、Swagger UI 5.29.5，按 npm SHA-512 校验并保留许可证。其后页面及 API 文档均从本地加载。原始数据、第三方浏览器包、PyTorch 权重不提交仓库。
- setup_phm.py 在原库中建表并导入。原十张表只读。模拟日表与 NASA 表按主键补齐，已存在的冻结版本不自动替换，复核记录不清空。研究指标由最新运行的 research.py 结果更新。若需要切换上线模型，应注册新的版本号。
- 服务面向个人本机研究。仅允许本机 Host，浏览器写入要求同源 JSON。复核人是自填字段，无多人账号鉴权。不要向公网暴露服务。发布前需要访问控制、最小权限账号、审计及独立实车验证。

## V2.0 生命周期

![生命周期与剩余次数](reports/phm/lifecycle.png)

**真实实验数据**来自 B. Saha 与 K. Goebel（2007）的 [NASA PCoE Battery Data Set](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)。本次官方对象下载返回 403，改用[固定版本的 MAT 镜像](https://github.com/Wondermindimran/Battery_Energy_Storage_System_Performance_Analysis/tree/76cf79b600eddb31bc0e42bb77ee42edb7d21f4b/data/raw)，逐文件检查对应 Git blob ID，不能据此证明与官方文件逐字节相同。脚本仅提取放电记录，保留容量回升。数据来自实验室单体，不能用于证明 L600 模组内短路检出率。

| 电芯 | 放电次数 | 首次达到 80% 的次数 | 趋势法 MAE / 次 | SOH 对齐 MAE / 次 |
|---|---:|---:|---:|---:|
| B0005 | 168 | 76 | 146.93 | 3.59 |
| B0006 | 168 | 65 | 10.69 | 16.03 |
| B0007 | 168 | 88 | 74.19 | 3.81 |
| B0018 | 132 | 62 | 12.53 | 9.28 |

项目统一采用 2 Ah 参考容量，SOH 为最近至多 5 次放电的平均容量除以 2 Ah。满 5 次后首次达到或低于 80% 定义为本实验终点。这个阈值是项目分析口径。EFC 为累计放电 Ah 除以 2 Ah。趋势法使用最近 30 个平滑点拟合直线，非下降趋势时留空，首次到达终点后估计固定为零。容量回升会导致极端外推误差。SOH 对齐法在另三颗参考电芯的历史单调包络上查找首次达到当前 SOH 的位置，对距离各自终点的剩余次数取中位数。两法比较只使用终点前趋势法有输出的相同起点。对齐法是在观察首轮误差后新增的探索性比较，B0006 的误差更大。

**独立五年仿真**以原 50 个 VIN 为索引，每车 1,825 天，共 91,250 条日记录。重新初始化为 133 Ah，采用累计 EFC、快充日标记、温度与高 SOC 时长驱动经验衰减，过去 90 天斜率估算剩余天数。吞吐量按双向等效计算。快充占比为快充日数比例。该仿真与原 7 天仿真时间轴分开。快充与 SOH 的关联受生成公式影响，不代表观测到的因果结论。

## V2.1 案例闭环

初始 84 条来自 V1.3.1 的常规测试、挑战测试及历史回放，排除未报警的对照车。按案例查看首报或峰值、电芯定位、逐日轨迹、线性 SHAP 及同场景案例。新增在线告警会自动进入队列。

- OPEN 可进入 WATCH、CONFIRMED、FALSE_ALARM 或 MISSED。WATCH 可转入结论或重新打开。完成结论后可以 CLOSED，已关闭案例可重新打开。
- 复核请求包含 revision、verdict、reviewer、note。MySQL 行锁和版本号防止覆盖他人结论，冲突返回 409。每次复核追加历史。
- 在算法实验页选择对应车组和模型回测。系统用原始日特征重新评分，单列最新已复核结论与本次是否报警的一致性。保留仿真真值，禁止用人工意见改写独立测试标签。在线事件没有同一套日特征，不纳入该回测。
- 重算失效的在线案例标为 SUPERSEDED，若同一时点重新触发则重开并增加版本。历史意见保留。

## V2.2 接口与增量处理

全部接口前缀为 /api/v1。字段及响应见本机 /docs 和 /openapi.json。请求体为 JSON。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | /overview、/warnings | 车队汇总、原始告警，可按 vin 和 minimum 查询 |
| GET | /vehicles/{vin}/health、/segments/{key} | 单车及工况抽样数据 |
| GET | /cases、/cases/{key} | 复核队列、证据及历史 |
| POST | /cases/{key}/review | 按版本提交复核 |
| GET | /life、/life/{vin} | NASA 与五年模拟数据 |
| GET | /models/version、/backtests | 模型注册表、最近 20 次回放 |
| POST | /backtest | 版本、车组及可选阈值 |
| POST | /detect/isc、/detect/self-discharge | 单窗口评分，不写库 |
| POST | /telemetry | 逐车增量接入，写入本地 MySQL |
| GET | /telemetry/{vin} | 最新水位、场景和最近 100 条变化 |

下面的请求只测试静置检测，无数据库写入。

```python
import httpx
frames = [
    dict(ts=1700000000+10*k, current=0, soc=96,
         volts=[3.45]*23+[3.45-.004*k/360], temps=[25]*8)
    for k in range(721)
]
response = httpx.post("http://127.0.0.1:8310/api/v1/detect/self-discharge",
                      json={"vin":"DEMO-001","frames":frames})
response.raise_for_status()
print(response.json())
```

ts 为 10 秒对齐的 Unix 秒，电流放电为正，温度单位 °C，电压单位 V，SOC 范围 0 至 100。balance 是正在均衡的电芯编号列表，从 1 开始。可选 total 与单体电压之和偏差需小于 0.5 V。每批最多 2,500 帧。输入超界返回 422。

增量模式按 VIN 加锁，规范化帧摘要用于幂等去重，同时间不同内容返回 409。跨批次保存上下文，每 720 帧保存检查点。迟到不超过 24 小时的帧从前一个检查点回放，超过限制返回 409。缺帧或切换场景会断开当前窗口。单车事务失败回滚。

行车需连续 90 帧大于 2 A，比较 EKF 累积残差与内阻偏离。静置需绝对电流小于 0.5 A，至少 721 帧，每 3 分钟更新一次，最多使用 6 小时，合并区间均衡标记。两条规则使用不同证据，等级按归一化证据 1、1.5 和 2.5 划分，连续两次无异常后恢复。在线规则与 V1.3.1 的日窗口融合模型独立，历史召回率不适用于在线接口。

## V3.0 前端与测试

首页数据来自原 MySQL 记录，单车页展示 24 节单体、8 个温度探针、SOC、电流及报警时间线。实验页支持按版本和阈值回测。修改即时阈值仅生成一条实验记录。案例中心复核会持久化。刷新按钮重新读取最新数据。

```powershell
python -m unittest discover -s tests -p test_validation.py
$env:PHM_DB_TEST='1'
python -m unittest discover -s tests -p test_phm.py
python -m unittest discover -s tests -p test_research.py
python tests/ui_smoke.py
```

数据库测试需要初始化的库和至少一条未复核的挑战漏检案例，测试写入全部回滚。浏览器测试需本机 Edge 和运行中的服务，会执行一次常规回测并生成两张页面截图，不提交人工复核。

## V3.1 论文方法复现与深度学习

参考 [Zeng 等的 DLinear](https://arxiv.org/abs/2205.13504)、[作者实现](https://github.com/cure-lab/LTSF-Linear/blob/main/models/DLinear.py) 与 [Nie 等的 PatchTST](https://arxiv.org/abs/2211.14730)。实验复现核心模型结构并迁移到放电容量预测，没有复刻原文全部数据集、训练配置或论文分数。

四折留一，每折用三颗电芯训练，一颗电芯测试。只用训练窗口的输入计算归一化参数。单颗电芯内部以步长 1 滚动，输入 32 次放电容量，同时预测未来 10 次。总计 472 个测试窗口，窗口重叠，不是 472 个独立样本。模型固定随机种子 310，CPU 单线程，Adam 学习率 0.01，全批次训练 100 轮，损失为 MSE。

| 模型 | MAE / Ah | RMSE / Ah | 第 10 步 MAE / Ah |
|---|---:|---:|---:|
| 上次容量保持不变 | 0.03033 | 0.03902 | 0.04439 |
| DLinear | 0.02040 | 0.03006 | 0.02490 |
| LSTM | 0.02260 | 0.03229 | 0.02903 |
| PatchTST | 0.01916 | 0.02890 | 0.02383 |

DLinear 用 25 点复制边界移动平均分解趋势与残差，双线性头相加。LSTM 使用 24 个隐状态。PatchTST 为单变量监督版本，窗口内可逆标准化，片长 8、步长 4，七个 token 进入单层四头编码器，嵌入宽度 16。每折权重、训练电芯列表和尺度保存在 data 下。以总体 MAE 比较时 PatchTST 最低，但并非每颗电芯都最优。样本量只有四颗，且已用于探索，仍需独立电芯与跨温度实验。
