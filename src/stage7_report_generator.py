from base64 import b64encode
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from jinja2 import Environment, FileSystemLoader
from .db import ROOT, read
from .stage2_data_cleaner import unpack

NAVY, TEAL, RED, GOLD = "#16334c", "#00867d", "#d44f38", "#df9729"
REPORT = ROOT / "reports"


def chart(axes, name):
    fig = axes[0].figure
    fig.tight_layout(pad=1.8)
    path = REPORT / "charts" / f"{name}.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return b64encode(path.read_bytes()).decode()


def segment(c, vin, scene):
    row = read(
        c,
        "SELECT * FROM dws_scene_segments WHERE vin=%s AND scene_type=%s ORDER BY end_time DESC LIMIT 1",
        (vin, scene),
    ).iloc[0]
    return read(
        c,
        "SELECT * FROM dwd_battery_telemetry_clean WHERE vin=%s AND collect_time BETWEEN %s AND %s ORDER BY collect_time",
        (vin, row.start_time.to_pydatetime(), row.end_time.to_pydatetime()),
    )


def run(c):
    (REPORT / "charts").mkdir(parents=True, exist_ok=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (
            f
            for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
            if f in fonts
        ),
        "DejaVu Sans",
    )
    plt.rcParams.update(
        {
            "font.family": font,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "axes.titlecolor": NAVY,
            "axes.edgecolor": "#c8d6da",
            "text.color": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
        }
    )
    stages = read(
        c,
        "SELECT * FROM sys_pipeline_metrics WHERE status='SUCCESS' ORDER BY stage_name",
    )
    stats = [json.loads(v) for v in stages.best_params_json]
    m = stats[5]
    fleet = read(
        c,
        """WITH ranked AS (
      SELECT *,row_number() OVER(PARTITION BY vin ORDER BY warn_time) rn
      FROM ads_warning_results WHERE risk_level>0)
      SELECT d.*,coalesce(w.peak,0) risk,r.suspect_cell_id,r.warn_time,r.trigger_reason
      FROM dim_vehicle_battery d LEFT JOIN ranked r ON d.vin=r.vin AND rn=1
      LEFT JOIN (SELECT vin,max(risk_level) peak FROM ads_warning_results GROUP BY vin) w
      ON d.vin=w.vin ORDER BY d.vin""",
    )
    images = []
    _, ax = plt.subplots(1, 3, figsize=(14, 4))
    counts = fleet.risk.value_counts().reindex(range(4), fill_value=0)
    ax[0].pie(
        counts,
        colors=[TEAL, GOLD, "#e88248", RED],
        wedgeprops=dict(width=0.28, edgecolor="white"),
        startangle=90,
    )
    ax[0].text(0, 0, str(len(fleet)) + " 辆", ha="center", va="center", size=17)
    ax[0].legend(
        [f"{k}  {v}" for k, v in zip(["正常", "关注", "严重", "高危"], counts)],
        loc="center left",
        bbox_to_anchor=(0.93, 0.5),
        frameon=False,
    )
    ax[0].set_title("车队最高风险等级")
    rates = fleet.assign(alarm=fleet.risk > 0).groupby("fault_type").alarm.mean()
    labels = ["ISC_MILD", "ISC_SEVERE", "SELF_DISCHARGE", "NORMAL", "SENSOR_DRIFT"]
    bars = ax[1].barh(
        ["轻微内短路", "严重内短路", "自放电", "健康车", "传感器漂移"],
        100 * rates[labels],
        color=[TEAL] * 3 + [RED] * 2,
    )
    ax[1].bar_label(bars, fmt="%.0f%%", padding=4)
    ax[1].set(xlim=(0, 125), title="故障检出率与对照组误报率", xlabel="%")
    for info, color, style, label in [
        (m["before"], NAVY, "-", "基线"),
        (m, RED, "--", "寻优后"),
    ]:
        p, r = info["pr"]
        ax[2].step(r, p, where="post", c=color, ls=style, label=label)
    ax[2].set(
        xlabel="召回率", ylabel="精确率", title="车辆级 PR 曲线", ylim=(-0.03, 1.05)
    )
    ax[2].legend(frameon=False)
    images.append(chart(ax, "fleet"))

    isc = fleet.query("fault_type=='ISC_SEVERE'").iloc[0]
    j = int(isc.fault_cell_id) - 1
    g = segment(c, isc.vin, "DRIVING")
    v, t = unpack(g.cell_voltages), unpack(g.probe_temps)
    history = read(
        c,
        "SELECT cell_detail FROM ads_battery_features WHERE vin=%s AND scene_type='DRIVING' ORDER BY calc_time",
        (isc.vin,),
    )
    r = np.array([json.loads(a)["r0"] for a in history.cell_detail])
    _, ax = plt.subplots(1, 3, figsize=(14, 4))
    mins = np.arange(len(v)) / 6
    for a, xx, arr in [(ax[0], mins, v), (ax[1], np.arange(1, len(r) + 1), r)]:
        a.plot(xx, np.median(arr, axis=1), color=TEAL, label="模组中位数")
        a.plot(xx, arr[:, j], color=RED, label=f"电芯 #{j+1}", lw=1)
        a.legend(frameon=False)
    ax[0].set(title="行车电压偏离", xlabel="分钟", ylabel="V")
    ax[1].set(title="FFRLS 内阻辨识", xlabel="行车片段序号", ylabel="mΩ")
    ax[2].plot(mins, t[:, j // 3], c=RED, label="局部探针")
    ax[2].plot(mins, np.median(t, axis=1), c=TEAL, label="探针中位数")
    ax[2].set(title="局部温度与相对温升", xlabel="分钟", ylabel="°C")
    right = ax[2].twinx()
    right.plot(mins, t[:, j // 3] - np.median(t, axis=1), color=GOLD, alpha=0.7)
    right.set_ylabel("相对温升 °C", color=GOLD)
    ax[2].legend(frameon=False)
    images.append(chart(ax, "isc"))

    sd = fleet.query("fault_type=='SELF_DISCHARGE'").iloc[0]
    j = int(sd.fault_cell_id) - 1
    g = segment(c, sd.vin, "STATIC_REST")
    hours = (g.collect_time - g.collect_time.iloc[0]).dt.total_seconds() / 3600
    v = unpack(g.cell_voltages[hours >= 0.5]) * 1000
    detail = read(
        c,
        "SELECT cell_detail FROM ads_battery_features WHERE vin=%s AND scene_type='STATIC_REST' ORDER BY calc_time DESC LIMIT 1",
        (sd.vin,),
    )
    slopes = json.loads(detail.cell_detail.iloc[0])["slopes"]
    _, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].plot(
        hours[hours >= 0.5].to_numpy()[::6], (v - v[0])[::6], color=TEAL, alpha=0.15
    )
    ax[0].plot(
        hours[hours >= 0.5].to_numpy()[::6],
        (v[:, j] - v[0, j])[::6],
        color=RED,
        label=f"电芯 #{j+1}",
    )
    ax[0].legend(frameon=False)
    ax[0].set(title="剔除极化后的相对电压", xlabel="静置小时", ylabel="mV")
    ax[1].bar(range(1, 25), slopes, color=[RED if k == j else TEAL for k in range(24)])
    ax[1].set(
        title="24 节电芯稳健回归斜率",
        xlabel="电芯编号",
        ylabel="mV/h",
        xticks=range(1, 25),
    )
    images.append(chart(ax, "discharge"))

    drift = fleet.query("fault_type=='SENSOR_DRIFT'").iloc[0]
    _, ax = plt.subplots(1, 2, figsize=(14, 4))
    for a, scene, title in zip(
        ax, ["DRIVING", "STATIC_REST"], ["行车阶段的采样波动", "静置阶段的压差恢复"]
    ):
        g = segment(c, drift.vin, scene)
        a.plot(
            np.arange(len(g)) / 360,
            g.delta_v,
            c=GOLD if scene == "DRIVING" else TEAL,
            lw=1,
        )
        a.set(title=title, xlabel="小时", ylabel="模组压差 mV", ylim=(0, 75))
    images.append(chart(ax, "drift"))
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=True)
    rows = fleet.fillna({"suspect_cell_id": 0, "trigger_reason": "未触发"}).to_dict(
        "records"
    )
    html = env.get_template("report.html").render(
        images=images, rows=rows, stats=stats, m=m, isc=isc, sd=sd, drift=drift
    )
    (REPORT / "final_warning_report.html").write_text(html, encoding="utf8")
    return dict(charts=len(images), vehicles=len(rows), passed=m["passed"])
