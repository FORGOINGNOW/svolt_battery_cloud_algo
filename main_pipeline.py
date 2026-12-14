import argparse
import importlib
import time
import uuid
from src.db import connect, read, record, ROOT

STAGES = [
    "stage1_data_simulator",
    "stage2_data_cleaner",
    "stage3_scene_splitter",
    "stage4_feature_engine",
    "stage5_algo_models",
    "stage6_eval_optimizer",
    "stage7_report_generator",
]


def execute(c, until, rerun):
    history = read(c, "SELECT * FROM sys_pipeline_metrics ORDER BY updated_at DESC")
    run_id = history.run_id.iloc[0] if len(history) else str(uuid.uuid4())
    if rerun:
        if rerun > until:
            raise ValueError("--from-stage must not exceed --until")
        if rerun == 4:
            c.cursor().execute("DELETE FROM ads_battery_features")
        for name in STAGES[rerun - 1 :]:
            c.cursor().execute(
                "UPDATE sys_pipeline_metrics SET status='STALE' WHERE run_id=%s AND stage_name=%s",
                (run_id, name),
            )
        c.commit()
    for number, stage in enumerate(STAGES[:until], 1):
        completed = stage in set(history.loc[history.status == "SUCCESS", "stage_name"])
        if number == 7 and not (ROOT / "reports/final_warning_report.html").exists():
            completed = False
        if completed and (not rerun or number < rerun):
            print("Checkpoint", stage)
            continue
        start = time.perf_counter()
        record(c, run_id, stage, {}, "RUNNING")
        try:
            info = importlib.import_module("src." + stage).run(c)
            info["seconds"] = round(time.perf_counter() - start, 2)
            record(c, run_id, stage, info)
            print("SUCCESS", stage, str(info)[:400], flush=True)
        except Exception as e:
            c.rollback()
            record(c, run_id, stage, {"error": str(e)[:500]}, "FAILED")
            raise
    print(
        run_id,
        read(
            c,
            "SELECT stage_name,status,recall_val,lead_time_hours FROM sys_pipeline_metrics ORDER BY stage_name",
        ).to_string(index=False),
    )
    if until >= 6:
        result = read(
            c,
            "SELECT JSON_UNQUOTE(JSON_EXTRACT(best_params_json,'$.passed')) ok FROM sys_pipeline_metrics WHERE stage_name='stage6_eval_optimizer'",
        )
        if result.ok.iloc[0] != "true":
            raise SystemExit("Quality targets missed. Inspect the evaluation results.")
        print("PASS | Recall >= 95% | FPR <= 2% | Localization >= 98%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int, default=7, choices=range(1, 8))
    parser.add_argument("--from-stage", type=int, choices=[4, 5, 6, 7])
    args = parser.parse_args()
    with connect(True) as c:
        lock = "battery_cloud_warning.pipeline"
        if read(c, "SELECT GET_LOCK(%s,0) acquired", (lock,)).acquired.iloc[0] != 1:
            raise RuntimeError("Pipeline already running")
        execute(c, args.until, args.from_stage)


if __name__ == "__main__":
    main()
