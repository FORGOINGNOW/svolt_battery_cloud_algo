"""Read-only JSON interface for backend integration."""

import argparse
import json
from src.db import connect, read


def warnings_for(c, vin=None, minimum=1):
    sql = """SELECT vin,warn_time,algo_type,risk_level,suspect_cell_id,anomaly_score,
        trigger_reason,p_rule,p_unsupervised,p_lgbm FROM ads_warning_results
        WHERE risk_level >= %s"""
    args = [minimum]
    if vin:
        sql += " AND vin=%s"
        args.append(vin)
    rows = read(c, sql + " ORDER BY warn_time,vin", tuple(args))
    return json.loads(rows.to_json(orient="records", date_format="iso"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vin")
    parser.add_argument("--minimum", type=int, choices=range(4), default=1)
    args = parser.parse_args()
    with connect() as c:
        print(
            json.dumps(
                warnings_for(c, args.vin, args.minimum), ensure_ascii=False, indent=2
            )
        )
