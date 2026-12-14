CREATE TABLE IF NOT EXISTS algo_validation_runs (
 run_id CHAR(32) PRIMARY KEY,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 seed INT UNSIGNED NOT NULL,
 protocol VARCHAR(32) NOT NULL,
 config_json JSON NOT NULL,
 metrics_json JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS algo_validation_cases (
 run_id CHAR(32) NOT NULL,
 cohort VARCHAR(16) NOT NULL,
 vin VARCHAR(32) NOT NULL,
 scenario VARCHAR(32) NOT NULL,
 outcome VARCHAR(32) NOT NULL,
 evidence_json JSON NOT NULL,
 PRIMARY KEY(run_id,cohort,vin),
 FOREIGN KEY(run_id) REFERENCES algo_validation_runs(run_id),
 INDEX idx_validation_outcome(run_id,cohort,outcome)
);
CREATE TABLE IF NOT EXISTS algo_validation_windows (
 run_id CHAR(32) NOT NULL,
 cohort VARCHAR(16) NOT NULL,
 vin VARCHAR(32) NOT NULL,
 day_no TINYINT UNSIGNED NOT NULL,
 scenario VARCHAR(32) NOT NULL,
 truth_cell TINYINT UNSIGNED,
 onset_day TINYINT UNSIGNED,
 features_json JSON NOT NULL,
 PRIMARY KEY(run_id,cohort,vin,day_no),
 FOREIGN KEY(run_id) REFERENCES algo_validation_runs(run_id)
);
