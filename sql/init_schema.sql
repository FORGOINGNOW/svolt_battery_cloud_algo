CREATE DATABASE IF NOT EXISTS battery_cloud_warning CHARACTER SET utf8mb4;
USE battery_cloud_warning;
CREATE TABLE IF NOT EXISTS dim_vehicle_battery(
 vin varchar(32) primary key, cell_type varchar(32), rated_capacity_ah float, series_count int,
 fault_type varchar(32), fault_cell_id int, fault_inject_time datetime, severe_time datetime, soh float, ambient float);
CREATE TABLE IF NOT EXISTS ods_battery_telemetry_raw(
 id bigint auto_increment primary key, vin varchar(32), collect_time datetime, vehicle_status tinyint,
 charge_status tinyint,total_voltage float,total_current float,soc float,insulation_res int,
 cell_voltages json,probe_temps json,is_dirty tinyint,index(vin,collect_time));
CREATE TABLE IF NOT EXISTS dwd_battery_telemetry_clean(
 id bigint auto_increment primary key, vin varchar(32), collect_time datetime, vehicle_status tinyint,
 charge_status tinyint,total_voltage float,total_current float,soc float,insulation_res int,
 cell_voltages json,probe_temps json,is_dirty tinyint,max_cell_v float,min_cell_v float,max_cell_id int,min_cell_id int,
 delta_v float,max_temp float,min_temp float,delta_t float,clean_flag int,unique(vin,collect_time));
CREATE TABLE IF NOT EXISTS dws_scene_segments(
 segment_id bigint auto_increment primary key,vin varchar(32), scene_type varchar(24),start_time datetime,end_time datetime,
 duration_sec int,start_soc float,end_soc float,avg_current float,avg_temp float,index(vin,start_time));
CREATE TABLE IF NOT EXISTS ads_battery_features(
 feature_id bigint auto_increment primary key,vin varchar(32),calc_time datetime,scene_type varchar(24),
 r0_est_max double,r0_zscore double,dv_dt_slope double,voltage_corr_min double,shannon_entropy_v double,
 temp_rise_rate_max double,static_dv_dt double,delta_soc_leak double,post_rest_delta_v double,ocv_residual_max double,
 end_lag double,slope_z double,cell_id int,cell_detail json,index(vin,calc_time));
CREATE TABLE IF NOT EXISTS ads_warning_results(
 warn_id bigint auto_increment primary key,vin varchar(32),warn_time datetime,algo_type varchar(32),risk_level tinyint,
 suspect_cell_id int,anomaly_score double,trigger_reason text,p_rule double,p_unsupervised double,p_lgbm double,index(vin,warn_time));
CREATE TABLE IF NOT EXISTS sys_pipeline_metrics(
 run_id varchar(36),stage_name varchar(64),status varchar(16),precision_val double,recall_val double,f1_score double,
 lead_time_hours double,best_params_json json,updated_at datetime default current_timestamp,primary key(run_id,stage_name));
