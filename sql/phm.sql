CREATE TABLE IF NOT EXISTS phm_nasa_cycle(
 cell char(5),cycle_no int,capacity double,soh double,efc double,peak_temp double,
 ambient double,seconds double,rul_cycles int,primary key(cell,cycle_no));
CREATE TABLE IF NOT EXISTS phm_daily(
 vin varchar(32),day_no int,capacity double,soh double,efc double,throughput_ah double,
 fast_charge tinyint,hot_hours double,high_soc_hours double,temp double,rul_days int,
 primary key(vin,day_no));
CREATE TABLE IF NOT EXISTS phm_models(
 version_id varchar(48) primary key,source_run char(32),params json,metrics json,created timestamp default current_timestamp);
CREATE TABLE IF NOT EXISTS phm_cases(
 id bigint auto_increment primary key,source_key varchar(120) unique,vin varchar(40),scenario varchar(32),
 outcome varchar(32),state varchar(16) default 'OPEN',revision int default 0,
 evidence json,updated timestamp default current_timestamp on update current_timestamp,index(state,vin));
CREATE TABLE IF NOT EXISTS phm_reviews(
 id bigint auto_increment primary key,case_id bigint,revision int,reviewer varchar(48),
 verdict varchar(24),note varchar(1000),created timestamp default current_timestamp,
 unique(case_id,revision),foreign key(case_id) references phm_cases(id));
CREATE TABLE IF NOT EXISTS phm_stream(
 vin varchar(40) primary key,last_ts bigint,context_json json,updated timestamp default current_timestamp on update current_timestamp);
CREATE TABLE IF NOT EXISTS phm_frames(
 vin varchar(40),ts bigint,frame_json json,primary key(vin,ts));
CREATE TABLE IF NOT EXISTS phm_events(
 vin varchar(40),ts bigint,level_no int,cell_no int,scene varchar(24),detail json,
 primary key(vin,ts));
CREATE TABLE IF NOT EXISTS phm_backtests(
 id bigint auto_increment primary key,version_id varchar(48),cohort varchar(16),cutoff double,
 metrics json,created timestamp default current_timestamp);
CREATE TABLE IF NOT EXISTS phm_checkpoints(
 vin varchar(40),ts bigint,context_json json,primary key(vin,ts));
