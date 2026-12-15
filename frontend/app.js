const {createApp,ref,computed,onMounted,onUnmounted,watch,shallowRef}=Vue;
const colors=['#008a79','#387acc','#e6a033','#da6246','#785ac0','#2aa6b8'];
const pct=n=>(100*n).toFixed(1)+'%',fmt=(n,d=1)=>n==null?'—':Number(n).toFixed(d),date=s=>s?s.slice(0,16).replace('T',' '):'—';
async function api(path,body){
 const resp=await fetch('/api/v1/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 if(!resp.ok){let e=await resp.json().catch(()=>({}));throw Error(typeof e.detail==='string'?e.detail:'请求失败 '+resp.status)}
 return resp.json()
}
const plot={props:{opt:Object,short:Boolean},template:'<div ref="node" class="plot" :class="{short}"></div>',setup(props){
 const node=ref(null);let chart,obs;
 function draw(){if(chart&&props.opt)chart.setOption({color:colors,animation:false,textStyle:{fontFamily:'Segoe UI,Microsoft YaHei'},...props.opt},true)}
 onMounted(()=>{chart=echarts.init(node.value);draw();obs=new ResizeObserver(()=>chart.resize());obs.observe(node.value)});
 watch(()=>props.opt,draw);onUnmounted(()=>{obs?.disconnect();chart?.dispose()});return{node}
}};
function axes(x,series,unit='',right='',legend=true){
 const axis=u=>({type:'value',scale:true,axisLabel:{color:'#75899a',formatter:'{value}'+u},splitLine:{lineStyle:{color:'#eaf0f4',type:'dashed'}}});
 return {grid:{left:8,right:16,top:legend?44:15,bottom:5,containLabel:true},tooltip:{trigger:'axis',confine:true,renderMode:'richText',valueFormatter:v=>fmt(v,3)},legend:{show:legend,type:'scroll',right:4,itemWidth:13,itemHeight:8,textStyle:{color:'#537081'}},xAxis:{type:'category',data:x,axisTick:{show:false},axisLabel:{hideOverlap:true,color:'#75899a'},axisLine:{lineStyle:{color:'#dce5eb'}}},yAxis:right?[axis(unit),axis(right)]:axis(unit),series:series.map(([name,data,type='line',yAxisIndex=0])=>({name,data,type,yAxisIndex,barMaxWidth:30,showSymbol:false,emphasis:{focus:'series'},itemStyle:{borderRadius:[4,4,0,0]}}))}
}
const tabs=['车队总览','单车诊断','案例中心','算法实验','生命周期','论文复现'];
const icons=['M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z','M2 12h5l3-8 4 16 3-8h5','M3 6h7l2 2h9v12H3z M7 12h10M7 16h6','M8 3h8M10 3v6l-6 10q-1 2 2 2h12q3 0 2-2L14 9V3M8 14h8','M4 6a10 10 0 1 1-1 10 M4 2v5h5M12 7v5l4 2','M4 3h12l4 4v14H4z M8 11h8M8 15h8M8 7h3'];
const sub=['原始 50 辆车 · 2026 年 1 月 1 日至 7 日 · 按车辆最高风险汇总','按工况回放清洗后的电压、温度和运行信号','查看证据并记录复核意见，保留每次状态变更','对同一批历史特征重新评分，比较版本与阈值','实测电芯与模拟车队分别分析，寿命单位不可混用','DLinear、PatchTST 方法迁移与 LSTM 对照实验'];
const levels=['正常','关注','严重','高危'],groups={validation:'调参验证',test:'常规测试',challenge:'挑战测试',legacy:'历史回放',verification:'独立验证',blind:'高干扰留出测试'};
const states={OPEN:'待复核',WATCH:'观察中',CONFIRMED:'已确认',FALSE_ALARM:'误报',MISSED:'漏检',CLOSED:'已关闭',SUPERSEDED:'重算失效'};
const scenes={DRIVING:'行车',FAST_CHARGE:'快充',SLOW_CHARGE:'慢充',STATIC_REST:'静置',CHARGE_END:'充电末端'};
const metricNames={recall:'召回率',precision:'精确率',fpr:'误报率',localization:'定位准确率'};
createApp({components:{plot},setup(){
const online=ref(null);async function events(v){await task(async()=>online.value=await api("telemetry/"+v))}
const tab=ref(0),busy=ref(false),error=ref(''),fleet=ref([]),days=ref([]),streams=ref([]),search=ref(''),risk=ref('');
const vin=ref(''),car=ref(null),segment=ref(null),frames=shallowRef([]);
const cases=ref([]),filter=ref(''),find=ref(''),chosen=ref(null),reviewer=ref(''),note=ref(''),verdict=ref('');
const models=ref([]),version=ref('3.2'),threshold=ref(''),cohort=ref('challenge'),metrics=ref(null),history=ref([]);
const life=shallowRef(null),lifeVin=ref(''),cell=ref('B0005'),daily=ref([]);
async function task(fn){busy.value=true;error.value='';try{await fn()}catch(e){error.value=e.message}finally{busy.value=false}}
async function loadCases(){cases.value=await api('cases')}
async function refresh(){await task(async()=>{
 const [o,m,l,h]=await Promise.all(['overview','models/version','life','backtests'].map(x=>api(x)));
 fleet.value=o.fleet;days.value=o.days;streams.value=o.stream;models.value=m;if(!m.some(x=>x.version_id===version.value))version.value='1.3.1';life.value=l;history.value=h;
 if(!vin.value)vin.value=o.fleet[0].vin;if(!lifeVin.value)lifeVin.value=l.fleet[0].vin;
 await loadCases();await go(tab.value)
})}
async function go(k){tab.value=k;window.scrollTo(0,0);if(k===1)await diagnose(vin.value);if(k===2&&cases.value.length)await pick(chosen.value?.id||cases.value[0].id);if(k===4)await loadDaily()}
async function diagnose(id){vin.value=id;tab.value=1;car.value=null;frames.value=[];window.scrollTo(0,0);await task(async()=>{
 const c=await api('vehicles/'+id+'/health');if(id!==vin.value)return;car.value=c;
 const seg=c.segments.find(s=>s.end_time===c.warnings[0]?.warn_time)||c.segments.at(-1);
 segment.value=seg.segment_id;await loadSegment()
})}
async function loadSegment(){const key=segment.value;frames.value=[];await task(async()=>{const f=await api('segments/'+key);if(key===segment.value)frames.value=f})}
const filteredFleet=computed(()=>fleet.value.filter(r=>(risk.value===''||String(r.risk)===risk.value)&&r.vin.includes(search.value.toUpperCase())));
const counts=computed(()=>levels.map((_,i)=>fleet.value.filter(r=>r.risk===i).length));
const kpis=computed(()=>[['接入车辆',fleet.value.length,'辆','24 串 · 8 个温度探针'],['未触发告警',counts.value[0],'辆','车队占比 '+pct(counts.value[0]/fleet.value.length)],['预警车辆',fleet.value.length-counts.value[0],'辆','其中高危 '+counts.value[3]+' 辆'],['告警片段',fleet.value.reduce((s,r)=>s+Number(r.alarms),0),'次','含同车重复触发']]);
const trend=computed(()=>{const labels=Array.from({length:7},(_,i)=>'01-0'+(i+1));const a=axes(labels,['alerts','vehicles'].map((key,i)=>[i?'预警车辆':'告警次数',labels.map(d=>days.value.find(v=>v.day.endsWith(d))?.[key]||0),i?'line':'bar']));a.series[1].showSymbol=true;a.series[1].symbolSize=7;return a});
const donut=computed(()=>({color:['#0c9985','#4b8bd4','#edab4c','#dc6451'],tooltip:{trigger:'item'},legend:{orient:'vertical',right:'3%',top:'center',itemGap:18,itemWidth:10,itemHeight:10,formatter:k=>k+'   '+counts.value[levels.indexOf(k)]+' 辆'},title:{text:String(fleet.value.length),subtext:'总车辆',left:'31%',top:'37%',textAlign:'center',textStyle:{fontSize:26,color:'#142e43'}},series:[{type:'pie',center:['32%','50%'],radius:['56%','77%'],label:{show:false},itemStyle:{borderColor:'#fff',borderWidth:3,borderRadius:4},data:levels.map((name,i)=>({name,value:counts.value[i]}))}]}));
const signal=(k,n)=>axes(frames.value.map(r=>r.t.slice(11)),Array.from({length:n},(_,i)=>[(k==='v'?'U':'T')+(i+1),frames.value.map(r=>r[k][i])]));
const cellPlot=computed(()=>signal('v',24)),temps=computed(()=>signal('temp',8));
const current=computed(()=>axes(frames.value.map(r=>r.t.slice(11)),[['SOC',frames.value.map(r=>r.soc)],['电流',frames.value.map(r=>r.amps),'line',1]],'%',' A'));
function cellColor(v){const u=frames.value.at(-1).v;return{background:'hsl('+(10+154*(v-Math.min(...u))/Math.max(.0001,Math.max(...u)-Math.min(...u)))+' 60% 90%)'}}
const openCount=computed(()=>cases.value.filter(c=>c.state==='OPEN').length);
const filteredCases=computed(()=>cases.value.filter(c=>(!filter.value||filter.value===c.state)&&(c.vin+c.scenario+c.outcome).includes(find.value.toUpperCase())));
let request=0;
async function pick(id){const ticket=++request;await task(async()=>{const row=await api('cases/'+id);if(ticket===request){chosen.value=row;note.value=verdict.value=''}})}
const choices=computed(()=>({OPEN:['WATCH','CONFIRMED','FALSE_ALARM','MISSED'],WATCH:['CONFIRMED','FALSE_ALARM','MISSED','OPEN'],CLOSED:['OPEN'],SUPERSEDED:[]}[chosen.value?.state]||['CLOSED','OPEN']));
async function review(){const r=chosen.value;await task(async()=>{const updated=await api('cases/'+r.id+'/review',{revision:r.revision,reviewer:reviewer.value,verdict:verdict.value,note:note.value});if(chosen.value.id===r.id){chosen.value=updated;note.value=verdict.value=''}await loadCases()})}
const trajectory=computed(()=>{const a=chosen.value.evidence.trajectory;return axes(a.map((_,i)=>'D'+(i+1)),[['最高分',a]],'','',false)});
const model=computed(()=>models.value.find(m=>m.version_id===version.value));
const availableGroups=computed(()=>Object.fromEntries(Object.entries(groups).filter(([k])=>model.value?.metrics[k])));
watch(version,()=>{if(!availableGroups.value[cohort.value])cohort.value='challenge'});
watch([version,cohort,threshold],()=>metrics.value=null);
async function run(){const payload={version:version.value,cohort:cohort.value,cutoff:threshold.value===''?null:Number(threshold.value)};await task(async()=>{const result=await api('backtest',payload);if(payload.version===version.value&&payload.cohort===cohort.value)metrics.value=result;history.value=await api('backtests')})}
const benchmark=computed(()=>{const a=models.value.filter(m=>m.source_run&&m.metrics[cohort.value]);return axes(a.map(m=>m.version_id),Object.keys(metricNames).map(k=>[metricNames[k],a.map(m=>100*m.metrics[cohort.value][k]),'bar']),'%')});
const cells=computed(()=>[...new Set(life.value.cycles.map(c=>c.cell))]);
const cycles=k=>life.value.cycles.filter(v=>v.cell===k);
const lastCycle=computed(()=>cycles(cell.value).at(-1));
const nasa=computed(()=>axes(Array.from({length:Math.max(...life.value.cycles.map(v=>v.cycle_no))},(_,i)=>i+1),cells.value.map(k=>[k,cycles(k).map(v=>v.soh*100)]),'%'));
const nasaRul=computed(()=>axes(cycles(cell.value).map(r=>r.cycle_no),[['趋势外推 / 次',cycles(cell.value).map(r=>r.rul_cycles)],['SOH 对齐 / 次',cycles(cell.value).map(r=>r.aligned)]]));
async function loadDaily(){const id=lifeVin.value;await task(async()=>{const r=await api('life/'+id);if(lifeVin.value===id)daily.value=r})}
const lifeRow=computed(()=>life.value.fleet.find(r=>r.vin===lifeVin.value));
const dailyPlot=computed(()=>axes(daily.value.map(r=>'D'+r.day_no),[['健康度',daily.value.map(r=>100*r.soh)],['剩余天数',daily.value.map(r=>r.rul_days),'line',1]],'%',' 天'));
const scatter=computed(()=>({grid:{containLabel:true,left:10,right:30,top:18,bottom:12},tooltip:{formatter:p=>p.data[2]+' · 快充 '+fmt(p.data[0])+'% · SOH '+fmt(p.data[1])+'%',renderMode:'richText'},xAxis:{axisLabel:{formatter:'{value}%'}},yAxis:{scale:true,axisLabel:{formatter:'{value}%'}},series:[{type:'scatter',data:life.value.fleet.map(r=>[100*r.fast,100*r.soh,r.vin])}]}));
const research=computed(()=>models.value.find(m=>m.version_id==='3.1-research')?.metrics);
const paper=computed(()=>{const r=research.value.overall;return axes(Object.keys(r),['mae','rmse','h10_mae'].map(k=>[k.toUpperCase(),Object.values(r).map(a=>a[k]),'bar']),' Ah')});
onMounted(refresh);
return {online,events,tab,tabs,icons,sub,pct,fmt,date,error,busy,refresh,go,fleet,streams,search,risk,filteredFleet,kpis,trend,donut,levels,diagnose,vin,segment,car,frames,scenes,loadSegment,cellPlot,temps,current,cellColor,states,filteredCases,filter,find,openCount,chosen,pick,note,reviewer,verdict,choices,review,trajectory,models,version,model,threshold,groups,availableGroups,cohort,metrics,metricNames,history,run,benchmark,life,lifeVin,cell,cells,lastCycle,nasa,nasaRul,lifeRow,loadDaily,dailyPlot,scatter,research,paper}
}}).mount('#app');
