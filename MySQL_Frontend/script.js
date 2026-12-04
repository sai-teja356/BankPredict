// BankPredict frontend wired to the FastAPI + MySQL backend with stakeholder roles and full CRUD.
const API_BASE_URL = window.BANKPREDICT_API_URL || "http://127.0.0.1:8000";
const FEATURES = ["age","job","marital","education","default","balance","housing","loan","contact","day","month","campaign","pdays","previous","poutcome"];
const NUMERIC = new Set(["age","balance","day","campaign","pdays","previous"]);
const CALL_STATUSES = ["Pending","Contacted","Converted","Not Interested"];
const RESULT_PAGE_SIZE = 100;
const PRIORITY_PAGE_SIZE = 100;
const $ = id => document.getElementById(id);

let currentRole = "analyst";
let currentPage = "dashboard";
let uploadedCustomers = [], uploadedFileName = "";
let savedHistory = [], priorityRows = [], batchesList = [], dashboardChart = null;
let bulkResultRows = [], resultPage = 0, resultShowAll = false;
let priorityPage = 0, priorityShowAll = false;
let historyOffset = 0, historyTotal = 0;

function toast(message){$("toast").textContent=message;$("toast").classList.add("show");setTimeout(()=>$("toast").classList.remove("show"),3200);}
function esc(v){return String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
async function api(path, options={}){
  const response=await fetch(API_BASE_URL+path,{...options,headers:{...(options.headers||{}),...(options.body?{"Content-Type":"application/json"}:{})}});
  const type=response.headers.get("content-type")||"", body=type.includes("application/json")?await response.json():await response.text();
  if(!response.ok) throw new Error(body?.detail||`Request failed (${response.status})`);
  return body;
}

const pageInfo={
  dashboard:["Dashboard","Banking campaign overview"],
  predictions:["Predictions","Campaign Analyst: upload CSV to create a prediction batch"],
  history:["Prediction History","View and manage normalized prediction records in MySQL"],
  prioritization:["Contact Prioritization","Rank positive predictions and track follow-up call outcomes"]
};

const roleConfig={
  analyst:{avatar:"CA",title:"Campaign Analyst",subtitle:"Batch Upload, History & Database CRUD"},
  agent:{avatar:"CC",title:"Call Center Agent",subtitle:"Priority Calling & Outcome Updates"}
};

function applyRole(role, notify=false){
  currentRole=role;
  const info=roleConfig[role]||roleConfig.analyst;
  $("role-avatar").textContent=info.avatar;
  $("role-title").textContent=info.title;
  $("role-subtitle").textContent=info.subtitle;
  document.querySelectorAll(".role-btn").forEach(b=>b.classList.toggle("active",b.dataset.role===role));

  const isAnalyst=role==="analyst";
  $("nav-predictions").classList.toggle("hidden",!isAnalyst);
  $("delete-batch-btn").classList.toggle("hidden",!isAnalyst);
  $("priority-role-note").textContent=isAnalyst
    ?"Campaign Analyst view: read-only call outcomes. Switch to Call Center Agent role to update follow-up call statuses."
    :"Call Center Agent view: select a Call Status from any row dropdown to update it directly in MySQL.";

  if(!isAnalyst && currentPage==="predictions"){
    showPage("prioritization");
  }else if(currentPage==="history"){
    loadHistory().catch(showError);
  }else if(currentPage==="prioritization"){
    renderPriorityTable();
  }
  if(notify) toast(`Switched to ${info.title} role.`);
}
document.querySelectorAll(".role-btn").forEach(b=>b.addEventListener("click",()=>applyRole(b.dataset.role,true)));

function showPage(name){
  if(currentRole!=="analyst" && name==="predictions") name="prioritization";
  currentPage=name;
  document.querySelectorAll(".page").forEach(p=>p.classList.toggle("active",p.id===name));
  document.querySelectorAll(".nav-link").forEach(b=>b.classList.toggle("active",b.dataset.page===name));
  $("page-title").textContent=pageInfo[name][0];
  $("page-description").textContent=pageInfo[name][1];
  if(name==="dashboard") refreshDashboard().catch(showError);
  if(name==="history") Promise.all([loadBatches(),loadHistory()]).catch(showError);
  if(name==="prioritization") buildPriority().catch(showError);
}
document.querySelectorAll(".nav-link").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.page)));
function showError(e){console.error(e);toast(e.message||"Something went wrong.");}

function normalizeCustomer(source){
  const result={};
  for(const f of FEATURES){
    if(!(f in source)||String(source[f]).trim()==="") throw new Error(`Missing required feature: ${f}`);
    if(NUMERIC.has(f)){const n=Number(source[f]);if(!Number.isFinite(n))throw new Error(`Invalid number for ${f}`);result[f]=f==="balance"?n:Math.trunc(n);}
    else result[f]=String(source[f]).trim().toLowerCase();
  }
  return result;
}

function renderResultTable(){
  const total=bulkResultRows.length;
  const start=resultShowAll?0:resultPage*RESULT_PAGE_SIZE;
  const end=resultShowAll?total:Math.min(total,start+RESULT_PAGE_SIZE);
  const slice=bulkResultRows.slice(start,end);
  $("result-head").innerHTML="<tr><th>Customer</th><th>Prediction</th><th>Probability</th><th>Priority</th><th>Call Status</th></tr>";
  $("result-body").innerHTML=slice.map((r,i)=>`<tr><td>${r.customer_index||start+i+1}</td><td>${esc(r.predicted_subscription)}</td><td>${Number(r.subscription_probability_pct).toFixed(2)}%</td><td>${esc(r.priority)}</td><td><span class="status-badge ${callStatusClass(r.call_status)}">${esc(r.call_status||"Pending")}</span></td></tr>`).join("");
  const pag=$("result-pagination");
  if(total<=RESULT_PAGE_SIZE){
    pag.classList.add("hidden");
  }else{
    pag.classList.remove("hidden");
    $("result-page-info").textContent=resultShowAll?`Showing all ${total.toLocaleString()} results`:`Showing ${(start+1).toLocaleString()}–${end.toLocaleString()} of ${total.toLocaleString()} results`;
    $("result-prev").disabled=resultShowAll||resultPage===0;
    $("result-next").disabled=resultShowAll||end>=total;
    $("result-show-all").textContent=resultShowAll?"Paginate (100/page)":"Show All";
  }
}
function showResults(rows,saved,total,batchName,duplicates=0,thresholdUsed=0.48){
  const yes=rows.filter(r=>r.predicted_subscription==="Yes").length, no=rows.length-yes;
  $("prediction-output").classList.remove("hidden");$("out-total").textContent=total.toLocaleString();
  $("out-yes").textContent=yes.toLocaleString();$("out-no").textContent=no.toLocaleString();
  $("out-saved").textContent=saved.toLocaleString();$("out-duplicates").textContent=duplicates.toLocaleString();
  bulkResultRows=rows;resultPage=0;resultShowAll=false;
  renderResultTable();
  const dupNote=duplicates>0?` · ${duplicates.toLocaleString()} duplicate(s) skipped`:"";
  $("save-message").textContent=`Batch "${batchName}" (threshold ${Number(thresholdUsed).toFixed(2)}) — ${saved.toLocaleString()} record(s) saved to MySQL${dupNote}.`;
  $("prediction-output").scrollIntoView({behavior:"smooth",block:"start"});
}
$("result-prev").addEventListener("click",()=>{if(resultPage>0){resultPage--;renderResultTable();}});
$("result-next").addEventListener("click",()=>{if((resultPage+1)*RESULT_PAGE_SIZE<bulkResultRows.length){resultPage++;renderResultTable();}});
$("result-show-all").addEventListener("click",()=>{resultShowAll=!resultShowAll;resultPage=0;renderResultTable();});

function parseCSV(text){
  const first=(text.split(/\r?\n/,1)[0]||""),delimiter=first.split(";").length>first.split(",").length?";":",";
  const rows=[];let row=[],field="",quoted=false;
  for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){field+='"';i++;}else quoted=!quoted;}
    else if(c===delimiter&&!quoted){row.push(field);field="";}
    else if((c==="\n"||c==="\r")&&!quoted){if(c==="\r"&&text[i+1]==="\n")i++;row.push(field);if(row.some(x=>x.trim()))rows.push(row);row=[];field="";}
    else field+=c;}
  if(quoted)throw new Error("CSV has an unclosed quoted field.");row.push(field);if(row.some(x=>x.trim()))rows.push(row);return rows;
}
function processCSV(text,file){
  const rows=parseCSV(text.replace(/^\uFEFF/,""));if(rows.length<2)throw new Error("CSV needs a header and at least one customer.");
  const headers=rows[0].map(x=>x.trim());if(new Set(headers).size!==headers.length)throw new Error("Duplicate CSV column names.");
  if(headers.includes("y"))throw new Error("Remove target column 'y' before prediction.");
  const missing=FEATURES.filter(f=>!headers.includes(f));if(missing.length)throw new Error("Missing columns: "+missing.join(", "));
  const extra=headers.filter(h=>!FEATURES.includes(h)&&h!=="duration");if(extra.length)throw new Error("Unexpected columns: "+extra.join(", "));
  const data=rows.slice(1);if(data.length>10000)throw new Error("Maximum 10,000 customer rows.");
  uploadedCustomers=data.map((values,i)=>{if(values.length!==headers.length)throw new Error(`CSV row ${i+2} has incorrect column count.`);
    const obj={};headers.forEach((h,j)=>obj[h]=values[j].trim());return normalizeCustomer(obj);});
  uploadedFileName=file.name;
  if(!$("batch-name-input").value.trim()) $("batch-name-input").value=file.name.replace(/\.csv$/i,"");
  $("file-information").textContent=`${file.name} · ${uploadedCustomers.length.toLocaleString()} records`;$("file-information").classList.remove("hidden");
  $("upload-report").classList.remove("hidden");$("preview-panel").classList.remove("hidden");$("record-count").textContent=uploadedCustomers.length.toLocaleString();
  $("duration-note").textContent=headers.includes("duration")?"Present — ignored":"Not present";
  $("preview-head").innerHTML=`<tr>${FEATURES.slice(0,6).map(f=>`<th>${esc(f)}</th>`).join("")}</tr>`;
  $("preview-body").innerHTML=uploadedCustomers.slice(0,5).map(c=>`<tr>${FEATURES.slice(0,6).map(f=>`<td>${esc(c[f])}</td>`).join("")}</tr>`).join("");
  toast("CSV validated. Ready to predict.");
}
function handleFile(file){if(!file||!file.name.toLowerCase().endsWith(".csv"))return toast("Choose a CSV file.");
  if(file.size>10*1024*1024)return toast("CSV must be 10 MB or smaller.");const reader=new FileReader();
  reader.onload=e=>{try{processCSV(e.target.result,file);}catch(err){uploadedCustomers=[];showError(err);}};
  reader.onerror=()=>toast("Could not read CSV.");reader.readAsText(file,"UTF-8");}
$("browse-button").addEventListener("click",()=>$("csv-file").click());
$("csv-file").addEventListener("change",e=>handleFile(e.target.files[0]));
$("drop-area").addEventListener("dragover",e=>{e.preventDefault();$("drop-area").classList.add("drag-over");});
$("drop-area").addEventListener("dragleave",()=>$("drop-area").classList.remove("drag-over"));
$("drop-area").addEventListener("drop",e=>{e.preventDefault();$("drop-area").classList.remove("drag-over");handleFile(e.dataTransfer.files[0]);});
$("remove-file").addEventListener("click",()=>{uploadedCustomers=[];uploadedFileName="";$("csv-file").value="";$("batch-name-input").value="";["file-information","upload-report","preview-panel"].forEach(id=>$(id).classList.add("hidden"));});

$("run-bulk").addEventListener("click",async()=>{
  if(!uploadedCustomers.length)return toast("Upload a valid CSV first.");
  const rawThresh=Number($("threshold-input").value||0.48);
  const threshold=Math.max(0.05,Math.min(0.95,Number.isFinite(rawThresh)?rawThresh:0.48));
  $("threshold-input").value=threshold.toFixed(2);
  const btn=$("run-bulk");btn.disabled=true;btn.textContent="Predicting...";
  try{
    const batchName=$("batch-name-input").value.trim()||uploadedFileName.replace(/\.csv$/i,"")||"CSV Batch";
    const r=await api("/predict-batch",{method:"POST",body:JSON.stringify({batch_name:batchName,threshold,customers:uploadedCustomers})});
    const rows=r.ranked_customers||[];
    const saved=Number(r.saved_records||0), skipped=Number(r.skipped_duplicates||0);
    showResults(rows,saved,r.total_customers||rows.length,r.batch_name||batchName,skipped,r.threshold_used??threshold);
    toast(r.message||`${saved.toLocaleString()} predictions saved to MySQL.`);
    refreshDashboard().catch(console.error);
  }catch(err){showError(err);}finally{btn.disabled=false;btn.textContent="Run Bulk Prediction";}
});
$("go-history").addEventListener("click",()=>showPage("history"));

function priorityClass(p){return p==="High"?"success":p==="Medium"?"warning":"neutral";}
function callStatusClass(s){
  if(s==="Converted") return "success";
  if(s==="Contacted") return "warning";
  if(s==="Not Interested") return "danger";
  return "neutral";
}

async function loadBatches(){
  const r=await api("/batches");
  batchesList=r.batches||[];
  const select=$("history-batch-filter");
  const prev=select.value;
  select.innerHTML='<option value="">All Batches</option>'+batchesList.map(b=>`<option value="${esc(b.batch_id)}">${esc(b.batch_name)} (${Number(b.stored_records||0).toLocaleString()} rows)</option>`).join("");
  if(prev && batchesList.some(b=>b.batch_id===prev)) select.value=prev;
  $("delete-batch-btn").disabled=!select.value;
}

async function loadHistory(){
  const rawLimit=$("history-limit").value||"50";
  const isAll=rawLimit==="all";
  const limit=isAll?0:Number(rawLimit);
  if(isAll) historyOffset=0;
  const batchId=$("history-batch-filter").value;
  $("delete-batch-btn").disabled=!batchId;

  const params=new URLSearchParams();
  if(isAll){params.set("all","true");}
  else{params.set("limit",String(limit));params.set("offset",String(historyOffset));}
  if(batchId) params.set("batch_id",batchId);

  const r=await api(`/predictions?${params.toString()}`);
  savedHistory=r.records||[];
  historyTotal=Number(r.total??savedHistory.length);
  if(!isAll&&historyOffset>=historyTotal&&historyTotal>0){
    historyOffset=Math.max(0,Math.floor((historyTotal-1)/limit)*limit);
    return loadHistory();
  }
  if(historyTotal===0){
    $("history-count").textContent="Showing 0 records from MySQL";
    $("history-page-info").textContent="";
  }else if(isAll){
    $("history-count").textContent=`Showing all ${savedHistory.length.toLocaleString()} of ${historyTotal.toLocaleString()} record(s) from MySQL`;
    $("history-page-info").textContent="All records";
  }else{
    const start=historyOffset+1, end=historyOffset+savedHistory.length;
    const totalPages=Math.max(1,Math.ceil(historyTotal/limit)), currentPageNum=Math.floor(historyOffset/limit)+1;
    $("history-count").textContent=`Showing ${start.toLocaleString()}–${end.toLocaleString()} of ${historyTotal.toLocaleString()} record(s) from MySQL`;
    $("history-page-info").textContent=`Page ${currentPageNum.toLocaleString()} of ${totalPages.toLocaleString()}`;
  }
  $("history-prev").disabled=isAll||historyOffset<=0;
  $("history-next").disabled=isAll||historyOffset+savedHistory.length>=historyTotal;

  const isAnalyst=currentRole==="analyst";
  $("history-head").innerHTML=`<tr><th>ID</th><th>Batch</th><th>Age</th><th>Job</th><th>Prediction</th><th>Probability</th><th>Priority</th><th>Call Status</th><th>Saved At</th>${isAnalyst?"<th>Action</th>":""}</tr>`;
  $("history-body").innerHTML=savedHistory.map(x=>{
    const batchLabel=x.batch_name||x.batch_id||"—";
    const status=x.call_status||"Pending";
    const actionCell=isAnalyst?`<td><button type="button" class="table-delete-btn" data-delete-id="${x.id}">Delete</button></td>`:"";
    return `<tr><td>${x.id}</td><td>${esc(batchLabel)}</td><td>${x.age}</td><td>${esc(x.job)}</td><td>${esc(x.predicted_subscription)}</td><td>${Number(x.subscription_probability_pct).toFixed(2)}%</td><td><span class="status-badge ${priorityClass(x.priority)}">${esc(x.priority)}</span></td><td><span class="status-badge ${callStatusClass(status)}">${esc(status)}</span></td><td>${esc(x.created_at)}</td>${actionCell}</tr>`;
  }).join("");
  $("history-empty").classList.toggle("hidden",savedHistory.length>0);
}

$("history-body").addEventListener("click",async e=>{
  const btn=e.target.closest("[data-delete-id]");
  if(!btn) return;
  const id=Number(btn.dataset.deleteId);
  if(!confirm(`Delete prediction record #${id} from MySQL?`)) return;
  btn.disabled=true;
  try{
    await api(`/predictions/${id}`,{method:"DELETE"});
    toast(`Record #${id} deleted from MySQL.`);
    await Promise.all([loadBatches(),loadHistory(),refreshDashboard()]);
  }catch(err){showError(err);btn.disabled=false;}
});

$("delete-batch-btn").addEventListener("click",async()=>{
  const batchId=$("history-batch-filter").value;
  if(!batchId) return;
  const batch=batchesList.find(b=>b.batch_id===batchId);
  const label=batch?batch.batch_name:batchId;
  if(!confirm(`Delete batch "${label}" and all its predictions from MySQL?`)) return;
  $("delete-batch-btn").disabled=true;
  try{
    const res=await api(`/batches/${encodeURIComponent(batchId)}`,{method:"DELETE"});
    $("history-batch-filter").value="";
    historyOffset=0;
    toast(`Deleted "${label}" (${Number(res.deleted_predictions||0).toLocaleString()} records).`);
    await Promise.all([loadBatches(),loadHistory(),refreshDashboard()]);
  }catch(err){showError(err);}
});

$("refresh-history").addEventListener("click",()=>{historyOffset=0;Promise.all([loadBatches(),loadHistory()]).catch(showError);});
$("history-limit").addEventListener("change",()=>{historyOffset=0;loadHistory().catch(showError);});
$("history-batch-filter").addEventListener("change",()=>{historyOffset=0;loadHistory().catch(showError);});
$("history-prev").addEventListener("click",()=>{
  const limit=Number($("history-limit").value||50);
  historyOffset=Math.max(0,historyOffset-limit);
  loadHistory().catch(showError);
});
$("history-next").addEventListener("click",()=>{
  const limit=Number($("history-limit").value||50);
  if(historyOffset+limit<historyTotal){historyOffset+=limit;loadHistory().catch(showError);}
});

async function getAllPositiveHistory(){
  const params=new URLSearchParams({all:"true",predicted_subscription:"Yes"});
  const statusFilter=$("priority-status-filter").value;
  if(statusFilter) params.set("call_status",statusFilter);
  const r=await api(`/predictions?${params.toString()}`);
  return r.records||[];
}

async function refreshDashboard(){
  const [health,summary,home]=await Promise.all([api("/db-health"),api("/predictions/summary"),api("/")]);
  const total=Number(summary.total_predictions||0), yes=Number(summary.predicted_yes||0), no=Number(summary.predicted_no||0), high=Number(summary.high_priority||0);
  $("dash-total").textContent=total.toLocaleString();$("dash-yes").textContent=yes.toLocaleString();$("dash-no").textContent=no.toLocaleString();$("dash-high").textContent=high.toLocaleString();
  $("dash-db").textContent=health.status==="connected"?"MySQL connected":"Disconnected";
  $("dash-batches").textContent=Number(summary.total_batches||0).toLocaleString();
  $("dash-calls").textContent=`${Number(summary.pending_calls||0).toLocaleString()} / ${Number(summary.contacted_calls||0).toLocaleString()} / ${Number(summary.converted_calls||0).toLocaleString()}`;
  $("dash-latest").textContent=summary.latest_created_at||"No records yet";
  $("dash-model").textContent=home.model_loaded||"Loaded";
  if(home.optimal_threshold!==undefined) $("dash-threshold").textContent=`${Number(home.optimal_threshold).toFixed(2)} (Max F1)`;
  const area=$("dashboard-chart");area.innerHTML='<canvas id="dashboard-canvas"></canvas>';
  if(dashboardChart)dashboardChart.destroy();
  if(typeof Chart!=="undefined")dashboardChart=new Chart($("dashboard-canvas"),{type:"doughnut",data:{labels:["Predicted Yes","Predicted No"],datasets:[{data:[yes,no]}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:"bottom"}}}});
}
$("refresh-dashboard").addEventListener("click",()=>refreshDashboard().then(()=>toast("Dashboard refreshed.")).catch(showError));

function currentPercent(){const n=Math.max(1,Math.min(100,Number($("capacity-number").value)||1));$("capacity-number").value=n;$("capacity-range").value=n;$("capacity-value").textContent=n+"%";return n;}
$("capacity-number").addEventListener("input",()=>currentPercent());
$("capacity-range").addEventListener("input",()=>{$("capacity-number").value=$("capacity-range").value;currentPercent();});

function renderPriorityTable(){
  const total=priorityRows.length;
  const start=priorityShowAll?0:priorityPage*PRIORITY_PAGE_SIZE;
  const end=priorityShowAll?total:Math.min(total,start+PRIORITY_PAGE_SIZE);
  const slice=priorityRows.slice(start,end);
  const isAgent=currentRole==="agent";

  $("priority-head").innerHTML="<tr><th>Rank</th><th>Record ID</th><th>Batch</th><th>Age</th><th>Job</th><th>Probability</th><th>Priority</th><th>Call Status</th></tr>";
  $("priority-body").innerHTML=slice.map((x,i)=>{
    const status=x.call_status||"Pending";
    const statusCell=isAgent
      ?`<td><select class="status-update" data-status-id="${x.id}">${CALL_STATUSES.map(s=>`<option value="${esc(s)}"${s===status?" selected":""}>${esc(s)}</option>`).join("")}</select></td>`
      :`<td><span class="status-badge ${callStatusClass(status)}">${esc(status)}</span></td>`;
    return `<tr><td>${(start+i+1).toLocaleString()}</td><td>${x.id}</td><td>${esc(x.batch_name||x.batch_id||"—")}</td><td>${x.age}</td><td>${esc(x.job)}</td><td>${Number(x.subscription_probability_pct).toFixed(2)}%</td><td><span class="status-badge ${priorityClass(x.priority)}">${esc(x.priority)}</span></td>${statusCell}</tr>`;
  }).join("");

  const pag=$("priority-pagination");
  if(total<=PRIORITY_PAGE_SIZE){
    pag.classList.add("hidden");
  }else{
    pag.classList.remove("hidden");
    $("priority-page-info").textContent=priorityShowAll?`Showing all ${total.toLocaleString()} prioritized leads`:`Showing ${(start+1).toLocaleString()}–${end.toLocaleString()} of ${total.toLocaleString()} leads`;
    $("priority-prev").disabled=priorityShowAll||priorityPage===0;
    $("priority-next").disabled=priorityShowAll||end>=total;
    $("priority-show-all").textContent=priorityShowAll?"Paginate (100/page)":"Show All";
  }
  $("priority-empty").classList.toggle("hidden",total>0);
  $("export-priority").disabled=!total;
}

async function buildPriority(){
  const pct=currentPercent();
  const positives=(await getAllPositiveHistory()).sort((a,b)=>Number(b.subscription_probability_pct)-Number(a.subscription_probability_pct));
  const count=Math.ceil(positives.length*pct/100);
  priorityRows=positives.slice(0,count);
  priorityPage=0;priorityShowAll=false;
  $("eligible-total").textContent=positives.length.toLocaleString();
  $("selected-total").textContent=priorityRows.length.toLocaleString();
  renderPriorityTable();
}

$("priority-prev").addEventListener("click",()=>{if(priorityPage>0){priorityPage--;renderPriorityTable();}});
$("priority-next").addEventListener("click",()=>{if((priorityPage+1)*PRIORITY_PAGE_SIZE<priorityRows.length){priorityPage++;renderPriorityTable();}});
$("priority-show-all").addEventListener("click",()=>{priorityShowAll=!priorityShowAll;priorityPage=0;renderPriorityTable();});
$("priority-status-filter").addEventListener("change",()=>buildPriority().catch(showError));
$("apply-priority").addEventListener("click",()=>buildPriority().then(()=>toast("Priority list updated.")).catch(showError));

$("priority-body").addEventListener("change",async e=>{
  const sel=e.target.closest("[data-status-id]");
  if(!sel) return;
  const id=Number(sel.dataset.statusId), newStatus=sel.value;
  sel.disabled=true;
  try{
    await api(`/predictions/${id}`,{method:"PATCH",body:JSON.stringify({call_status:newStatus})});
    const row=priorityRows.find(r=>r.id===id);
    if(row) row.call_status=newStatus;
    toast(`Record #${id} updated to "${newStatus}".`);
    refreshDashboard().catch(console.error);
  }catch(err){
    showError(err);
    buildPriority().catch(console.error);
  }finally{
    sel.disabled=false;
  }
});

$("export-priority").addEventListener("click",()=>{
  if(!priorityRows.length)return;
  const cols=["id","batch_id","batch_name","age","job","predicted_subscription","subscription_probability_pct","priority","call_status"];
  const csv=[cols.join(","),...priorityRows.map(r=>cols.map(c=>JSON.stringify(r[c]??"")).join(","))].join("\r\n");
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));const a=document.createElement("a");a.href=url;a.download="bankpredict_priority_list.csv";a.click();URL.revokeObjectURL(url);
});

async function initialize(){
  applyRole("analyst",false);
  try{
    const [health,home]=await Promise.all([api("/db-health"),api("/")]);
    $("backend-status").innerHTML='<span class="status-dot" style="background:#16a34a"></span>Backend connected<small>ML model · MySQL connected</small>';
    $("dash-db").textContent=health.status==="connected"?"MySQL connected":"Disconnected";
    $("dash-model").textContent=home.model_loaded||"Loaded";
    if(home.optimal_threshold!==undefined){
      const t=Number(home.optimal_threshold).toFixed(2);
      $("dash-threshold").textContent=`${t} (Max F1)`;
      $("threshold-input").value=t;
    }
  }catch(e){$("backend-status").innerHTML='<span class="status-dot" style="background:#dc2626"></span>Backend unavailable<small>Start MySQL and FastAPI</small>';console.error(e);}
  try{await refreshDashboard();}catch(e){console.error(e);}
}
initialize();