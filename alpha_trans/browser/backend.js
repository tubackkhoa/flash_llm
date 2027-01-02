// The translator of the static page: worker.js runs Alpha-Trans in this browser (own engine; ?engine=ort asks for ONNX Runtime Web).
// build_web.py puts this in place of the three server calls of web.py's page (mt, ttsInfo and the model line under the title).
// models/index.json lists the models of the site, the default one first. The switch is added to the options row; the choice
// is remembered in this browser, and ?model=ID picks one by address. Changing the model ends the worker and starts a new one.
let mtw=null,mtId=0,mtOk=null,mtLoaded=new Promise(a=>mtOk=a);const mtJobs=new Map(),mtQ=new URLSearchParams(location.search);
function mtStart(m){const old=mtOk;mtLoaded=new Promise(a=>mtOk=a);if(old)old(false);const ok=mtOk;
 if(mtw){mtw.terminate();for(const a of mtJobs.values())a({error:"đã đổi model"});mtJobs.clear()}
 const w=mtw=new Worker("mt/worker.js",{type:"module"});$("info").textContent="Đang tải model "+m.label+" về máy…";
 w.onerror=e=>{if(w!==mtw)return;$("info").textContent="Không chạy được model trong trình duyệt này: "+(e.message||"lỗi worker");ok(false)};
 w.onmessage=e=>{if(w!==mtw)return;const d=e.data;
  if(d.type==="progress")$("info").textContent="Đang tải model "+m.label+" về máy… "+Math.round(d.loaded/1e6)+" / "+Math.round(d.total/1e6)+" MB";
  else if(d.type==="ready"){const i=d.info;$("info").textContent="Alpha-Trans "+m.label+" · "+i.mb.toFixed(1)+" MB "+(m.bits===4?"4 bit":"int8")+" · chạy ngay trong trình duyệt bằng "+i.runtime+", "+i.threads+" luồng, không gửi gì lên máy chủ · tải và khởi động "+(i.load_ms/1000).toFixed(1)+" giây";ok(true)}
  else if(d.type==="result"){mtJobs.get(d.id)?.(d);mtJobs.delete(d.id)}
  else if(d.type==="error"){if(d.id==null){$("info").textContent="Không tải được model: "+d.message;ok(false)}else{mtJobs.get(d.id)?.({error:d.message});mtJobs.delete(d.id)}}};
 w.postMessage({type:"init",model:new URL(m.dir,location.href).href,engine:mtQ.get("engine")||""})}
const mt=async(text,direction,beam)=>{for(;;){const p=mtLoaded,ok=await p;if(p!==mtLoaded)continue;if(!ok)return{error:"model chưa tải được"};break}
 return new Promise(a=>{mtJobs.set(++mtId,a);mtw.postMessage({type:"translate",id:mtId,text,direction,beam})})};
fetch("models/index.json").then(r=>r.json()).then(list=>{let saved=null;try{saved=localStorage.getItem("alpha-trans-model")}catch(e){}
 const first=list.find(m=>m.id===mtQ.get("model"))||list.find(m=>m.id===saved)||list[0];
 if(list.length>1){const s=document.createElement("div");s.className="seg";s.id="model";s.title="Model dịch";
  for(const m of list){const b=document.createElement("button");b.textContent=m.label;b.title=m.params_m.toFixed(0)+"M tham số, "+m.mb.toFixed(1)+" MB"+(m.bits===4?" (4 bit)":"");b.classList.toggle("on",m===first);
   b.onclick=()=>{if(b.classList.contains("on"))return;s.querySelectorAll("button").forEach(x=>x.classList.toggle("on",x===b));try{localStorage.setItem("alpha-trans-model",m.id)}catch(e){}mtStart(m);go(false)};s.append(b)}
  $("beam").before(s)}
 mtStart(first)}).catch(e=>{$("info").textContent="Không đọc được danh sách model: "+e.message;mtOk(false)});
const ttsInfo=()=>fetch("tts/version.json").then(r=>r.ok?r.json():null).then(v=>v?{base:"tts/"+v+"/"}:null).catch(()=>null);
