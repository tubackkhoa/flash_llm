// The translator of the static page: worker.js runs Alpha-Trans in this browser (own engine; ?engine=ort asks for ONNX Runtime Web).
// build_web.py puts this in place of the three server calls of web.py's page (mt, ttsInfo and the model line under the title).
// models/index.json lists the models of the site, the default one first. The switch is added to the options row; the choice
// is remembered in this browser, and ?model=ID picks one by address. Changing the model ends the worker and starts a new one.
let mtw=null,mtId=0,mtOk=null,mtLoaded=new Promise(a=>mtOk=a);const mtJobs=new Map(),mtQ=new URLSearchParams(location.search);
function mtStart(m){const old=mtOk;mtLoaded=new Promise(a=>mtOk=a);if(old)old(false);const ok=mtOk;
 if(mtw){mtw.terminate();for(const a of mtJobs.values())a({error:"đã đổi model"});mtJobs.clear()}
 const w=mtw=new Worker("mt/"+BUILD+"/worker.js",{type:"module"});$("info").textContent="Đang tải model về máy…";
 w.onerror=e=>{if(w!==mtw)return;$("info").textContent="Không chạy được model trong trình duyệt này: "+(e.message||"lỗi worker");ok(false)};
 w.onmessage=e=>{if(w!==mtw)return;const d=e.data;
  if(d.type==="progress")$("info").textContent="Đang tải model về máy… "+Math.round(d.loaded/1e6)+" / "+Math.round(d.total/1e6)+" MB";
  else if(d.type==="ready"){const i=d.info;$("info").textContent="✓ Sẵn sàng · model "+i.mb.toFixed(1).replace(".",",")+" MB chạy ngay trong trình duyệt, không gửi gì lên máy chủ";
   $("info").title=i.runtime+", "+(m.bits===4?"4 bit":"int8")+", "+i.threads+" luồng, tải và khởi động "+(i.load_ms/1000).toFixed(1)+" giây";ok(true)}
  else if(d.type==="result"){mtJobs.get(d.id)?.(d);mtJobs.delete(d.id)}
  else if(d.type==="error"){if(d.id==null){$("info").textContent="Không tải được model: "+d.message;ok(false)}else{mtJobs.get(d.id)?.({error:d.message});mtJobs.delete(d.id)}}};
 w.postMessage({type:"init",model:new URL(m.dir,location.href).href,engine:mtQ.get("engine")||""})}
const mt=async(text,direction,beam)=>{for(;;){const p=mtLoaded,ok=await p;if(p!==mtLoaded)continue;if(!ok)return{error:"model chưa tải được"};break}
 return new Promise(a=>{mtJobs.set(++mtId,a);mtw.postMessage({type:"translate",id:mtId,text,direction,beam})})};
fetch("models/index.json",{cache:"no-cache"}).then(r=>r.json()).then(list=>{let saved=null;try{saved=localStorage.getItem("alpha-trans-bits")}catch(e){}
 const first=list.find(m=>m.id===mtQ.get("model"))||list.find(m=>m.id===saved)||list[0];
 if(list.length>1){const s=document.createElement("div");s.className="seg";s.id="model";s.title="Model dịch";
  for(const m of list){const b=document.createElement("button");b.textContent=m.label;b.title=m.params_m.toFixed(0)+"M tham số, "+m.mb.toFixed(1)+" MB"+(m.bits===4?" (4 bit)":"");b.classList.toggle("on",m===first);
   b.onclick=()=>{if(b.classList.contains("on"))return;s.querySelectorAll("button").forEach(x=>x.classList.toggle("on",x===b));try{localStorage.setItem("alpha-trans-bits",m.id)}catch(e){}mtStart(m);go(false)};s.append(b)}
  $("beam").before(s)}
 mtStart(first)}).catch(e=>{$("info").textContent="Không đọc được danh sách model: "+e.message;mtOk(false)});
const ttsInfo=()=>fetch("tts/version.json",{cache:"no-cache"}).then(r=>r.ok?r.json():null).then(v=>v?{base:"tts/"+v+"/"}:null).catch(()=>null);
// A new release of the page: browsers keep files for some minutes (GitHub Pages says 10). version.json is always asked anew; when it
// names another build than this page's, the page is fetched again under a new address, once. Asked when the page opens and when it is
// looked at again, and never while the microphone is on or a sentence is being typed.
async function freshen(){try{const v=await(await fetch("version.json?t="+Date.now(),{cache:"no-store"})).json();
 if(v===BUILD||listening||$("src").value||sessionStorage.getItem("alpha-trans-reload")===v)return;
 sessionStorage.setItem("alpha-trans-reload",v);const q=new URLSearchParams(location.search);q.set("v",v);location.replace("?"+q)}catch(e){}}
setTimeout(freshen,0);document.addEventListener("visibilitychange",()=>{if(!document.hidden)freshen()});
