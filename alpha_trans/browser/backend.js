// The translator of the static page: worker.js runs Alpha-Trans in this browser (own engine; ?engine=ort asks for ONNX Runtime Web). build_web.py puts this in place of the
// three server calls of web.py's page (mt, ttsInfo and the model line under the title).
const mtw=new Worker("mt/worker.js",{type:"module"}),mtJobs=new Map();let mtId=0,mtOk;const mtLoaded=new Promise(a=>mtOk=a);
mtw.onerror=e=>{$("info").textContent="Không chạy được model trong trình duyệt này: "+(e.message||"lỗi worker");mtOk(false)};
mtw.onmessage=e=>{const m=e.data;
 if(m.type==="progress")$("info").textContent="Đang tải model về máy… "+Math.round(m.loaded/1e6)+" / "+Math.round(m.total/1e6)+" MB";
 else if(m.type==="ready"){const i=m.info;$("info").textContent="Alpha-Trans "+i.params_m+"M · "+i.mb.toFixed(1)+" MB int8 · chạy ngay trong trình duyệt bằng "+i.runtime+", "+i.threads+" luồng, không gửi gì lên máy chủ · tải và khởi động "+(i.load_ms/1000).toFixed(1)+" giây";mtOk(true)}
 else if(m.type==="result"){mtJobs.get(m.id)?.(m);mtJobs.delete(m.id)}
 else if(m.type==="error"){if(m.id==null){$("info").textContent="Không tải được model: "+m.message;mtOk(false)}else{mtJobs.get(m.id)?.({error:m.message});mtJobs.delete(m.id)}}};
mtw.postMessage({type:"init",engine:new URLSearchParams(location.search).get("engine")||""});$("info").textContent="Đang tải model về máy…";
const mt=async(text,direction,beam)=>{if(!await mtLoaded)return{error:"model chưa tải được"};return new Promise(a=>{mtJobs.set(++mtId,a);mtw.postMessage({type:"translate",id:mtId,text,direction,beam})})};
const ttsInfo=()=>fetch("tts/version.json").then(r=>r.ok?r.json():null).then(v=>v?{base:"tts/"+v+"/"}:null).catch(()=>null);
