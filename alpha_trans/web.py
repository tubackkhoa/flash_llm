"""Web page to try Alpha-Trans (EN<->VI) on a CPU: a CTranslate2 model folder from ct2_mt.py, Python's own http.server.

    python alpha_trans/web.py out/alpha_trans_42m_ct2                 # http://127.0.0.1:7861
    python alpha_trans/web.py out/alpha_trans_42m_ct2 --threads 1     # one core, as on a cheap device

Finished translations are spoken by Flash-TTS, which runs in the browser: --tts is its built page (chotu-tts/out/web, made
by scripts/build_web.sh there). Without that folder the page only shows text.
"""
import argparse, json, mimetypes, os, re, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ctranslate2, sentencepiece as spm

VI_CHARS = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")
WORDS = re.compile(r"[^\w\s']|_")

class Translator:
    def __init__(s, folder, threads):
        s.sp = spm.SentencePieceProcessor(model_file=os.path.join(folder, "spm.model"))
        s.tr = ctranslate2.Translator(folder, device="cpu", inter_threads=1, intra_threads=threads)
        p = [s.sp.id_to_piece(i) for i in range(6)]; s.eos, s.tags, s.special = p[3], {"envi": p[4], "vien": p[5]}, set(p)
        s.name, s.threads = os.path.basename(os.path.normpath(folder)), threads
        lid = os.path.join(folder, "lid.json"); s.lid = json.load(open(lid, encoding="utf-8")) if os.path.exists(lid) else None      # make_lid.py
        s.size_mb = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder)) / 1e6
    def language(s, text):
        """vi or en. Word frequencies from the dialogue data decide (this also gets Vietnamese with no accented letter, like
        "con ma"); without lid.json, any Vietnamese accented letter means Vietnamese."""
        w = WORDS.sub(" ", text.lower()).split()
        if not s.lid or not w: return "vi" if any(c in VI_CHARS for c in text.lower()) else "en"
        v, e = s.lid["vi"], s.lid["en"]
        return "vi" if sum(v["words"].get(x, v["floor"]) - e["words"].get(x, e["floor"]) for x in w) > 0 else "en"
    def translate(s, text, direction="auto", beam=1):
        if direction not in s.tags: direction = "vien" if s.language(text) == "vi" else "envi"
        parts = [x.strip() for x in SPLIT.split(text) if x.strip()]
        if not parts: return {"text": "", "direction": direction, "ms": 0, "tokens": 0}
        src = [[s.tags[direction]] + s.sp.encode(x, out_type=str)[:200] + [s.eos] for x in parts]
        t = time.perf_counter(); res = s.tr.translate_batch(src, beam_size=beam, max_decoding_length=200, repetition_penalty=1.0); ms = (time.perf_counter() - t) * 1000
        out = [s.sp.decode_pieces([q for q in r.hypotheses[0] if q not in s.special]) for r in res]
        return {"text": "\n".join(out) if "\n" in text else " ".join(out), "direction": direction, "ms": round(ms, 1),
                "tokens": sum(len(r.hypotheses[0]) for r in res), "sentences": len(parts)}

PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alpha-Trans: dịch hội thoại Anh ↔ Việt</title><style>
:root{color-scheme:light dark;--bg:#f5f6f8;--card:#fff;--fg:#1a2130;--mut:#667085;--line:#dfe3ea;--acc:#2563eb;--soft:#eef3ff;--rec:#dc2626}
@media(prefers-color-scheme:dark){:root{--bg:#11141a;--card:#1a1f28;--fg:#e8ebf0;--mut:#93a0b4;--line:#2b3240;--acc:#6ea0ff;--soft:#1e2940}}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 -apple-system,system-ui,"Segoe UI",sans-serif}
main{max-width:960px;margin:0 auto;padding:20px 14px 40px}h1{font-size:22px;margin:0}.head{display:flex;justify-content:space-between;align-items:baseline;gap:12px}.head a{color:var(--acc);font-size:14px;text-decoration:none;white-space:nowrap;padding:4px 0}.tag{margin:2px 0 14px;color:var(--mut);font-size:14px}
button{font:inherit;color:inherit;cursor:pointer}:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.seg{display:flex;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card)}
.seg button{flex:1;border:0;background:transparent;padding:8px 14px;font-size:14px;white-space:nowrap}
.seg button+button{border-left:1px solid var(--line)}.seg button.on{background:var(--acc);color:#fff}
.seg.big{margin-bottom:12px}.seg.big button{padding:12px 10px;font-size:16px;font-weight:600}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:700px){.grid{grid-template-columns:1fr}}
.pane{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px;min-height:210px;display:flex;flex-direction:column}
.pane:focus-within{border-color:var(--acc)}.pane.res{background:var(--soft)}
.pane h2{font-size:12px;font-weight:600;color:var(--mut);text-transform:uppercase;letter-spacing:.05em;margin:0 0 6px}
textarea{flex:1;width:100%;border:0;outline:0;padding:0;margin:0;resize:none;background:transparent;color:inherit;font:19px/1.45 inherit;font-family:inherit;min-height:104px}
#out{flex:1;white-space:pre-wrap;font-size:19px;line-height:1.45}#out:empty::before{content:"Bản dịch hiện ở đây";color:var(--mut);opacity:.7}
.foot{display:flex;align-items:center;gap:8px;margin-top:10px;min-height:40px}
.foot .grow{flex:1;min-width:0;color:var(--mut);font-size:12px}
.icon{border:1px solid var(--line);background:var(--card);border-radius:10px;height:40px;min-width:40px;padding:0 10px;font-size:14px}
.mic{border:0;background:var(--acc);color:#fff;border-radius:999px;height:44px;padding:0 20px;font-weight:600;white-space:nowrap}
.mic.rec{background:var(--rec);animation:pulse 1.2s infinite}@keyframes pulse{50%{opacity:.65}}@media(prefers-reduced-motion:reduce){.mic.rec{animation:none}}
.chip.on{font-weight:600;color:var(--acc)}
.sub{color:var(--mut);font-size:12px;margin-top:10px}
.ex{display:flex;gap:6px;flex-wrap:wrap;margin-top:12px}.ex button{border:1px solid var(--line);background:var(--card);border-radius:999px;padding:6px 12px;font-size:13px;text-align:left}
details{margin-top:12px;font-size:14px;border:1px solid var(--line);border-radius:12px;background:var(--card);padding:0 14px}
summary{cursor:pointer;font-weight:600;padding:11px 0}details[open]{padding-bottom:12px}
.opts{display:flex;flex-direction:column;gap:10px}#tts:not([hidden]){display:contents}
label.chk{display:flex;gap:8px;align-items:center;min-height:24px}label.chk input{width:18px;height:18px;margin:0;accent-color:var(--acc);flex:none}
.hhead{display:flex;justify-content:space-between;align-items:center;margin-top:18px;font-size:13px;font-weight:600;color:var(--mut)}
.hhead button{border:0;background:none;color:var(--acc);font-size:13px;padding:4px}
.hist{font-size:15px;max-height:min(360px,50vh);overflow-y:auto;overscroll-behavior:contain}.hist div{padding:9px 0;border-top:1px solid var(--line)}.hist small{color:var(--mut)}.hist button{border:0;background:none;padding:0 6px}
.tw{overflow-x:auto}table{border-collapse:collapse;margin:8px 0;width:100%;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:6px 7px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}.cmp table+p{font-size:13px}th{font-size:12px;color:var(--mut);font-weight:600}tr.me td{font-weight:600}details p{color:var(--mut);margin:8px 0}
@media(max-width:500px){details{padding:0 10px}th,td{padding:6px 2px;font-size:11px;white-space:normal}}
</style></head><body><main>
<div class="head"><h1>Alpha-Trans</h1><a href="https://github.com/tubackkhoa/flash_llm/tree/master/alpha_trans" target="_blank" rel="noopener">GitHub ↗</a></div><p class="tag">Dịch hội thoại Anh ↔ Việt ngay trên máy của bạn</p>
<div class="seg big" id="dir"><button data-d="envi" class="on">Anh → Việt</button><button data-d="vien">Việt → Anh</button></div>
<div class="grid"><div class="pane"><h2 id="sl">Nguồn</h2><textarea id="src" aria-labelledby="sl" placeholder="Gõ hoặc bấm Nói… Enter để dịch" autofocus></textarea>
<div class="foot"><span class="grow chip" id="ml" aria-live="polite"></span><button class="icon" id="clear" aria-label="Xoá ô nhập" title="Xoá" hidden>✕</button><button class="mic" id="mic">🎤 Nói</button></div></div>
<div class="pane res"><h2 id="tl">Bản dịch</h2><div id="out" aria-live="polite"></div>
<div class="foot"><span class="grow" id="stat"></span><button class="icon" id="copy" hidden>Sao chép</button><button class="icon" id="replay" aria-label="Đọc lại bản dịch" title="Đọc lại" hidden>🔊</button></div></div></div>
<div class="sub" id="info" aria-live="polite"></div>
<div class="ex" id="ex"></div>
<details><summary>Tuỳ chọn</summary><div class="opts">
<label class="chk"><input type="checkbox" id="auto" checked> Tự dịch sau 1 giây ngừng gõ</label>
<label class="chk"><input type="checkbox" id="live"> Xem trước khi đang gõ hoặc nói</label>
<label class="chk" title="Bình thường trang đợi trình duyệt chốt xong cả câu rồi mới dịch: chữ đúng hơn, chậm hơn một chút"><input type="checkbox" id="fast" checked> Khi nói: dịch ngay lúc vừa ngừng, không đợi chốt câu</label>
<span id="tts" hidden><label class="chk"><input type="checkbox" id="speak" checked> Đọc bản dịch thành tiếng</label>
<label class="chk" title="Không đeo tai nghe thì micro tạm nghỉ trong lúc loa đang đọc, để không nghe lại chính nó"><input type="checkbox" id="phones"> Đeo tai nghe (nghe và nói cùng lúc)</label></span>
<div class="seg" id="beam"><button data-b="4" class="on" title="Chính xác hơn; câu chỉ vài từ thì dùng greedy">Beam 4</button><button data-b="1" title="Nhanh gấp đôi">Greedy</button></div>
</div></details>
<div class="hhead" id="hh" hidden><span>Lịch sử</span><button id="hclear">Xoá hết</button></div><div class="hist" id="hist"></div>
<details class="cmp"><summary>5,8 MB, khoảng 2 ms mỗi câu: so với các model khác</summary>
<div class="tw"><table><tr><th>Model</th><th>Tham số, file</th><th>Lệnh nói</th><th>Hội thoại</th><th>Thoại phim</th><th>ms/câu</th></tr>
<tr class="me"><td>Alpha-Trans</td><td>10M<br>5,8 MB</td><td>36,16 / 34,42</td><td>44,61 / 34,56</td><td>26,29 / 29,20</td><td>1,8</td></tr>
<tr><td>NLLB-200 distilled</td><td>600M<br>623 MB</td><td>x</td><td>x</td><td>24,54 / 30,20</td><td>x</td></tr>
<tr><td>Hy-MT3 7B (LLM, cần GPU)</td><td>7B<br>8,0 GB</td><td>x</td><td>x</td><td>23,35 / 25,40</td><td>x</td></tr>
<tr><td>OPUS-MT</td><td>2 × 72M<br>147 MB</td><td>31,70 / 30,74</td><td>41,06 / 34,96</td><td>29,64 / 34,02 *</td><td>40,5</td></tr>
<tr><td>HPLT-v2</td><td>2 × 77M<br>158 MB</td><td>38,62 / 37,27</td><td>50,26 / 36,38</td><td>22,57 / 27,05</td><td>46,7</td></tr>
<tr><td>EnViT5 (giáo viên)</td><td>275M<br>550 MB</td><td>38,87 / 38,15</td><td>45,02 / 39,26</td><td>29,77 / 34,41</td><td>x</td></tr></table></div>
<p>Điểm BLEU chiều Anh→Việt / Việt→Anh, cao hơn là tốt hơn. x: chưa đo. Chiều Anh→Việt và ms/câu đo bằng greedy; trang mặc định dùng beam 4 (chậm khoảng gấp đôi, thường đúng hơn). File: trọng số model (Alpha-Trans 4 bit; OPUS-MT, HPLT-v2, NLLB int8; EnViT5 16 bit; Hy-MT3 8 bit). ms/câu: CPU Apple M1, một luồng.
Lệnh nói (MASSIVE) và hội thoại (XNLI) chấm không phân biệt hoa thường, dấu câu; thoại phim chấm có phân biệt, giải mã greedy.
* OPUS-MT đã học 84% số câu thoại phim dùng để test.</p></details></main><script>
const $=id=>document.getElementById(id);
// Search: beam 4 (on the test sets it is about 1 BLEU better than greedy, at about twice the time), but greedy for a sentence of very
// few words, where greedy did a little better. Vietnamese is counted in syllables, hence one more. The other choice is greedy always.
const width=(d,text)=>beam>1&&text.trim().split(/\\s+/).length>(d==="vien"?3:2)?beam:1;
let dir="envi",beam=4,timer=null,seq=0;
/*BACKEND*/
const mt=(text,direction,beam)=>fetch("/translate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text,direction,beam})}).then(r=>r.json()).catch(e=>({error:e.message}));
const ttsInfo=()=>fetch("/tts").then(r=>r.ok?r.json():null).catch(()=>null);
fetch("/info").then(r=>r.json()).then(j=>{$("info").textContent=j.name+" · "+j.size_mb+" MB · "+j.compute_type+" · CPU "+j.threads+" luồng · CTranslate2 "+j.ct2});
/*END*/
const EX=["How was your day? You look a little tired.","Can you remind me to call my mom at seven tonight?","I don't think that's a good idea, but let's try it anyway.","Hôm nay con đi học có vui không?","Anh ơi, cho em hỏi đường ra bến xe với ạ.","Trời sắp mưa rồi, nhớ mang áo mưa theo nhé."];
const exDir=t=>/[à-ỹđ]/i.test(t)?"vien":"envi";
EX.forEach(t=>{const b=document.createElement("button");b.textContent=t;b.dataset.d=exDir(t);b.hidden=b.dataset.d!=="envi";b.onclick=()=>{$("src").value=t;go(true)};$("ex").appendChild(b)});
function seg(id,key,set,after=()=>go(false)){$(id).querySelectorAll("button").forEach(b=>b.onclick=()=>{$(id).querySelectorAll("button").forEach(x=>x.classList.remove("on"));b.classList.add("on");set(b.dataset[key]);after()})}
// The direction is chosen by hand: it says what to translate from, and which language the microphone listens for.
function setDir(v){dir=v;$("dir").querySelectorAll("button").forEach(x=>x.classList.toggle("on",x.dataset.d===v));$("ex").querySelectorAll("button").forEach(x=>x.hidden=x.dataset.d!==v);
 const l=v==="envi"?"en-US":"vi-VN";if(l!==micLang){micLang=l;if(listening&&rec){fails=0;startRec()}else micUI()}else micUI()}
// Changing the search mode translates the last sentence again, so that the two can be compared.
let last=null;
seg("dir","d",setDir);seg("beam","b",v=>beam=+v,()=>$("src").value.trim()?go(false):last&&go(false,last.text,last.d));
// Speech: Flash-TTS in a worker, one model per language. Finished translations wait in line and are read one after another.
const RATE=24000,tts={on:false,models:{},q:[],busy:false,job:0,ctx:null,at:0,src:[],pending:0};
async function ttsInit(){const i=await ttsInfo();if(!i)return;
 const [ms,vs]=await Promise.all(["models","voices"].map(f=>fetch(i.base+"model/"+f+".json").then(r=>r.json())));
 const best=l=>ms.filter(m=>(m.lang||"vi")===l).sort((a,b)=>b.download-a.download)[0],vi=best("vi"),en=best("en");     // the largest model of a language is its best voice (8 bit)
 if(vi)tts.models.vi={model:vi.id,voice:vi.voice||vs[0].id,style:[1,1,1]};if(en)tts.models.en={model:en.id,voice:en.voice,style:[1,0,1]};
 const first=tts.models.vi||tts.models.en;if(!first)return;
 const w=tts.w=new Worker(i.base+"worker.js",{type:"module"});w.onmessage=e=>ttsMsg(e.data);w.onerror=()=>{$("tts").hidden=true;ttsStop();tts.on=false};
 w.postMessage({type:"init",model:first.model,voice:first.voice})}
function ttsMsg(m){if(m.type==="ready"){tts.on=true;$("tts").hidden=false;result();if(tts.models.en&&tts.models.vi)tts.w.postMessage({type:"model",model:tts.models.en.model,voice:tts.models.en.voice});ttsNext();return}
 if(m.type==="error"){console.warn("TTS",m.message);if(tts.busy){tts.busy=false;ttsNext()}return}
 if(m.job!==tts.job)return;
 if(m.type==="audio"){const c=tts.ctx,b=c.createBuffer(1,m.audio.length,RATE);b.copyToChannel(m.audio,0);const n=c.createBufferSource();n.buffer=b;n.connect(c.destination);
  if(tts.at<c.currentTime+.01)tts.at=Math.ceil((c.currentTime+.05)*RATE)/RATE;n.start(tts.at);tts.at+=b.duration;tts.src.push(n);n.onended=()=>{tts.src=tts.src.filter(x=>x!==n)}}
 if(m.type==="done"){tts.busy=false;if(m.first!=null)$("stat").textContent=$("stat").textContent.replace(/ · giọng đọc.*$/,"")+" · giọng đọc sau "+Math.round(m.first)+" ms";
  tts.at+=.25;ttsNext()}}
function ttsNext(){if(!tts.on||tts.busy||!tts.q.length)return;const {text,lang}=tts.q.shift();tts.busy=true;tts.w.postMessage({type:"speak",job:++tts.job,text,...tts.models[lang]})}
// iPhones silence Web Audio when the ring switch is off unless the page says what it plays; "playback" alone would block the microphone.
function ttsAudio(){if(tts.w&&navigator.audioSession)navigator.audioSession.type=listening?"play-and-record":"playback";if(tts.w)(tts.ctx??=new AudioContext({sampleRate:RATE})).resume()}
function say(text,lang,force){if(!tts.w||!tts.models[lang]||!text.trim()||!(force||$("speak").checked))return;ttsAudio();tts.q.push({text,lang});ttsNext();
 if(listening&&!$("phones").checked&&rec&&!rec.done){rec.done=true;try{rec.abort()}catch(err){}}}     // onend waits for the reading to finish
function ttsStop(){tts.q=[];tts.busy=false;tts.job++;if(tts.w)tts.w.postMessage({type:"stop",job:tts.job});for(const n of tts.src)try{n.stop()}catch(err){}tts.src=[];tts.at=0}
const speaking=()=>tts.pending>0||tts.busy||(tts.on&&tts.q.length>0)||!!(tts.ctx&&tts.at>tts.ctx.currentTime);
addEventListener("pointerdown",ttsAudio);addEventListener("keydown",ttsAudio);     // browsers allow sound only after a click or a key
// The recogniser takes its settings when it starts: restart it when they change (onend does that).
$("fast").onchange=$("live").onchange=()=>{if(listening&&rec)try{rec.stop()}catch(err){}};
$("speak").onchange=()=>{if(!$("speak").checked)ttsStop()};
async function go(save,...a){if(save)tts.pending++;try{await translate(save,...a)}finally{if(save)tts.pending--}}
async function translate(save,given,fdir,part){const text=given===undefined?$("src").value:given;if(!text.trim()){$("out").textContent="";$("stat").textContent="";result();return}
 const my=++seq;const j=await mt(text,fdir||dir,width(fdir||dir,text));if(j.error){if(my===seq)$("stat").textContent="Lỗi: "+j.error;return}
 if(save&&j.text){const lang=j.direction==="envi"?"vi":"en";say(j.text,lang);
  const d=document.createElement("div");d.innerHTML="<small></small><br><span></span>";if(tts.models[lang]){const b=document.createElement("button");b.textContent="🔊";b.title="Đọc lại";b.onclick=()=>say(d.querySelector("span").textContent,lang,true);d.append(b)}d.querySelector("small").textContent=text;d.querySelector("span").textContent=j.text;$("hist").prepend(d);$("hist").scrollTop=0;$("hh").hidden=false;if(part)part.el=d;
  if($("src").value===text){$("src").value="";$("clear").hidden=true}}   // a finished turn empties the box (unless the next one has already started)
 if(my!==seq)return;
 last={text,d:fdir||dir};$("out").textContent=j.text;const en2vi=j.direction==="envi";$("tl").textContent="Bản dịch · "+(en2vi?"tiếng Việt":"tiếng Anh");
 $("stat").textContent="Dịch trong "+Math.round(j.ms)+" ms · "+(width(fdir||dir,text)>1?"beam 4":"greedy")+(j.sentences>1?" · "+j.sentences+" câu":"");$("stat").title=j.tokens+" token";result(en2vi?"vi":"en")}
// The buttons under the translation, and the one that empties the input box.
let lang="vi";
function result(l){if(l)lang=l;const has=!!$("out").textContent;$("copy").hidden=!has;$("replay").hidden=!(has&&tts.on&&tts.models[lang]);$("copy").textContent="Sao chép"}
$("copy").onclick=()=>navigator.clipboard.writeText($("out").textContent).then(()=>{$("copy").textContent="Đã chép"});
$("replay").onclick=()=>say($("out").textContent,lang,true);
$("clear").onclick=()=>{clearTimeout(idle);clearTimeout(timer);$("src").value="";$("clear").hidden=true;$("src").focus()};
$("hclear").onclick=()=>{$("hist").textContent="";$("hh").hidden=true};
// The titles of the two boxes follow the chosen direction.
function srcTitle(){const e=dir==="envi";$("sl").textContent=e?"Tiếng Anh":"Tiếng Việt";$("tl").textContent="Bản dịch · "+(e?"tiếng Việt":"tiếng Anh")}
// Microphone: the browser's own speech recognition. It keeps listening (and is restarted when the browser ends it after a pause)
// until the button is pressed again. The words appear as they are heard; the translation is made once per finished utterance.
// The browser's recogniser has to be given one language: it listens for the source language of the chosen direction, and
// changing the direction while it is on restarts it in the other language.
const SR=window.SpeechRecognition||window.webkitSpeechRecognition;let rec=null,listening=false,micLang="en-US";
function micUI(){$("mic").textContent=listening?"■ Dừng":"🎤 Nói";$("mic").classList.toggle("rec",listening);
 $("ml").textContent=listening?"đang nghe "+(micLang==="vi-VN"?"tiếng Việt":"tiếng Anh"):"";$("ml").classList.toggle("on",listening);srcTitle()}
// The browser takes a second or more of silence before it calls an utterance finished, which is too slow for talking by
// turns. So the page ends the utterance itself: when the words heard so far have not changed for QUIET ms, they are translated
// at once. The recogniser is NOT restarted for that (a restart leaves a gap in which speech is lost): it keeps running. Every
// utterance is followed by the number the browser gives it (r.seg): the words already translated are skipped by count inside
// that utterance only, and when the browser's own final text for it arrives, it replaces the early text if the words differ.
// A pause inside a sentence must not cut it: the wait is longer when the last word cannot end one ("because", "nhưng"), and
// when a cut is costly because the loudspeaker will then speak and stop the microphone.
const QUIET=700,words=t=>t.split(/\\s+/).filter(Boolean),key=t=>words(t.toLowerCase().replace(/[^\\p{L}\\p{N}\\s]/gu,"")).join(" ");
const OPEN_END=/(?:^| )(?:and|or|but|so|because|if|that|than|the|a|an|to|of|in|on|at|for|with|from|about|my|your|his|her|our|their|is|are|am|was|were|i|um|uh|và|hoặc|hay|nhưng|mà|thì|là|vì|nếu|của|cho|với|để|đến|từ|ở|một|những|các|đang|sẽ|rất|ờ|ừm)$/;
const quietFor=t=>QUIET+(OPEN_END.test(key(t))?800:0)+(tts.on&&$("speak").checked&&!$("phones").checked?300:0);
// Chrome on Android repeats what it already heard in later results, marks guesses as final (confidence 0), and is reliable
// only with one utterance per session.
const ANDROID=/Android/i.test(navigator.userAgent),isFinal=x=>x.isFinal&&!(ANDROID&&x[0].confidence===0);
const join=(a,b)=>ANDROID&&a.length&&(key(b.join(" "))+" ").startsWith(key(a.join(" "))+" ")?b:a.concat(b);
const SR_ERR={"network":"không kết nối được dịch vụ nhận dạng giọng nói của trình duyệt (Brave chặn dịch vụ này: hãy dùng Chrome, Edge hoặc Safari)","not-allowed":"trang chưa được phép dùng micro","service-not-allowed":"trình duyệt không cho dùng nhận dạng giọng nói","audio-capture":"không tìm thấy micro","language-not-supported":"trình duyệt không hỗ trợ ngôn ngữ này"};
// One recognition session at a time. A phone fails (and then keeps failing) when a session is started while the one before it is
// still shutting down, above all in another language: the old one is aborted and waited for, and on an iPhone a change of language
// gets a short rest. Failed sessions are retried more slowly, and not for ever. An automatic restart keeps the status line as it is.
let live=null,ended={at:0,lang:""},fails=0;
const IOS=/iP(hone|ad|od)/.test(navigator.userAgent)||(navigator.platform==="MacIntel"&&navigator.maxTouchPoints>1);
function release(r){if(live===r){live=null;ended={at:Date.now(),lang:r.lang}}}
function startRec(again){clearTimeout(startRec.wait);const later=ms=>{startRec.wait=setTimeout(()=>{if(listening)startRec(again)},ms)};
 if(!$("phones").checked&&speaking()){clearTimeout(tts.wait);tts.wait=setTimeout(()=>{if(listening)startRec(again)},100);$("ml").textContent="🔊 Đang đọc, micro tạm nghỉ";return}
 if(live){if(!live.dying){live.dying=Date.now();live.flush();live.done=true;try{live.abort()}catch(err){}}
  if(Date.now()-live.dying<1500)return later(100);release(live)}
 const rest=IOS&&ended.lang&&ended.lang!==micLang?ended.at+700-Date.now():0;if(rest>0){if(!again)micUI();return later(rest)}
 if(!again)micUI();const r=new SR();rec=r;const t0=Date.now();let heard=false,why="";r.lang=micLang;r.continuous=!ANDROID;const fast=$("fast").checked;r.interimResults=fast||$("live").checked;/* whole sentences: no guesses asked for */r.seg={};const d=r.lang==="en-US"?"envi":"vien",name=micLang==="vi-VN"?"tiếng Việt":"tiếng Anh";
 if(!again)$("ml").textContent="đang bật micro…";
 const commit=(i,t)=>{clearTimeout(r.quiet);r.pending=null;if(r.done||!t)return;const g=r.seg[i]??={n:0,parts:[]},part={text:t};g.n+=words(t).length;g.parts.push(part);
  clearTimeout(timer);$("src").value=t;part.done=go(true,t,d,part)};
 // The browser's final text of an utterance has the whole sentence as context (and words it changed its mind about). If the
 // utterance was cut at a pause, or the words differ, it is translated again as one sentence: the first history entry is
 // corrected in place and the other pieces are removed.
 const merge=async(parts,t)=>{await Promise.all(parts.map(p=>p.done));const kept=parts.filter(p=>p.el);if(!kept.length)return;
  const j=await mt(t,d,width(d,t));if(j.error||!j.text)return;const newest=kept.some(p=>p.el===$("hist").firstChild),el=kept[0].el;
  el.querySelector("small").textContent=t;el.querySelector("span").textContent=j.text;el.classList.add("fixed");for(const p of kept.slice(1))if(p.el!==el)p.el.remove();
  if(newest){$("out").textContent=j.text;result(d==="envi"?"vi":"en")}};
 const final=(i,w)=>{const g=r.seg[i];if(g&&g.fin)return;clearTimeout(r.quiet);r.pending=null;if(!g){commit(i,w.join(" "));if(r.seg[i])r.seg[i].fin=true;return}
  g.fin=true;const differs=key(w.slice(0,g.n).join(" "))!==key(g.parts.map(p=>p.text).join(" ")),rest=w.slice(g.n).join(" ");
  if(rest)commit(i,rest);if(g.parts.length>1||differs)merge(g.parts.slice(),w.join(" "))};
 r.onstart=()=>{if(rec===r)$("ml").textContent="đang nghe "+name};
 r.onspeechstart=()=>{heard=true;if(rec===r)$("ml").textContent="đang nghe "+name+" · có tiếng nói"};
 r.onspeechend=()=>{if(rec===r)$("ml").textContent="đang nghe "+name};
 r.onresult=e=>{heard=true;if(r.done)return;const R=e.results;
  for(let i=e.resultIndex;i<R.length;i++)if(isFinal(R[i]))final(i,words(R[i][0].transcript));
  let p=0;while(p<R.length&&isFinal(R[p]))p++;if(p>=R.length)return;      // what is still being said: every result that is not final yet, joined
  let w=[];for(let i=p;i<R.length;i++)w=join(w,words(R[i][0].transcript));
  const g=r.seg[p],text=w.slice(g?g.n:0).join(" ");if(!text)return;
  $("src").value=text;if($("live").checked){clearTimeout(timer);timer=setTimeout(()=>go(false,undefined,d),150)}
  clearTimeout(r.quiet);r.pending=[p,text];if(fast)r.quiet=setTimeout(()=>commit(p,text),quietFor(text))};      // else only the final text is translated
 r.onerror=e=>{why=e.error;if(e.error==="no-speech"||e.error==="aborted")return;       // both are normal: a silence, or the page's own restart
  $("stat").textContent="Micro: "+(SR_ERR[e.error]||e.error)+".";listening=false;micUI()};
 r.flush=()=>{if(r.pending)commit(...r.pending)};      // the session ended before the browser made the words final: keep them
 r.onend=()=>{release(r);r.flush();if(!listening||rec!==r)return;fails=why&&!heard&&!r.done&&Date.now()-t0<1500?fails+1:0;
  if(fails>=6){listening=false;fails=0;micUI();$("stat").textContent="Micro: máy không bật được nhận dạng giọng nói ("+why+", "+r.lang+"). Thử lại, hoặc dùng nút micro trên bàn phím.";return}
  clearTimeout(startRec.wait);startRec.wait=setTimeout(()=>{if(listening&&rec===r)startRec(true)},fails?900:50)};
 if(navigator.audioSession)navigator.audioSession.type="play-and-record";try{r.start();live=r}catch(err){$("stat").textContent="Micro: không bật được ("+err.message+"), đang thử lại…";setTimeout(()=>{if(listening&&rec===r)startRec(true)},300)}}
function stopRec(){clearTimeout(tts.wait);clearTimeout(startRec.wait);if(rec){const r=rec;clearTimeout(r.quiet);r.onend=()=>{release(r);r.flush()};try{r.stop()}catch(err){}}}
$("mic").onclick=()=>{if(!SR){$("stat").textContent="Trình duyệt này không có nhận dạng giọng nói. Hãy dùng Chrome, Edge hoặc Safari.";return}
 listening=!listening;fails=0;micUI();if(listening)startRec();else stopRec()};
micUI();
// Typing: the sentence is translated once, when it is finished: on Enter, or by itself after a 1 second pause (saved to the
// history, box emptied). "Xem trước" also shows a translation of the unfinished text, which can change as more is typed.
let idle=null;
$("src").addEventListener("input",()=>{$("clear").hidden=!$("src").value;clearTimeout(idle);idle=setTimeout(()=>{if($("auto").checked&&$("src").value.trim())go(true)},1000);
 if(!$("live").checked)return;clearTimeout(timer);timer=setTimeout(()=>go(false),250)});
$("src").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();clearTimeout(idle);clearTimeout(timer);go(true)}});
ttsInit();
</script></body></html>"""

def tts_folder(site):
    """The current release folder inside a built Flash-TTS page, or None. Read on every request, so a new build is picked up."""
    try: d = Path(site) / json.loads((Path(site) / "version.json").read_text()); return d if (d / "worker.js").exists() else None
    except (OSError, ValueError): return None

def make_handler(T, site=""):
    class H(BaseHTTPRequestHandler):
        def send(s, code, body, ctype):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            s.send_response(code); s.send_header("Content-Type", ctype if isinstance(body, bytes) else ctype + "; charset=utf-8")
            s.send_header("Content-Length", str(len(b))); s.send_header("Cache-Control", "no-store"); s.end_headers(); s.wfile.write(b)
        def do_GET(s):
            if s.path == "/": s.send(200, PAGE, "text/html")
            elif s.path == "/info": s.send(200, json.dumps({"name": T.name, "size_mb": round(T.size_mb, 1), "threads": T.threads, "compute_type": T.tr.compute_type, "ct2": ctranslate2.__version__}), "application/json")
            elif s.path == "/tts" and (d := tts_folder(site)): s.send(200, json.dumps({"base": f"/tts/{d.name}/"}), "application/json")
            elif s.path.startswith("/tts/"):
                root = Path(site).resolve(); f = (root / s.path[5:].split("?")[0]).resolve()
                if site and f.is_relative_to(root) and f.is_file():
                    kind = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}.get(f.suffix) or mimetypes.guess_type(f.name)[0]
                    s.send(200, f.read_bytes(), kind or "application/octet-stream")
                else: s.send(404, "not found", "text/plain")
            else: s.send(404, "not found", "text/plain")
        def do_POST(s):
            if s.path != "/translate": return s.send(404, "not found", "text/plain")
            try:
                q = json.loads(s.rfile.read(min(int(s.headers.get("Content-Length", 0)), 200_000)))
                r = T.translate(str(q.get("text", ""))[:20_000], q.get("direction", "auto"), 4 if q.get("beam") == 4 else 1)
                s.send(200, json.dumps(r, ensure_ascii=False), "application/json")
            except Exception as e:
                s.send(400, json.dumps({"error": str(e)}), "application/json")
        def log_message(s, *a): pass
    return H

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder"); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tts", default=str(Path(__file__).resolve().parents[2] / "chotu-tts/out/web"), help='built Flash-TTS page; "" = no speech')
    a = ap.parse_args(); T = Translator(a.folder, a.threads)
    print(f"Alpha-Trans {T.name} ({T.size_mb:.1f} MB, {T.tr.compute_type}, {a.threads} threads): http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(T, a.tts)).serve_forever()

if __name__ == "__main__":
    main()
