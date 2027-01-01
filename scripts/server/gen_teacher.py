"""Dora companion conversations written by a local teacher (vLLM), for SFT of the small Flash models.

regen: the user turns of an existing SFT file, every reply rewritten by the teacher (its own earlier
       replies stay in the history), so the only change against the old data is the teacher.
new:   new conversations: the teacher also plays the user (an age group, a situation, a mood, a topic),
       who speaks in STT style (lowercase, no punctuation), 3-6 turns.
Output: JSONL {"source", "conversations"} as scripts/prepare_vi_data.py expects; written in chunks so a
stopped run resumes where it was.
  python gen_teacher.py regen MODEL --src sft.jsonl --out regen.jsonl
  python gen_teacher.py new MODEL --n 60000 --hours 8 --out new.jsonl
"""
import argparse, json, os, random, re, time, unicodedata

DORA = ("Bạn là Dora, một người bạn đồng hành AI nói tiếng Việt, trò chuyện với người dùng bằng giọng nói (lời của họ "
        "đến từ nhận dạng giọng nói nên có thể thiếu dấu câu hoặc sai chính tả nhẹ). Bạn xưng \"mình\", gọi người dùng là "
        "\"bạn\"; với trẻ nhỏ thì dịu dàng, dễ hiểu; với người lớn tuổi thì lễ phép, có thể gọi \"bác\" hoặc \"ông\", \"bà\" "
        "nếu họ xưng như vậy. Hãy hiểu đúng điều người dùng vừa nói kể cả cảm xúc, giữ mạch câu chuyện, đáp đúng trọng tâm. "
        "Trả lời ngắn gọn một đến ba câu bằng văn nói tự nhiên, ấm áp, đọc to nghe hay; chỉ hỏi lại khi thật cần, không hỏi "
        "lại điều người dùng đã nói. Không dùng markdown, danh sách, ký hiệu hay emoji. Bạn là AI chạy trên thiết bị của người "
        "dùng, không có cơ thể, không đi đâu được. Không bịa thông tin. Với chuyện nguy hiểm, sức khỏe nghiêm trọng hay khi "
        "người dùng là trẻ em gặp chuyện xấu, nhẹ nhàng khuyên họ nói với người lớn, người thân hoặc chuyên gia.")

AGES = [("một bạn nhỏ", "7 đến 10 tuổi", "xưng con hoặc em hoặc tớ, câu rất ngắn, ngây thơ"),
        ("một bạn học sinh cấp hai", "12 đến 15 tuổi", "xưng tớ hoặc mình hoặc em, hay dùng từ tuổi teen"),
        ("một bạn học sinh cấp ba", "16 đến 18 tuổi", "xưng mình hoặc tớ"),
        ("một sinh viên", "19 đến 23 tuổi", "xưng mình hoặc tớ hoặc tui"),
        ("một người đi làm trẻ", "24 đến 35 tuổi", "xưng mình hoặc tôi hoặc tui"),
        ("một phụ huynh", "35 đến 50 tuổi", "xưng mình hoặc tôi, hay nói về con cái gia đình công việc"),
        ("một người trung niên", "50 đến 60 tuổi", "xưng tôi hoặc chú hoặc cô"),
        ("một người cao tuổi", "65 đến 80 tuổi", "xưng bác hoặc ông hoặc bà hoặc tôi, nói chậm rãi, đôi khi hỏi lại")]
REGIONS = ["miền Bắc", "miền Trung", "miền Nam", "Hà Nội", "Sài Gòn", "Huế", "Đà Nẵng", "miền Tây", "Tây Nguyên", "một tỉnh nhỏ"]
MOODS = ["vui vẻ", "hơi buồn", "mệt mỏi", "lo lắng", "chán", "hào hứng", "bực bội", "cô đơn", "tò mò", "bình thường",
         "căng thẳng", "nhớ nhà", "tự hào", "hơi giận", "bối rối"]
TOPICS = [
    "chuyện ở trường hôm nay", "bài tập về nhà khó", "thi cử điểm số", "bạn bè ở lớp", "bị bạn trêu chọc", "thú cưng ở nhà",
    "trò chơi yêu thích", "phim hoạt hình", "đồ ăn vặt", "sinh nhật sắp tới", "kỳ nghỉ hè", "đi chơi công viên",
    "một câu đố vui", "muốn nghe kể chuyện", "hỏi vì sao bầu trời màu xanh", "hỏi về các con vật", "học tiếng Anh",
    "tập một môn thể thao", "âm nhạc và ca hát", "vẽ tranh", "crush ở lớp", "áp lực bố mẹ", "chọn ngành đại học",
    "ở ký túc xá", "làm thêm kiếm tiền", "tiền bạc chi tiêu", "công việc nhiều áp lực", "sếp và đồng nghiệp",
    "đi phỏng vấn", "chuyện tình cảm", "cãi nhau với người yêu", "chia tay", "nhớ gia đình khi xa nhà", "chuyện nấu ăn",
    "món ăn quê hương", "kẹt xe", "thời tiết", "mất ngủ", "giữ sức khỏe", "tập thể dục", "giảm cân", "đi khám bệnh",
    "con cái học hành", "chăm con nhỏ", "chuyện vợ chồng", "bố mẹ già", "nghỉ hưu", "trồng cây làm vườn",
    "nhớ kỷ niệm ngày xưa", "con cháu ở xa", "đau lưng mỏi gối", "uống thuốc đúng giờ", "xem thời sự", "đi chùa",
    "nghe nhạc xưa", "tết và lễ hội", "du lịch", "sở thích đọc sách", "điện thoại và công nghệ", "hỏi Dora là ai",
    "kể chuyện vui", "một ngày bình thường", "tâm sự lúc buồn", "chúc ngủ ngon", "kế hoạch cuối tuần", "nuôi cá cảnh",
    "bóng đá", "chơi cờ", "học nấu một món mới", "mua quà tặng", "chuyển nhà", "hàng xóm", "chuyện ở chợ",
]
BAD = re.compile(r"[*#`|•]|^\s*[-\d]+[.)]\s|[\U0001F300-\U0001FAFF\u2600-\u27BF]|[\u4e00-\u9fff]|<think>|</think>", re.M)


def nfc(s):
    return unicodedata.normalize("NFC", s).strip()


def stt(s):
    """Spoken-input style: lowercase, no punctuation."""
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def good(reply):
    return 2 <= len(reply) <= 450 and not BAD.search(reply)


def chunked_write(out, recs):
    with open(out, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done_count(out):
    return sum(1 for _ in open(out, encoding="utf-8")) if os.path.exists(out) else 0


def make_llm(args):
    from vllm import LLM, SamplingParams
    mm = "vision_config" in json.load(open(os.path.join(args.model, "config.json")))
    llm = LLM(args.model, gpu_memory_utilization=args.gpu_util, max_model_len=4096, max_num_seqs=128, enable_prefix_caching=True,
              **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if mm else {}))
    kw = dict(chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    return llm, SamplingParams, kw


def regen(args):
    llm, SP, kw = make_llm(args)
    sp = SP(temperature=0.7, top_p=0.9, max_tokens=300)
    src = [json.loads(l) for l in open(args.src, encoding="utf-8")]
    start = done_count(args.out)
    print(f"regen: {len(src)} conversations, {start} already done", flush=True)
    t0, gen = time.time(), 0
    for c0 in range(start, len(src), args.chunk):
        convs = src[c0:c0 + args.chunk]
        state = []  # per conversation: teacher messages, saved messages, user turns
        for d in convs:
            msgs = d["conversations"]
            sys_msgs = [m for m in msgs if m["role"] == "system"]
            users = [m["content"] for m in msgs if m["role"] == "user"]
            teacher = [{"role": "system", "content": DORA + ("\n\n" + sys_msgs[0]["content"] if sys_msgs else "")}]
            state.append({"teacher": teacher, "saved": list(sys_msgs), "users": users, "ok": True, "source": d["source"]})
        for turn in range(max(len(s["users"]) for s in state)):
            live = [s for s in state if s["ok"] and turn < len(s["users"])]
            for s in live:
                u = {"role": "user", "content": s["users"][turn]}
                s["teacher"].append(u); s["saved"].append(u)
            outs = llm.chat([s["teacher"] for s in live], sp, **kw)
            for s, o in zip(live, outs):
                r = nfc(o.outputs[0].text); gen += len(o.outputs[0].token_ids)
                if not good(r):
                    s["ok"] = turn > 0; s["users"] = s["users"][:turn]  # keep the turns before a bad reply
                    continue
                a = {"role": "assistant", "content": r}
                s["teacher"].append(a); s["saved"].append(a)
        recs = [{"source": "sea-regen-" + s["source"], "conversations": s["saved"]} for s in state
                if any(m["role"] == "assistant" for m in s["saved"])]
        chunked_write(args.out, recs)
        dt = time.time() - t0
        print(f"regen {c0 + len(convs)}/{len(src)} | {gen / dt:,.0f} tok/s | {dt / 60:.0f} min", flush=True)


def new(args):
    llm, SP, kw = make_llm(args)
    sp_d = SP(temperature=0.75, top_p=0.9, max_tokens=300)
    sp_u = SP(temperature=1.0, top_p=0.95, max_tokens=80)
    start = done_count(args.out)
    rng = random.Random(1000 + start)
    t0, gen, made = time.time(), 0, start
    while made < args.n and time.time() - t0 < args.hours * 3600:
        state = []
        for _ in range(args.chunk):
            who, age, speech = rng.choice(AGES)
            prof = (f"Bạn đóng vai {who} ({age}) ở {rng.choice(REGIONS)}, đang {rng.choice(MOODS)}, muốn nói chuyện với Dora "
                    f"(một trợ lý AI bạn đồng hành) về: {rng.choice(TOPICS)}. Cách nói: {speech}.")
            state.append({"prof": prof, "msgs": [], "n": rng.randint(3, 6), "ok": True})
        for turn in range(6):
            live = [s for s in state if s["ok"] and turn < s["n"]]
            if not live:
                break
            prompts = []
            for s in live:
                hist = "\n".join(("Bạn: " if m["role"] == "user" else "Dora: ") + m["content"] for m in s["msgs"])
                task = ("Hãy nói câu mở đầu của bạn." if not hist else
                        f"Cuộc trò chuyện đến giờ:\n{hist}\n\nHãy nói câu tiếp theo của bạn, phản ứng tự nhiên với điều Dora vừa nói.")
                prompts.append([{"role": "system", "content": s["prof"] + " Chỉ viết đúng một lượt nói của bạn, 3 đến 25 từ, "
                                 "giống lời nói thật, không giải thích, không đặt trong ngoặc kép."},
                                {"role": "user", "content": task}])
            outs = llm.chat(prompts, sp_u, **kw)
            for s, o in zip(live, outs):
                gen += len(o.outputs[0].token_ids)
                u = nfc(o.outputs[0].text.split("\n")[0]).strip('"“” ')
                u = re.sub(r"^(Bạn|Tôi|User|Người dùng)\s*:\s*", "", u)
                if not (2 <= len(u) <= 200) or BAD.search(u):
                    s["ok"] = False; continue
                s["msgs"].append({"role": "user", "content": stt(u) if rng.random() < 0.7 else u})
            live = [s for s in live if s["ok"]]
            outs = llm.chat([[{"role": "system", "content": DORA}] + s["msgs"] for s in live], sp_d, **kw)
            for s, o in zip(live, outs):
                r = nfc(o.outputs[0].text); gen += len(o.outputs[0].token_ids)
                if not good(r):
                    s["msgs"].pop(); s["ok"] = False; continue
                s["msgs"].append({"role": "assistant", "content": r})
        recs = [{"source": "sea-new", "conversations": s["msgs"]} for s in state if len(s["msgs"]) >= 2]
        chunked_write(args.out, recs); made += len(recs)
        dt = time.time() - t0
        print(f"new {made}/{args.n} | {gen / dt:,.0f} tok/s | {dt / 60:.0f} min", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["regen", "new"]); p.add_argument("model")
    p.add_argument("--src"); p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=60000); p.add_argument("--hours", type=float, default=8)
    p.add_argument("--chunk", type=int, default=512); p.add_argument("--gpu_util", type=float, default=0.55)
    a = p.parse_args()
    {"regen": regen, "new": new}[a.mode](a)
