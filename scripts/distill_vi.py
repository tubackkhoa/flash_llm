"""
Sequence-level distillation for the Vietnamese companion (PERSONA in prepare_vi_data.py): a Qwen3 teacher (Apache-2.0,
run locally with mlx-lm) rewrites the assistant replies of dataset/vi/sft.jsonl in clean,
natural, concise Vietnamese; MiniMind-Flash is then fine-tuned on the result. No logits are
needed, so teacher and student can use different tokenizers.

    # a teacher behind an OpenAI-compatible API: --teacher api:MODEL (LLM_API_BASE / LLM_API_KEY in the
    # environment), e.g. set -a; . ~/.config/minimind/llm.env; set +a
    # 1. compare teachers on a few prompts (speed + quality)
    python scripts/distill_vi.py try --teacher mlx-community/Qwen3-4B-Instruct-2507-4bit
    # 2. generate replies (resumable: rerun to continue; stops after --minutes)
    python scripts/distill_vi.py generate --teacher mlx-community/Qwen3-4B-Instruct-2507-4bit --minutes 120
    # 2b. greetings, feelings and everyday chat: user messages and replies both by the teacher
    python scripts/distill_vi.py smalltalk
    # 2c. multi-turn conversations started from the small-talk messages
    python scripts/distill_vi.py dialogues
    # 2d. retrieval-style chats (passage in the system prompt, see prepare_vi_data.rag_system)
    python scripts/distill_vi.py rag
    # 3. filter + mix -> dataset/vi/distill/sft.jsonl, then pack it for training
    python scripts/distill_vi.py build
    python scripts/prepare_vi_data.py tokenize --skip_pretrain --sft_file dataset/vi/distill/sft.jsonl --sft_out dataset/vi/distill
    python trainer/train_flash.py --mode sft --init out/flash_pretrain_small.pth --data_dir dataset/vi/distill --name flash_distill_small

Which prompts: the first user turn of the instruction and chat sources (vi-alpaca, chat-alpaca,
chatting), in a fixed random order so any prefix of the run is a random sample. Role-play and
persona conversations are kept as they are (character voices; identity answers).
"""

import argparse
import glob
import itertools
import json
import os
import random
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_vi_data import NAME, PERSONA, RAG_HEADER, nfc, rag_system, rename_persona  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset", "vi")
OUT = os.path.join(DATA, "distill")
TEACHER_OUT = os.path.join(OUT, "teacher.jsonl")

TEACHER_SYSTEM = (
    f"Bạn là {NAME}, một người bạn đồng hành AI thân thiện, ấm áp và tinh tế. "
    "Luôn trả lời hoàn toàn bằng tiếng Việt tự nhiên, đúng chính tả và ngữ pháp; xưng \"mình\" và gọi người dùng là \"bạn\". "
    "Trả lời chính xác, đi thẳng vào ý chính và ngắn gọn (thường 2-5 câu, dưới 80 từ). "
    "Câu trả lời sẽ được đọc thành giọng nói, nên hãy viết đúng như khi nói chuyện: không dùng markdown, ký hiệu đặc biệt, "
    "emoji, gạch đầu dòng, đánh số, bảng hay code; cần liệt kê thì nói thành câu (thứ nhất…, thứ hai…, ngoài ra…); "
    "được hỏi về code hay công thức thì giải thích bằng lời. "
    "Không dùng chữ Trung Quốc. Nếu không chắc chắn hoặc không biết, hãy nói thật thay vì bịa ra."
)
SOURCES = ("vi-alpaca", "chat-alpaca", "chatting")
TRY_PROMPTS = [
    "Bạn là ai?",
    "Tại sao bầu trời có màu xanh?",
    "Hôm nay mình buồn quá, chẳng muốn làm gì cả.",
    "Giải thích quá trình cơ bản của quang hợp",
    "Gợi ý một số món ăn nổi tiếng của Việt Nam",
    "Hãy viết một hàm Python tính dãy Fibonacci",
    "Nếu ngày mai trời mưa, tôi nên chuẩn bị gì khi ra ngoài?",
    "So sánh ưu và nhược điểm của mèo và chó khi nuôi làm thú cưng",
]
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
VI_CHARS = re.compile(r"[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]", re.I)


class ApiTeacher:
    """OpenAI-compatible endpoints used as the teacher: --teacher api:MODEL answers without a
    reasoning phase, api:MODEL@low (or @high) lets it reason first at that effort. The endpoint
    comes from LLM_API_BASE / LLM_API_KEY in the environment; more can be given as LLM_API_BASE_2,
    LLM_API_KEY_2 (and LLM_API_MODEL_2 if that one names the model differently), _3, ... Requests
    take the endpoints in turn, and a rate-limited request is retried on the next one."""

    def __init__(self, spec):
        from openai import OpenAI
        self.model, _, self.effort = spec.partition("@")
        self.endpoints = [
            (OpenAI(base_url=os.environ["LLM_API_BASE" + s], api_key=os.environ["LLM_API_KEY" + s], max_retries=0,
                    timeout=180), os.environ.get("LLM_API_MODEL" + s, self.model))
            for s in [""] + [f"_{i}" for i in range(2, 10)] if os.environ.get("LLM_API_BASE" + s)]
        self.turn = itertools.count()
        self.lock = threading.Lock()
        self.rested_until = [0.0] * len(self.endpoints)  # a rate-limited endpoint rests a while
        self.strikes = [0] * len(self.endpoints)
        # requests that still fail after the retries go to this local model (LLM_FALLBACK="" turns it off)
        self.fallback = os.environ.get("LLM_FALLBACK", "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.local = None
        print(f"API teacher: {len(self.endpoints)} endpoint(s): "
              + ", ".join(f"{c.base_url.host} ({m})" for c, m in self.endpoints), flush=True)

    def pick(self):
        """The next endpoint in turn that is not resting; if all are, the one that is free soonest.
        Returns (index, seconds to wait first)."""
        with self.lock:
            now, n = time.time(), len(self.endpoints)
            for _ in range(n):
                i = next(self.turn) % n
                if self.rested_until[i] <= now:
                    return i, 0.0
            i = min(range(n), key=self.rested_until.__getitem__)
            return i, self.rested_until[i] - now

    def rate_limited(self, i):
        with self.lock:
            self.strikes[i] += 1
            self.rested_until[i] = time.time() + min(120, 2 ** min(self.strikes[i], 7)) * (0.5 + random.random())

    def served(self, i):
        self.strikes[i] = 0


def load_teacher(name):
    if name.startswith("api:"):
        return ApiTeacher(name[4:]), None
    from mlx_lm import load
    model, tok = load(name)
    return model, tok


def messages_for(user, system=None):
    """user: one message, a whole conversation (list of {role, content}), or a dict with its own
    "system" and "messages"."""
    if isinstance(user, dict):
        system, user = user["system"], user["messages"]
    turns = user if isinstance(user, list) else [{"role": "user", "content": user}]
    return [{"role": "system", "content": system or TEACHER_SYSTEM}] + turns


def encode(tok, user, system=None):
    msgs = messages_for(user, system)
    try:  # Qwen3 hybrid models: answer directly, without a <think> block
        return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True)


def run_batch(model, tok, items, max_tokens, batch_size, deadline=None, on_done=None, system=None, temp=0.7):
    """items: list of (key, user text or conversation). Calls on_done(key, text, finish_reason) as replies
    finish; stops early (dropping unfinished replies) once time.time() > deadline. With an
    ApiTeacher, batch_size is the number of requests in flight."""
    if isinstance(model, ApiTeacher):
        return run_api(model, items, max_tokens, batch_size, deadline, on_done, system, temp)
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler
    gen = BatchGenerator(model, stop_tokens=[[t] for t in tok.eos_token_ids],
                         sampler=make_sampler(temp=temp, top_p=0.95 if temp > 0.9 else 0.8, top_k=50 if temp > 0.9 else 20),
                         completion_batch_size=batch_size, prefill_batch_size=8)
    uids = gen.insert([encode(tok, u, system) for _, u in items], [max_tokens] * len(items))
    key_of = dict(zip(uids, (k for k, _ in items)))
    toks = {u: [] for u in uids}
    n_tok = 0
    try:
        while responses := gen.next_generated():
            for r in responses:
                if r.finish_reason != "stop":
                    toks[r.uid].append(r.token)
                    n_tok += 1
                if r.finish_reason is not None and on_done:
                    on_done(key_of[r.uid], tok.decode(toks.pop(r.uid)), r.finish_reason)
            if deadline and time.time() > deadline:
                break
    finally:
        gen.close()
    return n_tok


def run_api(t, items, max_tokens, workers, deadline, on_done, system, temp):
    """Same contract as run_batch, over HTTP. Failed requests are reported and skipped (no
    on_done), so a resumable command retries them on its next run."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    extra = {"reasoning_effort": t.effort} if t.effort else {"thinking": {"type": "disabled"}}

    def call(u):
        if deadline and time.time() > deadline:
            return None
        for attempt in range(8):
            try:
                i, wait = t.pick()
                if wait > 0:
                    time.sleep(wait)
                client, model = t.endpoints[i]
                r = client.chat.completions.create(
                    model=model, messages=messages_for(u, system), temperature=temp,
                    top_p=0.95 if temp > 0.9 else 0.8, max_tokens=max_tokens + (1024 if t.effort else 0), extra_body=extra)
                t.served(i)
                break
            except Exception as e:  # noqa: BLE001 - network / server errors: skip, retried on a later run
                client_error = "Error code: 4" in str(e) and "Error code: 429" not in str(e)  # bad request: won't improve
                if client_error or attempt == 7 or (deadline and time.time() > deadline):
                    return "error", str(e)[:160]
                # rate limited, connection or server error: rest that endpoint, retry (on another one if there is one)
                t.rate_limited(i)
                if len(t.endpoints) == 1:
                    time.sleep(min(60, 3 * 2 ** attempt) * (0.5 + random.random()))
        ch = r.choices[0]
        return ch.message.content or "", "stop" if ch.finish_reason == "stop" else "length", r.usage.completion_tokens

    n_tok, failed = 0, []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(call, u): (k, u) for k, u in items}
        for f in as_completed(futs):
            res = f.result()
            if res is None:
                continue
            if res[0] == "error":
                failed.append(futs[f])
                if len(failed) <= 3:
                    print(f"request failed: {res[1]}", flush=True)
                continue
            n_tok += res[2]
            if on_done:
                on_done(futs[f][0], res[0], res[1])
    if failed:
        print(f"{len(failed)} of {len(items)} requests failed"
              + (f", answering them with {t.fallback}" if t.fallback else ""), flush=True)
        if t.fallback:  # the local model answers what the API could not
            if t.local is None:
                t.local = load_teacher(t.fallback)
            n_tok += run_batch(*t.local, failed, max_tokens, 32, deadline, on_done, system, temp)
    return n_tok


def cmd_try(args):
    model, tok = load_teacher(args.teacher)
    out = {}
    t = time.time()
    n = run_batch(model, tok, list(enumerate(TRY_PROMPTS)), args.max_tokens, args.batch_size,
                  on_done=lambda k, text, why: out.__setitem__(k, (text, why)))
    dt = time.time() - t
    for i, q in enumerate(TRY_PROMPTS):
        text, why = out[i]
        print(f"\n### {q}\n{text.strip()}\n[{why}]")
    print(f"\n{args.teacher}: {n} tokens in {dt:.1f}s = {n / dt:.0f} tok/s with batch {args.batch_size}")


def prompts():
    """(line number, source, first user turn) for the sources to distill, in a fixed random order."""
    rows = []
    with open(os.path.join(DATA, "sft.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["source"] in SOURCES:
                user = next(m["content"] for m in r["conversations"] if m["role"] == "user")
                rows.append((i, r["source"], user))
    random.Random(0).shuffle(rows)
    return rows


def cmd_generate(args):
    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(TEACHER_OUT):
        with open(TEACHER_OUT, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [p for p in prompts() if p[0] not in done][: max(0, args.limit - len(done)) if args.limit else None]
    print(f"{len(done)} replies already generated, {len(todo)} to go (teacher {args.teacher})", flush=True)
    if not todo:
        return
    model, tok = load_teacher(args.teacher)
    meta = {p[0]: p for p in todo}
    deadline = time.time() + args.minutes * 60
    t0, n_done, n_tok = time.time(), 0, 0
    with open(TEACHER_OUT, "a", encoding="utf-8") as f:
        def on_done(key, text, why):
            nonlocal n_done
            _, src, user = meta[key]
            f.write(json.dumps({"id": key, "source": src, "user": user, "reply": text, "finish": why,
                                "teacher": args.teacher}, ensure_ascii=False) + "\n")
            f.flush()
            n_done += 1

        for s in range(0, len(todo), args.chunk):
            if time.time() > deadline:
                break
            chunk = [(p[0], p[2]) for p in todo[s: s + args.chunk]]
            n_tok += run_batch(model, tok, chunk, args.max_tokens, args.batch_size, deadline, on_done)
            el = time.time() - t0
            print(f"{len(done) + n_done} replies ({n_done} this run), {n_tok / el:.0f} tok/s, "
                  f"{el / 60:.1f} min", flush=True)
    print(f"done: {len(done) + n_done} replies in {TEACHER_OUT}")


# ---------------------------------------------------------------------------
# Small talk: greetings, feelings, everyday chat (prompts and replies both by the teacher)
# ---------------------------------------------------------------------------
SMALLTALK_OUT = os.path.join(OUT, "smalltalk.jsonl")
SMALLTALK_TOPICS = [
    "chào hỏi lúc mới bắt đầu trò chuyện (sáng, trưa, tối, khuya)",
    "hỏi thăm xem bạn ấy hôm nay thế nào",
    "kể về một ngày đi học hoặc đi làm bình thường",
    "rủ nói chuyện vu vơ vì đang rảnh hoặc buồn chán",
    "đang buồn vì một chuyện cụ thể (thi trượt, bị mắng, chia tay, mất đồ...)",
    "cảm thấy cô đơn, không có ai để nói chuyện",
    "đang căng thẳng, áp lực vì công việc hoặc học hành",
    "đang lo lắng về một việc sắp tới (phỏng vấn, thi, đi khám bệnh...)",
    "đang rất vui hoặc vừa có tin tốt muốn khoe",
    "đang bực mình, tức giận với ai đó",
    "bị mất ngủ hoặc mệt mỏi",
    "nhớ nhà, nhớ gia đình hoặc nhớ một người",
    "nói về thời tiết hôm nay",
    "hỏi nên ăn gì hoặc kể về món vừa ăn",
    "hỏi nên làm gì cuối tuần hoặc khi rảnh",
    "nói về sở thích: âm nhạc, phim, sách, game, thể thao",
    "nói về thú cưng của mình",
    "hỏi Dora là ai, tên gì, ai tạo ra, có phải người thật không",
    "hỏi Dora có cảm xúc không, thích gì, đang làm gì",
    "cảm ơn, khen ngợi Dora",
    "chào tạm biệt, chúc ngủ ngon",
    "nhờ kể chuyện cười hoặc nói gì đó cho vui",
    "xin một lời khuyên nhỏ trong cuộc sống hằng ngày",
    "tâm sự về bạn bè, người yêu hoặc gia đình",
    "hỏi những câu ngắn, cụt lủn kiểu tin nhắn (ừ, ok, haha, chán quá, alo...)",
    # added later (--from_topic 25 generates openers for these only)
    "kể chuyện ở chỗ làm: đồng nghiệp, sếp, họp hành, deadline",
    "kể chuyện ở trường: thầy cô, bạn cùng lớp, bài tập, điểm số",
    "nói về chuyện tình cảm: thích thầm ai, hẹn hò, cãi nhau với người yêu",
    "kể chuyện gia đình: bố mẹ, anh chị em, con cái, ông bà",
    "đang tính đi du lịch hoặc vừa đi du lịch về",
    "nói về chuyện nấu ăn, món mình vừa thử làm",
    "nói về sức khỏe: bị ốm, đau đầu, cảm cúm, đi khám",
    "đang tập thể dục, chạy bộ, giảm cân hoặc lười tập",
    "nói về tiền bạc: tiêu xài, tiết kiệm, cuối tháng hết tiền",
    "đang mua sắm hoặc phân vân có nên mua một món đồ không",
    "kể chuyện kẹt xe, đi lại, chuyện ngoài đường",
    "nói về một bộ phim, bài hát hoặc chương trình vừa xem, vừa nghe",
    "đang học một kỹ năng mới (ngoại ngữ, nhạc cụ, lập trình, vẽ)",
    "đang chán việc, muốn nghỉ việc hoặc đang tìm việc mới",
    "vừa chuyển nhà, sống một mình hoặc ở trọ",
    "kể về một kỷ niệm tuổi thơ hoặc chuyện ngày xưa",
    "nói về ngày lễ, Tết, sinh nhật hoặc một dịp đặc biệt sắp tới",
    "kể một chuyện buồn cười vừa xảy ra trong ngày",
    "thấy thiếu động lực, trì hoãn, không muốn làm gì",
    "hỏi ý kiến Dora về một quyết định nhỏ (mặc gì, ăn gì, đi đâu)",
    "nói về bạn bè: gặp lại bạn cũ, giận bạn, bạn mới quen",
    "đang chờ đợi một việc gì đó và thấy sốt ruột",
    "kể về giấc mơ đêm qua",
    "nói về công nghệ, điện thoại, mạng xã hội hằng ngày",
    "nói chuyện lúc khuya không ngủ được, suy nghĩ vẩn vơ",
]
PROMPT_WRITER = ("Bạn giúp tạo dữ liệu hội thoại tiếng Việt. Chỉ in ra đúng các câu được yêu cầu, mỗi câu một dòng, "
                 "không đánh số, không giải thích.")


CHAT_SYSTEM = TEACHER_SYSTEM + (" Đây là cuộc trò chuyện thân mật: trả lời ngắn (1-3 câu), ấm áp, tự nhiên như bạn bè đang nói chuyện trực tiếp, "
                               "đáp đúng điều người dùng vừa nói và thường hỏi lại một câu để tiếp tục câu chuyện. "
                               f"Chỉ giới thiệu bản thân (tên {NAME}, là AI) khi được hỏi trực tiếp.")
USER_SIM = (f"Bạn đóng vai một người Việt Nam đang trò chuyện bằng giọng nói với {NAME}, một người bạn AI. Hãy viết câu "
            "nói tiếp theo của bạn: ngắn (thường 1-2 câu), tự nhiên như văn nói hằng ngày, tiếp nối câu chuyện — trả lời điều "
            f"{NAME} vừa hỏi, kể thêm chi tiết hoặc cảm xúc, hỏi lại {NAME}, đôi khi chuyển sang chuyện khác hoặc chào "
            "tạm biệt. Chỉ viết đúng lời nói, không ghi tên người nói, không viết tắt, không emoji.")
DIALOGUES_OUT = os.path.join(OUT, "dialogues.jsonl")
RAG_OUT = os.path.join(OUT, "rag.jsonl")


def clean_line(line):
    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"“”').strip()
    return line if 2 <= len(line) <= 200 and not CJK.search(line) else None


def cmd_smalltalk(args):
    """Stage 1: the teacher writes varied user messages per topic; stage 2: it answers them as the
    companion, briefly, without introducing itself unless asked."""
    os.makedirs(OUT, exist_ok=True)
    model, tok = load_teacher(args.teacher)
    asks = [(f"{i}-{r}", f"Hãy viết {args.per_call} câu nói khác nhau mà một người Việt Nam có thể nói (bằng giọng nói) với "
             f"một người bạn AI tên {NAME} khi {topic}. Viết đúng như văn nói hằng ngày: đa dạng độ dài, giọng điệu, "
             f"xưng hô (mình/tớ/tôi/em/tui), có thể dùng từ đệm (ờ, à, ừm, ha, nhỉ); không viết tắt, không emoji.")
            for i, topic in enumerate(SMALLTALK_TOPICS) if i >= args.from_topic for r in range(args.calls)]
    users, t = {}, time.time()
    def got(key, text, why):
        topic = SMALLTALK_TOPICS[int(key.split("-")[0])]
        for line in text.split("\n"):
            u = clean_line(line)
            if u:
                users.setdefault(u, topic)
    run_batch(model, tok, asks, 1200, args.batch_size, on_done=got, system=PROMPT_WRITER, temp=1.0)
    print(f"stage 1: {len(users)} distinct user messages in {time.time() - t:.0f}s", flush=True)

    system = CHAT_SYSTEM
    items = list(enumerate(users))
    t = time.time()
    with open(args.out, "w", encoding="utf-8") as f:
        def done(key, text, why):
            u = items[key][1]
            f.write(json.dumps({"source": "smalltalk", "topic": users[u], "user": u, "reply": text, "finish": why,
                                "teacher": args.teacher}, ensure_ascii=False) + "\n")
        run_batch(model, tok, items, 200, args.batch_size, on_done=done, system=system)
    print(f"stage 2: {len(items)} replies in {time.time() - t:.0f}s -> {args.out}")



def cmd_dialogues(args):
    """Multi-turn conversations, the teacher playing both sides: the companion (CHAT_SYSTEM) and
    a simulated user (USER_SIM, which sees the conversation with the roles swapped). Opening
    messages come from the small-talk set. A conversation is cut before its first bad reply."""
    seeds = [json.loads(l)["user"] for l in open(args.seeds, encoding="utf-8")]
    rng = random.Random(2)
    rng.shuffle(seeds)
    convs = [[{"role": "user", "content": u}] for u in seeds[: args.n]]
    alive = set(range(len(convs)))
    model, tok = load_teacher(args.teacher)
    t = time.time()
    for rnd in range(args.rounds):
        replies = {}
        run_batch(model, tok, [(i, convs[i]) for i in sorted(alive)], 200, args.batch_size,
                  on_done=lambda k, text, why: replies.__setitem__(k, (text.strip(), why)), system=CHAT_SYSTEM)
        for i in list(alive):
            text, why = replies.get(i, ("", None))
            if good(text, why, convs[i][-1]["content"]):
                convs[i].append({"role": "assistant", "content": text})
            else:  # drop the unanswered user turn and stop this conversation
                convs[i].pop()
                alive.discard(i)
        print(f"round {rnd + 1}: {len(alive)} conversations going, {time.time() - t:.0f}s", flush=True)
        if rnd == args.rounds - 1:
            break
        swap = {"user": "assistant", "assistant": "user"}
        nxt = {}
        run_batch(model, tok, [(i, [{"role": swap[m["role"]], "content": m["content"]} for m in convs[i]])
                               for i in sorted(alive)], 80, args.batch_size,
                  on_done=lambda k, text, why: nxt.__setitem__(k, (text.strip(), why)), system=USER_SIM, temp=0.9)
        for i in list(alive):
            text, why = nxt.get(i, ("", None))
            u = clean_line(text.split("\n")[0]) if why == "stop" else None
            if u:
                convs[i].append({"role": "user", "content": u})
            else:
                alive.discard(i)
    with open(args.out, "w", encoding="utf-8") as f:
        n = 0
        for c in convs:
            if len(c) >= 4:  # at least two exchanges
                f.write(json.dumps({"source": "dialogue", "conversations": c}, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} conversations of 2+ exchanges ({sum(len(c) for c in convs) / max(len(convs), 1):.1f} messages "
          f"on average) -> {args.out}")



def wiki_passages(n, min_chars=800, max_chars=700, seed=3):
    """n passages (the opening of Vietnamese Wikipedia articles, cut at a sentence end)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    arts = []
    for path in sorted(fs.glob("datasets/lamhieu/wikipedia_dialogue_vi/**/*.parquet")):
        pf = pq.ParquetFile(fs.open(path, block_size=8 << 20))
        for rg in range(pf.metadata.num_row_groups):
            for msgs in pf.read_row_group(rg, columns=["messages"]).column("messages").to_pylist():
                a = nfc(msgs[-1]["content"]).strip()
                if len(a) >= min_chars:
                    arts.append(a)
            if len(arts) >= 20 * n:
                break
        if len(arts) >= 20 * n:
            break
    random.Random(seed).shuffle(arts)
    out = []
    for a in arts[:n]:
        cut = a[:max_chars]
        end = max(cut.rfind(". "), cut.rfind(".\n"))
        out.append(cut[: end + 1] if end > 200 else cut)
    return out


def cmd_rag(args):
    """Retrieval-style chats: a Wikipedia passage in the system prompt, a natural question about
    it, and a short conversational answer from it. Some questions are paired with an unrelated
    passage: then the answer should say it does not know rather than invent."""
    passages = wiki_passages(args.n)
    model, tok = load_teacher(args.teacher)
    qs = {}
    asks = [(i, f"Đoạn văn:\n{p}\n\nViết một câu hỏi ngắn, tự nhiên mà một người có thể nhắn hỏi bạn AI {NAME}, sao cho "
                f"câu trả lời nằm trong đoạn văn trên. Chỉ viết câu hỏi.") for i, p in enumerate(passages)]
    run_batch(model, tok, asks, 80, args.batch_size, on_done=lambda k, t, w: qs.__setitem__(k, clean_line(t.split("\n")[0])),
              system=PROMPT_WRITER, temp=0.9)
    rng = random.Random(4)
    items = []
    for i, q in qs.items():
        if not q:
            continue
        related = rng.random() >= args.unrelated
        j = i if related else rng.choice([k for k in range(len(passages)) if k != i])
        items.append((len(items), {"passage": passages[j], "user": q, "related": related}))
    print(f"{len(items)} questions ({sum(not it['related'] for _, it in items)} with an unrelated passage)", flush=True)
    rule = ("\n\nTrả lời dựa vào thông tin tham khảo ở trên, ngắn gọn (1-4 câu) bằng giọng trò chuyện tự nhiên, không nhắc tới "
            "\"thông tin tham khảo\" hay \"đoạn văn\". Nếu thông tin tham khảo không có câu trả lời, hãy nói thật là mình không "
            "biết rõ, đừng bịa.")
    with open(RAG_OUT, "w", encoding="utf-8") as f:
        def done(key, text, why):
            it = items[key][1]
            f.write(json.dumps({"source": "rag", **it, "reply": text, "finish": why, "teacher": args.teacher},
                               ensure_ascii=False) + "\n")
        run_batch(model, tok, [(k, {"system": CHAT_SYSTEM + "\n\n" + RAG_HEADER + "\n" + it["passage"] + rule,
                                    "messages": [{"role": "user", "content": it["user"]}]}) for k, it in items],
                  250, args.batch_size, on_done=done)
    print(f"wrote {len(items)} retrieval chats -> {RAG_OUT}")


ENGLISH = re.compile(r"\b(the|and|with|this|that|your|you|are|is|of|for|from|have|will|which|what|about|just|very|"
                     r"heart|really|because|but|when|where|there|their|they|it's|i'm|don't|please|thanks?|hello)\b", re.I)


def good(reply, finish, user=""):
    """Keep replies that finished on their own, are Vietnamese and look clean (no Chinese, no
    English words slipped into the Vietnamese prose unless the user wrote English; code is exempt)."""
    r = reply.strip()
    if finish != "stop" or len(r) < 2 or "<think>" in r or CJK.search(r):
        return False
    prose = re.sub(r"```.*?```|`[^`]*`", " ", r, flags=re.S)
    if ENGLISH.search(prose) and not ENGLISH.search(user):
        return False
    letters = sum(c.isalpha() for c in r)
    return letters < 40 or len(VI_CHARS.findall(r)) / max(letters, 1) > 0.08 or "```" in r


# replies are read aloud (STT -> LLM -> TTS): markdown, lists, code or emoji would be spoken as symbols
WRITTEN = re.compile(r"\*\*|__|^#+\s|```|`|^\s*[-*•+]\s|^\s*\d+[.)]\s|\|.*\||https?://", re.M)
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def speakable(text):
    return not WRITTEN.search(text) and not EMOJI.search(text)


def as_stt(text):
    """What a speech recogniser typically returns: lower case, no punctuation."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def spoken_input(msgs, rng, ratio):
    """For a share of the conversations, every user turn becomes speech-to-text output."""
    if rng.random() >= ratio:
        return msgs
    return [dict(m, content=as_stt(m["content"])) if m["role"] == "user" else m for m in msgs]


THINK_SYSTEM = (
    f"Bạn giúp tạo dữ liệu huấn luyện cho {NAME}, một người bạn đồng hành AI nói chuyện bằng giọng nói. "
    f"Với mỗi lượt trả lời của {NAME} trong đoạn hội thoại, hãy viết suy nghĩ ngắn {NAME} có ngay trước khi nói câu đó: "
    "người dùng đang cảm thấy gì hoặc muốn gì, và mình nên đáp theo hướng nào. "
    f"Mỗi suy nghĩ 1-2 câu, dưới 30 từ, tiếng Việt tự nhiên, theo góc nhìn của {NAME} (ví dụ: \"Bạn ấy đang buồn vì ..., "
    "mình nên ...\"). Nêu ý định và ý chính sẽ nói, không chép lại câu trả lời. "
    "Chỉ trả về đúng một mảng JSON gồm các chuỗi, mỗi lượt một chuỗi theo thứ tự, không thêm gì khác."
)
THINK_OUT = os.path.join(OUT, "sft_think.jsonl")


def with_thoughts(msgs, thoughts):
    it = iter(thoughts)
    return [dict(m, content=f"<think>\n{next(it)}\n</think>\n{m['content']}") if m["role"] == "assistant" else m
            for m in msgs]


def cmd_think(args):
    """Adds a short thought before every reply of the built SFT set (sft.jsonl -> sft_think.jsonl):
    what the user feels or wants and how to answer. The teacher writes all thoughts of one
    conversation in one call. Resumable: finished conversations are cached in think_cache.jsonl."""
    rows = [json.loads(l) for l in open(os.path.join(OUT, "sft.jsonl"), encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    cache_path = args.cache
    allowed = set(args.sources.split(",")) if args.sources else None
    cache = {}
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            r = json.loads(l)
            cache[r["i"]] = r["thoughts"]
    items = []
    for i, r in enumerate(rows):
        if i in cache or (allowed and r["source"] not in allowed):
            continue
        if args.n and len(items) + len(cache) >= args.n:
            break
        msgs = [m for m in r["conversations"] if m["role"] != "system"]
        n = sum(m["role"] == "assistant" for m in msgs)
        lines = [("Người dùng: " if m["role"] == "user" else f"{NAME}: ") + m["content"] for m in msgs]
        sys_msg = next((m["content"] for m in r["conversations"] if m["role"] == "system"), "")
        ctx = f"(Ngữ cảnh {NAME} được cho trước: {sys_msg[:600]})\n\n" if sys_msg.startswith(RAG_HEADER[:20]) else ""
        items.append((i, f"{ctx}Hội thoại:\n" + "\n".join(lines) + f"\n\nViết đúng {n} suy nghĩ, mỗi lượt của {NAME} một suy nghĩ."))
    print(f"{len(rows)} conversations, {len(cache)} cached, {len(items)} to annotate", flush=True)
    model, tok = load_teacher(args.teacher)
    lock, bad, t = threading.Lock(), [0], time.time()
    f = open(cache_path, "a", encoding="utf-8")

    def done(key, text, why):
        n = sum(m["role"] == "assistant" for m in rows[key]["conversations"])
        m = re.search(r"\[.*\]", text, re.S)
        try:
            th = [clean_line(str(x)) for x in json.loads(m.group(0))] if m else []
        except json.JSONDecodeError:
            th = []
        if len(th) != n or any(not x or len(x.split()) > 45 or CJK.search(x) or not VI_CHARS.search(x) for x in th):
            bad[0] += 1
            return
        with lock:
            cache[key] = th
            f.write(json.dumps({"i": key, "thoughts": th}, ensure_ascii=False) + "\n")
            if len(cache) % 2000 == 0:
                f.flush()
                print(f"{len(cache)} done, {bad[0]} rejected, {time.time() - t:.0f}s", flush=True)

    deadline = t + 60 * args.minutes if args.minutes else None
    for start in range(0, len(items), args.chunk):
        if deadline and time.time() > deadline:
            break
        run_batch(model, tok, items[start:start + args.chunk], 400, args.batch_size, deadline=deadline, on_done=done,
                  system=THINK_SYSTEM, temp=0.3)
        f.flush()
        print(f"{len(cache)} annotated, {bad[0]} rejected, {time.time() - t:.0f}s", flush=True)
    f.close()
    n = 0
    with open(args.out, "w", encoding="utf-8") as g:
        for i, r in enumerate(rows):
            if i in cache:
                g.write(json.dumps(dict(r, conversations=with_thoughts(r["conversations"], cache[i])), ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} of {len(rows)} conversations with thoughts ({bad[0]} rejected this run) -> {args.out}, "
          f"{time.time() - t:.0f}s")


def cmd_dss(args):
    """Distilling step-by-step (Hsieh et al. 2023): the thoughts become an extra training task,
    and the model still answers without them at inference (<think> banned), so it costs no
    latency. Two ways to add the task, each written as its own SFT file:
      inline     every conversation as it is, plus the annotated ones again with
                 "<think> thought </think> reply" in every assistant turn
      rationale  every conversation as it is, plus for each annotated one a copy cut at a random
                 assistant turn whose target is only "<think> thought </think>" (the rationale
                 alone, as in the paper: rationale and answer are separate outputs)"""
    rows = [json.loads(l) for l in open(os.path.join(OUT, "sft.jsonl"), encoding="utf-8")]
    cache = {}
    for l in open(args.cache, encoding="utf-8"):
        r = json.loads(l)
        cache[r["i"]] = r["thoughts"]
    rng = random.Random(4)
    inline, rationale = list(rows), list(rows)
    for i, th in cache.items():
        if i >= len(rows):
            continue
        msgs = rows[i]["conversations"]
        inline.append(dict(rows[i], source=rows[i]["source"] + "-think", conversations=with_thoughts(msgs, th)))
        turns = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
        k = rng.randrange(len(turns))
        cut = msgs[:turns[k]] + [{"role": "assistant", "content": f"<think>\n{th[k]}\n</think>"}]
        rationale.append(dict(rows[i], source=rows[i]["source"] + "-rationale", conversations=cut))
    for name, data in (("inline", inline), ("rationale", rationale)):
        rng.shuffle(data)
        dst = os.path.join(OUT, f"sft_dss_{name}.jsonl")
        with open(dst, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(data)} conversations ({len(cache)} with thoughts) -> {dst}")


def cmd_build(args):
    rng = random.Random(1)
    out, kept, dropped = [], 0, 0
    sources = [TEACHER_OUT] + sorted(glob.glob(os.path.join(OUT, "smalltalk*.jsonl")))
    rows = [json.loads(l) for p in sources if os.path.exists(p) for l in open(p, encoding="utf-8")]
    for r in rows:
        if not good(r["reply"], r["finish"], r["user"]) or not speakable(r["reply"]):
            dropped += 1
            continue
        msgs = [{"role": "user", "content": nfc(r["user"])}, {"role": "assistant", "content": rename_persona(nfc(r["reply"].strip()))}]
        msgs = spoken_input(msgs, rng, args.stt_ratio)
        if rng.random() < args.persona_system_ratio:
            msgs = [{"role": "system", "content": PERSONA["system"]}] + msgs
        out.append({"source": "distill-" + r["source"], "conversations": msgs})
        kept += 1
    if os.path.exists(RAG_OUT):  # retrieval chats: the passage goes in the system prompt, as at inference
        for line in open(RAG_OUT, encoding="utf-8"):
            r = json.loads(line)
            if good(r["reply"], r["finish"], r["user"] + r["passage"]) and speakable(r["reply"]):
                out.append({"source": "distill-rag", "conversations": spoken_input([
                    {"role": "system", "content": rag_system([r["passage"]])},
                    {"role": "user", "content": nfc(r["user"])},
                    {"role": "assistant", "content": rename_persona(nfc(r["reply"].strip()))}], rng, args.stt_ratio)})
                kept += 1
            else:
                dropped += 1
    for path in sorted(glob.glob(os.path.join(OUT, "dialogues*.jsonl"))):  # multi-turn, checked turn by turn
        for line in open(path, encoding="utf-8"):
            msgs = [{"role": m["role"], "content": rename_persona(nfc(m["content"]))} for m in json.loads(line)["conversations"]]
            cut = next((i for i, m in enumerate(msgs) if m["role"] == "assistant" and not speakable(m["content"])), len(msgs))
            msgs = msgs[:cut]  # up to the first reply that could not be read aloud
            if len(msgs) < 2:
                dropped += 1
                continue
            msgs = spoken_input(msgs, rng, args.stt_ratio)
            if rng.random() < args.persona_system_ratio:
                msgs = [{"role": "system", "content": PERSONA["system"]}] + msgs
            out.append({"source": "distill-dialogue", "conversations": msgs})
            kept += 1
    distilled = {r["id"] for r in rows if "id" in r}
    keep_src = set(args.keep_sources.split(",")) if args.keep_sources else set()
    size = lambda r: sum(len(m["content"]) for m in r["conversations"])
    # originals may take at most keep_share of all characters: long roleplay chats would swamp the teacher replies
    budget = args.keep_share / (1 - args.keep_share) * sum(map(size, out))
    cands = []
    with open(os.path.join(DATA, "sft.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if (r["source"] in keep_src and i not in distilled
                    and all(speakable(m["content"]) for m in r["conversations"] if m["role"] == "assistant")):
                cands.append(r)
    rng.shuffle(cands)
    cands.sort(key=lambda r: r["source"] != "persona")  # the identity conversations go in first
    # the persona set repeats a few templates hundreds of times: one copy of each is enough
    # (with every copy the model answered any greeting with its self-introduction)
    seen = set()
    for r in cands:
        key = json.dumps([m for m in r["conversations"] if m["role"] != "system"], ensure_ascii=False)
        r["dup"] = r["source"] == "persona" and key in seen
        seen.add(key)
    cands = [r for r in cands if not r.pop("dup")]
    n_keep = 0
    for r in cands:
        if budget <= 0:
            break
        out.append(r)
        budget -= size(r)
        n_keep += 1
    rng.shuffle(out)
    dst = os.path.join(OUT, "sft.jsonl")
    with open(dst, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} conversations to {dst}: {kept} teacher replies kept ({dropped} filtered out), "
          f"{n_keep} of {len(cands)} kept as they were from {sorted(keep_src)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("try", "generate"):
        s = sub.add_parser(name)
        s.add_argument("--teacher", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
        s.add_argument("--max_tokens", type=int, default=400)
        s.add_argument("--batch_size", type=int, default=32, help="replies generated in parallel")
        if name == "generate":
            s.add_argument("--minutes", type=float, default=120, help="time budget for this run")
            s.add_argument("--limit", type=int, default=0, help="stop at this many replies in total (0 = all)")
            s.add_argument("--chunk", type=int, default=512, help="prompts queued at a time")
    st = sub.add_parser("smalltalk", help="greetings / feelings / everyday chat, written and answered by the teacher")
    st.add_argument("--teacher", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    st.add_argument("--calls", type=int, default=3, help="prompt-writing calls per topic")
    st.add_argument("--per_call", type=int, default=20, help="user messages asked for per call")
    st.add_argument("--batch_size", type=int, default=48)
    st.add_argument("--from_topic", type=int, default=0, help="only the topics from this index on")
    st.add_argument("--out", default=SMALLTALK_OUT)
    dl = sub.add_parser("dialogues", help="multi-turn conversations, the teacher playing user and companion")
    dl.add_argument("--teacher", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    dl.add_argument("--n", type=int, default=800, help="conversations to start")
    dl.add_argument("--rounds", type=int, default=3, help="companion replies per conversation")
    dl.add_argument("--batch_size", type=int, default=64)
    dl.add_argument("--seeds", default=SMALLTALK_OUT, help="small-talk file whose user messages open the conversations")
    dl.add_argument("--out", default=DIALOGUES_OUT)
    rg = sub.add_parser("rag", help="retrieval-style chats from Wikipedia passages")
    rg.add_argument("--teacher", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    rg.add_argument("--n", type=int, default=700, help="passages")
    rg.add_argument("--unrelated", type=float, default=0.15, help="share of questions given an unrelated passage")
    rg.add_argument("--batch_size", type=int, default=48)
    b = sub.add_parser("build")
    b.add_argument("--persona_system_ratio", type=float, default=0.3)
    b.add_argument("--keep_sources", default="roleplay,persona", help="original conversations to mix in")
    b.add_argument("--keep_share", type=float, default=0.15, help="most of the characters the originals may take")
    b.add_argument("--stt_ratio", type=float, default=0.5,
                   help="share of conversations whose user turns look like speech-to-text output (lower case, no punctuation)")
    th = sub.add_parser("think", help="a short thought before every reply of the built SFT set")
    th.add_argument("--teacher", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    th.add_argument("--batch_size", type=int, default=32)
    th.add_argument("--chunk", type=int, default=512)
    th.add_argument("--limit", type=int, default=0, help="only the first rows of sft.jsonl")
    th.add_argument("--n", type=int, default=0, help="conversations to annotate in total (0 = all)")
    th.add_argument("--sources", default="", help="comma-separated sources to annotate (default: all)")
    th.add_argument("--minutes", type=float, default=0, help="time budget (0 = none)")
    th.add_argument("--cache", default=os.path.join(OUT, "think_qwen_cache.jsonl"))
    th.add_argument("--out", default=THINK_OUT)
    ds = sub.add_parser("dss", help="distilling step-by-step SFT files from the thoughts")
    ds.add_argument("--cache", default=os.path.join(OUT, "think_cache.jsonl"))
    args = p.parse_args()
    {"dss": cmd_dss, "think": cmd_think, "try": cmd_try, "generate": cmd_generate, "build": cmd_build, "smalltalk": cmd_smalltalk,
     "dialogues": cmd_dialogues, "rag": cmd_rag}[args.cmd](args)
