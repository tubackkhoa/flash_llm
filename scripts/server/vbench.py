import sys, time
from vllm import LLM, SamplingParams
def main():
    p = sys.argv[1]
    llm = LLM(p, dtype="bfloat16", gpu_memory_utilization=float(sys.argv[2]), max_model_len=2048)
    msgs = [[{"role": "user", "content": "Kể cho mình nghe một câu chuyện ngắn về chú mèo con đi lạc trong thành phố nhé."}]]
    sp = SamplingParams(max_tokens=256, min_tokens=256, temperature=0)
    kw = dict(chat_template_kwargs={"enable_thinking": False})
    llm.chat(msgs, sp, **kw)  # warm-up
    t = time.time(); o = llm.chat(msgs, sp, **kw); dt = time.time() - t
    t = time.time(); ob = llm.chat(msgs * 16, sp, **kw); db = time.time() - t
    print(f"VB {p.split('/')[-1]}: batch1 {256/dt:.0f} tok/s | 16 users {16*256/db:.0f} tok/s total | text: {o[0].outputs[0].text[:120]!r}", flush=True)


if __name__ == "__main__":
    main()
