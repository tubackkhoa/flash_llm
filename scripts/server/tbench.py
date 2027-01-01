"""Teacher throughput on a data-generation-like load: N conversations x 4 user turns, replies batched per turn."""
import json, sys, time


def main():
    from vllm import LLM, SamplingParams
    path, util, reps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    sysmsg = ("Bạn là Dora, một người bạn đồng hành nói tiếng Việt, trò chuyện với người dùng bằng giọng nói. "
              "Hãy trả lời ngắn gọn một đến ba câu, bằng văn nói tự nhiên, ấm áp, biết hỏi lại đúng lúc. "
              "Không dùng markdown, danh sách hay emoji.")
    sc = json.load(open("scenarios.json"))
    import os
    mm = "vision_config" in json.load(open(os.path.join(path, "config.json")))
    llm = LLM(path, gpu_memory_utilization=util, max_model_len=4096, max_num_seqs=128, **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if mm else {}))
    sp = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=200)
    kw = dict(chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    llm.chat([[{"role": "user", "content": "chào"}]], sp, **kw)  # warm-up
    convs = [[{"role": "system", "content": sysmsg}] for _ in range(len(sc) * reps)]
    gen = pre = 0; t0 = time.time()
    for turn in range(4):
        for k, c in enumerate(convs):
            c.append({"role": "user", "content": sc[k % len(sc)][turn]})
        outs = llm.chat(convs, sp, **kw)
        for c, o in zip(convs, outs):
            c.append({"role": "assistant", "content": o.outputs[0].text.strip()})
            gen += len(o.outputs[0].token_ids); pre += len(o.prompt_token_ids)
    dt = time.time() - t0
    name = path.rstrip("/").split("/")[-1]
    print(f"TB {name}: {len(convs)} conversations x 4 turns in {dt:.0f}s | generated {gen} tok = {gen/dt:,.0f} tok/s "
          f"| prompt {pre} tok | {gen/len(convs)/4:.0f} tok/reply", flush=True)
    json.dump(convs[:len(sc)], open(f"tb_{name}.json", "w"), ensure_ascii=False, indent=1)
    for k in (0, 2, 11):
        print("---", "\n".join(("U: " if m["role"] == "user" else "D: ") + m["content"] for m in convs[k][1:]), flush=True)


if __name__ == "__main__":
    main()
