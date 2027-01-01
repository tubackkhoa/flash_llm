"""An LLM as EN<->VI translator (vLLM), scored on the same 3000 PhoMT test sentences as train_mt.py's final test.
usage: llm_bench.py MODEL_DIR NAME"""
import sys, os, time, numpy as np, sacrebleu
D = os.path.expanduser("~/mt/data")
PROMPT = "Translate the following text into {lang}. Note that you should only output the translated result without any additional explanation:\n\n{src}"
def load_test():
    """MT_SET=phomt (default): 3000 random PhoMT test sentences, all domains. MT_SET=conv: the 3000 held-out film-dialogue sentences
    (make_conv.py). For conv, English is compared after joining split contractions ("do n't" -> "don't") on both sides, so a system
    that writes normal English is not marked down against the subtitle-style references."""
    import re
    s = os.environ.get("MT_SET", "phomt"); f = "test_conv" if s == "conv" else "test"
    en = open(f"{D}/{f}.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/{f}.vi", encoding="utf-8").read().splitlines()
    idx = np.arange(len(en)) if s == "conv" else np.random.default_rng(0).choice(len(en), 3000, replace=False)
    fix = (lambda x: re.sub(r"\s+(n't|'s|'re|'m|'ll|'ve|'d)\b", r"\1", x)) if s == "conv" else (lambda x: x)
    return s, en, vi, idx, fix

def main():
    from vllm import LLM, SamplingParams
    path, name = sys.argv[1:3]
    llm = LLM(path, gpu_memory_utilization=float(os.environ.get("GPU_FRAC", "0.85")), max_model_len=768, max_num_seqs=256, enable_prefix_caching=False)
    tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0.0, max_tokens=256, repetition_penalty=1.05)
    def chat(s, lang):
        m = [{"role": "user", "content": PROMPT.format(lang=lang, src=s)}]
        try: return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    for SET in ("conv", "phomt"):
        os.environ["MT_SET"] = SET; _, en, vi, idx, fix = load_test()
        for src, ref, lang, d in ((en, vi, "Vietnamese", "en-vi"), (vi, en, "English", "vi-en")):
            t = time.time(); outs = llm.generate([chat(src[i], lang) for i in idx], sp, use_tqdm=False); dt = time.time() - t
            hyp = [(o.outputs[0].text.split("</think>")[-1].strip().split("\n") or [""])[0] for o in outs]; r = [ref[i] for i in idx]
            if d == "vi-en": hyp, r = [fix(h) for h in hyp], [fix(x) for x in r]
            print(f"LLM {name} [{SET}] {d}: BLEU {sacrebleu.corpus_bleu(hyp, [r]).score:.2f} chrF {sacrebleu.corpus_chrf(hyp, [r]).score:.1f} | {len(idx) / dt:.0f} sent/s", flush=True)
            for k in range(3): print("  S:", src[idx[k]][:100], "\n  H:", hyp[k][:100], "\n  R:", r[k][:100], flush=True)
    print("LLM_BENCH_DONE", name, flush=True)
if __name__ == "__main__":
    main()
