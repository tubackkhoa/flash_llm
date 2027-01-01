"""Hy-MT3 teacher with vLLM. test: BLEU/chrF + speed on PhoMT test sample. gen: translate a file (resumable, chunked)."""
import sys, os, time, random
D = os.path.expanduser("~/mt/data")
PROMPT = "Translate the following text into {lang}. Note that you should only output the translated result without any additional explanation:\n\n{src}"
def main():
    from vllm import LLM, SamplingParams
    mode = sys.argv[1]
    llm = LLM("/opt/ai/models/Hy-MT3-1.8B", gpu_memory_utilization=float(os.environ.get("GPU_FRAC", "0.45")), max_model_len=512, max_num_seqs=512, enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=200, repetition_penalty=1.05)
    def tr(srcs, lang):
        ps = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(lang=lang, src=s)}], tokenize=False, add_generation_prompt=True) for s in srcs]
        outs = llm.generate(ps, sp, use_tqdm=False)
        return [o.outputs[0].text.strip().split("\n")[0] for o in outs], sum(len(o.outputs[0].token_ids) for o in outs)
    if mode == "test":
        import sacrebleu
        en = open(f"{D}/test.en").read().splitlines(); vi = open(f"{D}/test.vi").read().splitlines()
        idx = random.Random(0).sample(range(len(en)), 2000)
        for src, ref, lang, name in ((en, vi, "Vietnamese", "en-vi"), (vi, en, "English", "vi-en")):
            t = time.time(); hyp, n = tr([src[i] for i in idx], lang); dt = time.time() - t
            r = [ref[i] for i in idx]
            print(f"TEACHER {name}: BLEU {sacrebleu.corpus_bleu(hyp, [r]).score:.2f} chrF {sacrebleu.corpus_chrf(hyp, [r]).score:.2f} | {2000/dt:.0f} sent/s {n/dt:.0f} tok/s", flush=True)
            for k in range(3): print("  S:", src[idx[k]][:110], "\n  H:", hyp[k][:110], "\n  R:", r[k][:110], flush=True)
    else:  # gen SRC_FILE LANG OUT_FILE [HOURS]
        src_file, lang, out = sys.argv[2:5]; hours = float(sys.argv[5]) if len(sys.argv) > 5 else 99
        src = open(src_file).read().splitlines()
        done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
        t0 = time.time(); C = 20000
        with open(out, "a") as f:
            for i in range(done, len(src), C):
                hyp, _ = tr(src[i:i + C], lang)
                f.write("\n".join(h.replace("\n", " ") for h in hyp) + "\n"); f.flush()
                print(f"gen {lang} {i + C}/{len(src)} {(i + C - done) / (time.time() - t0):.0f} sent/s", flush=True)
                if time.time() - t0 > hours * 3600: break
        print("GEN_DONE", lang, flush=True)
if __name__ == "__main__":
    main()
