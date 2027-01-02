"""Alpha-Trans students against public EN<->VI models on a test set none of them trained on: the test split of Amazon MASSIVE 1.1
(spoken requests to a voice assistant, en-US and its human vi-VN translation; utterances with localised slots are left out).
The text is lower case without punctuation, like speech recognition output, so BLEU compares lower-cased words only.
Everything runs here on one thread, one utterance at a time: our models in the native engine (int8), the others in CTranslate2 int8.
  bench_massive.py MASSIVE_DATA_DIR ours NAME ENGINE_DIR TOK_DIR
  bench_massive.py MASSIVE_DATA_DIR marian NAME CT2_EN_VI CT2_VI_EN     (folders with model.bin, source.spm, target.spm)
BEAM=4 for beam search."""
import json, os, re, sys, time, unicodedata, sacrebleu, sentencepiece as spm
BEAM = int(os.environ.get("BEAM", "1"))
def load(d):
    L = lambda f: {(j := json.loads(l))["id"]: j for l in open(f"{d}/{f}.jsonl", encoding="utf-8")}
    e, v = L("en-US"), L("vi-VN")
    t = [i for i in e if e[i]["partition"] == "test" and i in v and not any(m["method"] == "localization" for m in v[i]["slot_method"])]
    return [unicodedata.normalize("NFC", e[i]["utt"]) for i in t], [unicodedata.normalize("NFC", v[i]["utt"]) for i in t]
key = lambda s: " ".join(re.sub(r"[^\w\s']", " ", s.lower()).split())
def report(name, d, H, R, ms):
    H, R = [key(h) for h in H], [key(r) for r in R]
    print(f"{name} beam {BEAM} {d}: BLEU {sacrebleu.corpus_bleu(H, [R]).score:.2f} chrF {sacrebleu.corpus_chrf(H, [R]).score:.1f} | {ms:.1f} ms per utterance | {len(H)} utterances | {H[1]!r} {H[7]!r}", flush=True)
def timed(f, S):
    for s in S[:20]: f(s)
    t = time.perf_counter(); H = [f(s) for s in S]; return H, (time.perf_counter() - t) * 1000 / len(S)
en, vi = load(sys.argv[1]); kind, name = sys.argv[2], sys.argv[3]
if kind == "ours":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from export_engine import Engine
    E = Engine(f"{sys.argv[4]}/model.atm"); sp = spm.SentencePieceProcessor(model_file=f"{sys.argv[5]}/spm.model")
    for d, tag, S, R in (("en-vi", 4, en, vi), ("vi-en", 5, vi, en)):
        H, ms = timed(lambda x: sp.decode([t for t in E.translate([tag] + sp.encode(x)[:200] + [3], BEAM) if t > 3]), S); report(name, d, H, R, ms)
else:
    import ctranslate2
    for d, h, S, R in (("en-vi", sys.argv[4], en, vi), ("vi-en", sys.argv[5], vi, en)):
        s = spm.SentencePieceProcessor(model_file=f"{h}/source.spm"); t = spm.SentencePieceProcessor(model_file=f"{h}/target.spm")
        tr = ctranslate2.Translator(h, device="cpu", intra_threads=1, inter_threads=1, compute_type="int8")
        tag = [">>vie<<"] if ">>vie<<" in json.load(open(f"{h}/shared_vocabulary.json", encoding="utf-8")) and d == "en-vi" else []
        f = lambda x: t.decode_pieces([q for q in tr.translate_batch([tag + s.encode(x, out_type=str)[:200] + ["</s>"]], beam_size=BEAM, max_decoding_length=200)[0].hypotheses[0] if q != "</s>"])
        H, ms = timed(f, S); report(name, d, H, R, ms)
