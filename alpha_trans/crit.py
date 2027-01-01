"""Meaning checks for a communication device: does the translation keep the things a listener would act on?
Rule-based, on held-out dialogue (data/crit.en, crit.vi from make_conv.py). A sentence counts for a check only when the
human reference itself passes it, so each check is known to apply to that sentence.
  numbers   every number written in digits in the source is in the translation
  negation  a negated source gives a negated translation
  no-neg    a plain statement does not come out negated
  names     names that the reference keeps as they are stay as they are
  question  a question stays a question

  python crit.py ct2/s42            # one of our CTranslate2 folders, on the CPU
  crit.report(src, hyp, ref, "envi")  # from other scripts, for any system"""
import os, re, sys
D = os.path.expanduser("~/mt/data")
EN_NEG = re.compile(r"\b(not|never|no|nobody|nothing|none|neither|nor|without|cannot|nowhere)\b|n't\b|n ?' ?t\b", re.I)
VI_NEG = re.compile(r"(?<!\w)((?<!hàng )(?<!trên )(?<!nếu )(?<!bầu )(?<!khoảng )không(?! khí| gian| trung| quân| lực| phận| tặc| gian)|chưa|chẳng|đừng|chả|chớ|ko|đâu có|làm gì có)(?!\w)", re.I)
WORDS = {"en": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
         "vi": "không một hai ba bốn năm sáu bảy tám chín mười|mười một|mười hai|mười ba|mười bốn|mười lăm|mười sáu|mười bảy|mười tám|mười chín|hai mươi".replace(" mười|", "|mười|").split("|")}
WORDS["vi"] = "không một hai ba bốn năm sáu bảy tám chín mười".split() + ["mười một", "mười hai", "mười ba", "mười bốn", "mười lăm", "mười sáu", "mười bảy", "mười tám", "mười chín", "hai mươi"]
def nums(s): return [str(int(x)) for x in re.findall(r"\d+", s) if len(x) < 12]
def has_num(x, t, lang):
    """The number is there in digits, or (up to twenty) spelled out: '5 giờ' -> 'five o'clock' keeps the number."""
    if x in nums(t): return True
    return int(x) <= 20 and re.search(r"(?<!\w)" + WORDS[lang][int(x)] + r"(?!\w)", t.lower()) is not None
def names(s): return [w for w in re.findall(r"(?<![.!?…\"“'-] )(?<!^)\b[A-Z][a-zA-Z]{2,}\b", s)]
def is_q(s): return s.rstrip(' "”\'').endswith("?")
def checks(direction):
    s_neg, t_neg = (EN_NEG, VI_NEG) if direction == "envi" else (VI_NEG, EN_NEG)
    tl = "vi" if direction == "envi" else "en"
    def numbers(s, t): n = nums(s); return None if not n else all(has_num(x, t, tl) for x in n)
    def negation(s, t): return None if (not s_neg.search(s) or is_q(s)) else bool(t_neg.search(t))
    def no_neg(s, t): return None if (s_neg.search(s) or is_q(s)) else not t_neg.search(t)
    def name(s, t): n = names(s); return None if not n else all(x in t for x in n)
    def question(s, t): return None if not is_q(s) else is_q(t)
    return (("numbers", numbers), ("negation", negation), ("no-neg", no_neg), ("names", name), ("question", question))
def report(src, hyp, ref, direction, label=""):
    out = {}
    for name, f in checks(direction):
        ok = n = 0; bad = []
        for s, h, r in zip(src, hyp, ref):
            if f(s, r) is not True: continue                    # the check does not apply, or the reference does not pass it
            n += 1; p = f(s, h); ok += bool(p)
            if not p and len(bad) < 3: bad.append((s, h))
        out[name] = (100 * ok / max(1, n), n, bad)
    print(f"CRIT {label} {direction}: " + " | ".join(f"{k} {v[0]:.1f}% of {v[1]}" for k, v in out.items()), flush=True)
    return out
def envit5(threads):
    import ctranslate2, sentencepiece as spm
    B = os.path.expanduser("~/mt/base"); sp = spm.SentencePieceProcessor(model_file=f"{B}/hf/envit5-translation/spiece.model"); dev = os.environ.get("DEVICE", "cpu")
    tr = ctranslate2.Translator(f"{B}/ct2/envit5", device=dev, intra_threads=threads, compute_type="float16" if dev == "cuda" else "int8_float32")
    def run(src, pre, post):
        R = tr.translate_batch([sp.encode(pre + x, out_type=str)[:200] + ["</s>"] for x in src], beam_size=1, max_batch_size=64, max_decoding_length=200)
        return [(lambda x: x[len(post):] if x.startswith(post) else x)(sp.decode_pieces(r.hypotheses[0])) for r in R]
    return run
if __name__ == "__main__":
    import ctranslate2, sentencepiece as spm
    en = open(f"{D}/crit.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/crit.vi", encoding="utf-8").read().splitlines()
    if sys.argv[1] == "envit5":
        run = envit5(int(os.environ.get("THREADS", "8")))
        for d, src, ref, pre, post in (("envi", en, vi, "en: ", "vi: "), ("vien", vi, en, "vi: ", "en: ")): report(src, run(src, pre, post), ref, d, "EnViT5")
        sys.exit()
    folder = sys.argv[1]; sp = spm.SentencePieceProcessor(model_file=f"{folder}/spm.model"); P = [sp.id_to_piece(i) for i in range(6)]
    tr = ctranslate2.Translator(folder, device="cpu", intra_threads=int(os.environ.get("THREADS", "8")))
    for d, src, ref, tag in (("envi", en, vi, P[4]), ("vien", vi, en, P[5])):
        R = tr.translate_batch([[tag] + sp.encode(x, out_type=str)[:200] + [P[3]] for x in src], beam_size=1, max_batch_size=64, max_decoding_length=200)
        hyp = [sp.decode_pieces([q for q in r.hypotheses[0] if q not in P]) for r in R]
        out = report(src, hyp, ref, d, os.path.basename(folder.rstrip("/")))
        if os.environ.get("SHOW"):
            for k, v in out.items():
                for s, h in v[2]: print(f"    miss {k}: {s[:70]!r} -> {h[:70]!r}")
