import os, numpy as np, sentencepiece as spm
D = os.path.expanduser("~/mt/data"); sp = spm.SentencePieceProcessor(model_file=f"{D}/spm.model")
for split in ("train", "valid", "test"):
    for l in ("en", "vi"):
        ids, off, buf = [], [0], []
        def flush():
            for x in sp.encode(buf, num_threads=20):
                ids.append(np.asarray(x, dtype=np.uint16)); off.append(off[-1] + len(x))
            buf.clear()
        for line in open(f"{D}/{split}.{l}", encoding="utf-8"):
            buf.append(line.rstrip("\n"))
            if len(buf) >= 500000: flush()
        flush()
        np.concatenate(ids).tofile(f"{D}/{split}.{l}.ids"); np.asarray(off, dtype=np.int64).tofile(f"{D}/{split}.{l}.off")
        print(split, l, len(off) - 1, "sentences", off[-1], "tokens", flush=True)
print("TOK_DONE")
