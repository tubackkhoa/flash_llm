// SentencePiece unigram tokenizer in plain JavaScript: the same ids as the Python library for the Alpha-Trans vocabularies
// (normalization rule "nfkc", extra spaces removed, "▁" before every word). verify_tokenizer.mjs checks that against Python.
// vocab.json (from export_web.py) gives the pieces and their scores; the first SPECIAL ids are pad, unk, bos, eos and the
// two target tags, which are never matched in text.
export const PAD = 0, UNK = 1, BOS = 2, EOS = 3, TAG = { envi: 4, vien: 5 }, SPECIAL = 6;

export class Tokenizer {
  constructor(pieces, scores) {
    this.pieces = pieces; this.root = new Map(); let min = Infinity;
    for (let i = SPECIAL; i < pieces.length; i++) {
      let n = this.root;
      for (const c of pieces[i]) { let m = n.get(c); if (!m) n.set(c, m = new Map()); n = m; }
      n.id = i; n.score = scores[i]; if (scores[i] < min) min = scores[i];
    }
    this.unk = min - 10;                                                 // SentencePiece: the lowest score minus a penalty of 10
  }
  normalize(text) {
    const t = text.normalize("NFKC").replace(/ +/g, " ").replace(/^ | $/g, "");
    return t ? "▁" + t.replace(/ /g, "▁") : "";
  }
  // The split with the highest sum of scores (Viterbi). A character that no piece covers alone may become one unknown token.
  encode(text) {
    const ch = Array.from(this.normalize(text)), n = ch.length;
    const best = new Float64Array(n + 1).fill(-Infinity), from = new Int32Array(n + 1), id = new Int32Array(n + 1); best[0] = 0;
    for (let i = 0; i < n; i++) {
      if (best[i] === -Infinity) continue;
      let node = this.root, single = false;
      for (let j = i; j < n; j++) {
        node = node.get(ch[j]); if (!node) break;
        if (node.id !== undefined) {
          if (j === i) single = true;
          const s = best[i] + node.score; if (s > best[j + 1]) { best[j + 1] = s; from[j + 1] = i; id[j + 1] = node.id; }
        }
      }
      if (!single) { const s = best[i] + this.unk; if (s > best[i + 1]) { best[i + 1] = s; from[i + 1] = i; id[i + 1] = UNK; } }
    }
    const out = [];
    for (let j = n; j > 0; j = from[j]) if (!(id[j] === UNK && out[out.length - 1] === UNK)) out.push(id[j]);    // a run of unknown characters is one token
    return out.reverse();
  }
  decode(ids) {
    let s = ""; for (const i of ids) s += i === UNK ? " ⁇ " : i < SPECIAL ? "" : this.pieces[i];
    return s.replace(/▁/g, " ").replace(/^ /, "");
  }
}

// Sentences of a text, as web.py splits them: after . ! ? … followed by a space, and at line breaks.
export const sentences = text => text.split(/(?<=[.!?…])\s+|\n+/).map(x => x.trim()).filter(Boolean);
