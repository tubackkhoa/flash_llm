// node alpha_trans/browser/verify_tokenizer.mjs VOCAB.json REF.json
// REF.json = {text: [...], ids: [...], round: [...]} made with the Python SentencePiece library (ids and decode(ids) per text).
import { readFileSync } from "node:fs";
import { Tokenizer } from "./tokenizer.js";
const v = JSON.parse(readFileSync(process.argv[2], "utf8")), ref = JSON.parse(readFileSync(process.argv[3], "utf8")), tok = new Tokenizer(v.pieces, v.scores);
let bad = 0, badDec = 0; const t = performance.now();
ref.text.forEach((x, i) => {
  const a = tok.encode(x), b = ref.ids[i];
  if (a.length !== b.length || a.some((q, j) => q !== b[j])) { if (bad++ < 8) console.log("ENCODE", JSON.stringify(x.slice(0, 60)), "\n   js", a.slice(0, 14).join(" "), "\n   py", b.slice(0, 14).join(" ")); }
  else if (tok.decode(b) !== ref.round[i]) { if (badDec++ < 8) console.log("DECODE", JSON.stringify(tok.decode(b).slice(0, 70)), "| py", JSON.stringify(ref.round[i].slice(0, 70))); }
});
console.log(`${ref.text.length} texts: ${bad} encoded differently, ${badDec} decoded differently, ${((performance.now() - t) / ref.text.length * 1000).toFixed(0)} µs per text`);
