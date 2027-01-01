"""EnViT5 -> CTranslate2 (float16 on disk). The T5 tokenizer does not load in this transformers version, so the converter
gets a stand-in built from the SentencePiece file: it only needs the vocabulary and three token names."""
import os, torch, transformers, sentencepiece as spm
from ctranslate2.converters import transformers as T
B = os.path.expanduser("~/mt/base"); h = f"{B}/hf/envit5-translation"; out = f"{B}/ct2/envit5"
sp = spm.SentencePieceProcessor(model_file=f"{h}/spiece.model")
class Tok:
    pad_token, eos_token, unk_token = sp.id_to_piece(0), sp.id_to_piece(1), sp.id_to_piece(2)
    def get_vocab(s): return {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
    def convert_ids_to_tokens(s, i): return sp.id_to_piece(i)
m = transformers.T5ForConditionalGeneration.from_pretrained(h, dtype=torch.float32).eval()
print("pad/eos/unk:", Tok.pad_token, Tok.eos_token, Tok.unk_token, "| pieces", sp.get_piece_size(), "model vocab", m.config.vocab_size, "decoder start", m.config.decoder_start_token_id)
spec = T.T5Loader()(m, Tok()); spec.validate(); spec.optimize(quantization="float16")
os.makedirs(out, exist_ok=True); spec.save(out)
print("saved", out, "%.0f MB" % (sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6))
