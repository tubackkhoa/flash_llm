// Browser port of src/flash_tts/cli/vi_g2p.py. Keep the two in step:
// scripts/check_web_g2p.mjs compares them on real text.
import { init, loadLanguage, normalizeSync, phonemize } from "./vendor/uccharan/index.js";

const CONTOURS = {
  north: { "˧": "1", "˨˩": "2", "˧˩˨": "3", "˧ˀ˥": "4", "˨˦": "5", "˨˩ʔ": "6" },
  south: { "˧": "1", "˨˩": "2", "˨˩˦": "3", "˧˥": "5", "˨˩˨": "6" },
};
const LANG = { north: "vi", south: "vi-vn-x-south" };
const TONED = /[ˈˌ]([^\sˈˌ˥˦˧˨˩]*)([˥˦˧˨˩][˥˦˧˨˩ˀ]*ʔ?)/gu;
const VI_SYLLABLE =
  /^(ngh|ng|nh|gh|gi|kh|ph|qu|th|tr|ch|[bcdghklmnprstvx])?(uye|oai|oay|uay|uya|ieu|yeu|uoi|uou|oeo|oao|ie|ye|uo|ua|ia|oa|oe|ue|uy|ai|ao|au|ay|eo|eu|iu|oi|ui|uu|[aeiouy])(ng|nh|ch|[cmnpt])?$/;
const WORD = /\p{L}+(?:['’]\p{L}+)?/gu;

const words = (s) => s.split(/\s+/).filter(Boolean);
const isEnglish = (w) => /^[\x00-\x7f]*$/.test(w) && !VI_SYLLABLE.test(w.toLowerCase());
export const regionOf = (voice) => (voice.startsWith("vs_") ? "south" : "north");

export async function loadG2p() {
  await init();
  await Promise.all([loadLanguage("vi"), loadLanguage("vi-vn-x-south")]);
}

export async function normalizeVi(text) {
  // The async version would also fetch British English (0.6 MB), which changes nothing here.
  return normalizeSync(words(text).join(" ").normalize("NFC"), { lang: "vi" }).text;
}

function keepSouthernV(text, ipa) {
  const w = words(text), p = words(ipa);
  if (w.length !== p.length) return ipa;
  return p.map((x, i) => (/^[^\p{L}\p{N}_]*v/iu.test(w[i]) ? x.replace("j", "v") : x)).join(" ");
}

export async function phonemizeVi(text, region = "north") {
  // Hindi letters would make uccharan ask for data this page does not ship.
  text = await normalizeVi(text.replace(/[\u0900-\u097f]+/g, " "));
  const runs = [];
  let cur = false, start = 0;
  for (const m of text.matchAll(WORD)) {
    const eng = isEnglish(m[0]);
    if (eng !== cur) {
      if (text.slice(start, m.index).trim()) {
        runs.push([cur, text.slice(start, m.index)]);
        start = m.index;
      }
      cur = eng;
    }
  }
  if (text.slice(start).trim()) runs.push([cur, text.slice(start)]);

  const out = [];
  for (const [eng, chunk] of runs) {
    if (eng) {
      out.push(await phonemize(chunk.trim(), { lang: "en-us", profile: "kokoro" }));
      continue;
    }
    let ipa = await phonemize(chunk.trim(), { lang: LANG[region], improved: true });
    ipa = ipa.replace(TONED, (_, onset, tone) => CONTOURS[region][tone] + onset);
    out.push(region === "south" ? keepSouthernV(chunk, ipa) : ipa);
  }
  return out.map((p) => p.trim()).filter(Boolean).join(" ").replace(/\s+([,.!?;:…])/gu, "$1");
}

/** Phonemes in the language of the voice: en_* voices read American English, the others Vietnamese. */
export const isEnglishVoice = (voice) => voice.startsWith("en_");
export const phonesOf = (text, voice) =>
  isEnglishVoice(voice) ? phonemize(text, { lang: "en-us", profile: "kokoro" }) : phonemizeVi(text, regionOf(voice));

export function toIds(phones, vocab) {
  return [0, ...[...phones].filter((c) => c in vocab).map((c) => vocab[c]), 0];
}
