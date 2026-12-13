//! SentencePiece-style BPE tokenizer (Llama-2, Gemma, Mistral, Phi) from GGUF
//! `tokenizer.ggml.tokens` + `tokenizer.ggml.scores`. Owner: WS1.
//!
//! Algorithm (same idea as llama.cpp's SPM path): spaces become U+2581 (`▁`), an optional `▁`
//! is prepended to the text (`tokenizer.ggml.add_space_prefix`, default true), the text is split
//! into characters, and adjacent symbols are merged greedily by the highest vocab score
//! (leftmost on ties) while their concatenation is a vocab token. Characters left unmatched fall
//! back to `<0xXX>` byte tokens, or the unknown token when the vocab has no byte tokens.
//!
//! Limits: merging is done per chunk, where a chunk starts at each `▁` that follows a non-`▁`
//! character, so a vocab token holding `▁` in the middle (such as `a▁b`) is never produced.
//! No Unicode normalisation (NFKC etc.) is applied. Special tokens (token_type 3/4) are matched
//! literally and the space prefix is added only when the text starts with plain text.

use crate::error::{FormatError, Result};
use crate::tokenizer::{opt_id, special_flags, str_array};
use crate::{MetaValue, ModelSource};
use std::collections::HashMap;

const SP: char = '\u{2581}';

pub struct SpmTokenizer {
    tokens: Vec<String>,
    scores: Vec<f32>,
    ids: HashMap<String, u32>,
    /// `byte_ids[b]` is the id of `<0xBB>` when present.
    byte_ids: [Option<u32>; 256],
    /// token id -> byte for `<0xBB>` tokens
    id_byte: HashMap<u32, u8>,
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    add_prefix: bool,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub unk: Option<u32>,
}

fn byte_token(s: &str) -> Option<u8> {
    let h = s.strip_prefix("<0x")?.strip_suffix('>')?;
    (h.len() == 2)
        .then(|| u8::from_str_radix(h, 16).ok())
        .flatten()
}

impl SpmTokenizer {
    pub fn from_vocab(
        tokens: Vec<String>,
        scores: Vec<f32>,
        special: &[bool],
        add_prefix: bool,
    ) -> Result<Self> {
        if scores.len() != tokens.len() {
            return Err(FormatError::Invalid(format!(
                "{} scores for {} tokens",
                scores.len(),
                tokens.len()
            )));
        }
        let mut ids = HashMap::with_capacity(tokens.len());
        let mut byte_ids = [None; 256];
        let mut id_byte = HashMap::new();
        let mut is_special = vec![false; tokens.len()];
        let mut specials = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t.clone()).or_insert(i as u32);
            if let Some(b) = byte_token(t) {
                byte_ids[b as usize].get_or_insert(i as u32);
                id_byte.insert(i as u32, b);
            } else if special.get(i).copied().unwrap_or(false) && !t.is_empty() {
                is_special[i] = true;
                specials.push((t.clone(), i as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(Self {
            tokens,
            scores,
            ids,
            byte_ids,
            id_byte,
            specials,
            is_special,
            add_prefix,
            bos: None,
            eos: None,
            unk: None,
        })
    }

    pub fn from_source(src: &dyn ModelSource) -> Result<Self> {
        let tokens = str_array(src, "tokenizer.ggml.tokens")?;
        let scores = match src.meta("tokenizer.ggml.scores") {
            Some(MetaValue::Array(a)) => a
                .iter()
                .map(|v| match v {
                    MetaValue::Float(f) => Ok(*f as f32),
                    MetaValue::Int(i) => Ok(*i as f32),
                    _ => Err(FormatError::Invalid("tokenizer.ggml.scores element".into())),
                })
                .collect::<Result<Vec<f32>>>()?,
            _ => return Err(FormatError::Invalid("missing tokenizer.ggml.scores".into())),
        };
        let add_prefix = !matches!(
            src.meta("tokenizer.ggml.add_space_prefix"),
            Some(MetaValue::Bool(false))
        );
        let mut t = Self::from_vocab(tokens, scores, &special_flags(src), add_prefix)?;
        t.bos = opt_id(src, "tokenizer.ggml.bos_token_id");
        t.eos = opt_id(src, "tokenizer.ggml.eos_token_id");
        t.unk = opt_id(src, "tokenizer.ggml.unknown_token_id");
        Ok(t)
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    fn encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut sym: Vec<String> = chunk.chars().map(String::from).collect();
        loop {
            let mut best: Option<(f32, usize)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                let joined = format!("{}{}", sym[i], sym[i + 1]);
                if let Some(&id) = self.ids.get(&joined) {
                    let sc = self.scores[id as usize];
                    if !matches!(best, Some((b, _)) if b >= sc) {
                        best = Some((sc, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let next = sym.remove(i + 1);
            sym[i].push_str(&next);
        }
        for s in sym {
            if let Some(&id) = self.ids.get(&s) {
                out.push(id);
                continue;
            }
            for b in s.bytes() {
                match (self.byte_ids[b as usize], self.unk) {
                    (Some(id), _) | (None, Some(id)) => out.push(id),
                    (None, None) => {
                        return Err(FormatError::Invalid(format!(
                            "no token for byte {b:#04x} and no unknown token"
                        )))
                    }
                }
            }
        }
        Ok(())
    }

    fn encode_plain(&self, text: &str, prefix: bool, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let mut s = String::with_capacity(text.len() + 3);
        if prefix {
            s.push(SP);
        }
        s.extend(text.chars().map(|c| if c == ' ' { SP } else { c }));
        let mut start = 0;
        let mut prev_sp = true; // a leading run of ▁ stays in the first chunk
        for (i, c) in s.char_indices() {
            if c == SP && !prev_sp {
                self.encode_chunk(&s[start..i], out)?;
                start = i;
            }
            prev_sp = c == SP;
        }
        self.encode_chunk(&s[start..], out)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        let mut first = true;
        while !rest.is_empty() {
            let hit = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id)))
                .min_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            let (plain, tail) = match hit {
                Some((p, len, id)) => (&rest[..p], Some((len, id))),
                None => (rest, None),
            };
            self.encode_plain(plain, first && self.add_prefix, &mut out)?;
            first = false;
            match tail {
                Some((len, id)) => {
                    out.push(id);
                    rest = &rest[plain.len() + len..];
                }
                None => break,
            }
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            let t = self
                .tokens
                .get(id as usize)
                .ok_or_else(|| FormatError::Invalid(format!("token id {id} out of range")))?;
            if let Some(&b) = self.id_byte.get(&id) {
                bytes.push(b);
            } else if self.is_special[id as usize] {
                bytes.extend(t.as_bytes());
            } else {
                let mut buf = [0u8; 4];
                for c in t.chars() {
                    let c = if c == SP { ' ' } else { c };
                    bytes.extend(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        let mut s = String::from_utf8_lossy(&bytes).into_owned();
        if self.add_prefix && s.starts_with(' ') {
            s.remove(0);
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufFile, GgufWriter};

    /// ids: 0 <unk>, 1 <s>, 2 </s>, 3..=258 byte tokens, then pieces.
    fn vocab(with_bytes: bool) -> (Vec<String>, Vec<f32>, Vec<bool>) {
        let mut t: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
        let mut sc = vec![0.0f32; 3];
        let mut sp = vec![false, true, true];
        if with_bytes {
            for b in 0..=255u32 {
                t.push(format!("<0x{b:02X}>"));
                sc.push(0.0);
                sp.push(false);
            }
        }
        for (p, s) in [
            ("\u{2581}", -10.0),
            ("h", -10.0),
            ("e", -10.0),
            ("l", -10.0),
            ("o", -10.0),
            ("w", -10.0),
            ("r", -10.0),
            ("d", -10.0),
            ("he", -1.0),
            ("ll", -2.0),
            ("hell", -3.0),
            ("hello", -4.0),
            ("\u{2581}hello", -5.0),
            ("or", -1.5),
            ("wor", -3.5),
            ("ld", -2.5),
            ("world", -4.5),
            ("\u{2581}world", -5.5),
        ] {
            t.push(p.into());
            sc.push(s);
            sp.push(false);
        }
        (t, sc, sp)
    }

    fn tok() -> SpmTokenizer {
        let (t, s, sp) = vocab(true);
        let mut k = SpmTokenizer::from_vocab(t, s, &sp, true).unwrap();
        k.unk = Some(0);
        k
    }

    #[test]
    fn merges_by_score() {
        let k = tok();
        let ids = k.encode("hello world").unwrap();
        let names: Vec<_> = ids.iter().map(|&i| k.token(i).unwrap()).collect();
        assert_eq!(names, vec!["\u{2581}hello", "\u{2581}world"]);
        assert_eq!(k.decode(&ids).unwrap(), "hello world");
    }

    #[test]
    fn byte_fallback_roundtrip() {
        let k = tok();
        for s in [
            "",
            "hello",
            "héllo wörld 世界",
            " leading",
            "two  spaces",
            "line\nbreak",
            "trailing ",
            "🚀 ok",
        ] {
            let ids = k.encode(s).unwrap();
            assert_eq!(k.decode(&ids).unwrap(), s, "text {s:?}");
        }
        // 'é' is not in the vocab: two byte tokens
        let ids = k.encode("\u{e9}").unwrap();
        assert!(ids.contains(&k.token_id("<0xC3>").unwrap()));
        assert!(ids.contains(&k.token_id("<0xA9>").unwrap()));
    }

    #[test]
    fn unknown_without_byte_tokens() {
        let (t, s, sp) = vocab(false);
        let mut k = SpmTokenizer::from_vocab(t, s, &sp, true).unwrap();
        assert!(k.encode("z").is_err());
        k.unk = Some(0);
        assert!(k.encode("z").unwrap().contains(&0));
    }

    #[test]
    fn special_tokens_and_no_prefix_mode() {
        let k = tok();
        let ids = k.encode("<s>hello</s>").unwrap();
        assert_eq!(ids[0], 1);
        assert_eq!(*ids.last().unwrap(), 2);
        assert_eq!(k.decode(&ids).unwrap(), "<s>hello</s>");
        let (t, s, sp) = vocab(true);
        let k2 = SpmTokenizer::from_vocab(t, s, &sp, false).unwrap();
        let ids = k2.encode("hello").unwrap();
        assert_eq!(k2.token(ids[0]).unwrap(), "hello");
        assert_eq!(k2.decode(&ids).unwrap(), "hello");
    }

    #[test]
    fn bad_inputs() {
        let (t, mut s, sp) = vocab(true);
        s.pop();
        assert!(SpmTokenizer::from_vocab(t, s, &sp, true).is_err());
        assert!(tok().decode(&[u32::MAX]).is_err());
    }

    #[test]
    fn loads_from_gguf_metadata() {
        let (t, s, sp) = vocab(true);
        let mut w = GgufWriter::new();
        w.meta(
            "tokenizer.ggml.tokens",
            MetaValue::Array(t.iter().cloned().map(MetaValue::Str).collect()),
        );
        w.meta(
            "tokenizer.ggml.scores",
            MetaValue::Array(s.iter().map(|&x| MetaValue::Float(x as f64)).collect()),
        );
        w.meta(
            "tokenizer.ggml.token_type",
            MetaValue::Array(
                sp.iter()
                    .map(|&x| MetaValue::Int(if x { 3 } else { 1 }))
                    .collect(),
            ),
        );
        w.meta("tokenizer.ggml.bos_token_id", MetaValue::Int(1));
        w.meta("tokenizer.ggml.eos_token_id", MetaValue::Int(2));
        w.meta("tokenizer.ggml.unknown_token_id", MetaValue::Int(0));
        let g = GgufFile::parse(w.to_bytes().unwrap()).unwrap();
        let k = SpmTokenizer::from_source(&g).unwrap();
        assert_eq!((k.bos, k.eos, k.unk), (Some(1), Some(2), Some(0)));
        let ids = k.encode("hello world").unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(k.vocab_size(), t.len());
        let empty = GgufFile::parse(GgufWriter::new().to_bytes().unwrap()).unwrap();
        assert!(SpmTokenizer::from_source(&empty).is_err());
    }
}
