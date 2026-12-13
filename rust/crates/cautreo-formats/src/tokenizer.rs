//! Byte-level BPE tokenizer (GPT-2 / Llama-3 / Qwen style) built from GGUF
//! `tokenizer.ggml.tokens` + `tokenizer.ggml.merges`. Owner: WS1.
//!
//! Limits (documented approximations):
//! - Pre-tokenization is a regex-free approximation of the GPT-2 pattern: a piece is an optional
//!   single leading space plus a run of letters, digits or other symbols; whitespace runs keep
//!   their last space for the following word. English contractions (`'s`, `'t`, ...) are not
//!   split specially and Llama-3/Qwen digit grouping (1-3 digits) is not applied, so ids can
//!   differ from the reference tokenizer on such text. Decoding is exact regardless.
//! - Special tokens (`tokenizer.ggml.token_type` 3 = control, 4 = user-defined) are matched
//!   literally in the input text; there is no normalisation and no added BOS/EOS (use the
//!   `bos` / `eos` fields).
//! - SentencePiece-style models use `SpmTokenizer` (W1-7) instead.

use crate::error::{FormatError, Result};
use crate::{MetaValue, ModelSource};
use std::collections::HashMap;

/// GPT-2 `bytes_to_unicode`: printable bytes map to themselves, the rest to U+0100...
pub fn byte_to_char_table() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut next = 256u32;
    for (b, slot) in t.iter_mut().enumerate() {
        let b = b as u32;
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
        *slot = if printable {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    t
}

pub(crate) fn str_array(src: &dyn ModelSource, key: &str) -> Result<Vec<String>> {
    Ok(str_refs(src, key)?.into_iter().map(str::to_string).collect())
}

/// Borrowed form of `str_array` (no copy of each string).
pub(crate) fn str_refs<'a>(src: &'a dyn ModelSource, key: &str) -> Result<Vec<&'a str>> {
    match src.meta(key) {
        Some(v) => v
            .strs()
            .ok_or_else(|| FormatError::Invalid(format!("{key}: non-string element"))),
        None => Err(FormatError::Invalid(format!("missing metadata {key}"))),
    }
}

pub(crate) fn opt_id(src: &dyn ModelSource, key: &str) -> Option<u32> {
    match src.meta(key) {
        Some(MetaValue::Int(i)) => u32::try_from(*i).ok(),
        _ => None,
    }
}

/// Per-token flags from `tokenizer.ggml.token_type` (3 control, 4 user-defined => special).
pub(crate) fn special_flags(src: &dyn ModelSource) -> Vec<bool> {
    match src.meta("tokenizer.ggml.token_type").and_then(MetaValue::ints) {
        Some(a) => a.iter().map(|&v| matches!(v, 3 | 4)).collect(),
        None => Vec::new(),
    }
}

#[derive(PartialEq, Clone, Copy)]
enum Class {
    Letter,
    Digit,
    Other,
}

fn class(c: char) -> Class {
    if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else {
        Class::Other
    }
}

/// Splits `text` into pre-tokenization pieces; concatenating them yields `text`.
pub fn pre_split(text: &str) -> Vec<&str> {
    let ch: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| ch.get(i).map_or(text.len(), |p| p.0);
    let mut out = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        if ch[i].1.is_whitespace() {
            let mut j = i;
            while j < ch.len() && ch[j].1.is_whitespace() {
                j += 1;
            }
            if j < ch.len() && ch[j - 1].1 == ' ' {
                if j - 1 > i {
                    out.push(&text[at(i)..at(j - 1)]);
                }
                i = j - 1; // the last space prefixes the next word
            } else {
                out.push(&text[at(i)..at(j)]);
                i = j;
                continue;
            }
        }
        // optional single leading space (always followed by a non-space here), then one class run
        let mut j = i;
        if ch[j].1 == ' ' {
            j += 1;
        }
        let cl = class(ch[j].1);
        while j < ch.len() && !ch[j].1.is_whitespace() && class(ch[j].1) == cl {
            j += 1;
        }
        out.push(&text[at(i)..at(j)]);
        i = j;
    }
    out
}

/// Qwen2/Qwen3.5 pre-tokenizer (llama.cpp `qwen2` / `qwen35` regex), hand-coded:
/// `'s|'t|'re|'ve|'m|'ll|'d` (any case) | `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` | `\p{N}` |
/// ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` | `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`.
/// `\p{L}`/`\p{M}` are approximated by `char::is_alphabetic` (no mark table in std).
pub fn pre_split_qwen(text: &str) -> Vec<&str> {
    let ch: Vec<(usize, char)> = text.char_indices().collect();
    let n = ch.len();
    let at = |i: usize| ch.get(i).map_or(text.len(), |p| p.0);
    let c = |i: usize| ch[i].1;
    let letter = |x: char| x.is_alphabetic();
    let num = |x: char| x.is_numeric() && !x.is_alphabetic();
    let nl = |x: char| x == '\r' || x == '\n';
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let mut j = i;
        // 1. contractions
        if c(i) == '\'' && i + 1 < n {
            let rest: String = ch[i + 1..n.min(i + 3)].iter().map(|p| p.1.to_ascii_lowercase()).collect();
            for suf in ["re", "ve", "ll", "s", "t", "m", "d"] {
                if rest.starts_with(suf) {
                    j = i + 1 + suf.len();
                    break;
                }
            }
        }
        // 2. optional non-letter/number/newline prefix + letters
        if j == i {
            let k = if !nl(c(i)) && !letter(c(i)) && !num(c(i)) { i + 1 } else { i };
            let mut e = k;
            while e < n && letter(c(e)) {
                e += 1;
            }
            if e > k {
                j = e;
            }
        }
        // 3. one number char
        if j == i && num(c(i)) {
            j = i + 1;
        }
        // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        if j == i {
            let k = if c(i) == ' ' { i + 1 } else { i };
            let mut e = k;
            while e < n && !c(e).is_whitespace() && !letter(c(e)) && !num(c(e)) {
                e += 1;
            }
            if e > k {
                while e < n && nl(c(e)) {
                    e += 1;
                }
                j = e;
            }
        }
        if j == i {
            // whitespace at i
            let mut e = i;
            while e < n && c(e).is_whitespace() {
                e += 1;
            }
            // 5. `\s*[\r\n]+`: longest prefix of the run ending in a newline
            if let Some(last_nl) = (i..e).rev().find(|&q| nl(c(q))) {
                j = last_nl + 1;
            } else if e == n || e - i == 1 {
                // 6/7. whole run (end of text, or a single space before a word)
                j = e;
            } else {
                // 6. `\s+(?!\S)`: leave the last space for the next word
                j = e - 1;
            }
        }
        out.push(&text[at(i)..at(j)]);
        i = j;
    }
    out
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PreSplit {
    Generic,
    Qwen,
}

/// Vocabulary in compact form: token strings back to back in one arena, and an
/// open-addressing table (FNV-1a) from string to id. About 10 bytes per token instead of
/// ~100 with `Vec<String>` + `HashMap<String, u32>`.
struct Vocab {
    strs: crate::StrList,
    table: Vec<u32>,
}

impl Vocab {
    fn hash(s: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in s {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn new<'a>(tokens: impl Iterator<Item = &'a str>) -> Self {
        let mut strs = crate::StrList::new();
        for t in tokens {
            strs.push(t);
        }
        let cap = (strs.len() * 2).next_power_of_two().max(16);
        let mut table = vec![u32::MAX; cap];
        for i in 0..strs.len() {
            let t = strs.get(i).unwrap_or("");
            let mut j = Self::hash(t.as_bytes()) as usize & (cap - 1);
            loop {
                let e = table[j];
                if e == u32::MAX {
                    table[j] = i as u32;
                    break;
                }
                // first id wins for duplicate strings (as `entry().or_insert`)
                if strs.get(e as usize) == Some(t) {
                    break;
                }
                j = (j + 1) & (cap - 1);
            }
        }
        Self { strs, table }
    }

    fn len(&self) -> usize {
        self.strs.len()
    }

    fn get(&self, id: u32) -> Option<&str> {
        self.strs.get(id as usize)
    }

    fn id(&self, t: &str) -> Option<u32> {
        let cap = self.table.len();
        let mut j = Self::hash(t.as_bytes()) as usize & (cap - 1);
        loop {
            let e = self.table[j];
            if e == u32::MAX {
                return None;
            }
            if self.strs.get(e as usize) == Some(t) {
                return Some(e);
            }
            j = (j + 1) & (cap - 1);
        }
    }
}

pub struct BpeTokenizer {
    pub pre: PreSplit,
    /// A pre-token that is itself in the vocab is emitted whole, without merges
    /// (llama.cpp `ignore_merges`, set for the `qwen4` pre-tokenizer).
    pub ignore_merges: bool,
    vocab: Vocab,
    /// Sorted by key `(left id << 32) | right id`: (key, rank, merged id); the lowest rank wins.
    merges: Vec<(u64, u32, u32)>,
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
}

impl BpeTokenizer {
    /// `merges` are "left right" strings in rank order. `special[i]` marks token i as special.
    pub fn from_vocab(tokens: Vec<String>, merges: &[String], special: &[bool]) -> Result<Self> {
        Self::from_lists(
            tokens.iter().map(String::as_str),
            merges.iter().map(String::as_str),
            special,
        )
    }

    fn from_lists<'a, 'b>(
        tokens: impl Iterator<Item = &'a str>,
        merges: impl Iterator<Item = &'b str>,
        special: &[bool],
    ) -> Result<Self> {
        let vocab = Vocab::new(tokens);
        let mut m = Vec::new();
        let mut cat = String::new();
        for (rank, line) in merges.enumerate() {
            let (l, r) = line
                .split_once(' ')
                .ok_or_else(|| FormatError::Invalid(format!("bad merge {line:?}")))?;
            let get = |s: &str| {
                vocab
                    .id(s)
                    .ok_or_else(|| FormatError::Invalid(format!("merge token {s:?} not in vocab")))
            };
            cat.clear();
            cat.push_str(l);
            cat.push_str(r);
            let (a, b, ab) = (get(l)?, get(r)?, get(&cat)?);
            m.push((((a as u64) << 32) | b as u64, rank as u32, ab));
        }
        // stable sort keeps rank order inside a key; keep the first (lowest rank)
        m.sort_by_key(|e| e.0);
        m.dedup_by_key(|e| e.0);
        m.shrink_to_fit();
        let b2u = byte_to_char_table();
        let u2b = b2u.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let mut is_special = vec![false; vocab.len()];
        let mut specials = Vec::new();
        for (i, flag) in is_special.iter_mut().enumerate() {
            let t = vocab.get(i as u32).unwrap_or("");
            if special.get(i).copied().unwrap_or(false) && !t.is_empty() {
                *flag = true;
                specials.push((t.to_string(), i as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(Self {
            vocab,
            merges: m,
            specials,
            is_special,
            b2u,
            u2b,
            bos: None,
            eos: None,
            pre: PreSplit::Generic,
            ignore_merges: false,
        })
    }

    fn merge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let k = ((a as u64) << 32) | b as u64;
        self.merges.binary_search_by_key(&k, |e| e.0).ok().map(|i| (self.merges[i].1, self.merges[i].2))
    }

    /// Reads `tokenizer.ggml.{tokens,merges,token_type,bos_token_id,eos_token_id}`.
    pub fn from_source(src: &dyn ModelSource) -> Result<Self> {
        let tokens = str_refs(src, "tokenizer.ggml.tokens")?;
        let merges = str_refs(src, "tokenizer.ggml.merges")?;
        let mut t = Self::from_lists(tokens.into_iter(), merges.into_iter(), &special_flags(src))?;
        t.bos = opt_id(src, "tokenizer.ggml.bos_token_id");
        t.eos = opt_id(src, "tokenizer.ggml.eos_token_id");
        if let Some(MetaValue::Str(p)) = src.meta("tokenizer.ggml.pre") {
            if matches!(p.as_str(), "qwen2" | "qwen35" | "qwen4" | "deepseek-r1-qwen") {
                t.pre = PreSplit::Qwen;
            }
            t.ignore_merges = p == "qwen4";
        }
        Ok(t)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.vocab.get(id)
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.vocab.id(text)
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut sym: Vec<u32> = Vec::new();
        if self.ignore_merges {
            let whole: String = word.bytes().map(|b| self.b2u[b as usize]).collect();
            if let Some(id) = self.vocab.id(&whole) {
                out.push(id);
                return Ok(());
            }
        }
        let mut buf = [0u8; 4];
        for b in word.bytes() {
            let s = self.b2u[b as usize].encode_utf8(&mut buf);
            sym.push(self.vocab.id(s).ok_or_else(|| {
                FormatError::Invalid(format!("byte {b:#04x} has no token in vocab"))
            })?);
        }
        loop {
            let best = sym
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merge(w[0], w[1]).map(|(r, m)| (r, i, m)))
                .min();
            let Some((_, i, merged)) = best else { break };
            sym[i] = merged;
            sym.remove(i + 1);
        }
        out.extend(sym);
        Ok(())
    }

    /// Encodes text to token ids. Errors when a byte has no vocab entry.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // earliest special occurrence; the longest wins on ties
            let hit = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id)))
                .min_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            let (plain, tail) = match hit {
                Some((p, len, id)) => (&rest[..p], Some((len, id))),
                None => (rest, None),
            };
            let words = match self.pre {
                PreSplit::Generic => pre_split(plain),
                PreSplit::Qwen => pre_split_qwen(plain),
            };
            for w in words {
                self.bpe_word(w, &mut out)?;
            }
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

    /// Decodes ids back to text (invalid UTF-8 from partial sequences becomes U+FFFD).
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            let t = self
                .vocab
                .get(id)
                .ok_or_else(|| FormatError::Invalid(format!("token id {id} out of range")))?;
            if self.is_special[id as usize] {
                bytes.extend(t.as_bytes());
                continue;
            }
            for c in t.chars() {
                bytes.push(*self.u2b.get(&c).ok_or_else(|| {
                    FormatError::Invalid(format!("token {id} holds non byte-level char {c:?}"))
                })?);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufFile, GgufWriter};

    /// 256 byte tokens (ids 0..=255 in byte order) + merged tokens + one special token.
    fn synthetic() -> (Vec<String>, Vec<String>, Vec<bool>) {
        let b2u = byte_to_char_table();
        let mut tokens: Vec<String> = b2u.iter().map(|c| c.to_string()).collect();
        let g = b2u[b' ' as usize];
        let ms: Vec<String> = [
            "h e".to_string(),
            "l l".into(),
            "he ll".into(),
            "hell o".into(),
            "o r".into(),
            "l d".into(),
            format!("{g} w"),
            format!("{g}w or"),
            format!("{g}wor ld"),
        ]
        .into();
        for m in &ms {
            let (l, r) = m.split_once(' ').unwrap();
            tokens.push(format!("{l}{r}"));
        }
        tokens.push("<|eot|>".into());
        let mut special = vec![false; tokens.len()];
        *special.last_mut().unwrap() = true;
        (tokens, ms, special)
    }

    fn tok() -> BpeTokenizer {
        let (t, m, s) = synthetic();
        BpeTokenizer::from_vocab(t, &m, &s).unwrap()
    }

    #[test]
    fn byte_table_matches_gpt2() {
        let t = byte_to_char_table();
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(t[b' ' as usize], '\u{120}'); // "Ġ"
        assert_eq!(t[b'\n' as usize], '\u{10a}'); // "Ċ"
        assert_eq!(t[0], '\u{100}');
        let set: std::collections::HashSet<_> = t.iter().collect();
        assert_eq!(set.len(), 256);
    }

    #[test]
    fn encodes_merged_words() {
        let t = tok();
        let ids = t.encode("hello world").unwrap();
        assert_eq!(ids.len(), 2, "{ids:?}");
        assert_eq!(t.token(ids[0]).unwrap(), "hello");
        assert_eq!(t.token(ids[1]).unwrap(), "\u{120}world");
        assert_eq!(t.decode(&ids).unwrap(), "hello world");
    }

    #[test]
    fn unmerged_text_falls_back_to_bytes() {
        let t = tok();
        let ids = t.encode("xyz").unwrap();
        assert_eq!(ids, vec![b'x' as u32, b'y' as u32, b'z' as u32]);
    }

    #[test]
    fn ignore_merges_keeps_vocab_words_whole() {
        // "xyz" is a vocab entry with no merge path to it: plain BPE gives bytes,
        // the qwen4 rule (llama.cpp `ignore_merges`) gives the one token.
        let (mut t, m, mut s) = synthetic();
        t.push("xyz".into());
        s.push(false);
        let mut tk = BpeTokenizer::from_vocab(t, &m, &s).unwrap();
        assert_eq!(tk.encode("xyz").unwrap().len(), 3);
        tk.ignore_merges = true;
        let ids = tk.encode("xyz").unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(tk.token(ids[0]).unwrap(), "xyz");
        assert_eq!(tk.decode(&tk.encode("hello world xyz").unwrap()).unwrap(), "hello world xyz");
    }

    #[test]
    fn roundtrips_arbitrary_text() {
        let t = tok();
        for s in [
            "",
            "hello",
            "héllo wörld 世界 🚀",
            "  leading and   multiple   spaces  ",
            "line1\nline2\r\n\ttab",
            "digits 12345 and punct!?...",
            "he said hello world hello",
            "\u{0}\u{1}\u{7f}",
        ] {
            let ids = t.encode(s).unwrap();
            assert_eq!(t.decode(&ids).unwrap(), s, "text {s:?}");
        }
    }

    #[test]
    fn special_tokens_match_literally() {
        let t = tok();
        let eot = t.token_id("<|eot|>").unwrap();
        let ids = t.encode("hello<|eot|>hello<|eot|>").unwrap();
        assert_eq!(ids.iter().filter(|&&i| i == eot).count(), 2);
        assert_eq!(t.decode(&ids).unwrap(), "hello<|eot|>hello<|eot|>");
        assert_eq!(t.encode("<|eot|>").unwrap(), vec![eot]);
    }

    #[test]
    fn qwen_pre_split_matches_regex_examples() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("I'm 123 ok!!", &["I", "'m", " ", "1", "2", "3", " ok", "!!"]),
            ("a  b", &["a", " ", " b"]),
            ("x\n\ny", &["x", "\n\n", "y"]),
            ("end   ", &["end", "   "]),
            ("Xin chào, Việt Nam.", &["Xin", " chào", ",", " Việt", " Nam", "."]),
            ("(foo)\n", &["(foo", ")\n"]),
            ("  \n  x", &["  \n", " ", " x"]),
        ];
        for (s, want) in cases {
            assert_eq!(&pre_split_qwen(s), want, "{s:?}");
            assert_eq!(pre_split_qwen(s).concat(), *s);
        }
    }

    #[test]
    fn pre_split_concatenates_to_input() {
        for s in [
            "",
            " ",
            "  ",
            "a b",
            " a  b",
            "a   ",
            "x\n y",
            "it's 3.14!",
            "世界 ok",
            "a\t b",
        ] {
            assert_eq!(pre_split(s).concat(), s, "{s:?}");
        }
        assert_eq!(pre_split("hello world"), vec!["hello", " world"]);
        assert_eq!(pre_split("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pre_split("ab12!!"), vec!["ab", "12", "!!"]);
    }

    #[test]
    fn bad_vocab_and_ids_are_errors() {
        let (t, mut m, s) = synthetic();
        m.push("nope also".into());
        assert!(BpeTokenizer::from_vocab(t, &m, &s).is_err());
        let (t, _, s) = synthetic();
        assert!(BpeTokenizer::from_vocab(t, &["nospace".into()], &s).is_err());
        let tk = tok();
        assert!(tk.decode(&[u32::MAX]).is_err());
        let small = BpeTokenizer::from_vocab(vec!["a".into()], &[], &[]).unwrap();
        assert!(small.encode("b").is_err());
    }

    #[test]
    fn loads_from_gguf_metadata() {
        let (t, m, s) = synthetic();
        let n = t.len();
        let mut w = GgufWriter::new();
        let strs = |v: &[String]| MetaValue::Array(v.iter().cloned().map(MetaValue::Str).collect());
        w.meta("tokenizer.ggml.tokens", strs(&t));
        w.meta("tokenizer.ggml.merges", strs(&m));
        w.meta(
            "tokenizer.ggml.token_type",
            MetaValue::Array(
                s.iter()
                    .map(|&sp| MetaValue::Int(if sp { 3 } else { 1 }))
                    .collect(),
            ),
        );
        w.meta("tokenizer.ggml.bos_token_id", MetaValue::Int(1));
        w.meta("tokenizer.ggml.eos_token_id", MetaValue::Int(n as i64 - 1));
        let g = GgufFile::parse(w.to_bytes().unwrap()).unwrap();
        let tk = BpeTokenizer::from_source(&g).unwrap();
        assert_eq!(tk.vocab_size(), n);
        assert_eq!((tk.bos, tk.eos), (Some(1), Some(n as u32 - 1)));
        let ids = tk.encode("hello world<|eot|>").unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[2], tk.eos.unwrap());
        assert_eq!(tk.decode(&ids).unwrap(), "hello world<|eot|>");

        let g = GgufFile::parse(GgufWriter::new().to_bytes().unwrap()).unwrap();
        assert!(BpeTokenizer::from_source(&g).is_err());
    }
}
