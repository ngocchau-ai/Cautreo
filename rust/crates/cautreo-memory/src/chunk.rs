//! Chunk store: raw text is tokenised by an injected tokenizer and cut into chunks of
//! `chunk_tokens` tokens (consecutive chunks share `overlap` tokens so short facts are never
//! split across every chunk). Each chunk keeps its id and the stream position of its first token.

/// Injected tokenizer. Tests use a whitespace tokenizer.
pub type Tokenizer = Box<dyn Fn(&str) -> Vec<u32> + Send + Sync>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub id: u32,
    /// Position (in the whole token stream) of the first token of this chunk.
    pub start: u64,
    pub tokens: Vec<u32>,
}

pub struct ChunkStore {
    tokenizer: Tokenizer,
    chunk_tokens: usize,
    overlap: usize,
    chunks: Vec<Chunk>,
    /// Tokens since the start of the next chunk (not yet emitted as a full chunk).
    pending: Vec<u32>,
    pending_start: u64,
    /// Tokens in `pending` not yet covered by an emitted chunk.
    fresh: usize,
    total_tokens: u64,
}

impl ChunkStore {
    /// `overlap` must be smaller than `chunk_tokens`, `chunk_tokens` must be > 0.
    pub fn new(tokenizer: Tokenizer, chunk_tokens: usize, overlap: usize) -> Result<Self, String> {
        if chunk_tokens == 0 || overlap >= chunk_tokens {
            return Err(format!(
                "invalid chunking: chunk_tokens={chunk_tokens} overlap={overlap}"
            ));
        }
        Ok(Self {
            tokenizer,
            chunk_tokens,
            overlap,
            chunks: Vec::new(),
            pending: Vec::new(),
            pending_start: 0,
            fresh: 0,
            total_tokens: 0,
        })
    }

    /// Appends raw text. Returns the ids of chunks completed by this call.
    pub fn append(&mut self, text: &str) -> Vec<u32> {
        let toks = (self.tokenizer)(text);
        self.append_tokens(&toks)
    }

    pub fn append_tokens(&mut self, toks: &[u32]) -> Vec<u32> {
        let first_new = self.chunks.len() as u32;
        self.total_tokens += toks.len() as u64;
        self.pending.extend_from_slice(toks);
        self.fresh += toks.len();
        let stride = self.chunk_tokens - self.overlap;
        while self.pending.len() >= self.chunk_tokens {
            self.emit(self.chunk_tokens);
            self.pending.drain(..stride);
            self.pending_start += stride as u64;
            self.fresh = self.pending.len().saturating_sub(self.overlap);
        }
        (first_new..self.chunks.len() as u32).collect()
    }

    /// Emits the trailing partial chunk, if it holds tokens not covered by any chunk yet.
    pub fn flush(&mut self) -> Option<u32> {
        if self.fresh == 0 || self.pending.is_empty() {
            return None;
        }
        let n = self.pending.len();
        self.emit(n);
        self.pending_start += n as u64;
        self.pending.clear();
        self.fresh = 0;
        Some(self.chunks.len() as u32 - 1)
    }

    fn emit(&mut self, n: usize) {
        let id = self.chunks.len() as u32;
        self.chunks.push(Chunk {
            id,
            start: self.pending_start,
            tokens: self.pending[..n].to_vec(),
        });
    }

    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        (self.tokenizer)(text)
    }
    pub fn get(&self, id: u32) -> Option<&Chunk> {
        self.chunks.get(id as usize)
    }
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
    pub fn total_tokens(&self) -> u64 {
        self.total_tokens
    }
    /// Bytes held by the store (token payload + chunk headers + pending buffer).
    pub fn bytes_held(&self) -> usize {
        self.chunks
            .iter()
            .map(|c| c.tokens.len() * 4 + std::mem::size_of::<Chunk>())
            .sum::<usize>()
            + self.pending.len() * 4
    }
}

/// Deterministic whitespace tokenizer (FNV-1a of the lowercased word) used by tests and the
/// long-context harness.
pub fn whitespace_tokenizer() -> Tokenizer {
    Box::new(|s: &str| {
        s.split_whitespace()
            .map(|w| {
                let mut h: u32 = 0x811c_9dc5;
                for b in w.to_lowercase().bytes() {
                    h ^= u32::from(b);
                    h = h.wrapping_mul(16_777_619);
                }
                h
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(n: usize) -> String {
        (0..n)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn rejects_bad_params() {
        assert!(ChunkStore::new(whitespace_tokenizer(), 0, 0).is_err());
        assert!(ChunkStore::new(whitespace_tokenizer(), 4, 4).is_err());
    }

    #[test]
    fn chunks_have_ids_and_positions() {
        let mut s = ChunkStore::new(whitespace_tokenizer(), 10, 0).unwrap();
        let done = s.append(&words(25));
        assert_eq!(done, vec![0, 1]);
        assert_eq!(s.get(0).unwrap().start, 0);
        assert_eq!(s.get(1).unwrap().start, 10);
        assert_eq!(s.flush(), Some(2));
        assert_eq!(s.get(2).unwrap().start, 20);
        assert_eq!(s.get(2).unwrap().tokens.len(), 5);
        assert_eq!(s.flush(), None);
        assert_eq!(s.total_tokens(), 25);
    }

    #[test]
    fn overlap_and_streaming_equal_one_shot() {
        let mut a = ChunkStore::new(whitespace_tokenizer(), 8, 3).unwrap();
        a.append(&words(40));
        a.flush();
        let mut b = ChunkStore::new(whitespace_tokenizer(), 8, 3).unwrap();
        for i in 0..40 {
            b.append(&format!("w{i}"));
        }
        b.flush();
        assert_eq!(a.len(), b.len());
        for i in 0..a.len() as u32 {
            assert_eq!(a.get(i), b.get(i));
        }
        // consecutive chunks share exactly `overlap` tokens
        let c0 = a.get(0).unwrap();
        let c1 = a.get(1).unwrap();
        assert_eq!(c1.start, 5);
        assert_eq!(&c0.tokens[5..], &c1.tokens[..3]);
        // every token is covered
        let last = a.get(a.len() as u32 - 1).unwrap();
        assert_eq!(last.start + last.tokens.len() as u64, 40);
    }

    #[test]
    fn no_redundant_tail_chunk() {
        let mut s = ChunkStore::new(whitespace_tokenizer(), 8, 3).unwrap();
        s.append(&words(8));
        // the 3 pending tokens are already inside chunk 0
        assert_eq!(s.flush(), None);
        assert_eq!(s.len(), 1);
    }
}
