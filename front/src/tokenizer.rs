//! Fast, zero-dependency, exact HF BPE tokenizer for Ergo (`tokenizer.json`).
//! Supports added_tokens (leftmost-longest), Replace(' ' -> '▁'), exact rank-ordered BPE
//! with BinaryHeap O(L log L), byte_fallback (<0x00>..<0xFF> = 249..504), and incremental
//! UTF-8 safe streaming decoding.

use crate::json::Parser;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::time::Instant;

pub const TOK_EOS: i32 = 1;
pub const TOK_BOS: i32 = 2;
pub const TOK_CTRL0: i32 = 7;
pub const TOK_CTRL1: i32 = 8;
pub const TOK_CTRL2: i32 = 9;
pub const TOK_CTRL3: i32 = 10;
pub const TOK_CTRL4: i32 = 11;
pub const TOK_CTRL100: i32 = 248;
pub const BYTE_BASE: i32 = 249; // <0x00> = 249 .. <0xFF> = 504

pub struct ErgoTokenizer {
    vocab: HashMap<String, i32>,
    id_to_piece: Vec<String>,
    is_special: Vec<bool>,
    merges: HashMap<u64, (u32, i32)>, // ((left << 32) | right) -> (rank, merged_id)
    added_by_first: Vec<Vec<(String, i32, bool)>>, // [256] sorted descending by byte length
}

impl ErgoTokenizer {
    pub fn from_tokenizer_json(path: &str) -> Result<Self, String> {
        let t0 = Instant::now();
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {}", path, e))?;
        let mut p = Parser::new(&raw);

        let mut vocab: HashMap<String, i32> = HashMap::with_capacity(270_000);
        let mut id_to_piece: Vec<String> = Vec::new();
        let mut is_special: Vec<bool> = Vec::new();
        let mut merges: HashMap<u64, (u32, i32)> = HashMap::with_capacity(560_000);
        let mut added_by_first: Vec<Vec<(String, i32, bool)>> = vec![Vec::new(); 256];

        if p.peek() != Some(b'{') {
            return Err("tokenizer.json root is not an object".into());
        }
        p.pos += 1;

        loop {
            if p.peek() == Some(b'}') {
                break;
            }
            let key = p.parse_string()?;
            if p.peek() != Some(b':') {
                return Err("expected ':' in root".into());
            }
            p.pos += 1;

            if key == "added_tokens" {
                Self::parse_added_tokens(&mut p, &mut added_by_first, &mut is_special)?;
            } else if key == "model" {
                Self::parse_model(&mut p, &mut vocab, &mut id_to_piece, &mut merges)?;
            } else {
                Self::skip_json_value(&mut p)?;
            }

            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    break;
                }
                _ => return Err(format!("unexpected byte at pos {}", p.pos)),
            }
        }

        // Ensure is_special covers full vocab
        if is_special.len() < id_to_piece.len() {
            is_special.resize(id_to_piece.len(), false);
        }
        // Sort each added_token bucket longest-first for leftmost-longest match
        for bucket in &mut added_by_first {
            bucket.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }

        eprintln!(
            "[ergo-serve] tokenizer loaded in {:.2}s (vocab={}, merges={})",
            t0.elapsed().as_secs_f64(),
            id_to_piece.len(),
            merges.len()
        );

        Ok(Self {
            vocab,
            id_to_piece,
            is_special,
            merges,
            added_by_first,
        })
    }

    fn parse_added_tokens(
        p: &mut Parser,
        added_by_first: &mut [Vec<(String, i32, bool)>],
        is_special: &mut Vec<bool>,
    ) -> Result<(), String> {
        if p.peek() != Some(b'[') {
            return Err("added_tokens not array".into());
        }
        p.pos += 1;
        if p.peek() == Some(b']') {
            p.pos += 1;
            return Ok(());
        }
        loop {
            let obj = p.parse_value()?;
            if let (Some(id), Some(content)) = (
                obj.get("id").and_then(|v| v.as_i64()),
                obj.get("content").and_then(|v| v.as_str()),
            ) {
                let spec = obj.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
                let id_i32 = id as i32;
                if id >= 0 {
                    let uid = id as usize;
                    if is_special.len() <= uid {
                        is_special.resize(uid + 1, false);
                    }
                    is_special[uid] = spec;
                }
                if let Some(&first_b) = content.as_bytes().first() {
                    added_by_first[first_b as usize].push((content.to_string(), id_i32, spec));
                }
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b']') => {
                    p.pos += 1;
                    break;
                }
                _ => return Err("bad added_tokens array".into()),
            }
        }
        Ok(())
    }

    fn parse_model(
        p: &mut Parser,
        vocab: &mut HashMap<String, i32>,
        id_to_piece: &mut Vec<String>,
        merges: &mut HashMap<u64, (u32, i32)>,
    ) -> Result<(), String> {
        if p.peek() != Some(b'{') {
            return Err("model not object".into());
        }
        p.pos += 1;
        loop {
            if p.peek() == Some(b'}') {
                p.pos += 1;
                break;
            }
            let key = p.parse_string()?;
            if p.peek() != Some(b':') {
                return Err("expected ':' in model".into());
            }
            p.pos += 1;

            if key == "vocab" {
                if p.peek() != Some(b'{') {
                    return Err("vocab not object".into());
                }
                p.pos += 1;
                if p.peek() == Some(b'}') {
                    p.pos += 1;
                } else {
                    loop {
                        let tok = p.parse_string()?;
                        if p.peek() != Some(b':') {
                            return Err("expected ':' in vocab".into());
                        }
                        p.pos += 1;
                        let id = p.parse_value()?.as_i64().ok_or("vocab id not int")? as i32;
                        if id >= 0 {
                            let uid = id as usize;
                            if id_to_piece.len() <= uid {
                                id_to_piece.resize(uid + 1, String::new());
                            }
                            id_to_piece[uid] = tok.clone();
                        }
                        vocab.insert(tok, id);
                        match p.peek() {
                            Some(b',') => p.pos += 1,
                            Some(b'}') => {
                                p.pos += 1;
                                break;
                            }
                            _ => return Err("bad vocab object".into()),
                        }
                    }
                }
            } else if key == "merges" {
                if p.peek() != Some(b'[') {
                    return Err("merges not array".into());
                }
                p.pos += 1;
                let mut rank: u32 = 0;
                if p.peek() == Some(b']') {
                    p.pos += 1;
                } else {
                    loop {
                        let (l_str, r_str) = match p.peek() {
                            Some(b'[') => {
                                p.pos += 1;
                                let a = p.parse_string()?;
                                if p.peek() != Some(b',') {
                                    return Err("expected ',' in merge pair".into());
                                }
                                p.pos += 1;
                                let b = p.parse_string()?;
                                if p.peek() != Some(b']') {
                                    return Err("expected ']' in merge pair".into());
                                }
                                p.pos += 1;
                                (a, b)
                            }
                            Some(b'"') => {
                                let pair = p.parse_string()?;
                                let mut sp = pair.splitn(2, ' ');
                                let a = sp.next().unwrap_or("").to_string();
                                let b = sp.next().unwrap_or("").to_string();
                                (a, b)
                            }
                            _ => return Err("unexpected merge entry".into()),
                        };
                        if let (Some(&lid), Some(&rid)) = (vocab.get(&l_str), vocab.get(&r_str)) {
                            let mut merged = String::with_capacity(l_str.len() + r_str.len());
                            merged.push_str(&l_str);
                            merged.push_str(&r_str);
                            if let Some(&mid) = vocab.get(&merged) {
                                let pair_key = ((lid as u64) << 32) | (rid as u32 as u64);
                                merges.entry(pair_key).or_insert((rank, mid));
                            }
                        }
                        rank += 1;
                        match p.peek() {
                            Some(b',') => p.pos += 1,
                            Some(b']') => {
                                p.pos += 1;
                                break;
                            }
                            _ => return Err("bad merges array".into()),
                        }
                    }
                }
            } else {
                Self::skip_json_value(p)?;
            }

            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => return Err("bad model object".into()),
            }
        }
        Ok(())
    }

    fn skip_json_value(p: &mut Parser) -> Result<(), String> {
        let _ = p.parse_value()?;
        Ok(())
    }

    /// Encode text into Ergo token IDs (matches HF ErgoTokenizer BPE + added_tokens + byte_fallback).
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut seg_start = 0usize;

        while i < bytes.len() {
            let bucket = &self.added_by_first[bytes[i] as usize];
            let mut matched: Option<(usize, i32)> = None;
            if !bucket.is_empty() {
                for (tok_str, tok_id, is_spec) in bucket {
                    if *is_spec && !allow_special {
                        continue;
                    }
                    let tlen = tok_str.len();
                    if i + tlen <= bytes.len() && &bytes[i..i + tlen] == tok_str.as_bytes() {
                        matched = Some((tlen, *tok_id));
                        break;
                    }
                }
            }
            if let Some((tlen, tok_id)) = matched {
                if i > seg_start {
                    self.encode_bpe_segment(&text[seg_start..i], &mut out);
                }
                out.push(tok_id);
                i += tlen;
                seg_start = i;
            } else {
                // Advance to next UTF-8 character boundary
                i += 1;
                while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                    i += 1;
                }
            }
        }
        if seg_start < bytes.len() {
            self.encode_bpe_segment(&text[seg_start..], &mut out);
        }
        out
    }

    fn encode_bpe_segment(&self, seg: &str, out: &mut Vec<i32>) {
        if seg.is_empty() {
            return;
        }
        // Normalizer: Replace(' ' -> '▁')
        let norm = seg.replace(' ', "\u{2581}");
        let mut ids: Vec<i32> = Vec::with_capacity(norm.len());
        let mut char_buf = [0u8; 4];

        for ch in norm.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.vocab.get(s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    ids.push(BYTE_BASE + b as i32);
                }
            }
        }

        let n = ids.len();
        if n <= 1 {
            out.extend_from_slice(&ids);
            return;
        }

        // Exact O(L log L) BPE via doubly-linked list + min-heap of (rank, left_pos)
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as isize } else { -1 })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);

        for i in 0..n - 1 {
            let key = ((ids[i] as u64) << 32) | (ids[i + 1] as u32 as u64);
            if let Some(&(rank, _)) = self.merges.get(&key) {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((rank, l))) = heap.pop() {
            if !alive[l] {
                continue;
            }
            let r_isize = next[l];
            if r_isize < 0 {
                continue;
            }
            let r = r_isize as usize;
            if !alive[r] {
                continue;
            }
            let key = ((ids[l] as u64) << 32) | (ids[r] as u32 as u64);
            let Some(&(cur_rank, merged_id)) = self.merges.get(&key) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }

            // Perform merge: l absorbs r
            ids[l] = merged_id;
            alive[r] = false;
            let nr = next[r];
            next[l] = nr;
            if nr >= 0 {
                prev[nr as usize] = l as isize;
                let k2 = ((ids[l] as u64) << 32) | (ids[nr as usize] as u32 as u64);
                if let Some(&(rk2, _)) = self.merges.get(&k2) {
                    heap.push(Reverse((rk2, l)));
                }
            }
            let pl = prev[l];
            if pl >= 0 {
                let p_idx = pl as usize;
                let k1 = ((ids[p_idx] as u64) << 32) | (ids[l] as u32 as u64);
                if let Some(&(rk1, _)) = self.merges.get(&k1) {
                    heap.push(Reverse((rk1, p_idx)));
                }
            }
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let idx = cur as usize;
            if alive[idx] {
                out.push(ids[idx]);
            }
            cur = next[idx];
        }
    }

    pub fn is_special_id(&self, id: i32) -> bool {
        if id < 0 {
            return true;
        }
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// Append decoded bytes of one token to `pending_bytes`, returning any complete valid UTF-8 prefix.
    pub fn push_decode_token(&self, id: i32, pending_bytes: &mut Vec<u8>, skip_special: bool) -> String {
        if id < 0 || (id as usize) >= self.id_to_piece.len() {
            return String::new();
        }
        if skip_special && self.is_special_id(id) {
            return String::new();
        }
        if (BYTE_BASE..BYTE_BASE + 256).contains(&id) {
            pending_bytes.push((id - BYTE_BASE) as u8);
            return drain_valid_utf8(pending_bytes);
        }
        let mut out = String::new();
        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(pending_bytes));
            pending_bytes.clear();
        }
        let piece = &self.id_to_piece[id as usize];
        out.push_str(&piece.replace('\u{2581}', " "));
        out
    }

    pub fn flush_pending_bytes(pending_bytes: &mut Vec<u8>) -> String {
        if pending_bytes.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(pending_bytes).into_owned();
        pending_bytes.clear();
        s
    }
}

fn drain_valid_utf8(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(buf) {
            Ok(valid) => {
                out.push_str(valid);
                buf.clear();
                break;
            }
            Err(e) => {
                let n = e.valid_up_to();
                if n > 0 {
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[..n]) });
                    buf.drain(..n);
                }
                if let Some(bad_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..bad_len);
                } else {
                    // Incomplete multi-byte UTF-8 sequence at end; wait for next token
                    break;
                }
            }
        }
    }
    out
}
