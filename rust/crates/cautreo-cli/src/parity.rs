//! `cautreo parity`: compare our logits with Hugging Face reference vectors (`topk.bin`).
use cautreo_formats::ModelSource;
use cautreo_models::{DecoderModel, Model};
use std::path::Path;

pub struct RefPos {
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub lse: f32,
}

pub struct RefVectors {
    pub topk: usize,
    pub positions: Vec<RefPos>,
}

/// Parses `topk.bin`: b"CTRV", u32 version=1, u32 n_tokens, u32 topk, then per position
/// topk x (u32 id, f32 logit) and f32 logsumexp; all little-endian.
pub fn parse_topk(b: &[u8]) -> Result<RefVectors, String> {
    if b.len() < 16 || &b[..4] != b"CTRV" {
        return Err("topk.bin: bad magic".into());
    }
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    if u(4) != 1 {
        return Err(format!("topk.bin: unsupported version {}", u(4)));
    }
    let (n, k) = (u(8) as usize, u(12) as usize);
    let per = k * 8 + 4;
    if k == 0 || b.len() != 16 + n * per {
        return Err(format!(
            "topk.bin: size {} does not match n_tokens={n} topk={k}",
            b.len()
        ));
    }
    let positions = (0..n)
        .map(|p| {
            let o = 16 + p * per;
            let mut ids = Vec::with_capacity(k);
            let mut logits = Vec::with_capacity(k);
            for j in 0..k {
                ids.push(u(o + j * 8));
                logits.push(f32::from_bits(u(o + j * 8 + 4)));
            }
            RefPos {
                ids,
                logits,
                lse: f32::from_bits(u(o + k * 8)),
            }
        })
        .collect();
    Ok(RefVectors { topk: k, positions })
}

/// Writes `topk.bin` (used by tests to build self-consistent vectors).
#[cfg(test)]
pub fn write_topk(positions: &[RefPos], topk: usize) -> Vec<u8> {
    let mut out = b"CTRV".to_vec();
    for v in [1u32, positions.len() as u32, topk as u32] {
        out.extend(v.to_le_bytes());
    }
    for p in positions {
        for j in 0..topk {
            out.extend(p.ids[j].to_le_bytes());
            out.extend(p.logits[j].to_le_bytes());
        }
        out.extend(p.lse.to_le_bytes());
    }
    out
}

pub fn log_sum_exp(l: &[f32]) -> f64 {
    let m = l.iter().fold(f32::MIN, |a, b| a.max(*b)) as f64;
    m + l.iter().map(|v| (*v as f64 - m).exp()).sum::<f64>().ln()
}

/// Indices of the `k` largest logits, descending (ties: lower index first).
pub fn top_ids(l: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..l.len() as u32).collect();
    idx.sort_by(|a, b| {
        l[*b as usize]
            .partial_cmp(&l[*a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    idx.truncate(k);
    idx
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub top1_agree: f64,
    pub topk_overlap: f64,
    pub max_abs_logprob_diff: f64,
    pub positions: usize,
}

/// Runs `model` over `ids[..n]` and compares each position against `refv`.
pub fn compare<S: ModelSource + Send + Sync>(
    model: &DecoderModel<S>,
    ids: &[u32],
    refv: &RefVectors,
    max_positions: Option<usize>,
) -> Result<Stats, String> {
    let n = ids
        .len()
        .min(refv.positions.len())
        .min(max_positions.unwrap_or(usize::MAX));
    if n == 0 {
        return Err("no positions to compare".into());
    }
    let mut state = model.new_state();
    let (mut agree, mut overlap, mut maxd) = (0usize, 0f64, 0f64);
    let mut err: Option<String> = None;
    model.forward_each(&ids[..n], state.as_mut(), &mut |p, logits| {
        let r = &refv.positions[p];
        let ours = top_ids(logits, refv.topk);
        let ref_top1 = (0..r.ids.len())
            .max_by(|a, b| r.logits[*a].total_cmp(&r.logits[*b]))
            .map(|i| r.ids[i]);
        if Some(ours[0]) == ref_top1 {
            agree += 1;
        } else if std::env::var_os("CAUTREO_PARITY_DUMP").is_some() {
            let rt = ref_top1.unwrap_or(0) as usize;
            let rl = |id: u32| r.ids.iter().position(|x| *x == id).map(|i| r.logits[i]);
            eprintln!(
                "pos {p}: ref top1 {rt} ours {} | ref gap {:?} | our gap {}",
                ours[0],
                rl(ours[0]).map(|v| rl(rt as u32).unwrap() - v),
                logits[ours[0] as usize] - logits[rt]
            );
        }
        overlap += r.ids.iter().filter(|i| ours.contains(i)).count() as f64 / r.ids.len() as f64;
        let lse = log_sum_exp(logits);
        for (id, rl) in r.ids.iter().zip(&r.logits) {
            let Some(l) = logits.get(*id as usize) else {
                err = Some(format!("reference id {id} outside vocab {}", logits.len()));
                return;
            };
            let d = ((*l as f64 - lse) - (*rl as f64 - r.lse as f64)).abs();
            maxd = maxd.max(if d.is_nan() { f64::INFINITY } else { d });
        }
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(Stats {
        top1_agree: agree as f64 / n as f64,
        topk_overlap: overlap / n as f64,
        max_abs_logprob_diff: maxd,
        positions: n,
    })
}

pub fn load_vectors(dir: &Path) -> Result<(Vec<u32>, RefVectors), String> {
    let tj = std::fs::read(dir.join("tokens.json"))
        .map_err(|e| format!("{}: {e}", dir.join("tokens.json").display()))?;
    let v: serde_json::Value =
        serde_json::from_slice(&tj).map_err(|e| format!("tokens.json: {e}"))?;
    let ids = v
        .get("ids")
        .and_then(|a| a.as_array())
        .ok_or("tokens.json: missing `ids`")?
        .iter()
        .map(|x| {
            x.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("tokens.json: bad id")
        })
        .collect::<Result<Vec<u32>, _>>()?;
    let tb = std::fs::read(dir.join("topk.bin"))
        .map_err(|e| format!("{}: {e}", dir.join("topk.bin").display()))?;
    Ok((ids, parse_topk(&tb)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_models::testutil::{SynthModel, SynthSpec};

    const IDS: [u32; 12] = [3, 17, 5, 5, 40, 1, 22, 9, 30, 2, 8, 11];

    fn synth(seed: u64) -> DecoderModel<SynthModel> {
        let spec = SynthSpec {
            seed,
            ..SynthSpec::tiny("llama")
        };
        DecoderModel::load(SynthModel::build(&spec)).unwrap()
    }

    fn vectors_from(m: &DecoderModel<SynthModel>, k: usize) -> Vec<RefPos> {
        let all = m.forward_all(&IDS, m.new_state().as_mut()).unwrap();
        all.iter()
            .map(|l| {
                let ids = top_ids(l, k);
                RefPos {
                    logits: ids.iter().map(|i| l[*i as usize]).collect(),
                    ids,
                    lse: log_sum_exp(l) as f32,
                }
            })
            .collect()
    }

    #[test]
    fn self_vectors_agree_through_files() {
        let m = synth(7);
        let dir = std::env::temp_dir().join(format!("cautreo_parity_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokens.json"),
            serde_json::json!({ "ids": IDS }).to_string(),
        )
        .unwrap();
        std::fs::write(dir.join("topk.bin"), write_topk(&vectors_from(&m, 8), 8)).unwrap();
        let (ids, refv) = load_vectors(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let s = compare(&m, &ids, &refv, None).unwrap();
        assert_eq!(s.positions, IDS.len());
        assert_eq!(s.top1_agree, 1.0);
        assert_eq!(s.topk_overlap, 1.0);
        assert!(s.max_abs_logprob_diff < 1e-4, "{}", s.max_abs_logprob_diff);
        let s5 = compare(&m, &ids, &refv, Some(5)).unwrap();
        assert_eq!(s5.positions, 5);
    }

    #[test]
    fn different_model_is_detected() {
        let refv = RefVectors {
            topk: 8,
            positions: vectors_from(&synth(99), 8),
        };
        let s = compare(&synth(7), &IDS, &refv, None).unwrap();
        assert!(s.top1_agree < 0.99);
        assert!(s.max_abs_logprob_diff > 0.01);
    }

    #[test]
    fn topk_parser_rejects_garbage() {
        assert!(parse_topk(b"nope").is_err());
        let good = write_topk(&vectors_from(&synth(7), 4), 4);
        assert!(parse_topk(&good).is_ok());
        assert!(parse_topk(&good[..good.len() - 1]).is_err());
    }
}
