//! Compressed tables against the C++ reference and on damaged files.
mod common;
use common::{bang, hash, ztab3, ztab4, ztab5, Rng};
use doc_nen::table::Table;

/// Sample, and the hash of the rows the C++ reference reads from it (`kiem/README.md`).
fn samples() -> Vec<(&'static str, Vec<u8>, u64)> {
    vec![
        ("ztab3", ztab3(1, 700, 46), 0x287a_3db3_b69f_5b54),
        ("ztab4", ztab4(2, &[(500, 38)]), 0xd00a_8a68_737e_c27e),
        (
            "ztab4_2",
            ztab4(3, &[(300, 60), (201, 16)]),
            0x6c20_76ea_0ab6_9697,
        ),
        ("ztab5", ztab5(4, 600, 64, 24), 0x8939_a15e_df66_b2bd),
        ("bang", bang(5, 3001), 0x1df0_14cf_cda4_455e),
    ]
}
fn rows(b: &[u8]) -> Vec<f32> {
    let t = Table::open(b).unwrap();
    let (mut y, mut all) = ([0f32; 128], Vec::new());
    for r in 0..t.rows() {
        t.row(b, r, &mut y).unwrap();
        all.extend_from_slice(&y[..t.width()]);
    }
    all
}

#[test]
fn same_bits_as_the_cpp_reference() {
    for (name, b, want) in samples() {
        assert!(Table::sniff(&b));
        assert_eq!(hash(rows(&b)), want, "{name}");
    }
}

#[test]
fn a_row_depends_only_on_its_range() {
    for (name, b, _) in samples() {
        let t = Table::open(&b).unwrap();
        let (mut p, mut q) = ([0f32; 128], [0f32; 128]);
        for r in (0..t.rows()).step_by(37).chain([t.rows() - 1]) {
            let at = t.row_range(&b, r).unwrap();
            let mut o = b.clone();
            let body = t.row_range(&b, 0).unwrap().start.min(at.start);
            if name != "bang" {
                o[body..].fill(0x5a);
                o[at.clone()].copy_from_slice(&b[at.clone()]);
            }
            t.row(&b, r, &mut p).unwrap();
            t.row(&o, r, &mut q).unwrap();
            assert!(at.end <= b.len());
            assert!(
                p.iter().zip(&q).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name} row {r}"
            );
        }
        assert!(t.row(&b, t.rows(), &mut p).is_err(), "row past the end");
        assert!(t.row(&b, u64::MAX, &mut p).is_err());
        assert!(t.row_range(&b, t.rows()).is_err());
        assert!(t.row(&b[1..], 0, &mut p).is_err(), "other bytes");
        assert!(t.row(&b, 0, &mut p[..8]).is_err(), "short buffer");
        assert_eq!(
            t.gguf_header(&b).map(|h| &h[..4]),
            (name != "bang").then_some(&b"GGUF"[..])
        );
    }
}

#[test]
fn truncated_tables_are_refused() {
    for (name, b, _) in samples() {
        for cut in (0..1500.min(b.len()))
            .step_by(7)
            .chain((1..40).map(|i| b.len() - i))
        {
            // BANG has no total size in its header, so a cut in the rows shows when a row is read
            match Table::open(&b[..cut]) {
                Err(_) => {}
                Ok(t) => {
                    assert_eq!(name, "bang", "{name} cut to {cut}");
                    let mut y = [0f32; 128];
                    assert!(
                        (0..t.rows()).any(|r| t.row(&b[..cut], r, &mut y).is_err()),
                        "cut to {cut}"
                    );
                }
            }
        }
    }
    assert!(Table::open(b"GGUF....").is_err() && !Table::sniff(b"GGUF"));
}

#[test]
fn random_damage_never_panics() {
    let mut g = Rng(99);
    for (name, good, _) in samples() {
        let (mut refused, mut read) = (0, 0);
        for i in 0..4000 {
            let mut b = good.clone();
            for _ in 0..1 + g.below(3) {
                let n = if i % 2 == 0 {
                    700.min(b.len())
                } else {
                    b.len()
                };
                let at = g.below(n);
                b[at] = (g.u32() >> 24) as u8;
            }
            let Ok(t) = Table::open(&b) else {
                refused += 1;
                continue;
            };
            let mut y = [0f32; 128];
            for r in [0, 1, t.rows() / 2, t.rows() - 1, g.u32() as u64 % t.rows()] {
                match t.row(&b, r, &mut y) {
                    Ok(()) => read += 1,
                    Err(_) => refused += 1,
                }
                let _ = t.row_range(&b, r);
            }
        }
        assert!(
            refused > 100 && read > 1000,
            "{name}: {refused} refused, {read} read"
        );
    }
}

/// See `tests/ben.rs`.
#[test]
#[ignore]
fn write_samples() {
    let dir = std::path::PathBuf::from(std::env::var("DOC_NEN_OUT").expect("DOC_NEN_OUT"));
    for (name, b, _) in samples() {
        std::fs::write(dir.join(name), b).unwrap();
    }
}
