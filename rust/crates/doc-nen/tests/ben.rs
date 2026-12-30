//! BEN products against the C++ reference, against plain matrix products, and on damaged files.
mod common;
use common::{ben, hash, Rng};
use doc_nen::ben::{route, Cpu, DownLut, Exec, Experts, Lut, Mat};

/// `(seed, experts, rows, cols)` and the hash of the C++ products (`kiem/README.md`).
const GOLDEN: [((u64, usize, usize, usize), u64); 4] = [
    ((1, 21, 512, 2048), 0x8a5f_37fd_6b77_ed16),
    ((2, 14, 2048, 512), 0x65d8_6b72_7d9e_f6c7),
    ((3, 7, 32, 256), 0x48ee_0ad6_795d_8b06),
    ((4, 28, 32, 512), 0x4e8e_9bd8_10fa_3e37),
];
const X_SEED: u64 = 7;

/// Products of every expert with the inputs of `kiem/doi_chieu.cpp`.
fn products(cpu: Cpu, b: &[u8], ix: &Experts, x: &mut Rng) -> Vec<f32> {
    let (mut lut, mut dl, mut out) = (Lut::default(), DownLut::default(), Vec::new());
    for e in 0..ix.n_experts() {
        out.extend(product(cpu, b, ix, e, &x.vec(ix.cols()), &mut lut, &mut dl));
    }
    out
}
fn product(
    cpu: Cpu,
    b: &[u8],
    ix: &Experts,
    e: usize,
    x: &[f32],
    lut: &mut Lut,
    dl: &mut DownLut,
) -> Vec<f32> {
    let mut y = vec![9f32; ix.rows()];
    if ix.is_down() {
        ix.down_tables(cpu, e, x, dl);
        ix.mul_down(cpu, b, 0, dl, &mut y);
    } else {
        lut.build(cpu, x, ix.codebooks(e));
        for (g, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            ix.mul_wide(cpu, b, e, g, lut, y);
        }
    }
    y
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn same_bits_as_the_cpp_reference() {
    for ((seed, n, rows, cols), want) in GOLDEN {
        let b = ben(seed, n, rows, cols);
        let ix = Experts::parse(&b, n, rows, cols).unwrap();
        for cpu in [Cpu::scalar(), Cpu::detect()] {
            assert_eq!(
                hash(products(cpu, &b, &ix, &mut Rng(X_SEED))),
                want,
                "{n} x {rows} x {cols}, {}",
                cpu.name()
            );
        }
    }
}

#[test]
fn products_match_the_unpacked_weights() {
    for ((seed, n, rows, cols), _) in GOLDEN {
        let b = ben(seed, n, rows, cols);
        let ix = Experts::parse(&b, n, rows, cols).unwrap();
        let (mut w, mut g) = (vec![0f32; rows * cols], Rng(5));
        for e in 0..n {
            ix.unpack(&b, e, &mut w);
            let x = g.vec(cols);
            let y = product(
                Cpu::detect(),
                &b,
                &ix,
                e,
                &x,
                &mut Lut::default(),
                &mut DownLut::default(),
            );
            for (r, (y, w)) in y.iter().zip(w.chunks_exact(cols)).enumerate() {
                let (mut s, mut size) = (0f64, 0f64);
                for (w, x) in w.iter().zip(&x) {
                    s += *w as f64 * *x as f64;
                    size += (*w as f64 * *x as f64).abs();
                }
                // 16-bit partial sums: about 2e-5 of the largest one per segment
                assert!(
                    (*y as f64 - s).abs() <= 1e-3 * size + 1e-12,
                    "expert {e}, row {r}: {y} against {s}"
                );
            }
        }
    }
}

#[test]
fn extreme_inputs_give_the_same_bits_on_every_path() {
    for (rows, cols) in [(64, 1024), (64, 512)] {
        let b = ben(11, 14, rows, cols);
        let ix = Experts::parse(&b, 14, rows, cols).unwrap();
        for v in [0.0f32, -0.0, 1e-38, 1e-45, 1e30, -1e30, 3e-20] {
            for spike in [false, true] {
                let x: Vec<f32> = (0..cols)
                    .map(|i| {
                        if spike {
                            if i == 300 {
                                v
                            } else {
                                1e-3
                            }
                        } else {
                            v
                        }
                    })
                    .collect();
                for e in 0..14 {
                    let y = |cpu| {
                        product(
                            cpu,
                            &b,
                            &ix,
                            e,
                            &x,
                            &mut Lut::default(),
                            &mut DownLut::default(),
                        )
                    };
                    assert_eq!(
                        bits(&y(Cpu::scalar())),
                        bits(&y(Cpu::detect())),
                        "{v:e} {spike} expert {e}"
                    );
                }
            }
        }
    }
}

fn threads(n: usize, f: &(dyn Fn(usize) + Sync)) {
    std::thread::scope(|s| (0..n).for_each(|i| drop(s.spawn(move || f(i)))));
}
fn silu(g: &mut [f32], u: &[f32]) {
    g.iter_mut()
        .zip(u)
        .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
}

#[test]
fn route_is_the_product_of_each_pick_for_any_batch_and_threads() {
    let (n, d, f) = (14, 1024, 512);
    let (g, u, w) = (ben(21, n, f, d), ben(22, n, f, d), ben(23, n, d, f));
    let ix =
        [(&g, f, d), (&u, f, d), (&w, d, f)].map(|(b, r, c)| Experts::parse(b, n, r, c).unwrap());
    let m = |i: usize, b| Mat {
        index: &ix[i],
        bytes: b,
    };
    let ex = |threads: usize, cpu| Exec {
        cpu,
        threads,
        run: &self::threads,
        act: &silu,
    };
    let nt = 5;
    let h = Rng(3).vec(nt * d);
    let picks: Vec<(usize, usize)> = (0..nt * 8).map(|i| (i / 8, i * 5 % n)).collect();
    let mut all = vec![0f32; picks.len() * d];
    route(
        &ex(3, Cpu::detect()),
        m(0, &g),
        m(1, &u),
        m(2, &w),
        &picks,
        &h,
        &mut all,
    )
    .unwrap();
    assert!(all.iter().any(|v| *v != 0.0));
    let (mut lut, mut dl) = (Lut::default(), DownLut::default());
    for (s, &(t, e)) in picks.iter().enumerate() {
        let x = &h[t * d..][..d];
        let mut a = product(Cpu::scalar(), &g, &ix[0], e, x, &mut lut, &mut dl);
        silu(
            &mut a,
            &product(Cpu::scalar(), &u, &ix[1], e, x, &mut lut, &mut dl),
        );
        // a dropped gate or up group skips the activation: plus zero instead of minus zero
        a.iter_mut().for_each(|v| *v += 0.0);
        let want = product(Cpu::scalar(), &w, &ix[2], e, &a, &mut lut, &mut dl);
        assert_eq!(bits(&all[s * d..][..d]), bits(&want), "pick {s}");
        let mut one = vec![0f32; d];
        route(
            &ex(1 + s % 4, Cpu::detect()),
            m(0, &g),
            m(1, &u),
            m(2, &w),
            &[(0, e)],
            x,
            &mut one,
        )
        .unwrap();
        assert_eq!(bits(&one), bits(&want), "pick {s} alone");
    }
    route(
        &ex(2, Cpu::detect()),
        m(0, &g),
        m(1, &u),
        m(2, &w),
        &[],
        &h,
        &mut [],
    )
    .unwrap();
}

#[test]
fn route_refuses_what_does_not_fit() {
    let (n, d, f) = (7, 1024, 512);
    let (g, w) = (ben(21, n, f, d), ben(23, n, d, f));
    let (gi, wi) = (
        Experts::parse(&g, n, f, d).unwrap(),
        Experts::parse(&w, n, d, f).unwrap(),
    );
    let (g, w) = (
        Mat {
            index: &gi,
            bytes: &g,
        },
        Mat {
            index: &wi,
            bytes: &w,
        },
    );
    let ex = Exec {
        cpu: Cpu::detect(),
        threads: 2,
        run: &threads,
        act: &silu,
    };
    let (h, mut out) = (vec![0.5f32; d], vec![0f32; d]);
    assert!(route(&ex, g, g, w, &[(0, 1)], &h, &mut out).is_ok());
    assert!(
        route(&ex, g, w, w, &[(0, 1)], &h, &mut out).is_err(),
        "wrong shape"
    );
    assert!(
        route(&ex, w, w, g, &[(0, 1)], &h, &mut out).is_err(),
        "gate and down swapped"
    );
    assert!(
        route(
            &ex,
            g,
            Mat {
                bytes: &g.bytes[1..],
                ..g
            },
            w,
            &[(0, 1)],
            &h,
            &mut out
        )
        .is_err(),
        "other bytes"
    );
    assert!(
        route(&ex, g, g, w, &[(1, 1)], &h, &mut out).is_err(),
        "token out of range"
    );
    assert!(
        route(&ex, g, g, w, &[(0, n)], &h, &mut out).is_err(),
        "expert out of range"
    );
    assert!(
        route(&ex, g, g, w, &[(0, 1)], &h[1..], &mut out).is_err(),
        "input size"
    );
    assert!(
        route(&ex, g, g, w, &[(0, 1)], &h, &mut out[1..]).is_err(),
        "output size"
    );
    for v in [f32::NAN, f32::INFINITY] {
        let mut h = h.clone();
        h[17] = v;
        assert!(route(&ex, g, g, w, &[(0, 1)], &h, &mut out).is_err(), "{v}");
    }
}

#[test]
fn ranges_cover_what_is_read() {
    for (rows, cols) in [(512, 1024), (1024, 512)] {
        let b = ben(31, 9, rows, cols);
        let ix = Experts::parse(&b, 9, rows, cols).unwrap();
        for e in 0..9 {
            let r = ix.byte_range(e).unwrap();
            assert!(r.end <= b.len() && ix.stored_bytes(e) <= r.len());
            // bytes outside the range do not matter
            let mut other = vec![0xffu8; b.len()];
            other[r.clone()].copy_from_slice(&b[r]);
            let (mut p, mut q) = (vec![0f32; rows * cols], vec![0f32; rows * cols]);
            ix.unpack(&b, e, &mut p);
            ix.unpack(&other, e, &mut q);
            assert_eq!(bits(&p), bits(&q));
        }
    }
}

#[test]
fn damaged_headers_are_refused() {
    let (n, rows, cols) = (14, 64, 1024);
    let good = ben(41, n, rows, cols);
    let parse = |b: &[u8]| Experts::parse(b, n, rows, cols);
    assert!(parse(&good).is_ok());
    for cut in (0..64 + 4 * 28).chain([good.len() / 2, good.len() - 32]) {
        assert!(parse(&good[..cut]).is_err(), "cut to {cut} bytes");
    }
    let with = |at: usize, v: u32| {
        let mut b = good.clone();
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        parse(&b)
    };
    assert!(with(0, 0x4e45_4255).is_err(), "magic");
    assert!(with(4, 0x80).is_err(), "unknown d in the mask");
    assert!(with(4, 0x3e).is_err(), "d = 6 used but not declared");
    assert!(with(8, 3).is_err(), "entries per expert");
    assert!(with(12, 1).is_err(), "unknown variant");
    assert!(with(68, 7 << 29 | 100).is_err(), "d = 7");
    assert!(with(68, 1 << 29).is_err(), "points into the header");
    assert!(
        with(68, 1 << 29 | 0x3f_ffff).is_err(),
        "points past the end"
    );
    for (n, r, c) in [
        (0, 64, 1024),
        (14, 0, 1024),
        (14, 64, 0),
        (14, 33, 1024),
        (14, 64, 1000),
        (usize::MAX, 64, 1024),
    ] {
        assert!(Experts::parse(&good, n, r, c).is_err(), "[{n}, {r}, {c}]");
    }
    // a down entry with more segments than fit 256 columns
    let mut down = ben(42, 7, 64, 512);
    down[68..72].copy_from_slice(&(6u32 << 29 | 100 << 22 | 4).to_le_bytes());
    assert!(Experts::parse(&down, 7, 64, 512).is_err());
}

#[test]
fn random_damage_never_panics() {
    let mut g = Rng(77);
    let (mut refused, mut read) = (0, 0);
    for (rows, cols) in [(64, 1024), (64, 512)] {
        let good = ben(43, 7, rows, cols);
        let index = 64 + 4 * 7 * 2; // two entries per expert in both
        for _ in 0..3000 {
            let mut b = good.clone();
            for _ in 0..1 + g.below(4) {
                let at = if g.below(4) == 0 {
                    g.below(b.len())
                } else {
                    g.below(index)
                };
                b[at] = (g.u32() >> 24) as u8;
            }
            if g.below(8) == 0 {
                b.truncate(g.below(b.len()));
            }
            match Experts::parse(&b, 7, rows, cols) {
                Err(_) => refused += 1,
                Ok(ix) => {
                    read += 1;
                    let (e, x) = (g.below(7), Rng(1).vec(cols));
                    let y = |cpu| {
                        product(
                            cpu,
                            &b,
                            &ix,
                            e,
                            &x,
                            &mut Lut::default(),
                            &mut DownLut::default(),
                        )
                    };
                    // damaged scales may be NaN; the paths must still agree on the rest
                    for (a, b) in y(Cpu::scalar()).iter().zip(&y(Cpu::detect())) {
                        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                    }
                    (0..7).for_each(|e| assert!(ix.byte_range(e).is_none_or(|r| r.end <= b.len())));
                }
            }
        }
    }
    assert!(
        refused > 500 && read > 500,
        "{refused} refused, {read} read"
    );
}

/// Writes the inputs of `GOLDEN` for the C++ side: `DOC_NEN_OUT=<dir> cargo test -- --ignored`.
#[test]
#[ignore]
fn write_samples() {
    let dir = std::path::PathBuf::from(std::env::var("DOC_NEN_OUT").expect("DOC_NEN_OUT"));
    for ((seed, n, rows, cols), _) in GOLDEN {
        std::fs::write(
            dir.join(format!("ben_{n}_{rows}_{cols}")),
            ben(seed, n, rows, cols),
        )
        .unwrap();
    }
}
