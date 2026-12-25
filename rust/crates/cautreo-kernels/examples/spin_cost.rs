//! How long a spin budget lasts: times `n` iterations of `std::hint::spin_loop()` for the
//! default 20k budget and for larger budgets, so the pool's `CAUTREO_SPIN` value can be read
//! in microseconds on this CPU.
use std::time::Instant;

fn main() {
    for n in [20_000u64, 200_000, 1_000_000] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let s = Instant::now();
            let mut i = 0u64;
            while i < n {
                std::hint::spin_loop();
                i += 1;
            }
            let us = s.elapsed().as_secs_f64() * 1e6;
            if us < best {
                best = us;
            }
        }
        println!("spins={n} best_us={best:.1} ns_per_spin={:.2}", best * 1000.0 / n as f64);
    }
}
