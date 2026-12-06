fn main() {
    let be = cautreo_kernels::detect();
    println!(
        "cautreo {} | backend: {}",
        env!("CARGO_PKG_VERSION"),
        be.name()
    );
}
