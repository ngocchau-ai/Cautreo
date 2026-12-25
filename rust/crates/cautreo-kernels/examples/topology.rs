//! Prints the CPU core topology: for every physical core, the logical processors it owns
//! (bitmask), plus the P-core mask used by the pool. Tells whether `--threads 8` puts threads on
//! SMT siblings or distinct physical cores.
#[cfg(windows)]
fn main() {
    use std::ffi::c_void;
    const RELATION_PROCESSOR_CORE: u32 = 0;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut c_void, len: *mut u32) -> i32;
        fn GetLastError() -> u32;
    }
    unsafe {
        let mut len: u32 = 0;
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
        let mut buf = vec![0u8; len as usize];
        if GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr() as *mut c_void, &mut len) == 0 {
            println!("rel err {}", GetLastError());
            return;
        }
        let rd32 = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let rdptr = |o: usize| {
            let mut v = 0usize;
            for i in 0..std::mem::size_of::<usize>() {
                v |= (buf[o + i] as usize) << (8 * i);
            }
            v
        };
        let mut off = 0usize;
        while off + 48 <= len as usize {
            let rel = rd32(off);
            let size = rd32(off + 4) as usize;
            if size < 48 || off + size > len as usize {
                break;
            }
            if rel == RELATION_PROCESSOR_CORE {
                let eff = buf[off + 9];
                let mask = rdptr(off + 32);
                println!("core eff={eff} mask={mask:#04x} lps={}", mask.count_ones());
            }
            off += size;
        }
    }
    println!("pinned_mask={:#x}", cautreo_kernels::parallel::pinned_mask().unwrap_or(0));
}

#[cfg(not(windows))]
fn main() {}
