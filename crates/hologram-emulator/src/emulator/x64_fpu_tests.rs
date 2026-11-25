//! The x87 unit against the processor running this test: the same x87 program,
//! the same operands, run natively and in the core, every result compared bit
//! for bit. Only on an x86-64 host.

use super::*;

const DATA: u64 = 0x4000;
const CODE: u64 = 0x1000;

// fninit; fldcw [rdi]; fld tbyte [rdi+32]; fld tbyte [rdi+16]
const HEAD: [u8; 10] = [0xdb, 0xe3, 0xd9, 0x2f, 0xdb, 0x6f, 0x20, 0xdb, 0x6f, 0x10];
// fnstsw [rdi+64]; fstp tbyte [rdi+48]; fninit
const TAIL: [u8; 8] = [0xdd, 0x7f, 0x40, 0xdb, 0x7f, 0x30, 0xdb, 0xe3];

/// Each case: its number, its name, and its bytes between the common head and
/// tail. With `rdi` = DATA: the control word at +0, a at +16, b at +32 (80 bits
/// each); the result goes to +48, the status word to +64, a stored integer or
/// float to +80, the flags to +96. The macro writes both the table and, for the
/// processor, the same bytes as an `asm!` block.
macro_rules! cases {
    ($($i:literal $name:literal => [$($b:literal),*];)*) => {
        const CASES: &[(&str, &[u8])] = &[$(($name, &[$($b),*]),)*];
        fn native(n: usize, data: &mut [u8; 128]) {
            match n {
                $($i => unsafe {
                    core::arch::asm!(
                        concat!(
                            ".byte 0xdb, 0xe3, 0xd9, 0x2f, 0xdb, 0x6f, 0x20, 0xdb, 0x6f, 0x10\n",
                            $(".byte ", stringify!($b), "\n",)*
                            ".byte 0xdd, 0x7f, 0x40, 0xdb, 0x7f, 0x30, 0xdb, 0xe3\n",
                        ),
                        in("rdi") data.as_mut_ptr(),
                        out("rax") _,
                        options(nostack),
                    );
                },)*
                _ => unreachable!(),
            }
        }
    };
}
cases! {
    0 "fadd" => [0xd8, 0xc1];
    1 "fmul" => [0xd8, 0xc9];
    2 "fsub" => [0xd8, 0xe1];
    3 "fsubr" => [0xd8, 0xe9];
    4 "fdiv" => [0xd8, 0xf1];
    5 "fdivr" => [0xd8, 0xf9];
    6 "faddp" => [0xde, 0xc1];
    7 "fsubp" => [0xde, 0xe9];
    8 "fsubrp" => [0xde, 0xe1];
    9 "fdivp" => [0xde, 0xf9];
    10 "fdivrp" => [0xde, 0xf1];
    11 "fsqrt" => [0xd9, 0xfa];
    12 "frndint" => [0xd9, 0xfc];
    13 "fprem" => [0xd9, 0xf8];
    14 "fprem1" => [0xd9, 0xf5];
    15 "fscale" => [0xd9, 0xfd];
    16 "fchs" => [0xd9, 0xe0];
    17 "fabs" => [0xd9, 0xe1];
    18 "fcom" => [0xd8, 0xd1];
    19 "fucom" => [0xdd, 0xe1];
    20 "fxam" => [0xd9, 0xe5];
    21 "fcomi" => [0xdb, 0xf1, 0x9c, 0x58, 0x48, 0x89, 0x47, 0x60];
    22 "fucomi" => [0xdb, 0xe9, 0x9c, 0x58, 0x48, 0x89, 0x47, 0x60];
    23 "fst64" => [0xdd, 0x5f, 0x50, 0xdd, 0x47, 0x50];
    24 "fst32" => [0xd9, 0x5f, 0x50, 0xd9, 0x47, 0x50];
    25 "fistp64" => [0xdf, 0x7f, 0x50, 0xdf, 0x6f, 0x50];
    26 "fistp32" => [0xdb, 0x5f, 0x50, 0xdb, 0x47, 0x50];
    27 "fistp16" => [0xdf, 0x5f, 0x50, 0xdf, 0x47, 0x50];
    28 "fisttp64" => [0xdd, 0x4f, 0x50, 0xdf, 0x6f, 0x50];
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// An extended value: ordinary numbers near one, large and small ones,
    /// integers, denormals, zeros, infinities, NaNs and invalid encodings.
    fn value(&mut self) -> u128 {
        let sign = u128::from(self.next() & 1) << 79;
        let m = u128::from(self.next()) | INTEGER_BIT;
        let e: u128 = match self.next() % 16 {
            0 => 0,
            1 => 0x7fff,
            2 => self.next() as u128 % 0x7ffe + 1,
            3 => 0x3fff + 63 - self.next() as u128 % 8,
            _ => 0x3fff - 70 + self.next() as u128 % 140,
        };
        let m = match self.next() % 10 {
            0 if e != 0 && e != 0x7fff => m & !INTEGER_BIT,
            1 => INTEGER_BIT,
            2 => m & !((1 << (self.next() % 64)) - 1),
            3 if e == 0 => 0,
            _ if e == 0 => m & !INTEGER_BIT,
            _ => m,
        };
        sign | (e << 64) | m
    }
}

/// The core running `code` over the same data block.
fn emulated(code: &[u8], data: &mut [u8; 128]) {
    let cpu = &mut Cpu::new(0x10000);
    cpu.load_at(DATA, data);
    cpu.load_at(CODE, code);
    cpu.rip = CODE;
    cpu.r[7] = DATA;
    cpu.rflags = 2;
    cpu.fpu = Fpu::default();
    assert_eq!(cpu.run(64), Halt::Halted);
    data.copy_from_slice(&cpu.ram[DATA as usize..DATA as usize + 128]);
}

fn f80_at(d: &[u8], at: usize) -> u128 {
    let mut b = [0u8; 16];
    b[..10].copy_from_slice(&d[at..at + 10]);
    u128::from_le_bytes(b)
}

#[test]
fn the_x87_unit_gives_what_this_processor_gives() {
    let only = std::env::var("X87_CASE").ok();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut failures: Vec<String> = Vec::new();
    let mut per_case: Vec<(&str, u32)> = Vec::new();
    let mut cases = 0;
    for (n, (name, body)) in CASES.iter().enumerate() {
        if only.as_deref().is_some_and(|o| o != *name) {
            continue;
        }
        let mut code = HEAD.to_vec();
        code.extend_from_slice(body);
        code.extend_from_slice(&TAIL);
        code.push(0xf4);
        let mut wrong = 0;
        for round in 0..4u16 {
            for _ in 0..1500 {
                let mut data = [0u8; 128];
                data[0..2].copy_from_slice(&(CW_DEFAULT | (round << 10)).to_le_bytes());
                data[16..26].copy_from_slice(&rng.value().to_le_bytes()[..10]);
                data[32..42].copy_from_slice(&rng.value().to_le_bytes()[..10]);
                let mut want = data;
                native(n, &mut want);
                let mut got = data;
                emulated(&code, &mut got);
                // C1 says whether a result was rounded up, which the core does not track.
                let sw = |d: &[u8; 128]| u16::from_le_bytes([d[64], d[65]]) & !C1;
                let flags =
                    |d: &[u8; 128]| u64::from_le_bytes(d[96..104].try_into().unwrap()) & 0x8d5;
                let same = want[48..58] == got[48..58]
                    && want[80..90] == got[80..90]
                    && sw(&want) == sw(&got)
                    && flags(&want) == flags(&got);
                cases += 1;
                if !same {
                    wrong += 1;
                    if failures.len() < 60 {
                        failures.push(format!(
                            "{name} rc{round} a={:020x} b={:020x}: want {:020x} [{:020x}] sw {:04x} fl {:x} / got {:020x} [{:020x}] sw {:04x} fl {:x}",
                            f80_at(&data, 16), f80_at(&data, 32),
                            f80_at(&want, 48), f80_at(&want, 80), sw(&want), flags(&want),
                            f80_at(&got, 48), f80_at(&got, 80), sw(&got), flags(&got),
                        ));
                    }
                }
            }
        }
        per_case.push((name, wrong));
    }
    let summary: Vec<String> = per_case
        .iter()
        .filter(|(_, w)| *w > 0)
        .map(|(n, w)| format!("{n}: {w}"))
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {cases} differ ({})\n{}",
        per_case.iter().map(|(_, w)| w).sum::<u32>(),
        summary.join(", "),
        failures.join("\n")
    );
}
