//! **The x86-64 compiler tier, first part: straight-line register code.**
//!
//! The interpreter, even with its decode-once fast path, does bookkeeping for
//! every guest instruction. This turns a run of guest instructions into one
//! WebAssembly function, so the host's own compiler makes machine code of it.
//!
//! It compiles from the fast path's decoded records ([`Fast`]), not from bytes,
//! so there is one decoder. A compiled block does what the interpreter does for
//! the same instructions, and is held to that: the tests run each generated
//! function in a WebAssembly interpreter beside the x86-64 interpreter and
//! compare every register and flag.
//!
//! **What a block is.** A function `(state: i32) -> i32` over a memory it
//! imports as `env.memory`. `state` points at the processor's registers in that
//! memory, laid out as [`Cpu`] lays them out: sixteen 64-bit general registers,
//! then `rip`, then `rflags`. It returns how many guest instructions it ran.
//!
//! **Flags.** Most flag results are overwritten before anything reads them. A
//! block keeps the operands and result of the last flag-setting instruction and
//! works the flags out once, at its end, as [`Cpu::flags_arith`] and
//! [`Cpu::flags_logic`] do. One case needs care: a logic instruction leaves AF
//! alone, so an arithmetic instruction followed by a logic one has its flags
//! worked out before the logic one replaces it.
//!
//! **What this part covers.** Register-to-register and immediate forms, at 32
//! and 64 bits, of `MOV`, `ADD`, `OR`, `AND`, `SUB`, `XOR`, `CMP`, `TEST`, the
//! zero and sign extensions and `NOP`, and `LEA`. No memory operands, no
//! branches, no `ADC`/`SBB`, no 8- or 16-bit destinations: a block ends before
//! the first instruction it does not cover. Nothing runs these blocks yet
//! outside the tests; wiring them into [`Cpu::run`] is the next part.

use super::*;

/// Byte offsets into the state a block is handed. They are [`Cpu`]'s own, and
/// [`tests::the_state_a_block_reads_is_where_the_cpu_keeps_it`] holds them to it.
pub(super) const STATE_RIP: u32 = 128;
pub(super) const STATE_RFLAGS: u32 = 136;

/// A compiled run of guest instructions.
pub(super) struct Block {
    /// A WebAssembly module exporting `block`.
    pub bytes: Vec<u8>,
    /// How many guest instructions it runs.
    pub count: u32,
    /// The address of the instruction after them.
    pub end: u64,
}

// The locals of a block's function. 0 is its parameter.
const L_STATE: u32 = 0;
const L_A: u32 = 1;
const L_B: u32 = 2;
const L_R: u32 = 3;
const L_FA: u32 = 4;
const L_FB: u32 = 5;
const L_FR: u32 = 6;

/// The flag-setting instruction a block has yet to account for.
#[derive(Clone, Copy, PartialEq)]
enum Pending {
    None,
    Logic(u8),
    Add(u8),
    Sub(u8),
}

/// A function body under construction.
struct Code {
    b: Vec<u8>,
}

impl Code {
    fn op(&mut self, o: u8) {
        self.b.push(o);
    }
    fn uleb(&mut self, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.b.push(byte);
                return;
            }
            self.b.push(byte | 0x80);
        }
    }
    fn sleb(&mut self, mut v: i64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if (v == 0 && byte & 0x40 == 0) || (v == -1 && byte & 0x40 != 0) {
                self.b.push(byte);
                return;
            }
            self.b.push(byte | 0x80);
        }
    }
    fn get(&mut self, local: u32) {
        self.op(0x20);
        self.uleb(u64::from(local));
    }
    fn set(&mut self, local: u32) {
        self.op(0x21);
        self.uleb(u64::from(local));
    }
    fn const64(&mut self, v: u64) {
        self.op(0x42);
        self.sleb(v as i64);
    }
    /// `i64.load` / `i64.store` at `state + offset`.
    fn load64(&mut self, offset: u32) {
        self.op(0x29);
        self.uleb(3);
        self.uleb(u64::from(offset));
    }
    fn store64(&mut self, offset: u32) {
        self.op(0x37);
        self.uleb(3);
        self.uleb(u64::from(offset));
    }
    fn and(&mut self) {
        self.op(0x83);
    }
    fn or(&mut self) {
        self.op(0x84);
    }
    fn xor(&mut self) {
        self.op(0x85);
    }
    fn add(&mut self) {
        self.op(0x7c);
    }
    fn shl(&mut self) {
        self.op(0x86);
    }
    fn shr_u(&mut self) {
        self.op(0x88);
    }

    /// Keep the low `size` bytes of the value on the stack.
    fn mask(&mut self, size: u8) {
        if size < 8 {
            self.const64(Cpu::mask(size));
            self.and();
        }
    }
    /// Push general register `n`, its low `size` bytes.
    fn reg(&mut self, n: u8, size: u8) {
        self.get(L_STATE);
        self.load64(u32::from(n) * 8);
        self.mask(size);
    }
    /// Store local `from` in general register `n`, whole: a 32-bit result has
    /// been masked already, and writing it clears the upper half.
    fn set_reg(&mut self, n: u8, from: u32) {
        self.get(L_STATE);
        self.get(from);
        self.store64(u32::from(n) * 8);
    }

    /// Work out the flags of the pending instruction into `rflags`, as
    /// `flags_logic` and `flags_arith` do. `fa`, `fb` and `fr` are its
    /// operands and result, each already cut to its size.
    fn flags(&mut self, pending: Pending) {
        let (size, arith, sub) = match pending {
            Pending::None => return,
            Pending::Logic(s) => (s, false, false),
            Pending::Add(s) => (s, true, false),
            Pending::Sub(s) => (s, true, true),
        };
        let top = u64::from(size) * 8 - 1;
        let clear =
            flag::ZF | flag::SF | flag::PF | flag::CF | flag::OF | if arith { flag::AF } else { 0 };
        self.get(L_STATE);
        self.get(L_STATE);
        self.load64(STATE_RFLAGS);
        self.const64(!clear);
        self.and();
        // ZF
        self.get(L_FR);
        self.op(0x50); // i64.eqz
        self.op(0xad); // i64.extend_i32_u
        self.const64(6);
        self.shl();
        self.or();
        // SF
        self.get(L_FR);
        self.const64(top);
        self.shr_u();
        self.const64(7);
        self.shl();
        self.or();
        // PF: the low byte has an even number of ones.
        self.get(L_FR);
        self.const64(0xff);
        self.and();
        self.op(0x7b); // i64.popcnt
        self.const64(1);
        self.and();
        self.const64(1);
        self.xor();
        self.const64(2);
        self.shl();
        self.or();
        if arith {
            // AF: a carry or borrow across bit 4.
            self.get(L_FA);
            self.get(L_FB);
            self.xor();
            self.get(L_FR);
            self.xor();
            self.const64(0x10);
            self.and();
            self.or();
            // CF: the sum wrapped below `a`, or `a` was below `b`.
            if sub {
                self.get(L_FA);
                self.get(L_FB);
            } else {
                self.get(L_FR);
                self.get(L_FA);
            }
            self.op(0x54); // i64.lt_u
            self.op(0xad);
            self.or();
            // OF: the operands' signs made a result of the wrong sign.
            self.get(L_FA);
            self.get(L_FB);
            self.xor();
            if !sub {
                self.const64(u64::MAX);
                self.xor();
            }
            self.get(L_FA);
            self.get(L_FR);
            self.xor();
            self.and();
            self.const64(top);
            self.shr_u();
            self.const64(1);
            self.and();
            self.const64(11);
            self.shl();
            self.or();
        }
        self.store64(STATE_RFLAGS);
    }
}

/// Whether a register operand of `size` bytes is a whole register this part
/// handles: 32 or 64 bits.
fn wide(size: u8) -> bool {
    size == 4 || size == 8
}

/// Emit one instruction. `false` when this part does not cover it; nothing has
/// been emitted then.
fn emit(c: &mut Code, pending: &mut Pending, e: &Fast) -> bool {
    let size = e.size;
    // An ALU operation on locals `a` and `b`, leaving the result in `r` and
    // the instruction pending for its flags.
    let alu = |c: &mut Code, pending: &mut Pending, sub: u8, size: u8| {
        let next = match sub {
            0 => Pending::Add(size),
            5 | 7 => Pending::Sub(size),
            _ => Pending::Logic(size),
        };
        // A logic instruction leaves AF as the arithmetic one before it set it.
        if matches!(next, Pending::Logic(_))
            && matches!(*pending, Pending::Add(_) | Pending::Sub(_))
        {
            c.flags(*pending);
        }
        c.get(L_A);
        c.get(L_B);
        match sub {
            0 => c.add(),
            1 => c.or(),
            4 => c.and(),
            5 | 7 => c.op(0x7d), // i64.sub
            _ => c.xor(),
        }
        c.mask(size);
        c.set(L_R);
        for (from, to) in [(L_A, L_FA), (L_B, L_FB), (L_R, L_FR)] {
            c.get(from);
            c.set(to);
        }
        *pending = next;
    };
    let alu_op = |sub: u8| matches!(sub, 0 | 1 | 4 | 5 | 6 | 7);
    match e.kind {
        K_NOP => {}
        K_MOV_RM_R | K_MOV_R_RM if e.mode == M_REG && wide(size) => {
            let (to, from) = if e.kind == K_MOV_RM_R {
                (e.rm, e.reg)
            } else {
                (e.reg, e.rm)
            };
            c.reg(from, size);
            c.set(L_R);
            c.set_reg(to, L_R);
        }
        K_MOV_R_IMM if wide(size) => {
            c.const64(e.imm & Cpu::mask(size));
            c.set(L_R);
            c.set_reg(e.reg, L_R);
        }
        K_MOV_RM_IMM if e.mode == M_REG && wide(size) => {
            c.const64(e.imm & Cpu::mask(size));
            c.set(L_R);
            c.set_reg(e.rm, L_R);
        }
        K_ALU_RM_R | K_ALU_R_RM if e.mode == M_REG && wide(size) && alu_op(e.sub) => {
            let (a, b) = if e.kind == K_ALU_RM_R {
                (e.rm, e.reg)
            } else {
                (e.reg, e.rm)
            };
            c.reg(a, size);
            c.set(L_A);
            c.reg(b, size);
            c.set(L_B);
            alu(c, pending, e.sub, size);
            if e.sub != 7 {
                c.set_reg(a, L_R);
            }
        }
        K_ALU_RM_IMM | K_ALU_ACC_IMM
            if (e.kind == K_ALU_ACC_IMM || e.mode == M_REG) && wide(size) && alu_op(e.sub) =>
        {
            let a = if e.kind == K_ALU_ACC_IMM {
                RAX as u8
            } else {
                e.rm
            };
            c.reg(a, size);
            c.set(L_A);
            c.const64(e.imm & Cpu::mask(size));
            c.set(L_B);
            alu(c, pending, e.sub, size);
            if e.sub != 7 {
                c.set_reg(a, L_R);
            }
        }
        K_TEST_RM_R if e.mode == M_REG && wide(size) => {
            c.reg(e.rm, size);
            c.set(L_A);
            c.reg(e.reg, size);
            c.set(L_B);
            // TEST is AND with the result thrown away.
            alu(c, pending, 4, size);
        }
        K_LEA if e.mode != M_REG && e.seg == 0 && wide(size) => {
            if e.mode == M_ABS {
                c.const64(e.target);
            } else {
                c.const64(e.disp as i64 as u64);
                if e.rm != NONE {
                    c.reg(e.rm, 8);
                    c.add();
                }
                if e.index != NONE {
                    c.reg(e.index, 8);
                    c.const64(u64::from(e.scale));
                    c.shl();
                    c.add();
                }
            }
            c.mask(size);
            c.set(L_R);
            c.set_reg(e.reg, L_R);
        }
        K_MOVZX | K_MOVSX | K_MOVSXD if e.mode == M_REG && wide(size) => {
            let from = if e.kind == K_MOVSXD { 4 } else { e.sub };
            // A byte source without REX may be AH, CH, DH or BH: not here.
            if from == 1 && !e.rex && (4..8).contains(&e.rm) {
                return false;
            }
            c.reg(e.rm, from);
            if e.kind != K_MOVZX {
                c.op(match from {
                    1 => 0xc2, // i64.extend8_s
                    2 => 0xc3, // i64.extend16_s
                    _ => 0xc4, // i64.extend32_s
                });
                c.mask(size);
            }
            c.set(L_R);
            c.set_reg(e.reg, L_R);
        }
        _ => return false,
    }
    true
}

/// Compile the longest run of instructions at the start of `records` that this
/// part covers. `None` when it does not cover the first.
pub(super) fn compile(records: &[Fast]) -> Option<Block> {
    let mut c = Code { b: Vec::new() };
    let mut pending = Pending::None;
    let mut count = 0u32;
    let mut end = 0u64;
    for e in records {
        if !emit(&mut c, &mut pending, e) {
            break;
        }
        count += 1;
        end = e.tag.wrapping_add(u64::from(e.len));
    }
    if count == 0 {
        return None;
    }
    c.flags(pending);
    c.get(L_STATE);
    c.const64(end);
    c.store64(STATE_RIP);
    c.op(0x41); // i32.const
    c.sleb(i64::from(count));
    c.op(0x0b); // end

    // The module around the one function.
    let mut body = Code { b: Vec::new() };
    body.uleb(1); // one run of locals:
    body.uleb(6); //   six
    body.op(0x7e); //  i64
    body.b.extend_from_slice(&c.b);

    let mut m = Code { b: Vec::new() };
    m.b.extend_from_slice(b"\0asm\x01\0\0\0");
    let section = |m: &mut Code, id: u8, content: &[u8]| {
        m.op(id);
        m.uleb(content.len() as u64);
        m.b.extend_from_slice(content);
    };
    // Types: (i32) -> i32.
    section(&mut m, 1, &[1, 0x60, 1, 0x7f, 1, 0x7f]);
    // Imports: env.memory, at least no pages.
    let mut imports = Code { b: vec![1] };
    for name in ["env", "memory"] {
        imports.uleb(name.len() as u64);
        imports.b.extend_from_slice(name.as_bytes());
    }
    imports.b.extend_from_slice(&[0x02, 0x00, 0x00]);
    section(&mut m, 2, &imports.b);
    // Functions: one, of type 0.
    section(&mut m, 3, &[1, 0]);
    // Exports: "block" is function 0.
    let mut exports = Code { b: vec![1] };
    exports.uleb(5);
    exports.b.extend_from_slice(b"block");
    exports.b.extend_from_slice(&[0x00, 0x00]);
    section(&mut m, 7, &exports.b);
    // Code: one body.
    let mut code = Code { b: vec![1] };
    code.uleb(body.b.len() as u64);
    code.b.extend_from_slice(&body.b);
    section(&mut m, 10, &code.b);

    Some(Block {
        bytes: m.b,
        count,
        end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn value(&mut self) -> u64 {
            const EDGES: [u64; 8] = [
                0,
                1,
                0x7f,
                0x80,
                0x7fff_ffff,
                0x8000_0000,
                0x7fff_ffff_ffff_ffff,
                0x8000_0000_0000_0000,
            ];
            match self.below(4) {
                0 => EDGES[self.below(8) as usize],
                1 => EDGES[self.below(8) as usize].wrapping_neg(),
                2 => self.next() & 0xff,
                _ => self.next(),
            }
        }
    }

    /// One instruction this part covers, as bytes.
    fn instruction(rng: &mut Rng) -> Vec<u8> {
        let wide = rng.below(2) == 1;
        let (r, b, x) = (rng.below(2) as u8, rng.below(2) as u8, rng.below(2) as u8);
        let reg = rng.below(8) as u8;
        let rm = rng.below(8) as u8;
        let rex = |r: u8, x: u8, b: u8| -> Option<u8> {
            let v = 0x40 | (wide as u8) << 3 | r << 2 | x << 1 | b;
            (v != 0x40 || rng_bit(reg, rm)).then_some(v)
        };
        // Whether to emit a REX of 0x40, which changes nothing here.
        fn rng_bit(a: u8, b: u8) -> bool {
            (a ^ b) & 1 == 1
        }
        let modrm = 0xc0 | reg << 3 | rm;
        let alu = [0u8, 1, 4, 5, 6, 7][rng.below(6) as usize];
        let mut out = Vec::new();
        let mut put = |prefix: Option<u8>, bytes: &[u8]| {
            out.extend(prefix);
            out.extend_from_slice(bytes);
        };
        let imm32 = (rng.value() as u32).to_le_bytes();
        match rng.below(14) {
            0 => put(rex(r, 0, b), &[alu << 3 | 1, modrm]),
            1 => put(rex(r, 0, b), &[alu << 3 | 3, modrm]),
            2 => put(
                rex(0, 0, b),
                &[
                    0x81,
                    0xc0 | alu << 3 | rm,
                    imm32[0],
                    imm32[1],
                    imm32[2],
                    imm32[3],
                ],
            ),
            3 => put(rex(0, 0, b), &[0x83, 0xc0 | alu << 3 | rm, imm32[0]]),
            4 => put(
                rex(0, 0, 0),
                &[alu << 3 | 5, imm32[0], imm32[1], imm32[2], imm32[3]],
            ),
            5 => put(rex(r, 0, b), &[0x85, modrm]),
            6 => put(rex(r, 0, b), &[0x89, modrm]),
            7 => put(rex(r, 0, b), &[0x8b, modrm]),
            8 => {
                // MOV r, imm: 32 bits, or with REX.W all 64.
                let v = rng.value().to_le_bytes();
                let n = if wide { 8 } else { 4 };
                let mut bytes = vec![0xb8 | rm];
                bytes.extend_from_slice(&v[..n]);
                put(rex(0, 0, b), &bytes);
            }
            9 => put(
                rex(0, 0, b),
                &[0xc7, 0xc0 | rm, imm32[0], imm32[1], imm32[2], imm32[3]],
            ),
            10 => {
                // LEA: a base (never rbp or r13, whose mod-0 forms mean something
                // else) and a displacement, or with a SIB an index and scale too.
                let base = [0u8, 1, 2, 3, 6, 7][rng.below(6) as usize];
                if rng.below(2) == 0 {
                    put(rex(r, 0, b), &[0x8d, 0x40 | reg << 3 | base, imm32[0]]);
                } else {
                    let index = [0u8, 1, 2, 3, 5, 6, 7][rng.below(7) as usize];
                    let scale = rng.below(4) as u8;
                    put(
                        rex(r, x, b),
                        &[
                            0x8d,
                            0x80 | reg << 3 | 4,
                            scale << 6 | index << 3 | base,
                            imm32[0],
                            imm32[1],
                            imm32[2],
                            imm32[3],
                        ],
                    );
                }
            }
            11 => put(
                rex(r, 0, b),
                &[0x0f, [0xb7u8, 0xbf][rng.below(2) as usize], modrm],
            ),
            12 => {
                // The byte extensions, always with REX so the source is a low byte.
                let v = 0x40 | (wide as u8) << 3 | r << 2 | b;
                put(
                    Some(v),
                    &[0x0f, [0xb6u8, 0xbe][rng.below(2) as usize], modrm],
                );
            }
            _ => put(rex(r, 0, b), &[0x63, modrm]),
        }
        out
    }

    /// Run a compiled block over `state` in the WebAssembly interpreter.
    fn run_block(bytes: &[u8], state: &mut [u8; 144]) -> i32 {
        use wasmi::{Engine, Linker, Memory, MemoryType, Module, Store};
        let engine = Engine::default();
        let module = Module::new(&engine, bytes).expect("the block is a valid module");
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, MemoryType::new(1, None)).expect("a memory");
        let mut linker: Linker<()> = Linker::new(&engine);
        linker
            .define("env", "memory", memory)
            .expect("defines the memory");
        let instance = linker
            .instantiate_and_start(&mut store, &module)
            .expect("instantiates");
        memory
            .write(&mut store, 64, state)
            .expect("writes the state");
        let block = instance
            .get_typed_func::<i32, i32>(&store, "block")
            .expect("exports block");
        let ran = block.call(&mut store, 64).expect("runs");
        memory.read(&store, 64, state).expect("reads the state");
        ran
    }

    #[test]
    fn the_state_a_block_reads_is_where_the_cpu_keeps_it() {
        assert_eq!(core::mem::offset_of!(Cpu, r), 0);
        assert_eq!(core::mem::offset_of!(Cpu, rip), STATE_RIP as usize);
        assert_eq!(core::mem::offset_of!(Cpu, rflags), STATE_RFLAGS as usize);
    }

    /// Thousands of generated blocks, each run by the interpreter and as
    /// compiled WebAssembly from the same registers and flags. They must leave
    /// the same registers, the same flags and the same instruction pointer.
    #[test]
    fn compiled_blocks_leave_what_the_interpreter_leaves() {
        const AT: u64 = 0x1000;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut compiled_instructions = 0u64;
        for case in 0..3000 {
            let wanted = 1 + rng.below(12) as usize;
            let mut code = Vec::new();
            let mut starts = Vec::new();
            for _ in 0..wanted {
                starts.push(code.len());
                code.extend(instruction(&mut rng));
            }
            let length = code.len();
            code.extend_from_slice(&[0xf4; 16]);

            let records: Vec<Fast> = starts
                .iter()
                .map(|&at| Fast::decode(AT + at as u64, code[at..at + 16].try_into().unwrap()))
                .collect();
            let block = compile(&records).unwrap_or_else(|| {
                panic!("case {case}: nothing compiled of {:02x?}", &code[..length])
            });
            assert_eq!(
                block.count as usize,
                wanted,
                "case {case}: every instruction of {:02x?} compiles",
                &code[..length]
            );
            assert_eq!(block.end, AT + length as u64);

            let mut cpu = Cpu::new(64 * 1024);
            cpu.load_at(AT, &code);
            for r in cpu.r.iter_mut() {
                *r = rng.value();
            }
            cpu.rflags = (rng.next()
                & (flag::CF | flag::PF | flag::AF | flag::ZF | flag::SF | flag::OF))
                | 2;
            let mut state = [0u8; 144];
            for (n, r) in cpu.r.iter().enumerate() {
                state[n * 8..n * 8 + 8].copy_from_slice(&r.to_le_bytes());
            }
            state[128..136].copy_from_slice(&cpu.rip.to_le_bytes());
            state[136..144].copy_from_slice(&cpu.rflags.to_le_bytes());

            assert_eq!(cpu.run(wanted as u64), Halt::OutOfBudget);
            assert_eq!(run_block(&block.bytes, &mut state), wanted as i32);

            let word = |at: usize| u64::from_le_bytes(state[at..at + 8].try_into().unwrap());
            for n in 0..16 {
                assert_eq!(
                    word(n * 8),
                    cpu.r[n],
                    "case {case}: register {n} after {:02x?}",
                    &code[..length]
                );
            }
            assert_eq!(
                word(136),
                cpu.rflags,
                "case {case}: flags after {:02x?}",
                &code[..length]
            );
            assert_eq!(word(128), cpu.rip, "case {case}: rip");
            compiled_instructions += wanted as u64;
        }
        assert!(compiled_instructions > 15_000);
    }

    #[test]
    fn a_block_ends_before_what_it_does_not_cover() {
        // add eax, ebx ; mov [rcx], eax ; add eax, ebx
        let code = [
            0x01, 0xd8, 0x89, 0x01, 0x01, 0xd8, 0xf4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let records: Vec<Fast> = [0usize, 2, 4]
            .iter()
            .map(|&at| Fast::decode(at as u64, code[at..at + 16].try_into().unwrap()))
            .collect();
        let block = compile(&records).expect("the first instruction compiles");
        assert_eq!(
            (block.count, block.end),
            (1, 2),
            "it stops at the store to memory"
        );
        assert!(
            compile(&records[1..]).is_none(),
            "and compiles nothing that starts there"
        );
    }
}
