//! Boot a legacy PC image and print its screen.
//!
//! ```text
//! cargo run --release -p hologram-emulator --example pcboot -- <image> <fda|hda> <virtual-ms> [--keys TEXT] [--at MS] [--vgabios FILE] [--ppm OUT]
//! ```
//!
//! `--vgabios` names a VGA BIOS image to take the 8x8 and 8x16 fonts from.

use std::time::Instant;

use hologram_emulator::emulator::pc::{BootDrive, Machine};

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let image = std::fs::read(&args[1]).expect("image");
    let drive = match args[2].as_str() {
        "hda" => BootDrive::Hard,
        "cdrom" => BootDrive::Cdrom,
        _ => BootDrive::Floppy,
    };
    let ms: u64 = args[3].parse().expect("ms");
    let mut keys = None;
    let mut at = ms / 2;
    let mut vgabios = None;
    let mut ppm = None;
    let mut snap: Option<String> = None;
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--keys" => keys = Some(args[i + 1].replace("\\n", "\n")),
            "--at" => at = args[i + 1].parse().unwrap(),
            "--vgabios" => vgabios = Some(args[i + 1].clone()),
            "--ppm" => ppm = Some(args[i + 1].clone()),
            "--snap" => snap = Some(args[i + 1].clone()),
            _ => panic!("unknown {}", args[i]),
        }
        i += 2;
    }
    let mut m = Machine::new(32);
    if let Some(v) = vgabios {
        let rom = std::fs::read(v).expect("vgabios");
        // Glyph 1 (the smiley) locates each font.
        let s16 = find(
            &rom,
            &[
                0x00, 0x00, 0x7e, 0x81, 0xa5, 0x81, 0x81, 0xbd, 0x99, 0x81, 0x81, 0x7e,
            ],
        )
        .expect("8x16")
            - 16;
        let s8 = find(&rom, &[0x7e, 0x81, 0xa5, 0x81, 0xbd, 0x99, 0x81, 0x7e]).expect("8x8") - 8;
        let f8: [u8; 2048] = rom[s8..s8 + 2048].try_into().unwrap();
        let f16: [u8; 4096] = rom[s16..s16 + 4096].try_into().unwrap();
        m.set_fonts(&f8, &f16);
    }
    let len = image.len() as u64;
    match drive {
        BootDrive::Floppy => m.attach_floppy(len, Box::new(image)),
        BootDrive::Hard => m.attach_hard(len, Box::new(image)),
        BootDrive::Cdrom => m.attach_cdrom(len, Box::new(image)),
    }
    m.board.trace_bios = std::env::var("PCBIOS").is_ok();
    m.power_on(drive);
    let t = Instant::now();
    let ms_ns = 1_000_000u64;
    let mut stop = m.run_for(at * ms_ns, u64::MAX);
    if let Some(k) = &keys {
        m.type_text(k);
    }
    if ms > at {
        stop = m.run_for((ms - at) * ms_ns, u64::MAX);
    }
    if let Ok(spec) = std::env::var("PCTRACE") {
        // PCTRACE=<reg index>:<value hex>: step until that register leaves the value, then print the last 200 steps.
        let (ri, val) = spec.split_once(':').unwrap();
        let ri: usize = ri.parse().unwrap();
        let val = u32::from_str_radix(val, 16).unwrap();
        let mut ring: std::collections::VecDeque<String> = Default::default();
        for _ in 0..50_000_000u64 {
            let c = &m.cpu;
            let pc = c.pc();
            let bytes: Vec<u8> = (0..6).map(|i| m.board.peek(pc + i)).collect();
            ring.push_back(format!(
                "{:04x}:{:04x} {:02x?} ax={:04x} cx={:04x} dx={:04x} bx={:04x} sp={:04x} if={}",
                c.seg[1].sel,
                c.ip,
                bytes,
                c.r[0] & 0xffff,
                c.r[1] & 0xffff,
                c.r[2] & 0xffff,
                c.r[3] & 0xffff,
                c.r[4] & 0xffff,
                (c.flags >> 9) & 1
            ));
            if ring.len() > 200 {
                ring.pop_front();
            }
            m.run_for(1_000_000_000, 1);
            if (ri < 8 && m.cpu.r[ri] & 0xffff == val) || (ri == 99 && m.cpu.ip == val) {
                break;
            }
        }
        for l in ring {
            eprintln!("{l}");
        }
        return;
    }
    let wall = t.elapsed().as_secs_f64();
    println!("{}", m.screen_text());
    let disk = m
        .board
        .cd
        .as_ref()
        .or(m.board.hda.as_ref())
        .or(m.board.fda.as_ref())
        .unwrap();
    eprintln!(
        "--- stop {:?}  mode {:#x}  insns {}  wall {:.2}s  {:.1} MIPS  virtual {} ms  blocks fetched {} of {}  pc {:04x}:{:04x}",
        stop,
        m.board.peek(0x449),
        m.cpu.insns,
        wall,
        m.cpu.insns as f64 / wall / 1e6,
        m.board.clock_ns / 1_000_000,
        disk.fetched(),
        disk.len.div_ceil(4096),
        m.cpu.seg[1].sel,
        m.cpu.ip
    );
    if std::env::var("PCDUMP").is_ok() {
        let c = &m.cpu;
        eprintln!(
            "regs {:08x?} flags {:08x} cr0 {:08x} halted {} segs {:?}",
            c.r,
            c.flags,
            c.cr0,
            c.halted,
            c.seg.iter().map(|s| s.sel).collect::<Vec<_>>()
        );
        let pc = c.pc();
        let bytes: Vec<u8> = (0..32).map(|i| m.board.peek(pc + i)).collect();
        eprintln!("code at {pc:05x}: {bytes:02x?}");
        eprintln!(
            "pic m irr {:02x} isr {:02x} imr {:02x} | s irr {:02x} isr {:02x} imr {:02x}",
            m.board.pics.m.irr,
            m.board.pics.m.isr,
            m.board.pics.m.imr,
            m.board.pics.s.irr,
            m.board.pics.s.isr,
            m.board.pics.s.imr
        );
    }
    if !m.board.debug_out.is_empty() {
        eprintln!(
            "debug port: {}",
            String::from_utf8_lossy(&m.board.debug_out)
        );
    }
    if let Some(dir) = snap {
        // Store the snapshot's pieces content-addressed, and report its size.
        let (root, pieces) = m.snapshot();
        let name = hologram_emulator::emulator::pc::named::name_of(&root);
        std::fs::create_dir_all(format!("{dir}/pieces")).unwrap();
        let mut new = 0usize;
        for (n, b) in &pieces {
            let path = format!(
                "{dir}/pieces/{}",
                hologram_emulator::emulator::pc::named::hex(n)
            );
            if !std::path::Path::new(&path).exists() {
                std::fs::write(&path, b).unwrap();
                new += 1;
            }
        }
        std::fs::write(
            format!(
                "{dir}/{}.root",
                hologram_emulator::emulator::pc::named::hex(&name)
            ),
            &root,
        )
        .unwrap();
        eprintln!(
            "snapshot blake3:{}  root {} B  pieces {} ({} KiB)  new to store {}",
            hologram_emulator::emulator::pc::named::hex(&name),
            root.len(),
            pieces.len(),
            pieces.len() * 4,
            new
        );
    }
    if let Some(p) = ppm {
        let (w, h, px) = m.framebuffer();
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend_from_slice(&px);
        std::fs::write(p, out).unwrap();
    }
}
