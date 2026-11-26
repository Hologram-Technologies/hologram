//! Suspend and resume a legacy PC by name.
//!
//! A snapshot is one root: `HPCS`, the processor and device state inline (a few
//! KiB), then the BLAKE3 regions of RAM and video memory, and the disk blocks the
//! guest changed, by name. The disks themselves are not in it: they are the
//! published images, attached again by their own names. The same machine state
//! always gives the same bytes and so the same name.
//!
//! Resume fetches the root, then every non-zero page by name, each checked
//! against its name. Pages shared between machines (the BIOS ROM, the fonts, a
//! DOS kernel several images load) are stored and fetched once.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use super::cpu::{Cpu, Seg};
use super::dev::{Cmos, Kbc, Pic8259, Pics, Pit, PitChan, Vga};
use super::disk::{Disk, BLOCK};
use super::named::{self, Fetch, Name, Pieces, Region};
use super::{BootDrive, Machine};

/// A little-endian writer of state.
#[derive(Default)]
pub struct W(pub Vec<u8>);

impl W {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn b(&mut self, v: bool) {
        self.0.push(v as u8);
    }
    pub fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn bytes(&mut self, v: &[u8]) {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
    }
    pub fn opt8(&mut self, v: Option<u8>) {
        self.b(v.is_some());
        self.u8(v.unwrap_or(0));
    }
    pub fn opt16(&mut self, v: Option<u16>) {
        self.b(v.is_some());
        self.u16(v.unwrap_or(0));
    }
}

/// The matching reader; every read fails cleanly past the end.
pub struct Rd<'a> {
    pub b: &'a [u8],
    pub at: usize,
}

impl<'a> Rd<'a> {
    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n)?;
        self.at += n;
        Some(s)
    }
    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    pub fn b(&mut self) -> Option<bool> {
        Some(self.u8()? != 0)
    }
    pub fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    pub fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }
    pub fn opt8(&mut self) -> Option<Option<u8>> {
        let some = self.b()?;
        let v = self.u8()?;
        Some(some.then_some(v))
    }
    pub fn opt16(&mut self) -> Option<Option<u16>> {
        let some = self.b()?;
        let v = self.u16()?;
        Some(some.then_some(v))
    }
    pub fn name(&mut self) -> Option<Name> {
        self.take(32)?.try_into().ok()
    }
}

fn save_cpu(c: &Cpu, w: &mut W) {
    for r in c.r {
        w.u32(r);
    }
    w.u32(c.ip);
    w.u32(c.flags);
    for s in c.seg {
        w.u16(s.sel);
        w.u32(s.base);
        w.u32(s.limit);
        w.b(s.big);
    }
    for v in [c.cr0, c.cr2, c.cr3, c.cr4, c.gdtr.0, c.idtr.0] {
        w.u32(v);
    }
    w.u16(c.gdtr.1);
    w.u16(c.idtr.1);
    w.b(c.halted);
    w.u64(c.insns);
    w.b(c.inhibit);
}

fn load_cpu(r: &mut Rd) -> Option<Cpu> {
    let mut c = Cpu::new();
    for i in 0..8 {
        c.r[i] = r.u32()?;
    }
    c.ip = r.u32()?;
    c.flags = r.u32()?;
    for i in 0..6 {
        c.seg[i] = Seg {
            sel: r.u16()?,
            base: r.u32()?,
            limit: r.u32()?,
            big: r.b()?,
        };
    }
    c.cr0 = r.u32()?;
    c.cr2 = r.u32()?;
    c.cr3 = r.u32()?;
    c.cr4 = r.u32()?;
    let gb = r.u32()?;
    let ib = r.u32()?;
    c.gdtr = (gb, r.u16()?);
    c.idtr = (ib, r.u16()?);
    c.halted = r.b()?;
    c.insns = r.u64()?;
    c.inhibit = r.b()?;
    Some(c)
}

impl Pic8259 {
    fn save(&self, w: &mut W) {
        let (init, icw4, read_isr, auto_eoi) = self.hidden();
        for v in [self.irr, self.isr, self.imr, self.base, init] {
            w.u8(v);
        }
        w.b(icw4);
        w.b(read_isr);
        w.b(auto_eoi);
    }
    fn load(r: &mut Rd) -> Option<Self> {
        let mut p = Pic8259::default();
        p.irr = r.u8()?;
        p.isr = r.u8()?;
        p.imr = r.u8()?;
        p.base = r.u8()?;
        let init = r.u8()?;
        let icw4 = r.b()?;
        let read_isr = r.b()?;
        let auto_eoi = r.b()?;
        p.set_hidden(init, icw4, read_isr, auto_eoi);
        Some(p)
    }
}

impl PitChan {
    fn save(&self, w: &mut W) {
        let (access, latched, lo_next, write_lo, bcd) = self.hidden();
        w.u32(self.reload);
        w.u8(self.mode);
        w.u8(access);
        w.u64(self.start);
        w.opt16(latched);
        w.b(lo_next);
        w.opt8(write_lo);
        w.b(self.gate);
        w.b(bcd);
    }
    fn load(r: &mut Rd) -> Option<Self> {
        let mut c = PitChan::default();
        c.reload = r.u32()?;
        c.mode = r.u8()?;
        let access = r.u8()?;
        c.start = r.u64()?;
        let latched = r.opt16()?;
        let lo_next = r.b()?;
        let write_lo = r.opt8()?;
        c.gate = r.b()?;
        let bcd = r.b()?;
        c.set_hidden(access, latched, lo_next, write_lo, bcd);
        Some(c)
    }
}

impl Kbc {
    fn save(&self, w: &mut W) {
        let q: Vec<u8> = self.queue.iter().copied().collect();
        w.bytes(&q);
        w.opt8(self.out);
        w.u8(self.cmd_byte);
        let (pc, pk) = self.hidden();
        w.opt8(pc);
        w.opt8(pk);
        w.b(self.a20);
        w.b(self.enabled);
        w.b(self.reset);
    }
    fn load(r: &mut Rd) -> Option<Self> {
        let mut k = Kbc::new();
        k.queue = r.bytes()?.iter().copied().collect::<VecDeque<u8>>();
        k.out = r.opt8()?;
        k.cmd_byte = r.u8()?;
        let pc = r.opt8()?;
        let pk = r.opt8()?;
        k.set_hidden(pc, pk);
        k.a20 = r.b()?;
        k.enabled = r.b()?;
        k.reset = r.b()?;
        Some(k)
    }
}

impl Vga {
    fn save_regs(&self, w: &mut W) {
        w.0.extend_from_slice(&self.crtc);
        w.0.extend_from_slice(&self.seq);
        w.0.extend_from_slice(&self.gc);
        w.0.extend_from_slice(&self.attr);
        for v in [
            self.crtc_idx,
            self.seq_idx,
            self.gc_idx,
            self.attr_idx,
            self.misc,
            self.mode,
        ] {
            w.u8(v);
        }
        for c in self.dac.iter() {
            w.0.extend_from_slice(c);
        }
        let (flip, dw, dr, dc, latch) = self.hidden();
        w.b(flip);
        w.u8(dw);
        w.u8(dr);
        w.u8(dc);
        w.0.extend_from_slice(&latch);
    }
    fn load_regs(&mut self, r: &mut Rd) -> Option<()> {
        self.crtc.copy_from_slice(r.take(32)?);
        self.seq.copy_from_slice(r.take(8)?);
        self.gc.copy_from_slice(r.take(16)?);
        self.attr.copy_from_slice(r.take(32)?);
        self.crtc_idx = r.u8()?;
        self.seq_idx = r.u8()?;
        self.gc_idx = r.u8()?;
        self.attr_idx = r.u8()?;
        self.misc = r.u8()?;
        self.mode = r.u8()?;
        for i in 0..256 {
            self.dac[i].copy_from_slice(r.take(3)?);
        }
        let flip = r.b()?;
        let dw = r.u8()?;
        let dr = r.u8()?;
        let dc = r.u8()?;
        let latch: [u8; 4] = r.take(4)?.try_into().ok()?;
        self.set_hidden(flip, dw, dr, dc, latch);
        Some(())
    }
}

fn save_disk(d: &Option<Disk>, w: &mut W, out: &mut Pieces) {
    let Some(d) = d else {
        w.u32(u32::MAX);
        return;
    };
    let dirty: Vec<u64> = d.dirty.keys().copied().collect();
    w.u32(dirty.len() as u32);
    for i in dirty {
        let b = d.block_bytes(i).expect("a dirty block is held");
        let n = named::name_of(b);
        out.entry(n).or_insert_with(|| b.to_vec());
        w.u64(i);
        w.0.extend_from_slice(&n);
    }
}

fn load_disk(d: &mut Option<Disk>, r: &mut Rd, fetch: &mut dyn Fetch) -> Option<()> {
    let n = r.u32()?;
    if n == u32::MAX {
        return Some(());
    }
    let disk = d.as_mut()?;
    for _ in 0..n {
        let i = r.u64()?;
        let name = r.name()?;
        let b = fetch.fetch(&name)?;
        if b.len() != BLOCK || named::name_of(&b) != name {
            return None;
        }
        disk.apply_block(i, b.as_slice().try_into().ok()?);
    }
    Some(())
}

/// Why a resume was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeError {
    /// The root is not a snapshot of this format.
    NotASnapshot,
    /// A piece could not be had, or was not what its name says.
    Piece,
    /// The disks attached are not the ones the snapshot was taken with.
    Disks,
}

impl Machine {
    /// Suspend: the snapshot's root and every piece it names.
    pub fn snapshot(&self) -> (Vec<u8>, Pieces) {
        let mut pieces = Pieces::new();
        let b = &self.board;
        let mut w = W::default();
        w.0.extend_from_slice(b"HPCS\x01");
        w.u8(match self.boot {
            BootDrive::Floppy => 0,
            BootDrive::Hard => 1,
            BootDrive::Cdrom => 2,
        });
        save_cpu(&self.cpu, &mut w);
        b.pics.m.save(&mut w);
        b.pics.s.save(&mut w);
        for c in &b.pit.ch {
            c.save(&mut w);
        }
        w.u64(b.pit.next_irq0);
        b.kbc.save(&mut w);
        w.0.extend_from_slice(&b.cmos.ram);
        w.u8(b.cmos.index);
        w.u64(b.cmos.epoch);
        b.vga.save_regs(&mut w);
        w.u8(b.port61);
        w.u8(b.port92);
        w.u64(b.clock_ns);
        w.b(b.kbd_e0);
        w.u64(b.ns_per_insn);
        let ram = Region::build(&b.ram, &mut pieces);
        w.bytes(&ram.encode());
        let mut planes = Vec::with_capacity(4 * 0x10000);
        for p in &b.vga.planes {
            planes.extend_from_slice(p);
        }
        let vram = Region::build(&planes, &mut pieces);
        w.bytes(&vram.encode());
        save_disk(&b.fda, &mut w, &mut pieces);
        save_disk(&b.hda, &mut w, &mut pieces);
        save_disk(&b.cd, &mut w, &mut pieces);
        (w.0, pieces)
    }

    /// Resume into this machine, whose disks the host has attached already,
    /// fetching each piece by name and checking it.
    pub fn resume<F: Fetch>(&mut self, root: &[u8], mut fetch: F) -> Result<(), ResumeError> {
        use ResumeError::*;
        let fetch: &mut dyn Fetch = &mut fetch;
        if root.len() < 6 || &root[..5] != b"HPCS\x01" {
            return Err(NotASnapshot);
        }
        let mut r = Rd { b: root, at: 5 };
        let boot = match r.u8().ok_or(NotASnapshot)? {
            0 => BootDrive::Floppy,
            1 => BootDrive::Hard,
            _ => BootDrive::Cdrom,
        };
        let cpu = load_cpu(&mut r).ok_or(NotASnapshot)?;
        let b = &mut self.board;
        b.pics = Pics {
            m: Pic8259::load(&mut r).ok_or(NotASnapshot)?,
            s: Pic8259::load(&mut r).ok_or(NotASnapshot)?,
        };
        let mut pit = Pit::new();
        for i in 0..3 {
            pit.ch[i] = PitChan::load(&mut r).ok_or(NotASnapshot)?;
        }
        pit.next_irq0 = r.u64().ok_or(NotASnapshot)?;
        b.pit = pit;
        b.kbc = Kbc::load(&mut r).ok_or(NotASnapshot)?;
        let mut cmos = Cmos::new(0);
        cmos.ram.copy_from_slice(r.take(128).ok_or(NotASnapshot)?);
        cmos.index = r.u8().ok_or(NotASnapshot)?;
        cmos.epoch = r.u64().ok_or(NotASnapshot)?;
        b.cmos = cmos;
        b.vga.load_regs(&mut r).ok_or(NotASnapshot)?;
        b.port61 = r.u8().ok_or(NotASnapshot)?;
        b.port92 = r.u8().ok_or(NotASnapshot)?;
        b.clock_ns = r.u64().ok_or(NotASnapshot)?;
        b.kbd_e0 = r.b().ok_or(NotASnapshot)?;
        b.ns_per_insn = r.u64().ok_or(NotASnapshot)?.max(1);
        let ram = Region::decode(r.bytes().ok_or(NotASnapshot)?).ok_or(NotASnapshot)?;
        let vram = Region::decode(r.bytes().ok_or(NotASnapshot)?).ok_or(NotASnapshot)?;
        if ram.len as usize != b.ram.len() || vram.len != 4 * 0x10000 {
            return Err(NotASnapshot);
        }
        b.ram = named::read_region(&ram, fetch).ok_or(Piece)?;
        let planes = named::read_region(&vram, fetch).ok_or(Piece)?;
        for (i, p) in b.vga.planes.iter_mut().enumerate() {
            p.copy_from_slice(&planes[i * 0x10000..(i + 1) * 0x10000]);
        }
        load_disk(&mut b.fda, &mut r, fetch).ok_or(Disks)?;
        load_disk(&mut b.hda, &mut r, fetch).ok_or(Disks)?;
        load_disk(&mut b.cd, &mut r, fetch).ok_or(Disks)?;
        b.reset = false;
        self.cpu = cpu;
        self.boot = boot;
        Ok(())
    }
}
