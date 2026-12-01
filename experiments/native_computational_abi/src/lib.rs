//! Structured x86-64 encoder for the Zero-App frame ABI.
//! The binary input is a sequence of typed numerical symbols, with no text path.
use std::collections::BTreeMap;

pub const MAX_INPUT: usize = 6 + 2 * 65536;
const MAX_IMAGE: usize = 65536;
const BLOCK: u16 = 64;
const COMMIT: u16 = 65;
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Debug, Clone, Copy)]
enum Operand {
    Reg {
        width: u8,
        id: u8,
    },
    Mem {
        width: u8,
        base: u8,
        index: Option<u8>,
        shift: u8,
        disp: i32,
    },
    Imm(i64),
    Block(u16),
    Region(u16),
    Cl,
}

impl Operand {
    fn width(self) -> Result<u8> {
        match self {
            Self::Reg { width, .. } | Self::Mem { width, .. } => Ok(width),
            _ => Err("expected register or memory"),
        }
    }

    fn register(self) -> Result<u8> {
        match self {
            Self::Reg { id, .. } => Ok(id),
            _ => Err("expected register"),
        }
    }

    fn same_width(self, other: Self) -> Result<u8> {
        let w = self.width()?;
        if w != other.width()? || (w != 32 && w != 64) {
            return Err("operand width mismatch or unsupported width");
        }
        Ok(w)
    }

    fn normal_width(self) -> Result<u8> {
        let w = self.width()?;
        if w == 32 || w == 64 {
            Ok(w)
        } else {
            Err("unsupported width")
        }
    }
}

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn peek(&self) -> Option<u16> {
        self.0.get(..2).map(|p| u16::from_le_bytes([p[0], p[1]]))
    }

    fn word(&mut self) -> Result<u16> {
        let w = self.peek().ok_or("truncated stream")?;
        self.0 = &self.0[2..];
        Ok(w)
    }

    fn int(&mut self) -> Result<i64> {
        let mut acc = 0u64;
        for i in 0..10 {
            let w = self.word()?;
            if !(256..512).contains(&w) {
                return Err("invalid constant digit");
            }
            let digit = u64::from(w & 127);
            if i == 9 && digit > 1 {
                return Err("constant overflow");
            }
            acc |= digit << (i * 7);
            if w < 384 {
                if i > 0 && digit == 0 {
                    return Err("noncanonical constant");
                }
                return Ok((acc >> 1) as i64 ^ -((acc & 1) as i64));
            }
        }
        Err("unterminated constant")
    }

    fn handle(&mut self) -> Result<u16> {
        let w = self.word()?;
        if (513..=768).contains(&w) {
            Ok(w - 512)
        } else {
            Err("invalid block handle")
        }
    }

    fn operand(&mut self) -> Result<Operand> {
        use Operand::*;
        Ok(match self.word()? {
            w @ 80..=111 => Reg {
                width: if w < 96 { 32 } else { 64 },
                id: (w & 15) as u8,
            },
            w @ (112 | 113 | 116) => {
                let base = match self.word()? {
                    v @ 128..=143 => (v - 128) as u8,
                    _ => return Err("invalid base"),
                };
                let index = match self.word()? {
                    160 => None,
                    148 => return Err("rsp is not an index"),
                    v @ 144..=159 => Some((v - 144) as u8),
                    _ => return Err("invalid index"),
                };
                let shift = match self.word()? {
                    v @ 161..=164 => (v - 161) as u8,
                    _ => return Err("invalid scale"),
                };
                if index.is_none() && shift != 0 {
                    return Err("scale without index");
                }
                Mem {
                    width: if w == 112 {
                        32
                    } else if w == 113 {
                        64
                    } else {
                        8
                    },
                    base,
                    index,
                    shift,
                    disp: i32::try_from(self.int()?).map_err(|_| "displacement exceeds disp32")?,
                }
            }
            114 => Imm(self.int()?),
            115 => Cl,
            w @ 513..=768 => Block(w - 512),
            w @ 801..=803 => Region(w - 800),
            _ => return Err("invalid operand symbol"),
        })
    }
}

/// Emit the REX, opcode, ModRM, optional SIB and displacement of a single x86 op.
fn rm(out: &mut Vec<u8>, width: u8, op: &[u8], reg: u8, arg: Operand) -> Result<()> {
    use Operand::*;
    let (base, index) = match arg {
        Reg { id, .. } => (id, None),
        Mem { base, index, .. } => (base, index),
        _ => return Err("invalid r/m operand"),
    };
    let rex = 0x40
        | (u8::from(width == 64) << 3)
        | ((reg >> 3) << 2)
        | ((index.unwrap_or(0) >> 3) << 1)
        | (base >> 3);
    if rex != 0x40 {
        out.push(rex)
    }
    out.extend_from_slice(op);
    let r = (reg & 7) << 3;
    if let Mem { shift, disp, .. } = arg {
        let mode = if disp == 0 && base & 7 != 5 {
            0
        } else if i8::try_from(disp).is_ok() {
            1
        } else {
            2
        };
        let sib = index.is_some() || base & 7 == 4;
        out.push((mode << 6) | r | if sib { 4 } else { base & 7 });
        if sib {
            out.push((shift << 6) | ((index.unwrap_or(4) & 7) << 3) | (base & 7))
        }
        match mode {
            1 => out.push(disp as u8),
            2 => out.extend_from_slice(&disp.to_le_bytes()),
            _ => {}
        }
    } else {
        out.push(0xc0 | r | (base & 7));
    }
    Ok(())
}

fn imm32(o: &mut Vec<u8>, n: i64, width: u8) -> Result<()> {
    if n < i32::MIN as i64
        || n > if width == 64 {
            i32::MAX as i64
        } else {
            u32::MAX as i64
        }
    {
        return Err("immediate exceeds instruction width");
    }
    o.extend_from_slice(&(n as u32).to_le_bytes());
    Ok(())
}

fn mov(out: &mut Vec<u8>, dest: Operand, src: Operand) -> Result<()> {
    use Operand::*;
    let width = dest.normal_width()?;
    match (dest, src) {
        (Reg { .. }, Region(h)) => {
            let va = match h {
                1 => 0x10100000,
                2 => 0x20400000,
                3 => 0x10000000,
                _ => return Err("invalid region"),
            };
            mov(out, dest, Imm(va))
        }
        (Reg { id, .. }, Imm(n)) if width == 32 || i32::try_from(n).is_err() => {
            let rex = 0x40 | (u8::from(width == 64) << 3) | (id >> 3);
            if rex != 0x40 {
                out.push(rex)
            }
            out.push(0xb8 + (id & 7));
            if width == 32 {
                imm32(out, n, width)
            } else {
                out.extend_from_slice(&n.to_le_bytes());
                Ok(())
            }
        }
        (_, Imm(n)) => {
            rm(out, width, &[0xc7], 0, dest)?;
            imm32(out, n, width)
        }
        (_, Reg { id, .. }) => rm(out, dest.same_width(src)?, &[0x89], id, dest),
        (Reg { id, .. }, Mem { .. }) => rm(out, dest.same_width(src)?, &[0x8b], id, src),
        _ => Err("invalid MOV operands"),
    }
}

fn alu(out: &mut Vec<u8>, ext: u8, a: Operand, b: Operand) -> Result<()> {
    use Operand::*;
    let w = a.normal_width()?;
    match b {
        Imm(n) => {
            if i8::try_from(n).is_ok() {
                rm(out, w, &[0x83], ext, a)?;
                out.push(n as u8);
                Ok(())
            } else {
                rm(out, w, &[0x81], ext, a)?;
                imm32(out, n, w)
            }
        }
        Reg { id, .. } => rm(out, a.same_width(b)?, &[(ext << 3) + 1], id, a),
        Mem { .. } => rm(out, a.same_width(b)?, &[(ext << 3) + 3], a.register()?, b),
        _ => Err("invalid ALU operands"),
    }
}

fn instruction(
    out: &mut Vec<u8>,
    fixups: &mut Vec<(usize, u16)>,
    op: u16,
    args: &[Operand],
) -> Result<()> {
    use Operand::*;
    match (op, args) {
        (1, [a, b]) => mov(out, *a, *b)?,
        (2..=7, [a, b]) => alu(out, [0, 1, 4, 5, 6, 7][usize::from(op - 2)], *a, *b)?,
        (8, [a, Imm(n)]) => {
            let w = a.normal_width()?;
            rm(out, w, &[0xf7], 0, *a)?;
            imm32(out, *n, w)?;
        }
        (8, [a, b]) => rm(out, a.same_width(*b)?, &[0x85], b.register()?, *a)?,
        (9, [a, b @ Mem { .. }]) => rm(out, a.normal_width()?, &[0x8d], a.register()?, *b)?,
        (10, [a, Imm(n)]) => {
            let w = a.normal_width()?;
            rm(out, w, &[0x69], a.register()?, *a)?;
            imm32(out, *n, w)?;
        }
        (10, [a, b, Imm(n)]) => {
            let w = a.same_width(*b)?;
            rm(out, w, &[0x69], a.register()?, *b)?;
            imm32(out, *n, w)?;
        }
        (10, [a, b]) => rm(out, a.same_width(*b)?, &[0x0f, 0xaf], a.register()?, *b)?,
        (11..=16, [a]) => {
            let ext = [0, 1, 2, 3, 6, 7][usize::from(op - 11)];
            rm(
                out,
                a.normal_width()?,
                &[if op <= 12 { 0xff } else { 0xf7 }],
                ext,
                *a,
            )?;
        }
        (17..=19, [a, b]) => {
            let ext = [4, 5, 7][usize::from(op - 17)];
            match b {
                Cl => rm(out, a.normal_width()?, &[0xd3], ext, *a)?,
                Imm(n) => {
                    rm(out, a.normal_width()?, &[0xc1], ext, *a)?;
                    out.push(u8::try_from(*n).map_err(|_| "invalid shift count")?);
                }
                _ => return Err("invalid shift operands"),
            }
        }
        (20 | 21, [Reg { width: 64, id }]) => {
            if *id >= 8 {
                out.push(0x41)
            }
            out.push((if op == 20 { 0x50 } else { 0x58 }) + (id & 7));
        }
        (22, []) => out.push(0xc3),
        (23..=36, [Block(h)]) => {
            match op {
                23 => out.push(0xe9),
                24 => out.push(0xe8),
                _ => {
                    out.push(0x0f);
                    out.push(
                        [
                            0x84, 0x85, 0x82, 0x83, 0x86, 0x87, 0x8c, 0x8d, 0x8e, 0x8f, 0x88, 0x89,
                        ][usize::from(op - 25)],
                    );
                }
            }
            fixups.push((out.len(), *h));
            out.extend_from_slice(&[0; 4]);
        }
        (37, []) => out.extend_from_slice(&[0xcd, 0x80]),
        (38, []) => out.push(0x90),
        (39, []) => out.push(0x99),
        (40, []) => out.extend_from_slice(&[0x48, 0x99]),
        (41, []) => out.extend_from_slice(&[0xf3, 0x90]),
        (42, []) => out.extend_from_slice(&[0x0f, 0x0b]),
        (43, [Reg { width: 32, id }, m @ Mem { width: 8, .. }]) => {
            rm(out, 32, &[0x0f, 0xb6], *id, *m)?
        }
        (44, [Reg { width: 64, id }, b]) if b.width()? == 32 => rm(out, 64, &[0x63], *id, *b)?,
        _ => return Err("unsupported opcode or operands"),
    }
    Ok(())
}

#[derive(Debug)]
pub struct Image {
    pub code: Vec<u8>,
    pub instructions: usize,
    pub blocks: usize,
    pub decode_ns: u128,
    pub encode_ns: u128,
    pub link_ns: u128,
}

enum Command {
    Block(u16),
    Instruction {
        op: u16,
        operands: [Operand; 3],
        count: usize,
    },
}

fn decode(input: &[u8]) -> Result<Vec<Command>> {
    if input.len() > MAX_INPUT || input.len() % 2 != 0 || !input.starts_with(b"RABI\0\0") {
        return Err("invalid version or size");
    }
    let mut r = Reader(&input[6..]);
    let mut commands = Vec::new();
    let mut has_instruction = false;
    loop {
        match r.word()? {
            BLOCK => {
                let h = r.handle()?;
                if commands.is_empty() && h != 1 {
                    return Err("first block must have handle 1");
                }
                commands.push(Command::Block(h));
            }
            COMMIT if r.0.is_empty() && has_instruction => return Ok(commands),
            op @ 1..=44 if !commands.is_empty() => {
                let mut operands = [Operand::Cl; 3];
                let mut count = 0;
                while matches!(r.peek(), Some(80..)) {
                    if count == 3 {
                        return Err("too many operands");
                    }
                    operands[count] = r.operand()?;
                    count += 1;
                }
                has_instruction = true;
                commands.push(Command::Instruction {
                    op,
                    operands,
                    count,
                });
            }
            _ => return Err("invalid command, ordering or trailing data"),
        }
    }
}

/// Decode, validate, encode and resolve block relocations before publishing an image.
pub fn compile(input: &[u8]) -> Result<Image> {
    use std::time::Instant;
    let start = Instant::now();
    let commands = decode(input)?;
    let decoded = Instant::now();
    let mut blocks = BTreeMap::new();
    let mut code = Vec::new();
    let mut fixups = Vec::new();
    let mut instructions = 0;
    for command in commands {
        match command {
            Command::Block(h) => {
                if blocks.insert(h, code.len()).is_some() {
                    return Err("duplicate block");
                }
            }
            Command::Instruction {
                op,
                operands,
                count,
            } => {
                instruction(&mut code, &mut fixups, op, &operands[..count])?;
                instructions += 1;
                if code.len() + 2 > MAX_IMAGE {
                    return Err("image exceeds 64 KiB");
                }
            }
        }
    }
    code.extend_from_slice(&[0x0f, 0x0b]);
    let encoded = Instant::now();
    for (offset, block) in fixups {
        let target = *blocks.get(&block).ok_or("unresolved block")?;
        let rel = (target as i32) - (offset as i32 + 4);
        code[offset..offset + 4].copy_from_slice(&rel.to_le_bytes());
    }
    Ok(Image {
        code,
        instructions,
        blocks: blocks.len(),
        decode_ns: decoded.duration_since(start).as_nanos(),
        encode_ns: encoded.duration_since(decoded).as_nanos(),
        link_ns: encoded.elapsed().as_nanos(),
    })
}
