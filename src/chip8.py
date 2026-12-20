"""Deterministic CHIP-8: emulator, tiny assembler, and per-instruction change logs.

Built for training a neural CPU, so every step is a pure function of
(state, keys, random byte, timer tick) and reports exactly what it changed.

Quirks (fixed, modern "CHIP-48" style):
  8XY6 / 8XYE shift VX in place (VY ignored)      FX55 / FX65 leave I unchanged
  8XY1/2/3 do not reset VF                          BNNN jumps to NNN + V0
  DXYN: start position wraps, pixels past the edge are clipped
  FX0A: takes the lowest pressed key, repeats while none is pressed
"""
import re

W, H = 64, 32
PROG_START = 0x200
FONT_ADDR = 0x50
FONT = bytes([
    0xF0, 0x90, 0x90, 0x90, 0xF0, 0x20, 0x60, 0x20, 0x20, 0x70, 0xF0, 0x10, 0xF0, 0x80, 0xF0,
    0xF0, 0x10, 0xF0, 0x10, 0xF0, 0x90, 0x90, 0xF0, 0x10, 0x10, 0xF0, 0x80, 0xF0, 0x10, 0xF0,
    0xF0, 0x80, 0xF0, 0x90, 0xF0, 0xF0, 0x10, 0x20, 0x40, 0x40, 0xF0, 0x90, 0xF0, 0x90, 0xF0,
    0xF0, 0x90, 0xF0, 0x10, 0xF0, 0xF0, 0x90, 0xF0, 0x90, 0x90, 0xE0, 0x90, 0xE0, 0x90, 0xE0,
    0xF0, 0x80, 0x80, 0x80, 0xF0, 0xE0, 0x90, 0x90, 0x90, 0xE0, 0xF0, 0x80, 0xF0, 0x80, 0xF0,
    0xF0, 0x80, 0xF0, 0x80, 0x80,
])

# change kinds: (kind, index, new_value)
K_V, K_I, K_PC, K_SP, K_STACK, K_DT, K_ST, K_MEM, K_DISP = range(9)
KIND_NAMES = ["V", "I", "PC", "SP", "STACK", "DT", "ST", "MEM", "DISP"]


class Chip8:
    def __init__(self, rom=b""):
        self.mem = bytearray(4096)
        self.mem[FONT_ADDR:FONT_ADDR + len(FONT)] = FONT
        self.mem[PROG_START:PROG_START + len(rom)] = rom
        self.V = bytearray(16)
        self.I = 0
        self.pc = PROG_START
        self.sp = 0
        self.stack = [0] * 16
        self.dt = 0
        self.st = 0
        self.disp = bytearray(W * H)
        self.bad_op = False

    def copy(self):
        c = Chip8.__new__(Chip8)
        c.mem, c.V, c.disp = bytearray(self.mem), bytearray(self.V), bytearray(self.disp)
        c.stack = list(self.stack)
        c.I, c.pc, c.sp, c.dt, c.st, c.bad_op = self.I, self.pc, self.sp, self.dt, self.st, self.bad_op
        return c

    def same_as(self, o):
        return (self.V == o.V and self.I == o.I and self.pc == o.pc and self.sp == o.sp
                and self.stack == o.stack and self.dt == o.dt and self.st == o.st
                and self.mem == o.mem and self.disp == o.disp)

    def opcode(self):
        return (self.mem[self.pc] << 8) | self.mem[(self.pc + 1) & 0xFFF]

    # ------------------------------------------------------------------ execution
    def step(self, keys=0, rnd=0, tick=False):
        """Execute one instruction. keys: 16-bit pressed mask; rnd: random byte for CXNN;
        tick: decrement timers after this instruction (60 Hz boundary).
        Returns the list of (kind, index, new_value) changes it made."""
        m, V = self.mem, self.V
        pc = self.pc
        op = (m[pc] << 8) | m[(pc + 1) & 0xFFF]
        x, y, n = (op >> 8) & 0xF, (op >> 4) & 0xF, op & 0xF
        nn, nnn, t = op & 0xFF, op & 0xFFF, op >> 12
        npc = (pc + 2) & 0xFFF
        ch = []

        def setv(i, val):
            val &= 0xFF
            if V[i] != val:
                V[i] = val
                ch.append((K_V, i, val))

        if t == 0:
            if op == 0x00E0:
                for i, p in enumerate(self.disp):
                    if p:
                        self.disp[i] = 0
                        ch.append((K_DISP, i, 0))
            elif op == 0x00EE:
                self.sp = (self.sp - 1) & 0xF
                ch.append((K_SP, 0, self.sp))
                npc = self.stack[self.sp]
            # 0NNN (machine-code call) is ignored
        elif t == 1:
            npc = nnn
        elif t == 2:
            self.stack[self.sp] = npc
            ch.append((K_STACK, self.sp, npc))
            self.sp = (self.sp + 1) & 0xF
            ch.append((K_SP, 0, self.sp))
            npc = nnn
        elif t == 3:
            if V[x] == nn:
                npc = (npc + 2) & 0xFFF
        elif t == 4:
            if V[x] != nn:
                npc = (npc + 2) & 0xFFF
        elif t == 5:
            if V[x] == V[y]:
                npc = (npc + 2) & 0xFFF
        elif t == 6:
            setv(x, nn)
        elif t == 7:
            setv(x, V[x] + nn)
        elif t == 8:
            vx, vy = V[x], V[y]
            if n == 0:
                setv(x, vy)
            elif n == 1:
                setv(x, vx | vy)
            elif n == 2:
                setv(x, vx & vy)
            elif n == 3:
                setv(x, vx ^ vy)
            elif n == 4:
                setv(x, vx + vy); setv(0xF, 1 if vx + vy > 255 else 0)
            elif n == 5:
                setv(x, vx - vy); setv(0xF, 1 if vx >= vy else 0)
            elif n == 6:
                setv(x, vx >> 1); setv(0xF, vx & 1)
            elif n == 7:
                setv(x, vy - vx); setv(0xF, 1 if vy >= vx else 0)
            elif n == 0xE:
                setv(x, vx << 1); setv(0xF, (vx >> 7) & 1)
            else:
                self.bad_op = True
        elif t == 9:
            if V[x] != V[y]:
                npc = (npc + 2) & 0xFFF
        elif t == 0xA:
            self.I = nnn
            ch.append((K_I, 0, nnn))
        elif t == 0xB:
            npc = (nnn + V[0]) & 0xFFF
        elif t == 0xC:
            setv(x, rnd & nn)
        elif t == 0xD:
            x0, y0 = V[x] % W, V[y] % H
            hit = 0
            for r in range(n):
                if y0 + r >= H:
                    break
                byte = m[(self.I + r) & 0xFFF]
                for b in range(8):
                    if x0 + b >= W:
                        break
                    if byte & (0x80 >> b):
                        i = (y0 + r) * W + x0 + b
                        if self.disp[i]:
                            hit = 1
                        self.disp[i] ^= 1
                        ch.append((K_DISP, i, self.disp[i]))
            setv(0xF, hit)
        elif t == 0xE:
            pressed = (keys >> (V[x] & 0xF)) & 1
            if (nn == 0x9E and pressed) or (nn == 0xA1 and not pressed):
                npc = (npc + 2) & 0xFFF
            elif nn not in (0x9E, 0xA1):
                self.bad_op = True
        elif t == 0xF:
            if nn == 0x07:
                setv(x, self.dt)
            elif nn == 0x0A:
                if keys & 0xFFFF:
                    setv(x, (keys & -keys).bit_length() - 1)
                else:
                    npc = pc
            elif nn == 0x15:
                if self.dt != V[x]:
                    self.dt = V[x]; ch.append((K_DT, 0, self.dt))
            elif nn == 0x18:
                if self.st != V[x]:
                    self.st = V[x]; ch.append((K_ST, 0, self.st))
            elif nn == 0x1E:
                self.I = (self.I + V[x]) & 0xFFF; ch.append((K_I, 0, self.I))
            elif nn == 0x29:
                self.I = FONT_ADDR + (V[x] & 0xF) * 5; ch.append((K_I, 0, self.I))
            elif nn == 0x33:
                for k, d in enumerate((V[x] // 100, (V[x] // 10) % 10, V[x] % 10)):
                    a = (self.I + k) & 0xFFF
                    if m[a] != d:
                        m[a] = d; ch.append((K_MEM, a, d))
            elif nn == 0x55:
                for k in range(x + 1):
                    a = (self.I + k) & 0xFFF
                    if m[a] != V[k]:
                        m[a] = V[k]; ch.append((K_MEM, a, V[k]))
            elif nn == 0x65:
                for k in range(x + 1):
                    setv(k, m[(self.I + k) & 0xFFF])
            else:
                self.bad_op = True
        self.pc = npc
        ch.append((K_PC, 0, npc))
        if tick:
            if self.dt:
                self.dt -= 1; ch.append((K_DT, 0, self.dt))
            if self.st:
                self.st -= 1; ch.append((K_ST, 0, self.st))
        return ch

    def apply(self, changes):
        """Apply a change list (e.g. one predicted by a neural CPU) to this state."""
        for kind, i, v in changes:
            if kind == K_V: self.V[i] = v & 0xFF
            elif kind == K_I: self.I = v & 0xFFF
            elif kind == K_PC: self.pc = v & 0xFFF
            elif kind == K_SP: self.sp = v & 0xF
            elif kind == K_STACK: self.stack[i & 0xF] = v & 0xFFF
            elif kind == K_DT: self.dt = v & 0xFF
            elif kind == K_ST: self.st = v & 0xFF
            elif kind == K_MEM: self.mem[i & 0xFFF] = v & 0xFF
            elif kind == K_DISP: self.disp[i % (W * H)] = v & 1

    def screen_text(self, on="#", off="."):
        return "\n".join("".join(on if self.disp[r * W + c] else off for c in range(W))
                         for r in range(H))


# ---------------------------------------------------------------------- assembler

_REG = re.compile(r"^v([0-9a-f])$", re.I)


def _num(tok, labels, consts):
    t = tok.lower()
    if t in labels: return labels[t]
    if t in consts: return consts[t]
    if t.startswith("0x"): return int(t, 16)
    if t.startswith("0b"): return int(t, 2)
    if t.lstrip("-").isdigit(): return int(t) & 0xFFFF
    raise ValueError(f"unknown symbol {tok!r}")


def assemble(src):
    """Tiny two-pass CHIP-8 assembler. Returns (rom_bytes, labels{name: address}).
    Syntax: 'label:', 'name = value', 'op a, b, c', 'db 1, 2', comments with ';'."""
    lines, consts = [], {}
    for raw in src.splitlines():
        line = raw.split(";")[0].strip()
        while line:
            mlab = re.match(r"^([A-Za-z_]\w*):\s*(.*)$", line)
            if mlab:
                lines.append(("label", mlab.group(1).lower()))
                line = mlab.group(2).strip()
                continue
            mc = re.match(r"^([A-Za-z_]\w*)\s*=\s*(\S+)$", line)
            if mc:
                consts[mc.group(1).lower()] = int(mc.group(2), 0)
            else:
                parts = line.split(None, 1)
                args = [a.strip() for a in parts[1].split(",")] if len(parts) > 1 else []
                lines.append(("op", parts[0].lower(), args, raw.strip()))
            break

    def size(item):
        return len(item[2]) if item[1] == "db" else 2

    labels, addr = {}, PROG_START
    for it in lines:
        if it[0] == "label":
            labels[it[1]] = addr
        else:
            addr += size(it)

    out = bytearray()
    for it in lines:
        if it[0] == "label":
            continue
        _, op, a, raw = it
        try:
            if op == "db":
                out += bytes(_num(v, labels, consts) & 0xFF for v in a)
                continue
            out += _encode(op, a, labels, consts).to_bytes(2, "big")
        except Exception as e:
            raise ValueError(f"cannot assemble {raw!r}: {e}") from None
    return bytes(out), labels


def _encode(op, a, labels, consts):
    R = lambda s: int(_REG.match(s).group(1), 16) if _REG.match(s) else None
    N = lambda s: _num(s, labels, consts)
    lo = [s.lower() for s in a]
    if op == "cls": return 0x00E0
    if op == "ret": return 0x00EE
    if op == "jp":
        if lo[0] == "v0": return 0xB000 | (N(a[1]) & 0xFFF)
        return 0x1000 | (N(a[0]) & 0xFFF)
    if op == "call": return 0x2000 | (N(a[0]) & 0xFFF)
    if op in ("se", "sne"):
        x, ry = R(lo[0]), R(lo[1])
        if ry is not None: return (0x5000 if op == "se" else 0x9000) | x << 8 | ry << 4
        return (0x3000 if op == "se" else 0x4000) | x << 8 | (N(a[1]) & 0xFF)
    if op == "ld":
        d, s = lo
        if d == "i": return 0xA000 | (N(a[1]) & 0xFFF)
        if d == "dt": return 0xF015 | R(s) << 8
        if d == "st": return 0xF018 | R(s) << 8
        if d == "f": return 0xF029 | R(s) << 8
        if d == "b": return 0xF033 | R(s) << 8
        if d == "[i]": return 0xF055 | R(s) << 8
        x = R(d)
        if s == "dt": return 0xF007 | x << 8
        if s == "k": return 0xF00A | x << 8
        if s == "[i]": return 0xF065 | x << 8
        if R(s) is not None: return 0x8000 | x << 8 | R(s) << 4
        return 0x6000 | x << 8 | (N(a[1]) & 0xFF)
    if op == "add":
        if lo[0] == "i": return 0xF01E | R(lo[1]) << 8
        x, ry = R(lo[0]), R(lo[1])
        if ry is not None: return 0x8004 | x << 8 | ry << 4
        return 0x7000 | x << 8 | (N(a[1]) & 0xFF)
    alu = {"or": 1, "and": 2, "xor": 3, "sub": 5, "subn": 7}
    if op in alu: return 0x8000 | R(lo[0]) << 8 | R(lo[1]) << 4 | alu[op]
    if op == "shr": return 0x8006 | R(lo[0]) << 8
    if op == "shl": return 0x800E | R(lo[0]) << 8
    if op == "rnd": return 0xC000 | R(lo[0]) << 8 | (N(a[1]) & 0xFF)
    if op == "drw": return 0xD000 | R(lo[0]) << 8 | R(lo[1]) << 4 | (N(a[2]) & 0xF)
    if op == "skp": return 0xE09E | R(lo[0]) << 8
    if op == "sknp": return 0xE0A1 | R(lo[0]) << 8
    raise ValueError(f"unknown instruction {op!r}")


def disassemble(op):
    """Short human-readable name for an opcode (used for stats and error reports)."""
    t, x, y, n, nn, nnn = op >> 12, (op >> 8) & 0xF, (op >> 4) & 0xF, op & 0xF, op & 0xFF, op & 0xFFF
    if op == 0x00E0: return "CLS"
    if op == 0x00EE: return "RET"
    names = {1: f"JP {nnn:03X}", 2: f"CALL {nnn:03X}", 3: f"SE V{x:X},{nn}", 4: f"SNE V{x:X},{nn}",
             5: f"SE V{x:X},V{y:X}", 6: f"LD V{x:X},{nn}", 7: f"ADD V{x:X},{nn}",
             9: f"SNE V{x:X},V{y:X}", 0xA: f"LD I,{nnn:03X}", 0xB: f"JP V0,{nnn:03X}",
             0xC: f"RND V{x:X},{nn}", 0xD: f"DRW V{x:X},V{y:X},{n}"}
    if t in names: return names[t]
    if t == 8:
        return {0: "LD", 1: "OR", 2: "AND", 3: "XOR", 4: "ADD", 5: "SUB", 6: "SHR", 7: "SUBN",
                0xE: "SHL"}.get(n, "?") + f" V{x:X},V{y:X}"
    if t == 0xE: return {0x9E: "SKP", 0xA1: "SKNP"}.get(nn, "?") + f" V{x:X}"
    if t == 0xF:
        return {0x07: f"LD V{x:X},DT", 0x0A: f"LD V{x:X},K", 0x15: f"LD DT,V{x:X}", 0x18: f"LD ST,V{x:X}",
                0x1E: f"ADD I,V{x:X}", 0x29: f"LD F,V{x:X}", 0x33: f"LD B,V{x:X}",
                0x55: f"LD [I],V{x:X}", 0x65: f"LD V{x:X},[I]"}.get(nn, "?")
    return "?"


def op_family(op):
    """Instruction family without operands, e.g. 'DRW', 'ADD Vx,nn', 'SE Vx,nn'."""
    t, nn, n = op >> 12, op & 0xFF, op & 0xF
    fam = {0x0: "SYS", 0x1: "JP", 0x2: "CALL", 0x3: "SE Vx,nn", 0x4: "SNE Vx,nn", 0x5: "SE Vx,Vy",
           0x6: "LD Vx,nn", 0x7: "ADD Vx,nn", 0x9: "SNE Vx,Vy", 0xA: "LD I", 0xB: "JP V0",
           0xC: "RND", 0xD: "DRW"}
    if op == 0x00E0: return "CLS"
    if op == 0x00EE: return "RET"
    if t in fam: return fam[t]
    if t == 8:
        return {0: "LD Vx,Vy", 1: "OR", 2: "AND", 3: "XOR", 4: "ADD Vx,Vy", 5: "SUB", 6: "SHR",
                7: "SUBN", 0xE: "SHL"}.get(n, "8??")
    if t == 0xE: return {0x9E: "SKP", 0xA1: "SKNP"}.get(nn, "E??")
    return {0x07: "LD Vx,DT", 0x0A: "LD Vx,K", 0x15: "LD DT", 0x18: "LD ST", 0x1E: "ADD I",
            0x29: "LD F", 0x33: "BCD", 0x55: "STORE", 0x65: "LOAD"}.get(nn, "F??")
