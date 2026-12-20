"""Neural CPU for CHIP-8 Snake: state encoding, datasets, model, and a drop-in stepper.

Design ("neural core, real memory bus"):
  The network does the CPU's job: decode the instruction, do the arithmetic, set flags,
  branch, push/pop the stack, run the timers, read keys. Memory and the screen stay in
  real arrays. A fixed bus hands the network the bytes it may need each step and writes
  its answers back:
    - the 2 instruction bytes at PC
    - 16 memory bytes starting at I
    - 8 screen pixels at (V[x], V[y]) where x, y are the opcode's register fields
  So the network never sees the whole 4 KB memory, but every value it outputs (registers,
  PC, flags, memory writes, pixels) is computed by the network alone.
  Limitation: the screen window is one row of 8 pixels, enough for Snake's 1-pixel sprites.
"""
import numpy as np
import torch
import torch.nn as nn
from chip8 import Chip8, W, H

# ---- input slots (48 bytes)
IN_NAMES = ([f"V{i:X}" for i in range(16)] + ["I_hi", "I_lo", "PC_hi", "PC_lo", "SP", "STK_hi",
            "STK_lo", "DT", "ST", "OP_hi", "OP_lo"] + [f"M{i}" for i in range(16)]
            + ["DISP", "KEY_hi", "KEY_lo", "RND", "TICK"])
# ---- output slots (43 bytes): the new value of each piece of state
OUT_NAMES = ([f"V{i:X}" for i in range(16)] + ["I_hi", "I_lo", "PC_hi", "PC_lo", "SP", "STK_hi",
             "STK_lo", "DT", "ST"] + [f"M{i}" for i in range(16)] + ["DISP", "CLR"])
N_IN, N_OUT = len(IN_NAMES), len(OUT_NAMES)
# which input slot holds the "old" value of each output slot (-1: none)
OUT_FROM_IN = np.array([IN_NAMES.index(n) if n in IN_NAMES else -1 for n in OUT_NAMES])
# output slots that are 12-bit or smaller, for readable error reports
GROUPS = {"registers V0-VF": list(range(16)), "I": [16, 17], "PC": [18, 19], "stack": [20, 21, 22],
          "timers": [23, 24], "memory writes": list(range(25, 41)), "screen": [41, 42]}


def _disp_window(emu, x0, y0):
    b = 0
    row = y0 * W
    for k in range(8):
        if x0 + k < W and emu.disp[row + x0 + k]:
            b |= 0x80 >> k
    return b


def encode(emu, keys, rnd, tick):
    """State before an instruction -> (48 input bytes, bus info for write-back)."""
    V, m = emu.V, emu.mem
    op = (m[emu.pc] << 8) | m[(emu.pc + 1) & 0xFFF]
    x0, y0 = V[(op >> 8) & 0xF] % W, V[(op >> 4) & 0xF] % H
    stk = emu.stack[(emu.sp - 1) & 0xF] if emu.sp else 0
    x = bytearray(N_IN)
    x[0:16] = V
    x[16], x[17] = emu.I >> 8, emu.I & 0xFF
    x[18], x[19] = emu.pc >> 8, emu.pc & 0xFF
    x[20] = emu.sp
    x[21], x[22] = stk >> 8, stk & 0xFF
    x[23], x[24] = emu.dt, emu.st
    x[25], x[26] = op >> 8, op & 0xFF
    for k in range(16):
        x[27 + k] = m[(emu.I + k) & 0xFFF]
    x[43] = _disp_window(emu, x0, y0)
    x[44], x[45] = (keys >> 8) & 0xFF, keys & 0xFF
    x[46], x[47] = rnd & 0xFF, 1 if tick else 0
    return x, (emu.I, x0, y0, emu.sp, stk)


def read_after(emu, bus, cleared):
    """State after an instruction (at the same bus positions) -> 43 target bytes."""
    I0, x0, y0, sp0, stk0 = bus
    stk = emu.stack[(emu.sp - 1) & 0xF] if emu.sp > sp0 else stk0
    y = bytearray(N_OUT)
    y[0:16] = emu.V
    y[16], y[17] = emu.I >> 8, emu.I & 0xFF
    y[18], y[19] = emu.pc >> 8, emu.pc & 0xFF
    y[20] = emu.sp
    y[21], y[22] = stk >> 8, stk & 0xFF
    y[23], y[24] = emu.dt, emu.st
    for k in range(16):
        y[25 + k] = emu.mem[(I0 + k) & 0xFFF]
    y[41] = _disp_window(emu, x0, y0)
    y[42] = 1 if cleared else 0
    return y


def write_back(emu, y, bus):
    """Apply the network's 43 output bytes to the machine (the bus's job)."""
    I0, x0, y0, sp0, _ = bus
    if y[42] & 1:
        emu.disp[:] = bytes(W * H)
    emu.V[:] = bytes(y[0:16])
    emu.I = ((y[16] << 8) | y[17]) & 0xFFF
    emu.pc = ((y[18] << 8) | y[19]) & 0xFFF
    emu.sp = y[20] & 0xF
    if emu.sp > sp0:
        emu.stack[(emu.sp - 1) & 0xF] = ((y[21] << 8) | y[22]) & 0xFFF
    emu.dt, emu.st = y[23], y[24]
    for k in range(16):
        emu.mem[(I0 + k) & 0xFFF] = y[25 + k]
    row = y0 * W
    for k in range(8):
        if x0 + k < W:
            emu.disp[row + x0 + k] = (y[41] >> (7 - k)) & 1


def _real_step(emu, keys, rnd, tick):
    x, bus = encode(emu, keys, rnd, tick)
    cleared = ((x[25] << 8) | x[26]) == 0x00E0
    emu.step(keys, rnd, tick)
    return x, read_after(emu, bus, cleared)


def examples_from_run(rom, tr, start=0, count=None):
    """Replay a recorded run with the real CPU and return (X[n,48], Y[n,43]) uint8 arrays."""
    n = len(tr["pc"]) if count is None else min(count, len(tr["pc"]))
    emu = Chip8(rom)
    X = np.zeros((n, N_IN), np.uint8); Y = np.zeros((n, N_OUT), np.uint8)
    for s in range(n):
        x, y = _real_step(emu, int(tr["keys"][s]), int(tr["rnd"][s]), bool(tr["tick"][s]))
        X[s] = np.frombuffer(bytes(x), np.uint8); Y[s] = np.frombuffer(bytes(y), np.uint8)
    return X[start:], Y[start:]


def random_examples(rom, code_pcs, n, seed=0):
    """Steps from random machine states, using only the instructions in the program.
    These cover arithmetic and branch cases that rarely or never occur in normal play,
    so the network learns the rules instead of memorising Snake's habits. Instruction types
    are sampled evenly, so rare ones get as much practice as common ones."""
    from chip8 import op_family
    rng = np.random.default_rng(seed)
    pcs = np.array(sorted(code_pcs))
    base = Chip8(rom)
    # balance across instruction types, so rare ones (RND, DRW, LOAD...) get as much practice
    fams = {}
    for a in pcs:
        o = (base.mem[a] << 8) | base.mem[a + 1]
        fams.setdefault(op_family(o), []).append(int(a))
    fam_pcs = list(fams.values())
    emu = Chip8(rom)
    X = np.zeros((n, N_IN), np.uint8); Y = np.zeros((n, N_OUT), np.uint8)
    for i in range(n):
        emu.mem[:] = base.mem
        emu.disp[:] = bytes(W * H)
        emu.V[:] = rng.integers(0, 256, 16, dtype=np.uint8).tobytes()
        if rng.random() < 0.5:  # snake-like coordinates half the time
            emu.V[2], emu.V[3] = int(rng.integers(64)), int(rng.integers(32))
            emu.V[6], emu.V[7] = int(rng.integers(64)), int(rng.integers(32))
        group = fam_pcs[rng.integers(len(fam_pcs))]
        emu.pc = group[rng.integers(len(group))]
        emu.I = int(rng.choice([rng.integers(0, 4096), 0x400 + 2 * rng.integers(256),
                                rng.integers(0x2D0, 0x2E0)]))
        for k in range(16):  # random memory at I, without overwriting the program
            a = (emu.I + k) & 0xFFF
            if not (0x200 <= a < 0x200 + len(rom)):
                emu.mem[a] = int(rng.integers(256))
        emu.sp = int(rng.integers(0, 3))
        for k in range(emu.sp):
            emu.stack[k] = int(pcs[rng.integers(len(pcs))]) + 2
        emu.dt = int(rng.choice([0, 0, 1, 2, 3, rng.integers(256)]))
        emu.st = int(rng.choice([0, 0, rng.integers(256)]))
        op = emu.opcode()
        x0, y0 = emu.V[(op >> 8) & 0xF] % W, emu.V[(op >> 4) & 0xF] % H
        for k in range(8):
            if x0 + k < W and rng.random() < 0.3:
                emu.disp[y0 * W + x0 + k] = 1
        keys = 0 if rng.random() < 0.4 else 1 << int(rng.integers(16))
        x, y = _real_step(emu, keys, int(rng.integers(256)), bool(rng.random() < 0.1))
        X[i] = np.frombuffer(bytes(x), np.uint8); Y[i] = np.frombuffer(bytes(y), np.uint8)
    return X, Y


def gen_examples_worker(args):
    """Multiprocessing helper.
    ('run', rom, path, take, seed): replay a recorded run, keep a random sample of `take` steps.
    ('random', rom, code_pcs, n, seed): n steps from random machine states."""
    if args[0] == "run":
        import snake_lib as S
        _, rom, path, take, seed = args
        X, Y = examples_from_run(rom, S.load_run(path))
        if take and take < len(X):
            idx = np.sort(np.random.default_rng(seed).choice(len(X), take, replace=False))
            X, Y = X[idx], Y[idx]
        return X, Y
    _, rom, code_pcs, n, seed = args
    return random_examples(rom, code_pcs, n, seed)


# ---------------------------------------------------------------- model

class NeuralCPU(nn.Module):
    """A transformer that reads the 48 state bytes and writes the 43 new-state bytes.
    Each byte is a token; 43 learned 'output' tokens attend to the state and are each
    classified into 256 values, so every output is an exact byte (no rounding needed)."""

    def __init__(self, d=256, layers=6, heads=8):
        super().__init__()
        self.val = nn.Embedding(256, d)
        self.pos = nn.Parameter(torch.randn(N_IN, d) * 0.02)
        self.query = nn.Parameter(torch.randn(N_OUT, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256)

    def forward(self, x):
        h = self.val(x.long()) + self.pos
        q = self.query.unsqueeze(0).expand(x.shape[0], -1, -1)
        z = self.body(torch.cat([h, q], 1))[:, N_IN:]
        return self.head(self.norm(z))


def slot_weights(X, Y, changed_weight=5.0):
    """Weight output bytes that actually change more, so the loss isn't dominated by copying."""
    old = np.zeros_like(Y)
    m = OUT_FROM_IN >= 0
    old[:, m] = X[:, OUT_FROM_IN[m]]
    return np.where(Y != old, changed_weight, 1.0).astype(np.float32)


@torch.no_grad()
def predict(model, X, device, batch=8192):
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], device=device)
        out.append(model(xb).argmax(-1).to(torch.uint8).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_OUT), np.uint8)


class NeuralStepper:
    """Drop-in replacement for the real CPU in snake_lib.replay / live play:
    stepper(emu, keys, rnd, tick) advances emu by one instruction using the network."""

    def __init__(self, model, device):
        self.model, self.device = model.eval(), device

    @torch.no_grad()
    def __call__(self, emu, keys, rnd, tick):
        x, bus = encode(emu, keys, rnd, tick)
        xb = torch.frombuffer(bytearray(x), dtype=torch.uint8).to(self.device).unsqueeze(0)
        y = self.model(xb).argmax(-1)[0].to(torch.uint8).cpu().numpy()
        write_back(emu, y.tolist(), bus)
