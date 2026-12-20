# NeuralCPU

A neural network that runs Snake by acting as the CPU.

I trained a 4.9-million-parameter transformer to act as the CPU of CHIP-8, a simple virtual console from the 1970s, and had it run a Snake game I wrote. The network does all of the CPU's work: decoding, math, jumps, the stack, timers and drawing. A fixed memory bus just moves bytes between it and the machine's memory.

![The autopilot playing Snake](figures/autopilot.gif)

## Results

- **About 2.8 million instructions without a single wrong bit.** That's a little over an hour of play, including brand-new games with up to 60% random moves.
- **Error rate of at most about 1 in a million.** For comparison, a simulated CPU that randomly flips bits needed between 1 error in 10,000 and 1 in 33,333 instructions just to keep Snake running for a minute.
- **Trained in under two hours** on one NVIDIA L4 GPU in Google Colab.

![The neural CPU on the crash curve](figures/neural_on_crash_curve.png)

## How it works

![The neural network, memory bus and machine state](figures/network_and_bus.png)

Every instruction, the memory bus gathers 48 bytes from the machine: the registers, the current instruction, 16 bytes of memory, a row of 8 pixels, the keys, a random number and the timer tick. The network answers with 43 bytes: the new values of everything the instruction can change. The bus writes them back.

## What's in here

| Folder | What it holds |
|---|---|
| `notebooks/` | The three Colab notebooks that make up the whole project |
| `src/` | The CHIP-8 emulator, the neural CPU, the experiments and the demo page |
| `rom/` | The Snake game: assembly source (`snake.asm`) and the built ROM (`snake.ch8`, 223 bytes) |
| `figures/` | The figures from the paper |
| `results/` | The crash curve numbers |

The notebooks are self-contained: each one writes the files it needs from `src/` and `rom/` into Colab, so you don't need to clone the repo to run them.

## Running it

Open the notebooks in Google Colab, in order. They save everything to a `neural-snake` folder on your Google Drive.

1. **`part1_data.ipynb`** (CPU runtime, about 10 minutes): builds the emulator and the Snake ROM, records 100 games of 500,000 instructions with an autopilot, and measures the crash curve.
2. **`part2_train.ipynb`** (GPU runtime, under two hours on an L4): trains the neural CPU and replays held-out games with it.
3. **`part3_experiments_and_demo.ipynb`** (GPU runtime): the long-run and stress-test experiments, then a playable demo where you steer the snake with your keyboard while the network runs the game and a real CPU checks every bit.

`snake.ch8` also runs in any normal CHIP-8 emulator. Keys: 2 = up, 8 = down, 4 = left, 6 = right.
