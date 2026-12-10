# hdm_esp32: hdm_core on an ESP32-S3

This firmware runs the full `hdm_core` pipeline on the chip, built `no_std` + `alloc`.
It drives in closed loop against the simulated LiDAR, which is also ray-cast on the chip.
The 128×64 OLED shows the lane the robot sees, and the serial port prints timing and memory.

A second firmware, `hil`, takes the LiDAR data and odometry over UART from a PC simulator
instead (see [Hardware in the loop](#hardware-in-the-loop-over-uart-2026-11-28)).

## Build and flash

```bash
source ~/export-esp.sh
cargo build --release --offline
espflash flash --port /dev/ttyACM0 -m qio -f 80mhz --monitor target/xtensa-esp32s3-none-elf/release/hdm_esp32
```

At boot the board runs a short benchmark and prints `BENCH ...` lines. The same runs on the PC
come from:

```bash
cd ../hdm_core && cargo run --release --example mcu_check
```

The two sets of lines can be compared directly.

## Wiring

SPI OLED, SSD1306-compatible:

| OLED pin | GPIO |
|---|---|
| SCK | 12 |
| MOSI | 11 |
| CS | 10 |
| DC | 9 |
| RES | 14 |

Buttons connect to GND and use the internal pull-ups:

| Button | GPIO | Action |
|---|---|---|
| UP | 4 | Zoom in |
| DOWN | 5 | Zoom out |
| LEFT | 6 | Previous scene |
| RIGHT | 7 | Next scene |
| OK | 15 | Next LiDAR density (0.4° / 1° / 2°), then restart |
| BACK | 16 | Pause |

The firmware does not touch the board's other parts (CC1101, PN532, IR, RFID, iButton).

## Screen

- **Left half:** a bird's-eye view with the robot at the bottom, facing up.
  - Dotted lines: the real walls and curbs of the simulated world.
  - Solid lines: the edges the robot detected.
  - Dashed line: the divider.
  - Dot fill: the kept half of the walkway.
- **Right half:**
  - Lane state.
  - Scene name.
  - Offset from the walkway centre.
  - Gap to the edge and to the divider.
  - TLC.
  - Mean `process_scan` time.
  - LiDAR step and speed.

## Results (2026-11-28)

Board: ESP32-S3 rev 0.2 at 240 MHz, no PSRAM, 16 MB flash in QIO 80 MHz mode.
PC: Ryzen 5 5600H, near idle. Each row is the mean of 40 scans of the `straight` scene;
the `parked_cart` scene gives the same numbers.

There were two rounds of measurements:

- **First port:** a direct port, with the B-tree denoise and `atan2` / `sqrt` computed up
  to 3 times per point.
- **After speed-ups:** a sorted-key denoise, and range and bearing computed once per point.
  Results are unchanged (see below).

| LiDAR step | Points in / kept | PC (after) | ESP32-S3 first port | ESP32-S3 after | Ingest ESP32-S3 | Fits 10 Hz (100 ms)? |
|---|---|---|---|---|---|---|
| 0.4° (paper's 16-beam model) | 10.2k / 6.3k | 0.49 ms | 142 ms | **76 ms** | 4.6 ms | Yes (81 ms in total) |
| 1.0° | 4.1k / 2.5k | 0.23 ms | 65 ms | **35 ms** | 1.8 ms | Yes |
| 2.0° | 2.0k / 1.3k | 0.13 ms | 38 ms | **20 ms** | 0.9 ms | Yes (≈4.8× margin) |

### Speed-ups (results unchanged)

- **Denoise:** the points are sorted by packed voxel key. For each of the 9 neighbour
  columns, a pointer only moves forward through the sorted list. This replaces 27 map
  lookups per point. The test `sorted_keys_match_hash_map` checks the result against the
  original hash-map version, and that version remains as a fallback.
- **Ground and height band:** `atan2` and `sqrt` are computed once per point and reused for
  the ground grid, the height band, free space and occlusion. The cached values are stored
  in the denoise scratch buffer, so no extra RAM is needed.
- **Low-obstacle memory:** `sin_cos` is computed once instead of once per remembered point.
  The oldest entries are trimmed before new ones are added, so the buffer never grows.
- **Checks:**
  - All 6 board runs and the PC runs give identical x, y, yaw, v, lane state and offset.
  - 12 full domain-randomized site runs (`site_dr`, `SEED=7`) were done before and after.
    Every run after the change equals the same run from one of two runs of the old
    binary, and both give 11 of 12 successful.
  - The old binary itself is **not repeatable** run to run: `std` `HashMap` iteration
    order is random per process, and 2 of 12 runs differed between two runs of the same
    binary.
  - **Fixed:** `hdm_core` now uses ordered maps (`BTreeMap`) in both builds. Two runs of
    the same 12 seeds give identical `runs.csv` and trajectories, and the PC and the
    microcontroller run the same algorithm. The paper's run sets were re-run with it; see
    `hdm_sim/runs/rerun_deterministic.sh`.

- **Denser scenes are borderline:** in `blocked_narrow` at 0.4° (11.0k points in, 7.65k
  kept, a person in front), `process_scan` takes 97 ms. With ingest that is about 102 ms,
  just over the 10 Hz budget. The 1° or 2° settings keep a wide margin.
- **Same answers as the PC:** after 40 scans, x, y, yaw, v, lane state and offset match the
  PC to every printed digit in all 6 runs. They are not always bit-identical: see the
  hardware-in-the-loop section. The maths functions come from the musl `libm`
  in `compiler_builtins`, the same code `std` falls back to.
- **Where the time goes (0.4°, ms):**

  | Stage | First port (ms) | After (ms) |
  |---|---|---|
  | denoise | 64 | 30 |
  | ground (incl. `atan2`/`sqrt` once per point) | 16 | 17 |
  | level (f64, software float) | 8 | 8 |
  | height band | 33 | 8 |
  | LiDAR odometry | 6 | 6 |
  | low-obstacle memory | 11 | 3 |
  | edges | 2 | 2 |
  | rest | 2 | 2 |

- **Faster flash barely helps:** QIO 80 MHz instead of DIO 40 MHz gains only 2–8%, so the
  code is limited by computation, not by reading code from flash.
- **Memory:** the heap is 372 KB (73 KB reclaimed + 300 KB). `Hdm::new` takes 322 KB,
  almost all of it the fixed buffers: points, obstacles, low-obstacle memory and the 64 KB
  scratch. The peak is 338 KB.
- **Simulator cost:** ray casting is the simulator's own work, not the robot's. It takes
  53–300 ms per scan here, so the demo runs slower than real time. Simulated time is kept
  separately, so this does not change the results.

## Hardware in the loop over UART (2026-11-28)

The second firmware, `src/bin/hil.rs`, runs the pipeline on data that arrives over the
board's UART (through the CH343 USB bridge, 3 Mbaud, 8N1). The PC program
`hdm_core/examples/hil_host.rs` simulates the world, the LiDAR and the robot:

- **LiDAR:** the PC sends LiDAR data the way a spinning multi-beam sensor does: one block
  per azimuth step, with one 16-bit range in mm per beam (0 = no return). A calibration
  table (sin/cos of each beam and azimuth) is sent once at start. This is our own format,
  not any real sensor's protocol.
- **Odometry:** the PC sends a pose every 20 ms. The board answers each one with a speed
  and yaw-rate command, and the PC drives the robot with the newest command it has.
- **Receiving on the board:** a UART interrupt copies incoming bytes into a 16 KB ring, so
  data keeps arriving while a scan is being processed.
- **Frames:** sync bytes, type, length and CRC-16. Text the board prints, such as a panic,
  is skipped by the PC and shown if an answer does not come.
- **One core or two**, chosen per run with `--cores`:
  - *One core:* core 0 does everything, so odometry waits while `process_scan` runs.
  - *Two cores:* core 1 runs the heavy perception stages (`Front::perceive`: denoise,
    level, ground, height band, low-obstacle memory, 95% of the time). Core 0 keeps
    answering odometry and runs the light rest (`Hdm::scan_finish`: LiDAR odometry, edges,
    reference, route, braking). Parts of the next scan that arrive meanwhile wait in a
    pending buffer until core 1 hands the perception buffers back.
- **How the core is split:** `Hdm::process_scan` itself is unchanged in what it computes.
  It is now `scan_begin` → `Front::perceive` → `scan_finish`, in that order, on one thread.
  LiDAR odometry moved to `scan_finish` but gets the same input (the height-band obstacles
  only). On the PC the tests pass, `mcu_check` is unchanged, and 12 hospital-route worlds
  (`site_dr`, seed 1) give an identical `runs.csv` and trajectories to the paper's
  `dr4_medium`.
- **Smaller point buffers:** they hold 5120 points (`Hdm::with_capacity`), enough for 1°
  scans (about 4.4k points). This frees about 100 KB for core 1's 16 KB stack and the
  pending buffer.

```bash
# board
source ~/export-esp.sh
cargo build --release --offline --bin hil
espflash flash --port /dev/ttyACM0 -m qio -f 80mhz target/xtensa-esp32s3-none-elf/release/hil
# PC
cd ../hdm_core
cargo run --release --example hil_host -- --mode lockstep --scene parked_cart --az 1.0 --cores 2
cargo run --release --example hil_host -- --mode realtime --scene parked_cart --az 1.0 --cores 2
```

There are two modes:

- **lockstep:** one step at a time. The PC also runs its own copy of the pipeline on the
  same bytes and compares every result and command.
- **realtime:** wall-clock pacing. Each scan is sent in parts spread over 100 ms, as a
  spinning sensor sends while it turns. Odometry is sent every 20 ms ahead of any waiting
  scan part.

Results are in `hil_runs/<mode>_<scene>_az<step>_<n>core/` (`summary.txt`, plus a CSV per scan
or per tick). Folders without `_<n>core` are from the first, single-core firmware.

### Real time at 1° (12.4 KB per scan, 41 ms on the wire)

| Scene, cores | Odometry → command, median / p99 / max | Ticks using an older command | Last scan part → result on the board, median / max | Core 1 perception | Ring peak | Lost |
|---|---|---|---|---|---|---|
| parked_cart, 1 | 4.4 / 42 / 43 ms | 37% | 39.8 / 43.0 ms | – | 5.4 KB | 0 |
| parked_cart, 2 | 1.0 / 6.9 / 11 ms | 0% | 42.1 / 45.5 ms | 35.5 ms | 1.5 KB | 0 |
| blocked_narrow, 1 | 8.8 / 47 / 50 ms | 40% | 42.9 / 46.5 ms | – | 6.3 KB | 0 |
| blocked_narrow, 2 | 2.3 / 11 / 12 ms | 0% | 45.4 / 49.4 ms | 37.4 ms | 1.4 KB | 0 |

"Ticks using an older command": the robot drove a 20 ms tick on a command older than the one
for the previous tick.

### What the runs show

- **Two cores fix the late commands.**
  - The worst odometry-to-command delay drops from 43–50 ms to 11–12 ms.
  - No tick drives on an older command any more.
  - The scan result comes 2–3 ms later, because core 0 now interleaves the finishing work
    with odometry.
  - The remaining 11–12 ms worst case is core 0 busy with `scan_finish`, catching up on
    pending scan parts, or redrawing the OLED.
- **Same answers as the PC copy, on one core and on two.** In lockstep, every scan had the
  same point count, lane state, mode and lateral offset as the PC copy. Speed and yaw-rate
  commands differed by at most 1.1e-7 in a few ticks. The cause is rounding in the maths
  library: the PC's `std` calls glibc, while the board uses the Rust `libm`, and the two
  can differ in the last bit. End poses equal a PC-only run to every printed digit.
- **Same behaviour in real time.**
  - parked_cart: the robot passes the cart with 0.98 m clearance (from its centre).
  - blocked_narrow: it stops for the person at x = 10.88–10.89 m.
- **The link keeps up.** No byte was lost or failed the CRC in any run.
- **Core 1's idle loop must run from internal RAM.** When it spun in code fetched from
  flash, core 0's `process_scan` was 12% slower (42.8 instead of 38.3 ms), measured with
  core 1 running and not started. The likely cause is the shared instruction cache.
  `wait_for_job` is now `#[ram]`.
- **0.4° does not fit:** about 10k points per scan, and 102 ms per scan on a 3 Mbaud link.
  The firmware refuses steps finer than 1° with a message.

Earlier single-core runs at 2° (`hil_runs/*_az2`): `process_scan` took 22 ms, a scan needed
21 ms on the wire, commands were up to 23 ms late, and 9% of ticks used an older command.

### Still not tested

- A real sensor's protocol, scan pattern and noise.
- A separate link for encoders and motors.

### Hospital route (`site_dr` worlds, 2026-11-29)

`site_dr` can use the board as the node: `NODE=hil` (with `HIL_MODE=lockstep|realtime`,
`HIL_CORES`, `HIL_PORT`), or `NODE=rays` for the PC reference fed the same range data. The PC
sends the run's parameters as JSON (`PARAMS` frames), and reads the board's final pose back
(`QUERY` / `STATE`). Scripts: `hil_runs/run_site.sh` (first runs) and `hil_runs/run_site_fix.sh`
(after the turn fix). Settings: seed 1, level 1, medium robot, 1°, two cores.

- **Same decisions as the PC:** in lockstep (`site_lockstep_fix/`), no scan's point count, lane
  state, mode or route step differed from the PC copy fed the same bytes.
- **Slow turn entry, fixed:** entering a turn took up to 938 ms on the chip, because `turn::plan`
  evaluated about a million point-to-path distances with `hypot` (~1 µs each in `libm`). In
  real time this overflowed the 16 KB ring (200–440 KB lost per run). `turn::min_dist` and
  `turn::within` compare squared distances first and call `hypot` only for borderline pairs.
  The results are bit-identical (unit test; all 60 `dr4_medium` worlds unchanged). Worst turn
  entry 115 ms; scans during a turn take as long as on straight legs (~25 ms). A second step
  (`turn::all_at_least`: a yes/no test per candidate radius that stops at the first point too
  close; the exact clearance only when no radius passes) brought the worst turn entry to 59 ms,
  within one scan period (`site_lockstep_fix2/`, again bit-identical on all 60 worlds).
- **1° is the limit, not the board:** on worlds 0–11 the PC solves 4 at 1° against 9 at 0.4°.
- **A borderline world:** world 1 succeeds on the PC but gets stuck on the board. Flipping the
  PC's yaw-rate command by ±1e-7 rad/s (`W_EPS`, `hil_runs/w_eps/`) makes it get stuck in 5 of
  8 runs, so the board result is within the PC's own sensitivity.
- **Real time, 12 worlds (`site_realtime_fix/`):** 11 runs lost no data, one lost 3 KB (before
  the fix: 200–440 KB in every run). The outcome matched the PC reference (`site_rays_az1/`) in
  11 of 12 worlds; the other is world 1 above. Success 3/12 (PC at 1°: 4/12). Odometry →
  command 0.94 ms median, p99 at most 5.7 ms, at most 0.1% of ticks used an older command.
  Single delays of 54–140 ms remained; these runs used the first version (turn entry up to
  115 ms, on core 0, which also answers odometry).
- **Real time with the 59 ms planner (`site_realtime_fix2/`):** no data lost in any of the 12
  runs; odometry → command 0.94 ms median, p99 at most 5.2 ms, worst single delay 47 ms.
  Success 3/12 again, but the outcome matched the PC reference in 9 of 12 worlds (worlds 1, 3,
  5 flipped). Lockstep results are identical for both planner versions, so the flips come from
  real-time timing (which scan a command is based on), as in the ±1e-7 test.
- **Repeated (`site_realtime_fix2_repeat/`, same firmware, same worlds):** 3/12 again, no data
  lost, outcome matched the PC in 11 of 12 (only world 1); worlds 3, 5 and 11 changed between
  the two runs. Worst single delay 84 ms in one run, at most 47 ms in the other 23 runs.

## What differs from the PC build (no `std`)

- **Maps:** no difference any more. Both builds use `BTreeMap` and `BTreeSet`.
- **Fixed buffer sizes:** the point buffers hold 8,192 points each (`MCU_MAX_POINTS`; the `hil`
  firmware uses 5,120 through `Hdm::with_capacity`);
  further points are dropped instead of growing the heap. Low-obstacle memory keeps at most
  1,500 points instead of 20,000.
- **Timing:** `proc_ms` and `stage_ms` use a clock the firmware installs through
  `hdm_core::clock::set_micros`.
- **Learned turn policies:** `MlpPolicy` and `RuleRecorder` need `std`. The `TurnPolicy`
  trait itself is still available.

## Possible next steps (untested)

- **Denoise (30 ms):** mostly the sort of 64-bit keys on a 32-bit CPU. A radix sort would
  need a second 64 KB buffer.
- **Ground (17 ms):** mostly software `atan2f` and `sqrtf`. The FPU's own square-root
  instruction sequence would be faster; it is IEEE-exact, but needs inline assembly.
- **Level (8 ms):** f64 sums in software float. Changing them to f32 would change results.
- Size the buffers for a real low-cost LiDAR of about 2k points per scan. That frees
  roughly 150 KB.
- Feed points from a real UART LiDAR instead of the PC (the link itself is tested above).

## Restoring the previous firmware

The previous firmware (PocketPal) can be restored in either of two ways:

- Flash it from its source in `~/Desktop/Emnlator/firmware`.
- Write the backup taken before the first flash (first 4 MB) back to the board:

  ```bash
  espflash write-bin --port /dev/ttyACM0 0 backup/pocketpal_first4MB.bin
  ```
