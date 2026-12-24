# Reproduce one benchmark cell

This guide runs one cell of the benchmark: task `reach`, vessel BlueBoat, calm
water, the classical PID planner, 64 episodes. It needs no checkpoint.

**Status (2026-12-24).** The commands and flags were read from the code in this
repository. Nobody has followed this guide from a clean machine, and nobody has
run this exact cell from this repository. Steps marked **[UNTESTED]** have not
been tried in this form.

## 1. What you should get

| Quantity | Reference | How close |
|---|---|---|
| Successful episodes | **64 of 64** | Expect 64. 63 can happen (see below). 62 or fewer: treat as a failed reproduction. This limit is a judgement, not a measured bound |
| Time to reach the goal, median (informative only) | about 8.0 s (range 6.5 to 9.6 s) | No tolerance has been measured |

Where the reference comes from:

- It was recorded on Linux with an RTX 4090, driver 595.71.05, and the software
  versions in section 2.
- It was produced by a **later version of the code** than the one in this
  repository. The planner gains, planner memory, hydrodynamics and scenario
  generator files are identical. The environment files differ, and those
  differences were not fully reviewed. The later version also marks an episode
  as "late" when it exceeds a time limit; this repository does not. All 64
  reference episodes were on time.

Results are not bit-identical between machines. In internal repeats across
Linux and Windows, 1 of 256 episodes changed its outcome, and that one was on a
different task. Compare the success count, not single trajectories.

## 2. Machine and software

One NVIDIA RTX GPU. Only the RTX 4090 is confirmed for the reference run; the
minimum GPU memory was not measured.

The evaluator refuses to start unless these versions match exactly
(`scripts/reference_environment.json`, checked by
`scripts/reference_environment.py`):

| Package | Version |
|---|---|
| Python | 3.11.15 |
| torch | 2.7.0+cu128 |
| numpy | 1.26.0 |
| isaacsim | 5.1.0.0 |
| isaaclab | 2.3.2 |
| hydra-core | 1.3.4 |
| omegaconf | 2.3.1 |
| skrl | 1.4.3 |

## 3. Install

1. **[UNTESTED]** Create a Python 3.11.15 environment. Install Isaac Sim 5.1.0
   and Isaac Lab 2.3.2 from source, following the official Isaac Lab
   installation page for that version (`./isaaclab.sh -i`, or `isaaclab.bat -i`
   on Windows).
2. **[UNTESTED]** Correct any package that differs from the table:

   ```
   python -m pip install "numpy==1.26.0" "hydra-core==1.3.4" "omegaconf==2.3.1" "skrl==1.4.3"
   python -m pip list
   ```

3. **[UNTESTED]** Get this repository and check it. Run everything below from
   the repository root, with the same Python environment active.

   ```
   git clone --branch journal/v2.6.6 https://github.com/<USER>/usvbench.git
   cd usvbench
   python -B releases/verify_release_tree.py --release releases/v2.6.9 --rev HEAD
   ```

   The last line must print `VERIFY-OK`. The tasks load from this folder; do
   not copy them into Isaac Lab. The vessel models are in `assets_v2/`.

## 4. The one extra file

The cell needs one scenario file that is not in git, even in calm water:

| | |
|---|---|
| Name | `reach__blueboat_v2__seed41041.json.gz` |
| Size | 1,227,222 bytes |
| SHA-256 | `85d03fbf7550d2c7b755e9047127e7b1b4a860966a1dbf7258f6a67032ab5fb3` |
| Pinned in | `tasks/hazard_nav/d7_pools/MANIFEST.json` |

It belongs to the pool bundle `g53pool-07650cdebac4`. **[UNTESTED] A public
download address still has to be added here before this guide is published.**
Put the file in an empty folder, called `POOL_DIR` below. The program compares
the hash with the pin and stops if it differs.

## 5. Run

Linux, bash **[UNTESTED]**:

```
unset USVBENCH_ASSETS_V2
export USVBENCH_D7_POOL_DIR=/absolute/path/to/POOL_DIR
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONDONTWRITEBYTECODE=1
mkdir -p out
```

`OMNI_KIT_ACCEPT_EULA=YES` accepts NVIDIA's licence for Isaac Sim. Read the
licence first. Other variables starting with `USVBENCH_`, `OBS_`, `WAVE_` or
`SPAWN_` must not be set; the program refuses them.

First check the plan. This does not start the simulator:

```
python -B scripts/run_cell.py --task journal:reach --vessel blueboat \
  --controller classical --run-purpose final_test --seed-namespace final_test \
  --eval-seed-block final-01 --level 0 --episodes 64 --num-envs 64 \
  --out out/reach_blueboat_pid_calm.json --dry-run
```

Then run the same command without `--dry-run`:

```
python -B scripts/run_cell.py --task journal:reach --vessel blueboat \
  --controller classical --run-purpose final_test --seed-namespace final_test \
  --eval-seed-block final-01 --level 0 --episodes 64 --num-envs 64 \
  --out out/reach_blueboat_pid_calm.json
```

Calm water means that no `--suite` option is given. `--episodes` must be given:
its default is 128, not 64. An existing output file is never overwritten, so
use a new name for a second run.

**Time.** The 64 episodes took about 52 s in the reference run. That excludes
the start of Isaac Sim. The first start also compiles shaders and can take much
longer; it was not measured.

## 6. Read the result

The program prints a line of this form:

```
  episodes=64 SR=1.0000 (64/64)
```

**The number in brackets is the one to compare.** The full record is in
`out/reach_blueboat_pid_calm.json`. To count from the file:

```
python -c "import json; r=json.load(open('out/reach_blueboat_pid_calm.json'))['records']; print(sum(bool(x['success']) for x in r), 'of', len(r))"
```

To check that the file is complete and well formed **[UNTESTED]**:

```
python -B scripts/validate_cert_v3.py out/reach_blueboat_pid_calm.json --num-envs 64 --episodes-per-env 1
```

## 7. About the seed

Seed 41041 (`final-01`) is the benchmark's final-test seed. Use it to check a
finished controller, never to tune one. Seed 11001 is also reserved for formal
examination. For development, use the development seed 42.
