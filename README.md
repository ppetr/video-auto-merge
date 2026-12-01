# 🎬 video-auto-merge

_*Disclaimer:* This is not an officially supported Google product._

<a id="what-this-is"></a>

## 🎞️ What this is

A tool that takes two releases of the same film (or series) and produces a
single merged result with ffmpeg - for example, attaching an old dub track
onto a newer or re-cut/extended video release, even when the two releases
differ by scattered insertions and removals rather than a single constant
offset. Where the second release has content with no matching audio,
subtitles may be added instead.

```mermaid
flowchart LR
  subgraph LEFT["Left video - kept as it is"]
    direction LR
    L1["scene A"] --> L2["scene B<br/>only in left"] --> L3["scene C"]
  end
  subgraph RIGHT["Right video - audio and subtitles are taken"]
    direction LR
    R1["scene A"] --> R2["scene X<br/>only in right"] --> R3["scene C"]
  end
  subgraph OUT["Merged result"]
    direction LR
    O1["A: right audio"] --> O2["B: fall-back audio<br/>of the left video"] --> O3["C: right audio"]
  end
  L1 -.-|match| R1
  L3 -.-|match| R3
  R1 --> O1
  L2 --> O2
  R3 --> O3
  R2 -.-> D["dropped"]
```

The video of the left release is kept; for every scene that both releases
share, the audio (and text subtitles) of the right release is cut in. Scenes
that exist only in the left release get a fall-back audio, scenes that exist
only in the right release are dropped.

### 🧭 How it works

```mermaid
flowchart LR
  A["left.mkv"] --> S1["Signatures<br/>ffmpeg"]
  B["right.mkv"] --> S2["Signatures<br/>ffmpeg"]
  S1 --> C[("cache dir")]
  S2 --> C
  C --> D["Frame alignment<br/>dynamic programming, GPU"]
  D --> E["Plan<br/>matched and unmatched segments"]
  E --> F["Mux<br/>cut and join with ffmpeg"]
  F --> G["merged.mkv"]
```

The intended pipeline, end to end:

1. Compute per-frame descriptors of both videos (ffmpeg's MPEG-7
   `signature` filter).
2. Align the two descriptor sequences at frame resolution (GPU-accelerated
   dynamic programming, no band or pre-estimated offset required).
3. Turn the alignment into a list of matched and unmatched segments.
4. Cut and join the audio/video segments with ffmpeg.
5. Optionally fill the gaps that have no audio with subtitles.
6. Write out the complete result.

Steps 1-4 and 6 are implemented for audio and text subtitles, step 5 is not
yet - see [Status](#status).

Split out of [avtools](https://github.com/ppetr/avtools) into its own
project: the GPU/JAX dependency and the dynamic-programming/divide-and-conquer
algorithm it relies on are both substantial and technologically
unrelated to the rest of that toolkit's ffmpeg-wrapper scripts, so this
grew into a project of its own rather than one more tool among many.

See [docs/frame_dp_align_notes.md](docs/frame_dp_align_notes.md) for the
design history (what was tried, what worked) and
[docs/frame_dp_align_future_work.md](docs/frame_dp_align_future_work.md)
for ideas deliberately deferred.

<a id="status"></a>

## 🚧 Status

Early stage (pre-alpha). Alignment and attaching the right video's audio
and text subtitles to the left video work, also for whole series; filling
gaps with subtitles and the other planned features do not exist yet.

| Component | State |
|---|---|
| Frame-level DP alignment ([`AlignFrames`](src/video_auto_merge/frame_dp_align.py)) | Implemented; validated against brute-force references on synthetic data |
| GPU/streaming path for whole-film-length inputs | Implemented; correctness tests only, no large-scale stress test |
| Descriptor extraction (ffmpeg `signature` filter, caching) | Implemented ([`signatures.py`](src/video_auto_merge/signatures.py)) |
| Alignment path to segment list (matched / unmatched spans, timestamps) | Implemented ([`report.py`](src/video_auto_merge/report.py) table, [`plan.py`](src/video_auto_merge/plan.py) segment plan) |
| Cutting and joining audio with ffmpeg | Implemented for audio and text subtitles ([`merge.py`](src/video_auto_merge/merge.py)): right streams onto the left video, crossfaded audio cuts, gaps from a fall-back track; see [design notes](docs/merge_design.md) |
| Merging whole series | Implemented ([`batch.py`](src/video_auto_merge/batch.py)): episodes paired by number ([`episodes.py`](src/video_auto_merge/episodes.py)), parallel work within CPU, memory and GPU budgets ([`scheduler.py`](src/video_auto_merge/scheduler.py)) |
| Subtitles for spans without matching audio | Not implemented (planned, optional); re-timing the right video's own text subtitles works |
| Constant-speed drift compensation (e.g. PAL/NTSC) | Not implemented (deferred, see [future work](docs/frame_dp_align_future_work.md)); `merge --right-stretch` is a manual workaround |
| Command-line interface | `align`, `merge` and `batch` (see [Usage](#usage)) |

The alignment algorithm was validated on a real pair of differently-cut
film releases, in a prototype and again with the `align` command.

<a id="installation"></a>

## 📦 Installation

Linux is the supported platform. The steps below assume a Debian-like
distribution; adjust the package names for others.

### 📋 1. System prerequisites

- **Python 3.12 or newer** (Debian 13 "trixie" ships 3.13), with `venv` and
  `pip`.
- **`ffmpeg` and `ffprobe`** in `$PATH`, with `libopus` (the merged audio is
  written as Opus). Check with `ffmpeg -hide_banner -encoders | grep opus`.
- *Optional, for speed:* an **NVIDIA GPU with a recent proprietary driver**
  (`nvidia-smi` must work). You do **not** need to install the CUDA toolkit
  yourself, the GPU variant of `jax` brings the CUDA libraries with it.
  Without a GPU everything still works, just far slower - aligning a whole
  film on a CPU is only practical for experiments. A GPU with about 6 GB of
  memory is enough for a feature film.

```
sudo apt install ffmpeg python3-venv python3-pip
```

### 🐍 2. Create a virtual environment

A virtual environment keeps the dependencies (notably `jax`) away from the
system Python:

```
git clone <this repository> video-auto-merge
cd video-auto-merge
python3 -m venv .venv
source .venv/bin/activate        # in every new shell
```

### 📥 3. Install the package

```
pip install -e .
```

This installs a CPU-only `jax`. With an NVIDIA GPU, replace it with the
CUDA-enabled variant (`cuda12` suits current drivers; use `jax[cuda13]` etc.
to match yours):

```
pip install -U 'jax[cuda12]'
```

The module docstring of
[`src/video_auto_merge/frame_dp_align.py`](src/video_auto_merge/frame_dp_align.py)
describes the cost model, `FrameDpParams` its tunable parameters.

### ✅ 4. Verify

```
video-auto-merge --help
python -c 'import jax; print(jax.devices())'
```

The second command should print a `CudaDevice` when the GPU variant is
installed, a `CpuDevice` otherwise.

### 🩹 Troubleshooting

- `jax` prints `CpuDevice` although you installed `jax[cuda12]`: check that
  `nvidia-smi` works and that the driver supports the CUDA version of the
  installed `jax[cuda*]` package.
- `Unknown encoder 'libopus'`: install an ffmpeg build with Opus support
  (the Debian package has it).
- `video-auto-merge: command not found`: the virtual environment is not
  active (`source .venv/bin/activate`).

<a id="usage"></a>

## 🚀 Usage

All commands share the option `--cache-dir` (default:
`~/.cache/video-auto-merge/signatures`), where per-frame signatures and
finished alignments are stored. Signatures are slow to compute (ffmpeg, with
`-hwaccel cuda` decoding by default; `--hwaccel none` turns it off), so later
runs reuse them. The alignment needs a GPU for whole-film inputs;
`--c0`/`--c1` set the cost of a jump over frames present in only one video.

### 🔍 `align` - see what differs

```
video-auto-merge align film-L.mkv film-R.mkv --cache-dir signatures/
```

Prints a table of the blocks present in only one of the two videos, in the
order in which they would appear in a film assembled from both (`out` is
the block's start in that film). `--all` lists matched blocks too, `-o`
writes the table to a file.

### ✂️ `merge` - merge one pair

```
video-auto-merge merge film-L.mkv film-R.mkv merged.mkv --cache-dir signatures/
```

Writes the left video with all its streams unchanged plus the audio and
text subtitles of the right video, cut to fit the left timeline (audio as
Opus; tracks keep their language and title). Parts of the left video
missing from the right one are filled from the left video's first audio
stream (`--fallback INDEX` picks another), parts only in the right video
are dropped, every audio cut is crossfaded (`--crossfade-ms`).
`--right-audio INDEX` (repeatable) selects which right audio streams to
attach, `--right-subtitles INDEX` and `--no-subtitles` do the same for
subtitles (image-based ones are skipped). `--right-stretch F` lengthens the
right audio (resampled) and subtitles by `F`, e.g. `1.0427` (25/23.976) for
a right video sped up from 23.976 to 25 fps. Design and open items:
[docs/merge_design.md](docs/merge_design.md).

### 📚 `batch` - merge a whole series

```
video-auto-merge batch series-L/ series-R/ merged/ --dry-run
video-auto-merge batch series-L/ series-R/ merged/ --cache-dir signatures/
```

Finds the episodes in both directories (`S01E02` or `1x02` in the file
name), pairs them by season and episode number and merges each pair as
`merge` does. The result keeps the file name of the left directory's file
with an `.mkv` suffix and is written into the output directory. Files that
cannot be paired reliably (no number, duplicates, overlapping multi-episode
files) are never guessed, only reported.

- **Start with `--dry-run`**: it prints the pairing and what would be done,
  without touching anything. `--color auto|always|never` controls the
  colouring of this plan and of the final summary.
- **Re-runs are cheap**: episodes whose output already exists are skipped
  (`--force` redoes them), and signatures and alignments come from the cache.
- **Parallelism**: signatures and muxing of several episodes run in
  parallel, the GPU alignments one at a time, so the CPU work of later
  episodes overlaps with the GPU work of earlier ones. The scheduler keeps
  the running tasks within `--cpus` (default: all cores), `--memory-mb`
  (default: 80 % of RAM) and `--vram-mb` (default: 90 % of the first GPU).
  Lower them when the machine is used for something else.
- All alignment and merge options of the `merge` command (`--right-audio`,
  `--fallback`, `--right-stretch`, `--c0`, ...) apply to every episode.

<a id="testing"></a>

## 🧪 Testing

```
pip install -e .[test]
pytest test/ -v
```

`jax` picks whichever backend its installed `jaxlib` provides - there
is no test-specific flag for this. Plain `pip install -e .[test]`
pulls in a CPU-only `jaxlib` by default, so the suite above runs
(correctly, just slower) on CPU.

To actually exercise the GPU path, install a CUDA-enabled `jaxlib`
instead (matching your CUDA version, e.g. `pip install -U
"jax[cuda12]"`), then explicitly run the `gpu`-marked suite in
[`test/test_frame_dp_align_gpu.py`](test/test_frame_dp_align_gpu.py) - the *same* tests as above, just
re-collected under a fixture that fails loudly if jax doesn't resolve
to a real GPU device, rather than silently running on CPU under a
false "GPU-tested" label:

```
pytest -m gpu -v
```

This is excluded from a plain `pytest`/`pytest test/` run on purpose
(see `addopts` in [`pyproject.toml`](pyproject.toml)) - a routine test run shouldn't
require a GPU to pass. `pytest test/test_frame_dp_align_gpu.py` alone
(without `-m gpu`) will report 0 selected for the same reason; the
marker has to be given explicitly.

Note that both suites use tiny inputs (a few dozen frames per side),
so they check *correctness* of the GPU code path, not the whole-film-
scale memory behavior documented in
[docs/frame_dp_align_notes.md](docs/frame_dp_align_notes.md) (the three GPU memory pitfalls found during development only manifest
around ~10^5 x 10^5-scale inputs). There is no large-scale stress test
in this repo yet - see
[docs/frame_dp_align_future_work.md](docs/frame_dp_align_future_work.md).

<a id="contributions"></a>

## 🤝 Contributions

Please see [Code of Conduct](docs/code-of-conduct.md) and
[Contributing](docs/contributing.md).
