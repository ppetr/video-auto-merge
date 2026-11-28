# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Merges whole series: every episode of one directory with its counterpart.

For each paired episode four tasks run (a signature of each video, the
alignment, the mux), handing over their results through the cache directory
(see `align.AlignmentCachePath`):

  signatures of both videos (CPU, in parallel)
    -> alignment (GPU, one at a time, in this process)
    -> mux (CPU, in parallel).

The scheduler keeps the sum of the declared core and memory costs of the
running tasks within the budget, so the CPU-bound work of later episodes
overlaps with the GPU work of earlier ones.
"""
import asyncio
import dataclasses
import os
import pathlib
import subprocess
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import termcolor

from video_auto_merge import align
from video_auto_merge import audio
from video_auto_merge import episodes
from video_auto_merge import frame_dp_align
from video_auto_merge import merge
from video_auto_merge import plan
from video_auto_merge import scheduler
from video_auto_merge import signatures

# Static estimates measured on two feature films (1h45m and 1h33m); episodes
# are shorter, so these are on the safe side.
SIGNATURE_CORES = 2
SIGNATURE_MEMORY_MB = 1000
ALIGN_CORES = 3
ALIGN_MEMORY_MB = 7000
MUX_CORES = 2
MUX_MEMORY_MB = 1000
# Each hardware-decoding ffmpeg opens its own CUDA context (~240 MB measured,
# 400 with surfaces); the alignment peaks at ~5000 MB (4400 MB steady) on a
# 6 GB GPU, so a decoder started next to it can still fail.
SIGNATURE_VRAM_MB = 400
ALIGN_VRAM_MB = 5000

OUTPUT_SUFFIX = '.mkv'


@dataclasses.dataclass
class Options:
  """Settings shared by all episodes (plain data, so it can be pickled)."""
  cache_dir: pathlib.Path
  ffmpeg: str = 'ffmpeg'
  ffprobe: str = 'ffprobe'
  pre_input_args: Tuple[str, ...] = ()
  c0: float = frame_dp_align.FrameDpParams().c0
  c1: float = frame_dp_align.FrameDpParams().c1
  right_audio: Optional[List[int]] = None
  right_subtitles: Optional[List[int]] = None
  fallback: Optional[int] = None
  crossfade_s: float = audio.DEFAULT_CROSSFADE_S
  right_stretch: float = 1.0
  min_match_s: float = plan.DEFAULT_MIN_MATCH_S

  def Params(self) -> frame_dp_align.FrameDpParams:
    return frame_dp_align.FrameDpParams(c0=self.c0, c1=self.c1)


@dataclasses.dataclass
class Job:
  """One episode to merge."""
  key: episodes.EpisodeKey
  left: pathlib.Path
  right: pathlib.Path
  output: pathlib.Path

  @property
  def label(self) -> str:
    return episodes.FormatKey(self.key)


def OutputPath(output_dir: pathlib.Path, left: pathlib.Path) -> pathlib.Path:
  return output_dir / (left.stem + OUTPUT_SUFFIX)


def PlanJobs(pairing: episodes.Pairing, output_dir: pathlib.Path) -> List[Job]:
  """One job per paired episode."""
  return [
      Job(key, left, right, OutputPath(output_dir, left))
      for key, left, right in pairing.pairs
  ]


def WithoutHwaccel(args: Tuple[str, ...]) -> Tuple[str, ...]:
  result = []
  skip = False
  for arg in args:
    if skip:
      skip = False
    elif arg == '-hwaccel':
      skip = True
    else:
      result.append(arg)
  return tuple(result)


def _EnsureSignature(video: pathlib.Path, options: Options) -> None:
  """Computes the signature; when hardware decoding fails (e.g. the GPU memory
  is taken by the alignment), decodes in software instead."""
  xml_path = signatures.SignatureCachePath(options.cache_dir, video)
  args = options.pre_input_args
  try:
    asyncio.run(
        signatures.EnsureSignature(options.ffmpeg, video, xml_path, list(args)))
  except subprocess.CalledProcessError:
    software = WithoutHwaccel(args)
    if software == args:
      raise
    asyncio.run(
        signatures.EnsureSignature(options.ffmpeg, video, xml_path,
                                   list(software)))


def _Align(left: pathlib.Path, right: pathlib.Path, options: Options) -> None:
  align.AlignVideos(left,
                    right,
                    options.cache_dir,
                    options.Params(),
                    ffmpeg_path=options.ffmpeg,
                    pre_input_args=list(options.pre_input_args))


def _Mux(left: pathlib.Path, right: pathlib.Path, output: pathlib.Path,
         options: Options) -> None:
  # Never aligns here: that would run the GPU work outside its lane.
  alignment = align.CachedAlignment(options.cache_dir, left, right,
                                    options.Params())
  if alignment is None:
    raise RuntimeError('the alignment is missing from the cache')
  partial = output.with_name(f'.{output.stem}.partial{output.suffix}')
  try:
    merge.Merge(left,
                right,
                alignment,
                partial,
                right_audio=options.right_audio,
                right_subtitles=options.right_subtitles,
                fallback_stream=options.fallback,
                crossfade_s=options.crossfade_s,
                right_stretch=options.right_stretch,
                min_match_s=options.min_match_s,
                ffmpeg_path=options.ffmpeg,
                ffprobe_path=options.ffprobe)
    os.replace(partial, output)
  finally:
    partial.unlink(missing_ok=True)


def _UsesHwaccel(options: Options) -> bool:
  return '-hwaccel' in options.pre_input_args


def BuildTasks(jobs: List[Job], options: Options) -> List[scheduler.Task]:
  """The task graph of `jobs`, ordered so that episodes finish one by one."""
  tasks = []
  signature_vram = SIGNATURE_VRAM_MB if _UsesHwaccel(options) else 0
  for job in jobs:
    name = job.label
    tasks += [
        scheduler.Task(f'{name} signature left',
                       _EnsureSignature, (job.left, options),
                       cores=SIGNATURE_CORES,
                       memory_mb=SIGNATURE_MEMORY_MB,
                       vram_mb=signature_vram),
        scheduler.Task(f'{name} signature right',
                       _EnsureSignature, (job.right, options),
                       cores=SIGNATURE_CORES,
                       memory_mb=SIGNATURE_MEMORY_MB,
                       vram_mb=signature_vram),
        scheduler.Task(f'{name} align',
                       _Align, (job.left, job.right, options),
                       lane=scheduler.MAIN,
                       cores=ALIGN_CORES,
                       memory_mb=ALIGN_MEMORY_MB,
                       vram_mb=ALIGN_VRAM_MB,
                       deps=(f'{name} signature left',
                             f'{name} signature right')),
        scheduler.Task(f'{name} mux',
                       _Mux, (job.left, job.right, job.output, options),
                       cores=MUX_CORES,
                       memory_mb=MUX_MEMORY_MB,
                       deps=(f'{name} align',)),
    ]
  return tasks


def DefaultMemoryMb() -> int:
  """80 % of the physical memory, as the default budget."""
  total = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
  return int(total / (1 << 20) * 0.8)


def DefaultVramMb() -> Optional[int]:
  """90 % of the first GPU's memory as the default budget; None when it cannot
  be read."""
  try:
    out = subprocess.run([
        'nvidia-smi', '--query-gpu=memory.total',
        '--format=csv,noheader,nounits'
    ],
                         capture_output=True,
                         text=True,
                         check=True).stdout
    return int(int(out.splitlines()[0]) * 0.9)
  except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
    return None


# style -> (termcolor colour, termcolor attributes)
_STYLES = {
    'dim': (None, ['dark']),
    'red': ('red', None),
    'green': ('green', None),
    'yellow': ('yellow', None),
}


def _Paint(text: str, style: str, color: Optional[bool]) -> str:
  """Colours `text`; `color` True/False forces colour on/off, None leaves it to
  termcolor (a terminal, NO_COLOR, FORCE_COLOR)."""
  name, attrs = _STYLES[style]
  return termcolor.colored(text,
                           name,
                           attrs=attrs,
                           force_color=True if color else None,
                           no_color=True if color is False else None)


def FormatPlan(pairing: episodes.Pairing,
               jobs: List[Job],
               skipped: List[Job],
               color: Optional[bool] = None) -> str:
  """Human-readable overview of what a run would do and what it leaves out."""

  def Paint(text: str, style: str) -> str:
    return _Paint(text, style, color)

  lines = []
  for job in jobs:
    if job in skipped:
      lines.append(
          Paint(
              f'{job.label}: {job.left} + {job.right} -> {job.output} '
              '(output exists, skipped)', 'dim'))
    else:
      label = Paint(job.label, 'green')
      lines.append(f'{label}: {job.left} + {job.right} -> {job.output}')
  if not jobs:
    lines.append(Paint('no episode pairs found', 'red'))
  for key, path in pairing.only_left:
    lines.append(
        Paint(f'only in left: {episodes.FormatKey(key)} {path}', 'yellow'))
  for key, path in pairing.only_right:
    lines.append(
        Paint(f'only in right: {episodes.FormatKey(key)} {path}', 'yellow'))
  for side, found in (('left', pairing.left), ('right', pairing.right)):
    for key, paths in found.ambiguous.items():
      names = ', '.join(str(p) for p in paths)
      lines.append(
          Paint(f'ambiguous in {side}: {episodes.FormatKey(key)}: {names}',
                'red'))
    for path in found.malformed:
      lines.append(Paint(f'malformed numbering in {side}: {path}', 'red'))
    for path in found.no_number:
      lines.append(Paint(f'no episode number in {side}: {path}', 'dim'))
  for left, right in pairing.overlaps:
    lines.append(
        Paint(f'overlapping episodes, not paired: {left} / {right}', 'yellow'))
  return '\n'.join(lines) + '\n'


def SelectJobs(jobs: List[Job], force: bool) -> Tuple[List[Job], List[Job]]:
  """Splits `jobs` into those to run and those whose output already exists
  (left alone unless `force`)."""
  if force:
    return list(jobs), []
  todo = [job for job in jobs if not job.output.exists()]
  return todo, [job for job in jobs if job.output.exists()]


@dataclasses.dataclass
class Result:
  """Episode labels by outcome (`skipped`: output already existed); `errors`
  maps a failed label to a message."""
  done: List[str] = dataclasses.field(default_factory=list)
  failed: List[str] = dataclasses.field(default_factory=list)
  skipped: List[str] = dataclasses.field(default_factory=list)
  errors: Dict[str, str] = dataclasses.field(default_factory=dict)


def Run(
    jobs: List[Job],
    options: Options,
    cores: int,
    memory_mb: int,
    vram_mb: Optional[int] = None,
    progress: Optional[Callable[[str, str], None]] = None,
    skipped: Sequence[Job] = ()
) -> Result:
  """Merges `jobs`; `skipped` are the episodes left out because their output
  exists, only counted in the result."""
  for job in jobs:
    job.output.parent.mkdir(parents=True, exist_ok=True)
  tasks = BuildTasks(jobs, options)
  outcomes = scheduler.Run(tasks, cores, memory_mb, vram_mb, progress=progress)
  result = Result(skipped=[job.label for job in skipped])
  for job in jobs:
    mine = [(t.name, outcomes[t.name])
            for t in tasks
            if t.name.startswith(f'{job.label} ')]
    failures = [(n, o) for n, o in mine if o.status == scheduler.FAILED]
    if failures:
      name, outcome = failures[0]
      result.failed.append(job.label)
      result.errors[job.label] = f'{name}: {outcome.error}'
    else:
      result.done.append(job.label)
  return result


def FormatSummary(result: Result, color: Optional[bool] = None) -> str:
  """One line of counts, then one line per failed episode."""
  lines = [
      ', '.join([
          _Paint(f'done: {len(result.done)}', 'green', color),
          _Paint(f'failed: {len(result.failed)}', 'red', color),
          _Paint(f'skipped: {len(result.skipped)}', 'yellow', color),
      ])
  ]
  for label, message in result.errors.items():
    lines.append(_Paint(f'FAILED {label}: {message}', 'red', color))
  return '\n'.join(lines) + '\n'
