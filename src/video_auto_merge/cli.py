#!/usr/bin/env python3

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
"""Command-line interface: `video-auto-merge align|merge|batch`."""
import argparse
import logging
import os
import pathlib
import sys
from typing import List, Optional

from video_auto_merge import align
from video_auto_merge import audio
from video_auto_merge import batch
from video_auto_merge import episodes
from video_auto_merge import frame_dp_align
from video_auto_merge import merge
from video_auto_merge import plan
from video_auto_merge import report

_NO_HWACCEL = 'none'
# --color value -> force on / force off / decide by terminal and environment
_COLOR_MODES = {'auto': None, 'always': True, 'never': False}
_LOG = logging.getLogger(__name__)


def _DefaultCacheDir() -> pathlib.Path:
  base = os.environ.get('XDG_CACHE_HOME') or pathlib.Path.home() / '.cache'
  return pathlib.Path(base) / 'video-auto-merge' / 'signatures'


def _AddAlignmentArguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument('left', type=pathlib.Path, help='left video')
  parser.add_argument('right', type=pathlib.Path, help='right video')
  _AddAlignmentOptions(parser)


def _AddAlignmentOptions(parser: argparse.ArgumentParser) -> None:
  defaults = frame_dp_align.FrameDpParams()
  parser.add_argument(
      '--cache-dir',
      type=pathlib.Path,
      default=_DefaultCacheDir(),
      help='where per-frame signatures and alignments are cached '
      '(default: %(default)s)')
  parser.add_argument('--ffmpeg',
                      default='ffmpeg',
                      help='ffmpeg binary (default: %(default)s)')
  parser.add_argument(
      '--hwaccel',
      default='cuda',
      help=f'ffmpeg -hwaccel value for decoding, or "{_NO_HWACCEL}" '
      '(default: %(default)s)')
  parser.add_argument(
      '--c0',
      type=float,
      default=defaults.c0,
      help='flat cost of a jump over frames present in only one video '
      '(default: %(default)s)')
  parser.add_argument('--c1',
                      type=float,
                      default=defaults.c1,
                      help='per-frame cost of a jump (default: %(default)s)')


def _AddMergeOptions(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
      '--right-audio',
      type=int,
      action='append',
      metavar='INDEX',
      help='stream index of a right audio stream to attach (repeatable; '
      'default: all)')
  parser.add_argument(
      '--right-subtitles',
      type=int,
      action='append',
      metavar='INDEX',
      help='stream index of a right text subtitle stream to attach '
      '(repeatable; default: all text subtitles)')
  parser.add_argument('--no-subtitles',
                      action='store_true',
                      help='do not attach any subtitles')
  parser.add_argument(
      '--fallback',
      type=int,
      metavar='INDEX',
      help='stream index of the left audio stream filling the gaps '
      '(default: its first audio stream)')
  parser.add_argument(
      '--crossfade-ms',
      type=float,
      default=audio.DEFAULT_CROSSFADE_S * 1000,
      help='crossfade length at every cut (default: %(default)s)')
  parser.add_argument(
      '--right-stretch',
      type=float,
      default=1.0,
      help='lengthen the right audio and subtitles by this factor, e.g. '
      '1.0427 (25/23.976) when the right video is sped up from 23.976 to '
      '25 fps; the audio is resampled, so its pitch drops back too '
      '(default: %(default)s)')
  parser.add_argument(
      '--min-match',
      type=float,
      default=plan.DEFAULT_MIN_MATCH_S,
      help='matched blocks shorter than this many seconds are taken from '
      'the fall-back (default: %(default)s)')
  parser.add_argument('--ffprobe',
                      default='ffprobe',
                      help='ffprobe binary (default: %(default)s)')


def _BuildParser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog='video-auto-merge',
      description='Automatic merging of two releases of the same film.')
  commands = parser.add_subparsers(dest='command', required=True)

  align_parser = commands.add_parser(
      'align',
      help='find what is shared by two videos and what is only in one',
      description='Aligns two videos at frame resolution and prints a table '
      'of the blocks in path order, i.e. the order in which they would '
      'appear in a film assembled from both. By default only blocks '
      'present in just one video are listed.')
  _AddAlignmentArguments(align_parser)
  align_parser.add_argument('--all',
                            action='store_true',
                            help='list matched blocks too')
  align_parser.add_argument('-o',
                            '--output',
                            type=pathlib.Path,
                            help='write the table to a file, not stdout')

  merge_parser = commands.add_parser(
      'merge',
      help='attach the right video\'s audio and subtitles to the left video',
      description='Aligns the two videos, then writes the left video with '
      'all its streams unchanged plus the audio and text subtitles of the '
      'right video, cut to fit the left timeline: parts missing from the '
      'right video are filled from a fall-back audio stream of the left '
      'video, parts present only in the right video are dropped. Every '
      'audio cut is crossfaded.')
  _AddAlignmentArguments(merge_parser)
  merge_parser.add_argument('output', type=pathlib.Path, help='output file')
  _AddMergeOptions(merge_parser)

  batch_parser = commands.add_parser(
      'batch',
      help='merge all matching episodes of two directories',
      description='Finds the episodes (S01E02 or 1x02 in the file name) of '
      'two directories, pairs them by number and merges each pair as `merge` '
      'does, writing LEFT_DIR\'s file name with an .mkv suffix into '
      'OUTPUT_DIR. Computing signatures and muxing of several episodes run '
      'in parallel, the alignments one at a time on the GPU. Files that '
      'cannot be paired reliably are only reported.')
  batch_parser.add_argument('left_dir', type=pathlib.Path, help='left videos')
  batch_parser.add_argument('right_dir', type=pathlib.Path, help='right videos')
  batch_parser.add_argument('output_dir',
                            type=pathlib.Path,
                            help='where the merged videos are written')
  _AddAlignmentOptions(batch_parser)
  _AddMergeOptions(batch_parser)
  batch_parser.add_argument(
      '--cpus',
      type=int,
      default=os.cpu_count() or 1,
      help='CPU core budget of all running tasks (default: %(default)s)')
  batch_parser.add_argument(
      '--memory-mb',
      type=int,
      default=batch.DefaultMemoryMb(),
      help='memory budget of all running tasks in MB (default: 80%% of '
      'physical memory = %(default)s)')
  batch_parser.add_argument(
      '--vram-mb',
      type=int,
      default=batch.DefaultVramMb(),
      help='GPU memory budget of the alignment and of hardware-decoding '
      'signatures in MB (default: 90%% of the first GPU, none if unreadable: '
      '%(default)s)')
  batch_parser.add_argument(
      '--color',
      choices=tuple(_COLOR_MODES),
      default='auto',
      help='colour the plan and the summary (auto: on a terminal, unless '
      'NO_COLOR is set; default: %(default)s)')
  batch_parser.add_argument('--dry-run',
                            action='store_true',
                            help='only print what would be done')
  batch_parser.add_argument('--force',
                            action='store_true',
                            help='redo episodes whose output already exists')
  return parser


def _RunBatch(args: argparse.Namespace, pre_input_args: List[str]) -> int:
  pairing = episodes.PairDirectories(args.left_dir, args.right_dir)
  jobs = batch.PlanJobs(pairing, args.output_dir)
  todo, skipped = batch.SelectJobs(jobs, args.force)
  color = _COLOR_MODES[args.color]
  sys.stdout.write(batch.FormatPlan(pairing, jobs, skipped, color))
  if not jobs:
    return 1
  if args.dry_run or not todo:
    return 0
  options = batch.Options(
      cache_dir=args.cache_dir,
      ffmpeg=args.ffmpeg,
      ffprobe=args.ffprobe,
      pre_input_args=tuple(pre_input_args),
      c0=args.c0,
      c1=args.c1,
      right_audio=args.right_audio,
      right_subtitles=[] if args.no_subtitles else args.right_subtitles,
      fallback=args.fallback,
      crossfade_s=args.crossfade_ms / 1000,
      right_stretch=args.right_stretch,
      min_match_s=args.min_match)
  result = batch.Run(
      todo,
      options,
      args.cpus,
      args.memory_mb,
      args.vram_mb,
      progress=lambda name, status: _LOG.info('%s: %s', name, status),
      skipped=skipped)
  sys.stdout.write(batch.FormatSummary(result, color))
  return 1 if result.failed else 0


def main(argv: Optional[List[str]] = None) -> int:
  """Runs the command-line tool; returns the process exit code."""
  args = _BuildParser().parse_args(argv)
  logging.basicConfig(level=logging.WARNING,
                      format='%(asctime)s %(message)s',
                      stream=sys.stderr)
  logging.getLogger('video_auto_merge').setLevel(logging.INFO)
  pre_input_args = ([] if args.hwaccel == _NO_HWACCEL else
                    ['-hwaccel', args.hwaccel])
  if args.command == 'batch':
    return _RunBatch(args, pre_input_args)
  alignment = align.AlignVideos(args.left,
                                args.right,
                                args.cache_dir,
                                frame_dp_align.FrameDpParams(c0=args.c0,
                                                             c1=args.c1),
                                ffmpeg_path=args.ffmpeg,
                                pre_input_args=pre_input_args)
  if args.command == 'merge':
    merge.Merge(
        args.left,
        args.right,
        alignment,
        args.output,
        right_audio=args.right_audio,
        right_subtitles=([] if args.no_subtitles else args.right_subtitles),
        fallback_stream=args.fallback,
        crossfade_s=args.crossfade_ms / 1000,
        right_stretch=args.right_stretch,
        min_match_s=args.min_match,
        ffmpeg_path=args.ffmpeg,
        ffprobe_path=args.ffprobe)
    return 0
  table = report.FormatTable(report.OrderedBlocks(alignment.result),
                             alignment.left_times,
                             alignment.right_times,
                             only_differences=not args.all)
  if args.output:
    args.output.write_text(table)
  else:
    sys.stdout.write(table)
  return 0


if __name__ == '__main__':
  sys.exit(main())
