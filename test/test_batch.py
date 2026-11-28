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
"""Tests for batch: the task graph and plan (no media), then real runs."""

import shutil
import subprocess

import pytest

pytest.importorskip('jax')

from video_auto_merge import batch  # noqa: E402  pylint: disable=wrong-import-position
from video_auto_merge import cli  # noqa: E402  pylint: disable=wrong-import-position
from video_auto_merge import episodes  # noqa: E402  pylint: disable=wrong-import-position
from video_auto_merge import scheduler  # noqa: E402  pylint: disable=wrong-import-position


def _touch(root, *names):
  for name in names:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')


def _dirs(tmp_path):
  left, right = tmp_path / 'a', tmp_path / 'b'
  _touch(left, 'Show.S01E01.mkv', 'Show.S01E02.mkv', 'Show.S01E03.mkv')
  _touch(right, 'Show 1x01.mp4', 'Show 1x02.mp4', 'Show 1x04.mp4')
  return left, right


def test_jobs_are_named_after_the_left_file(tmp_path):
  left, right = _dirs(tmp_path)
  jobs = batch.PlanJobs(episodes.PairDirectories(left, right), tmp_path / 'out')
  assert [j.output for j in jobs] == [
      tmp_path / 'out/Show.S01E01.mkv', tmp_path / 'out/Show.S01E02.mkv'
  ]


def test_existing_outputs_are_left_alone_unless_forced(tmp_path):
  left, right = _dirs(tmp_path)
  jobs = batch.PlanJobs(episodes.PairDirectories(left, right), tmp_path / 'out')
  jobs[0].output.parent.mkdir()
  jobs[0].output.write_bytes(b'')
  assert batch.SelectJobs(jobs, force=False) == (jobs[1:], jobs[:1])
  assert batch.SelectJobs(jobs, force=True) == (jobs, [])


def test_task_graph_per_episode(tmp_path):
  left, right = _dirs(tmp_path)
  jobs = batch.PlanJobs(episodes.PairDirectories(left, right), tmp_path / 'out')
  tasks = batch.BuildTasks(jobs, batch.Options(cache_dir=tmp_path / 'cache'))
  by_name = {t.name: t for t in tasks}
  assert len(tasks) == 8
  align = by_name['S01E01 align']
  assert align.lane == scheduler.MAIN
  assert align.deps == ('S01E01 signature left', 'S01E01 signature right')
  assert by_name['S01E01 mux'].deps == ('S01E01 align',)
  assert by_name['S01E01 mux'].lane == scheduler.POOL
  assert by_name['S01E02 signature left'].cores == batch.SIGNATURE_CORES


def test_hardware_decoding_signatures_claim_vram(tmp_path):
  left, right = _dirs(tmp_path)
  jobs = batch.PlanJobs(episodes.PairDirectories(left, right), tmp_path / 'out')
  hw = batch.Options(cache_dir=tmp_path / 'c',
                     pre_input_args=('-hwaccel', 'cuda'))
  by_name = {t.name: t for t in batch.BuildTasks(jobs, hw)}
  assert by_name['S01E01 signature left'].vram_mb == batch.SIGNATURE_VRAM_MB
  assert by_name['S01E01 align'].vram_mb == batch.ALIGN_VRAM_MB
  sw = batch.Options(cache_dir=tmp_path / 'c')
  by_name = {t.name: t for t in batch.BuildTasks(jobs, sw)}
  assert by_name['S01E01 signature left'].vram_mb == 0


def test_software_fallback_drops_only_hwaccel():
  assert batch.WithoutHwaccel(
      ('-hwaccel', 'cuda', '-threads', '2')) == ('-threads', '2')
  assert not batch.WithoutHwaccel(())


def test_episodes_with_existing_output_are_counted_as_skipped(tmp_path):
  left, right = _dirs(tmp_path)
  jobs = batch.PlanJobs(episodes.PairDirectories(left, right), tmp_path / 'out')
  result = batch.Run([],
                     batch.Options(cache_dir=tmp_path / 'c'),
                     cores=1,
                     memory_mb=1000,
                     skipped=jobs[:1])
  assert result.skipped == ['S01E01']
  assert 'skipped: 1' in batch.FormatSummary(result, color=False)


def test_plan_lists_what_is_not_paired(tmp_path):
  left, right = _dirs(tmp_path)
  pairing = episodes.PairDirectories(left, right)
  jobs = batch.PlanJobs(pairing, tmp_path / 'out')
  text = batch.FormatPlan(pairing, jobs, skipped=jobs[:1])
  assert 'S01E01' in text and '(output exists, skipped)' in text
  assert 'only in left: S01E03' in text
  assert 'only in right: S01E04' in text


def test_plan_and_summary_are_coloured_only_when_forced(tmp_path):
  left, right = _dirs(tmp_path)
  pairing = episodes.PairDirectories(left, right)
  jobs = batch.PlanJobs(pairing, tmp_path / 'out')
  assert '\x1b[' not in batch.FormatPlan(pairing, jobs, [], color=False)
  assert '\x1b[32mS01E01\x1b[0m' in batch.FormatPlan(pairing,
                                                     jobs, [],
                                                     color=True)
  result = batch.Result(failed=['S01E02'], errors={'S01E02': 'boom'})
  assert '\x1b[' not in batch.FormatSummary(result, color=False)
  assert '\x1b[31mFAILED S01E02: boom' in batch.FormatSummary(result, True)


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, capsys):
  left, right = _dirs(tmp_path)
  out = tmp_path / 'out'
  assert cli.main([
      'batch',
      str(left),
      str(right),
      str(out), '--dry-run', '--color', 'never'
  ]) == 0
  assert 'S01E02' in capsys.readouterr().out
  assert not out.exists()


def test_color_always_reaches_the_dry_run_output(tmp_path, capsys):
  left, right = _dirs(tmp_path)
  args = ['batch', str(left), str(right), str(tmp_path / 'out'), '--dry-run']
  assert cli.main(args + ['--color', 'never']) == 0
  assert '\x1b[' not in capsys.readouterr().out
  assert cli.main(args + ['--color', 'always']) == 0
  assert '\x1b[' in capsys.readouterr().out


def test_no_pairs_is_an_error(tmp_path, capsys):
  (tmp_path / 'a').mkdir()
  (tmp_path / 'b').mkdir()
  args = [
      'batch',
      str(tmp_path / 'a'),
      str(tmp_path / 'b'),
      str(tmp_path / 'o')
  ]
  assert cli.main(args) == 1
  assert 'no episode pairs found' in capsys.readouterr().out


pytestmark_media = pytest.mark.skipif(not shutil.which('ffmpeg'),
                                      reason='ffmpeg not on PATH')


def _with_audio(video, name, frequency):
  out = video.with_name(name)
  subprocess.run([
      'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i',
      str(video), '-f', 'lavfi', '-i', f'sine=frequency={frequency}',
      '-shortest', '-c:v', 'copy', '-c:a', 'libopus',
      str(out)
  ],
                 check=True)
  return out


def _streams(path):
  return subprocess.run([
      'ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of',
      'csv=p=0',
      str(path)
  ],
                        check=True,
                        capture_output=True,
                        text=True).stdout.split()


def _batch_args(tmp_path, *extra):
  return [
      'batch',
      str(tmp_path / 'a'),
      str(tmp_path / 'b'),
      str(tmp_path / 'out'), '--cache-dir',
      str(tmp_path / 'cache'), '--hwaccel', 'none', '--c0', '500', '--c1', '50',
      '--cpus', '4', '--memory-mb', '20000', '--color', 'never', *extra
  ]


@pytestmark_media
def test_batch_merges_every_pair_and_skips_finished_ones(
    tmp_path, inserted_segment_videos):
  left_video, right_video = inserted_segment_videos.paths
  left_video = _with_audio(left_video, 'l.mkv', 220)
  right_video = _with_audio(right_video, 'r.mkv', 880)
  for number in (1, 2):
    _copy(left_video, tmp_path / 'a' / f'Show.S01E0{number}.mkv')
    _copy(right_video, tmp_path / 'b' / f'Show 1x0{number}.mkv')

  assert cli.main(_batch_args(tmp_path)) == 0

  for number in (1, 2):
    output = tmp_path / 'out' / f'Show.S01E0{number}.mkv'
    assert _streams(output) == ['video', 'audio', 'audio']
  assert not list((tmp_path / 'out').glob('.*partial*'))

  stamp = (tmp_path / 'out' / 'Show.S01E01.mkv').stat().st_mtime_ns
  assert cli.main(_batch_args(tmp_path)) == 0
  assert (tmp_path / 'out' / 'Show.S01E01.mkv').stat().st_mtime_ns == stamp


@pytestmark_media
def test_a_failing_episode_does_not_stop_the_others(tmp_path, capsys,
                                                    inserted_segment_videos):
  left_video, right_video = inserted_segment_videos.paths
  right_video = _with_audio(right_video, 'r.mkv', 880)
  _copy(left_video, tmp_path / 'a' / 'Show.S01E01.mkv')
  _copy(left_video, tmp_path / 'a' / 'Show.S01E02.mkv')
  _copy(right_video, tmp_path / 'b' / 'Show.S01E01.mkv')
  broken = tmp_path / 'b' / 'Show.S01E02.mkv'
  broken.write_bytes(b'not a video')

  assert cli.main(_batch_args(tmp_path)) == 1

  assert (tmp_path / 'out' / 'Show.S01E01.mkv').exists()
  assert not (tmp_path / 'out' / 'Show.S01E02.mkv').exists()
  out = capsys.readouterr().out
  assert 'done: 1, failed: 1' in out
  assert 'FAILED S01E02' in out


def _copy(source, destination):
  destination.parent.mkdir(parents=True, exist_ok=True)
  shutil.copyfile(source, destination)
