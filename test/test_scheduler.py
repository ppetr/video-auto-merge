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
"""Tests for scheduler (sleeping tasks, no media involved)."""

import pathlib
import time

import pytest

from video_auto_merge import scheduler


def work(path, seconds):
  """Sleeps `seconds`, then records its start and end time in `path`."""
  start = time.time()
  time.sleep(seconds)
  pathlib.Path(path).write_text(f'{start} {time.time()}', encoding='utf-8')
  return seconds


def boom():
  raise RuntimeError('boom')


def _times(tmp_path, name):
  start, end = (tmp_path / name).read_text(encoding='utf-8').split()
  return float(start), float(end)


def _task(tmp_path, name, seconds=0.3, **kwargs):
  return scheduler.Task(name, work, (str(tmp_path / name), seconds), **kwargs)


def test_cores_budget_limits_concurrency(tmp_path):
  tasks = [_task(tmp_path, f't{i}', cores=2) for i in range(4)]
  outcomes = scheduler.Run(tasks, cores=4)
  assert all(o.status == scheduler.DONE for o in outcomes.values())
  spans = [_times(tmp_path, t.name) for t in tasks]
  for start, _ in spans:
    overlapping = sum(1 for s, e in spans if s <= start < e)
    assert overlapping * 2 <= 4


def test_memory_budget_limits_concurrency(tmp_path):
  tasks = [_task(tmp_path, f't{i}', memory_mb=600) for i in range(3)]
  scheduler.Run(tasks, cores=3, memory_mb=1000)
  spans = [_times(tmp_path, t.name) for t in tasks]
  for start, _ in spans:
    assert sum(1 for s, e in spans if s <= start < e) == 1


def test_vram_budget_limits_concurrency(tmp_path):
  tasks = [_task(tmp_path, f't{i}', vram_mb=400) for i in range(4)]
  scheduler.Run(tasks, cores=4, vram_mb=900)
  spans = [_times(tmp_path, t.name) for t in tasks]
  for start, _ in spans:
    assert sum(1 for s, e in spans if s <= start < e) <= 2


def test_task_larger_than_budget_runs_alone(tmp_path):
  tasks = [
      _task(tmp_path, 'big', cores=8),
      _task(tmp_path, 'small'),
  ]
  outcomes = scheduler.Run(tasks, cores=2)
  assert outcomes['big'].status == scheduler.DONE
  big, small = _times(tmp_path, 'big'), _times(tmp_path, 'small')
  assert big[1] <= small[0] or small[1] <= big[0]


def test_dependencies_run_first(tmp_path):
  tasks = [
      _task(tmp_path, 'a', 0.2),
      _task(tmp_path, 'b', 0.0, lane=scheduler.MAIN, deps=('a',)),
  ]
  scheduler.Run(tasks, cores=4)
  assert _times(tmp_path, 'a')[1] <= _times(tmp_path, 'b')[0]


def test_main_lane_runs_one_task_at_a_time_while_pool_continues(tmp_path):
  tasks = [
      _task(tmp_path, 'm1', 0.4, lane=scheduler.MAIN),
      _task(tmp_path, 'm2', 0.4, lane=scheduler.MAIN),
      _task(tmp_path, 'p', 0.2),
  ]
  scheduler.Run(tasks, cores=4)
  m1, m2, p = (_times(tmp_path, n) for n in ('m1', 'm2', 'p'))
  assert m1[1] <= m2[0]
  assert p[0] < m1[1]


def test_waiting_main_task_is_not_starved_by_pool_tasks(tmp_path):
  tasks = [
      _task(tmp_path, 'a', 0.2),
      _task(tmp_path, 'b1', 0.8),
      _task(tmp_path, 'm', 0.1, lane=scheduler.MAIN, cores=2, deps=('a',)),
      _task(tmp_path, 'b2', 0.1),
  ]
  scheduler.Run(tasks, cores=2)
  assert _times(tmp_path, 'm')[0] < _times(tmp_path, 'b2')[0]


def test_failure_skips_dependents_but_not_others(tmp_path):
  tasks = [
      scheduler.Task('bad', boom),
      _task(tmp_path, 'child', deps=('bad',)),
      _task(tmp_path, 'grandchild', deps=('child',), lane=scheduler.MAIN),
      _task(tmp_path, 'other'),
  ]
  events = []
  outcomes = scheduler.Run(tasks,
                           cores=2,
                           progress=lambda n, s: events.append((n, s)))
  assert outcomes['bad'].status == scheduler.FAILED
  assert isinstance(outcomes['bad'].error, RuntimeError)
  assert outcomes['child'].status == scheduler.SKIPPED
  assert outcomes['grandchild'].status == scheduler.SKIPPED
  assert outcomes['other'].status == scheduler.DONE
  assert ('child', scheduler.SKIPPED) in events


def test_main_task_failure_is_reported():
  outcomes = scheduler.Run([scheduler.Task('m', boom, lane=scheduler.MAIN)],
                           cores=1)
  assert outcomes['m'].status == scheduler.FAILED


@pytest.mark.parametrize('tasks', [
    [scheduler.Task('a', boom),
     scheduler.Task('a', boom)],
    [scheduler.Task('a', boom, deps=('missing',))],
    [scheduler.Task('a', boom, deps=('b',)),
     scheduler.Task('b', boom)],
    [scheduler.Task('a', boom, lane='gpu')],
])
def test_invalid_graphs_are_rejected(tasks):
  with pytest.raises(ValueError):
    scheduler.Run(tasks, cores=1)
