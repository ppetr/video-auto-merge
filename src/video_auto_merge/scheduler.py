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
"""Runs a graph of tasks under a static CPU-core and memory budget.

Every task declares how many cores (and optionally how much memory) it
needs; the scheduler never starts a task that would push the sum over the
budget. Nothing is measured at run time.

There are two lanes:
  * `POOL` tasks run in worker processes (spawned, so they never inherit a
    GPU context) and may run concurrently, within the budget.
  * `MAIN` tasks run one at a time in a thread of this process; this is
    where GPU work belongs.
Both lanes start tasks in the order given, so a task that does not fit yet
is never overtaken forever by later, smaller ones.

A failing task does not stop the others; tasks depending on it are skipped.
"""
import concurrent.futures
import dataclasses
import multiprocessing
from typing import Any, Callable, Dict, List, Optional, Tuple

POOL = 'pool'
MAIN = 'main'

DONE = 'done'
FAILED = 'failed'
SKIPPED = 'skipped'
STARTED = 'started'


@dataclasses.dataclass
class Task:
  """One unit of work. `func(*args)` must be picklable for the POOL lane."""
  name: str
  func: Callable[..., Any]
  args: Tuple[Any, ...] = ()
  lane: str = POOL
  cores: int = 1
  memory_mb: int = 0
  vram_mb: int = 0
  deps: Tuple[str, ...] = ()


@dataclasses.dataclass
class Outcome:
  status: str  # DONE, FAILED or SKIPPED
  value: Any = None
  error: Optional[BaseException] = None


def _Validate(tasks: List[Task]) -> None:
  names = [task.name for task in tasks]
  if len(set(names)) != len(names):
    raise ValueError('duplicate task names')
  position = {name: i for i, name in enumerate(names)}
  for i, task in enumerate(tasks):
    if task.lane not in (POOL, MAIN):
      raise ValueError(f'{task.name}: unknown lane {task.lane!r}')
    for dep in task.deps:
      if dep not in position:
        raise ValueError(f'{task.name}: unknown dependency {dep!r}')
      if position[dep] >= i:
        raise ValueError(f'{task.name}: dependency {dep!r} must come earlier')


def _TerminateWorkers(pool: concurrent.futures.ProcessPoolExecutor) -> None:
  terminate = getattr(pool, 'terminate_workers', None)
  if terminate is not None:
    terminate()
    return
  for process in list(getattr(pool, '_processes', {}).values()):
    process.terminate()


def Run(
    tasks: List[Task],
    cores: int,
    memory_mb: Optional[int] = None,
    vram_mb: Optional[int] = None,
    progress: Optional[Callable[[str, str],
                                None]] = None) -> Dict[str, Outcome]:
  """Runs `tasks` (dependencies listed before dependents) and returns the
  outcome of each by name.

  `cores`, `memory_mb` and `vram_mb` (None = unlimited) are the budgets; a
  task asking for more than the whole budget is clamped so that it runs alone. `progress`
  is called as `progress(task_name, status)` from the calling thread.
  """
  _Validate(tasks)
  if cores < 1:
    raise ValueError('cores must be at least 1')
  notify = progress or (lambda name, status: None)
  outcomes: Dict[str, Outcome] = {}
  waiting = list(tasks)
  running: Dict[concurrent.futures.Future, Task] = {}
  used_cores = 0
  used_memory = 0
  used_vram = 0

  def Clamp(need: int, budget: Optional[int]) -> int:
    return need if budget is None else min(need, budget)

  def Cost(task: Task) -> Tuple[int, int, int]:
    return (min(max(task.cores, 1),
                cores), Clamp(task.memory_mb,
                              memory_mb), Clamp(task.vram_mb, vram_mb))

  def Fits(task: Task) -> bool:
    need_cores, need_mem, need_vram = Cost(task)
    if used_cores + need_cores > cores:
      return False
    if memory_mb is not None and used_memory + need_mem > memory_mb:
      return False
    return vram_mb is None or used_vram + need_vram <= vram_mb

  def Start(task: Task, executor: concurrent.futures.Executor) -> None:
    nonlocal used_cores, used_memory, used_vram
    running[executor.submit(task.func, *task.args)] = task
    waiting.remove(task)
    cost = Cost(task)
    used_cores += cost[0]
    used_memory += cost[1]
    used_vram += cost[2]
    notify(task.name, STARTED)

  def SkipBlocked() -> None:
    for task in list(waiting):
      if any(
          outcomes[dep].status != DONE for dep in task.deps if dep in outcomes):
        waiting.remove(task)
        outcomes[task.name] = Outcome(SKIPPED)
        notify(task.name, SKIPPED)

  def Ready(lane: str) -> List[Task]:
    return [
        task for task in waiting
        if task.lane == lane and all(dep in outcomes for dep in task.deps)
    ]

  pool = concurrent.futures.ProcessPoolExecutor(
      max_workers=cores, mp_context=multiprocessing.get_context('spawn'))
  main_thread = concurrent.futures.ThreadPoolExecutor(max_workers=1)
  try:
    while waiting or running:
      SkipBlocked()
      main_busy = any(task.lane == MAIN for task in running.values())
      main_ready = [] if main_busy else Ready(MAIN)
      blocked_main = False
      if main_ready:
        if Fits(main_ready[0]):
          Start(main_ready[0], main_thread)
        else:
          blocked_main = True
      if not blocked_main:
        for task in Ready(POOL):
          if not Fits(task):
            break
          Start(task, pool)
      if not running:
        if waiting:
          raise RuntimeError('scheduler stalled; unsatisfiable tasks: ' +
                             ', '.join(task.name for task in waiting))
        break
      finished, _ = concurrent.futures.wait(
          running, return_when=concurrent.futures.FIRST_COMPLETED)
      for future in finished:
        task = running.pop(future)
        cost = Cost(task)
        used_cores -= cost[0]
        used_memory -= cost[1]
        used_vram -= cost[2]
        error = future.exception()
        if error is None:
          outcomes[task.name] = Outcome(DONE, value=future.result())
          notify(task.name, DONE)
        else:
          outcomes[task.name] = Outcome(FAILED, error=error)
          notify(task.name, FAILED)
  except BaseException:
    _TerminateWorkers(pool)
    raise
  finally:
    pool.shutdown(wait=False, cancel_futures=True)
    main_thread.shutdown(wait=False, cancel_futures=True)
  return outcomes
