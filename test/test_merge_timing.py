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
import logging

import numpy as np
import pytest

pytest.importorskip('jax')

# pylint: disable=wrong-import-position
from video_auto_merge import align
from video_auto_merge import merge
from video_auto_merge import report


def _Blocks():
  return [
      report.Block('both', 0, 100, 0, 100),
      report.Block('left', 100, 110, 100, 100),
      report.Block('both', 110, 210, 100, 200),
  ]


def _Times():
  return np.arange(300) / 23.976, np.arange(300) / 25.0


def test_detect_stretch_is_the_frame_rate_ratio():
  left, right = _Times()
  assert merge.DetectStretch(_Blocks(), left, right) == pytest.approx(25 /
                                                                      23.976)


def test_detect_stretch_without_matches_is_one():
  left, right = _Times()
  assert merge.DetectStretch([report.Block('left', 0, 5, 0, 0)], left,
                             right) == 1.0


def _Log(caplog, stretch):
  left, right = _Times()
  alignment = align.VideoAlignment(left, right, None)
  with caplog.at_level(logging.INFO, logger='video_auto_merge'):
    merge._LogTiming(_Blocks(), alignment, stretch)  # pylint: disable=protected-access
  return [(r.levelno, r.getMessage()) for r in caplog.records]


def test_log_warns_when_stretch_is_missing(caplog):
  records = _Log(caplog, 1.0)
  assert [level for level, _ in records] == [logging.WARNING]
  assert '1.04271' in records[0][1]


def test_log_is_info_when_stretch_matches(caplog):
  records = _Log(caplog, 25 / 23.976)
  assert [level for level, _ in records] == [logging.INFO]
