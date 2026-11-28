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
"""Tests for episodes (file names only, no media involved)."""

import pytest

from video_auto_merge import episodes


@pytest.mark.parametrize('name, key', [
    ('Show.S01E02.1080p.mkv', (1, (2,))),
    ('show_s1e2_x264.mkv', (1, (2,))),
    ('Show - 1x02 - Title.mkv', (1, (2,))),
    ('Show 12x103.mkv', (12, (103,))),
    ('Show.S10E05.mkv', (10, (5,))),
    ('Show.S01E01E02.mkv', (1, (1, 2))),
    ('Show.S01E01-E02.mkv', (1, (1, 2))),
    ('Show.S01E01-02.mkv', (1, (1, 2))),
    ('Show.S01E01-E03.mkv', (1, (1, 2, 3))),
    ('Show.S01E01E03.mkv', (1, (1, 3))),
    ('Show.1x01-02.mkv', (1, (1, 2))),
    ('Show.S01E01.720p.mkv', (1, (1,))),
    ('Show.S01E01-720p.mkv', (1, (1,))),
    ('Show.mkv', None),
    ('Show.1080x720.mkv', None),
    ('Show.x264.mkv', None),
    ('Show.S01E1234.mkv', None),
])
def test_parse_episode(name, key):
  assert episodes.ParseEpisode(name) == key


@pytest.mark.parametrize('name', [
    'Show.S01E02E01.mkv',
    'Show.S01E02-E02.mkv',
    'Show.S01E01-E99.mkv',
])
def test_malformed_numbering_is_rejected(name):
  with pytest.raises(ValueError):
    episodes.ParseEpisode(name)


def test_format_key():
  assert episodes.FormatKey((1, (1, 2))) == 'S01E01E02'


def _touch(root, *names):
  for name in names:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')


def test_pairs_match_across_notations_and_subdirectories(tmp_path):
  left, right = tmp_path / 'a', tmp_path / 'b'
  _touch(left, 'Season 1/Show.S01E01.mkv', 'Show.S01E02.mkv')
  _touch(right, 'Show 1x01.mp4', 'Show 1x02.avi')
  pairing = episodes.PairDirectories(left, right)
  assert [key for key, _, _ in pairing.pairs] == [(1, (1,)), (1, (2,))]
  assert pairing.pairs[0][1] == left / 'Season 1/Show.S01E01.mkv'
  assert pairing.pairs[0][2] == right / 'Show 1x01.mp4'


def test_unpaired_and_unusable_files_are_reported(tmp_path):
  left, right = tmp_path / 'a', tmp_path / 'b'
  _touch(left, 'Show.S01E01.mkv', 'Show.S01E02.mkv', 'extra.mkv',
         'Show.S01E05E02.mkv', 'notes.txt')
  _touch(right, 'Show.S01E01.mkv', 'Show.S01E03.mkv')
  pairing = episodes.PairDirectories(left, right)
  assert [key for key, _, _ in pairing.pairs] == [(1, (1,))]
  assert [key for key, _ in pairing.only_left] == [(1, (2,))]
  assert [key for key, _ in pairing.only_right] == [(1, (3,))]
  assert pairing.left.no_number == [left / 'extra.mkv']
  assert pairing.left.malformed == [left / 'Show.S01E05E02.mkv']


def test_duplicate_number_is_ambiguous_and_not_paired(tmp_path):
  left, right = tmp_path / 'a', tmp_path / 'b'
  _touch(left, 'Show.S01E01.720p.mkv', 'Show.S01E01.1080p.mkv')
  _touch(right, 'Show.S01E01.mkv')
  pairing = episodes.PairDirectories(left, right)
  assert not pairing.pairs
  assert list(pairing.left.ambiguous) == [(1, (1,))]
  assert not pairing.only_right


def test_double_episode_pairs_only_with_identical_double(tmp_path):
  left, right = tmp_path / 'a', tmp_path / 'b'
  _touch(left, 'Show.S01E01E02.mkv', 'Show.S01E03-E04.mkv')
  _touch(right, 'Show.S01E01.mkv', 'Show.S01E02.mkv', 'Show.S01E03E04.mkv')
  pairing = episodes.PairDirectories(left, right)
  assert [key for key, _, _ in pairing.pairs] == [(1, (3, 4))]
  assert [key for key, _ in pairing.only_left] == [(1, (1, 2))]
  assert [key for key, _ in pairing.only_right] == [(1, (1,)), (1, (2,))]
  assert pairing.overlaps == [
      (left / 'Show.S01E01E02.mkv', right / 'Show.S01E01.mkv'),
      (left / 'Show.S01E01E02.mkv', right / 'Show.S01E02.mkv'),
  ]
