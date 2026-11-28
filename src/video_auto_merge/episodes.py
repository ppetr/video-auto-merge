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
"""Pairs episodes of a series found in two directories.

Files are matched by the season and episode numbers found in the file name
(`S01E02` or `1x02`, case-insensitive). A multi-episode file (`S01E01E02`,
`S01E01-E02`, `S01E01-02`) has several episode numbers and is paired only
with a file that has exactly the same ones, never with a single episode of
them. Files that cannot be paired reliably (no number, several files with
the same numbers in one directory, malformed numbering, overlapping but
different episode sets) are never guessed; they are reported separately.
"""
import dataclasses
import pathlib
import re
from typing import Dict, List, Optional, Tuple

# (season, (episode, ...)); the episode numbers are ascending.
EpisodeKey = Tuple[int, Tuple[int, ...]]

VIDEO_SUFFIXES = frozenset(
    ['.mkv', '.mp4', '.m4v', '.avi', '.mov', '.webm', '.ts', '.m2ts', '.mpg'])

# `(?<![A-Za-z0-9])` instead of `\b`, so that `Show_S01E02` also matches
# (`_` is a word character).
_PATTERNS = [
    re.compile(r'(?<![A-Za-z0-9])S(\d{1,2})E(\d{1,3})(?![0-9])', re.IGNORECASE),
    re.compile(r'(?<![A-Za-z0-9])(\d{1,2})x(\d{1,3})(?![A-Za-z0-9])',
               re.IGNORECASE),
]
# Further episodes after the first one: `E02` (another episode), `-E03` (a
# range from the previous episode) or `-03`. A bare `-NN` is limited to two
# digits not followed by a letter, so that `S01E01-720p` is not a range.
_NEXT = re.compile(
    r'(?:(?P<dash>-?)E(?P<e>\d{1,3})(?![0-9])|(?P<bare_dash>-)(?P<n>\d{1,2})'
    r'(?![A-Za-z0-9]))', re.IGNORECASE)


@dataclasses.dataclass
class Episodes:
  """Result of scanning one directory."""
  by_key: Dict[EpisodeKey,
               pathlib.Path] = dataclasses.field(default_factory=dict)
  # Several files with the same number: key -> all of them.
  ambiguous: Dict[EpisodeKey,
                  List[pathlib.Path]] = dataclasses.field(default_factory=dict)
  malformed: List[pathlib.Path] = dataclasses.field(default_factory=list)
  no_number: List[pathlib.Path] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Pairing:
  """Episodes of two directories matched by number."""
  pairs: List[Tuple[EpisodeKey, pathlib.Path, pathlib.Path]]
  only_left: List[Tuple[EpisodeKey, pathlib.Path]]
  only_right: List[Tuple[EpisodeKey, pathlib.Path]]
  # Same season, different but intersecting episode sets, e.g. `S01E01E02`
  # on the left and `S01E01` + `S01E02` on the right.
  overlaps: List[Tuple[pathlib.Path, pathlib.Path]]
  left: Episodes
  right: Episodes


def FormatKey(key: EpisodeKey) -> str:
  season, numbers = key
  return f'S{season:02d}' + ''.join(f'E{n:02d}' for n in numbers)


def ParseEpisode(name: str) -> Optional[EpisodeKey]:
  """Returns `(season, episodes)` from a file name.

  Returns None if the name has no episode number. Raises ValueError if the
  numbering is malformed (not ascending, absurdly long range).
  """
  for pattern in _PATTERNS:
    match = pattern.search(name)
    if match is None:
      continue
    numbers = [int(match.group(2))]
    pos = match.end()
    while True:
      nxt = _NEXT.match(name, pos)
      if nxt is None:
        break
      value = int(nxt.group('e') or nxt.group('n'))
      if value <= numbers[-1]:
        raise ValueError(f'malformed episode numbers: {name}')
      if nxt.group('dash') or nxt.group('bare_dash'):
        if value - numbers[-1] > 50:
          raise ValueError(f'malformed episode range: {name}')
        numbers.extend(range(numbers[-1] + 1, value + 1))
      else:
        numbers.append(value)
      pos = nxt.end()
    return int(match.group(1)), tuple(numbers)
  return None


def ScanDirectory(directory: pathlib.Path) -> Episodes:
  """Scans `directory` recursively for video files and parses their names."""
  result = Episodes()
  found: Dict[EpisodeKey, List[pathlib.Path]] = {}
  for path in sorted(directory.rglob('*')):
    if path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
      continue
    try:
      key = ParseEpisode(path.name)
    except ValueError:
      result.malformed.append(path)
      continue
    if key is None:
      result.no_number.append(path)
    else:
      found.setdefault(key, []).append(path)
  for key, paths in sorted(found.items()):
    if len(paths) == 1:
      result.by_key[key] = paths[0]
    else:
      result.ambiguous[key] = paths
  return result


def PairDirectories(left_dir: pathlib.Path, right_dir: pathlib.Path) -> Pairing:
  """Matches episodes of `left_dir` and `right_dir` by their number."""
  left = ScanDirectory(left_dir)
  right = ScanDirectory(right_dir)
  keys = sorted(left.by_key.keys() & right.by_key.keys())
  overlaps = [(lpath, rpath)
              for (lseason, lnums), lpath in sorted(left.by_key.items())
              for (rseason, rnums), rpath in sorted(right.by_key.items())
              if lseason == rseason and
              (lseason, lnums) != (rseason, rnums) and set(lnums) & set(rnums)]
  return Pairing(
      pairs=[(key, left.by_key[key], right.by_key[key]) for key in keys],
      only_left=[(key, path)
                 for key, path in sorted(left.by_key.items())
                 if key not in right.by_key and key not in right.ambiguous],
      only_right=[(key, path)
                  for key, path in sorted(right.by_key.items())
                  if key not in left.by_key and key not in left.ambiguous],
      overlaps=overlaps,
      left=left,
      right=right)
