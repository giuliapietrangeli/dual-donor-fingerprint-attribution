"""English checkout paths with read compatibility for historical artifact references.

No file contents, model labels, schema keys or hashes are rewritten by this class.
Only path components passed to a path join are normalized. Private source trees
must be accessed with pathlib.Path, not this compatibility path class.
"""
import json
import os
from pathlib import Path as NativePath
from functools import lru_cache
ROOT=NativePath(__file__).resolve().parent
@lru_cache(maxsize=1)
def component_map():
    return json.loads((ROOT/'configs/path_migration.json').read_text())['components']
def translate_relative(value):
    raw=os.fspath(value)
    if not isinstance(raw,str):return raw
    return '/'.join(component_map().get(part,part) for part in raw.split('/'))
class Path(type(NativePath())):
    def __truediv__(self,key):
        return super().__truediv__(translate_relative(key))
    def joinpath(self,*parts):
        return super().joinpath(*(translate_relative(p) for p in parts))
