"""Copy regular files, including independent shards, before changing weights."""

import sys

from paths import SOURCE, STAGE, DEST

if len(sys.argv) > 1:
    from paths import quant_paths

    SOURCE, STAGE, DEST = quant_paths(sys.argv[1])
import os, shutil

assert not DEST.exists()
STAGE.mkdir(exist_ok=True)
for f in sorted(SOURCE.iterdir()):
    if not f.is_file() or f.name in ("crc32.txt", ".gitattributes", "README.md"):
        continue
    dst = STAGE / f.name
    if dst.exists():
        assert not os.path.samefile(f, dst) and f.stat().st_size == dst.stat().st_size
        continue
    tmp = dst.with_suffix(".partial")
    shutil.copyfile(f, tmp)
    tmp.replace(dst)
    print(f.name, flush=True)
(STAGE / ".copied").touch()
