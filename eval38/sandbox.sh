#!/bin/bash
set -eu
root=/tmp/jail38
mkdir -p "$root"/{usr/lib,usr/bin,lib64,lib/x86_64-linux-gnu}
cp -L /usr/bin/python3.12 "$root"/usr/bin/
cp -a /usr/lib/python3.12 "$root"/usr/lib/
cp -r /opt/sglang/lib/python3.12/site-packages/numpy{,.libs} "$root"/
cp -L /lib64/ld-linux-x86-64.so.2 "$root"/lib64/
find "$root" -type f \( -name '*.so*' -o -name python3.12 \) -exec ldd {} \; 2>/dev/null|awk '$3~/^\//{print $3}'|sort -u|xargs -I{} cp -L {} "$root"/lib/x86_64-linux-gnu/
cp /tmp/lcb38/lcb_runner/evaluation/testing_util.py "$root"/
cp judge.py "$root"/
