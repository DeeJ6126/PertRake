#!/usr/bin/env bash
# Run on shy-server inside CellDee. Optional arguments: first and last shard.
set -eu
root=/home/shy/CellDee
dest="$root/RawData/Tahoe/full_expression"
mkdir -p "$dest"
cd "$dest"
exec 9>.download.lock
flock -n 9 || exit 0
revision=2dc57900b7981cfcf5e211527169a0b006546a95
base="https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/$revision/data"
first=${1:-0}
last=${2:-3387}
for ((i=first;i<=last;i++)); do
    printf -v file 'train-%05d-of-03388.parquet' "$i"
    test -s "$file" && continue
    echo "$(date -Is) downloading $file"
    failures=0
    until curl -q -fLsS --proxy socks5h://127.0.0.1:20170 --noproxy '' \
        --connect-timeout 25 --speed-limit 1024 --speed-time 180 --continue-at - \
        --output "$file.partial" "$base/$file?download=true&request=$(date +%s)"; do
        failures=$((failures+1))
        echo "$(date -Is) retry $failures $file"
        sleep 90
    done
    mv -- "$file.partial" "$file"
    echo "$(date -Is) saved $file"
done
echo "$(date -Is) complete $first..$last"
