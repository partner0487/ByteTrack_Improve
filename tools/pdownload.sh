#!/usr/bin/env bash
# 平行分段下載（Zenodo 單線很慢但支援 Range）。用法：pdownload.sh URL 輸出檔 [段數]
set -u
url="$1"; out="$2"; n="${3:-12}"
size=$(curl -sIL "$url" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
[ -z "$size" ] && { echo "無法取得檔案大小"; exit 1; }
chunk=$(( (size + n - 1) / n ))
echo "size=$size parts=$n"
for i in $(seq 0 $((n-1))); do
  s=$(( i * chunk )); e=$(( s + chunk - 1 )); [ $e -ge $size ] && e=$((size-1))
  part="$out.part$i"
  (
    for try in 1 2 3 4 5 6 7 8; do
      have=0; [ -f "$part" ] && have=$(stat -c %s "$part")
      want=$(( e - s + 1 ))
      [ "$have" -ge "$want" ] && break
      curl -sfL --max-time 7200 -r $((s+have))-$e "$url" >> "$part"
    done
  ) &
done
wait
for i in $(seq 0 $((n-1))); do cat "$out.part$i"; done > "$out"
got=$(stat -c %s "$out")
if [ "$got" -eq "$size" ]; then rm -f "$out".part*; echo "OK $out $got"; else echo "大小不符 $got != $size"; exit 1; fi
