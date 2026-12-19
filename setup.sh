#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for program in python3.14 clang ffmpeg curl; do
  command -v "$program" >/dev/null || { echo "Install $program first"; exit 1; }
done
mkdir -p Shared LipScope.app/Contents/MacOS
chmod +x 'Launch LipScope.command'
if [[ ! -x .venv/bin/python ]]; then python3.14 -m venv .venv; fi
.venv/bin/python -m pip install -r requirements.txt
fetch_model() {
  local file=$1 hash=$2 url=$3
  if [[ -f "$file" ]] && [[ "$(shasum -a 256 "$file" | cut -d' ' -f1)" == "$hash" ]]; then return; fi
  curl -fSL --retry 2 "$url" -o "$file.part"
  echo "$hash  $file.part" | shasum -a 256 -c -
  mv "$file.part" "$file"
}
base=https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main
fetch_model tokens.json 97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c "$base/tokens.json"
fetch_model lipread_ctc.int8.onnx da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b "$base/lipread_ctc.int8.onnx"
fetch_model face.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
lm=https://huggingface.co/Xenova/distilgpt2/resolve/a41c10485c18a64b6606729b6a082330cbd8f49e
fetch_model tokenizer.json cda20b8ca044949aa07ac4078420c80d1a57139d5f9f33700e46fb2d891e7c66 "$lm/tokenizer.json"
fetch_model decoder_model_quantized.onnx 1d3ab4d7e08ca9b8ea9a42dda13a05b7ff0f1b0c9bdc4f6eba27e7f0ceff8431 "$lm/onnx/decoder_model_quantized.onnx"
clang launcher.c -o LipScope.app/Contents/MacOS/LipScope
.venv/bin/python - <<'PY'
import json,os
p=os.getcwd()
cmd=p+'/.venv/bin/python'
args=[p+'/server.py']
with open('mcp.json','w') as out:
    json.dump({'mcpServers':{'lipscope':dict(command=cmd,args=args)}},out,indent=2)
with open('codex.toml','w') as out:
    out.write(f'[mcp_servers.lipscope]\ncommand = {json.dumps(cmd)}\nargs = {json.dumps(args)}\n')
PY
echo 'Ready. Open LipScope.app.'
