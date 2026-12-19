# LipScope for Apple silicon

LipScope estimates English speech from silent video and plots mouth-region movement. It includes a browser studio and a local stdio MCP server. Use only with consent, for noncommercial research.

## Install from GitHub

On Apple silicon macOS with Xcode command line tools, Homebrew Python 3.14 and FFmpeg, run the following from the cloned repository. Setup installs packages in .venv, downloads about 290 MB of model files with SHA-256 verification, builds the launcher, and generates local configuration examples. Review the model terms below before downloading.

```sh
bash setup.sh
.venv/bin/python -m unittest
```

## Use the studio

Open **LipScope.app** in Finder. Keep it in this folder with its models and Python environment. It starts a private browser interface on this Mac. If the browser does not open, run **Launch LipScope.command** and open the printed local address. **Quit studio** shuts down that session.

Choose or drop a video of one consenting speaker, set the start and length, then click **Analyze segment**. Try a well-lit, close frontal view at 25 fps or higher. The studio accepts MP4, MOV, M4V and WebM up to 300 MB. Browser preview support varies by codec. Use 1–20 second segments and adjust the start time for longer recordings. After analysis, playback starts automatically. Click a motion bar or a highlighted transcript piece to seek, use the arrow buttons to step through the 25 fps analysis, or play at half or quarter speed. The overlay switch hides the tracking geometry.

- Cyan markers show detected eye positions, nose and mouth corners. The lines connect those five points. Interpolated frames have no face overlay.
- The grayscale tile shows the aligned 88 × 88 image sent to the model. The colored tile highlights differences from the previous frame. The orange box marks the region used for motion measurements.
- The motion plot shows changes per frame. Orange ticks and word highlighting show when the model emitted text. These timings can lag behind visible speech.
- **Export replay** records the dashboard in real time at normal speed. Keep the tab visible. The output is silent MP4 or WebM depending on browser support. The replay includes the face and estimated words, so get permission before sharing.
- **JSON** saves a compact report without frames. The MCP tools still return only text and numbers.

The model guesses English from visible movement alone. It may invent entire phrases or miss speech. Face coverage measures tracking, not accuracy. The JSON report averages the mouth-region pixel changes over 200 ms intervals. Head motion, camera movement and lighting can all affect them. Token times show model emissions, not exact word boundaries. This does not measure deception, intent or emotion.

## Connect an assistant

The MCP server runs separately from the studio. The setup script leaves assistant settings unchanged.

1. For a client using the Claude Desktop JSON format, merge the lipscope entry from **mcp.json** into its mcpServers object. For Codex, add the section in **codex.toml** to your user config.toml. Preserve existing entries. Both examples point to this installation. Update absolute paths if you move it.
2. Restart the client or reload MCP servers. The client must support local stdio MCP and have permission to run the bundled environment and access this folder. A cloud-only client cannot directly launch this server.
3. Copy a consenting speaker's video into **Shared**. Ask the assistant to call list_clips, then read_lips with the filename, start and duration in seconds. For example, “Use LipScope on sample.mp4 from 5 to 12 seconds. Mark all text as tentative.” Remove the file to stop future access.

Studio selections are processed through a temporary file and are not added to Shared. MCP tools return filenames and analysis data, including guessed words, to the calling assistant. Its provider may receive and retain those results. Only use trusted media. No remote model API or API key is needed for inference.

## Dependencies and terms

For noncommercial research only. Uses [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al., ICASSP 2023, via [eschmechel's quantized visual-only model and vocabulary](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx). The model inherits LRS3 research restrictions. Uses [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) under the included license. YuNet alignment differs from the published MediaPipe pipeline. Published accuracy numbers do not apply.

This installation uses Homebrew Python 3.14 and FFmpeg on this Mac. If the Python installation changes, recreate .venv with python3 -m venv .venv and run .venv/bin/python -m pip install -r requirements.txt from this directory. The native launcher can be rebuilt with clang launcher.c -o LipScope.app/Contents/MacOS/LipScope.

## Comparing readings

The decoder tracks up to 20 possible token sequences from Auto-AVSR and scores the resulting English phrases with a local [DistilGPT2 ONNX model](https://huggingface.co/Xenova/distilgpt2). It can only select a sequence proposed by the visual model. The scoring rule adds 0.4 times the sum of the language log likelihood and four points per language token to the visual log score. This adjustment reduces the preference for short phrases. No audio, prompts, API keys or network inference are used.

The studio shows the original reading when it differs. JSON and MCP expose the selected text in `hypothesis`, the old result in `visual_only` and the processing mode in `decoder`. If the language files are missing, the app falls back to the original greedy decoder. Names and unusual wording can be especially vulnerable to substitution. Verify any consequential statement independently.

### Decoder benchmark

We used the first 100 clips for development and rows 100–399 (zero-based) for evaluation from the first [LRS3 test shard](https://huggingface.co/datasets/mattymchen/lrs3-test). These are 300 separate clips with 2,253 reference words. The split is by row, so it does not ensure speaker separation. The dataset is distributed under the split name train. No weights were trained here.

| Metric | Original | Language ranked |
| --- | ---: | ---: |
| Word edits | 774 | 708 |
| Word error rate | 34.35% | 31.42% |
| Exact transcripts | 55/300 | 81/300 |

Errors fell on 88 clips, stayed equal on 179 and rose on 33. Word error rate counts substitutions, insertions and deletions divided by reference words. The benchmark feeds centered 88 × 88 patches from existing 96 × 96 mouth crops to the model, skipping video decoding, tracking and the motion gate. Results do not estimate accuracy on arbitrary camera footage.

To reproduce after setup, run these optional commands from the repository. The benchmark reads the video and label columns only. The research shard is about 347 MB.

```sh
.venv/bin/python -m pip install pyarrow==26.0.1 rapidfuzz==4.0.1
curl -fLsS https://huggingface.co/datasets/mattymchen/lrs3-test/resolve/main/data/train-00000-of-00002-6d235766a16b101a.parquet -o test.parquet
.venv/bin/python benchmark.py test.parquet
```

## Testing videos with face tracking

Use `.venv/bin/python video_benchmark.py /path/to/clips scores.jsonl` with a new output filename. Pair each MP4, MOV, M4V or WebM file with a same-stem UTF-8 text file containing the reference on the first line. Use clips under 20 seconds. The runner passes the video through the same FFmpeg, face detection, alignment and speech pipeline as the studio. It ignores audio and uses the reference only for scoring. It reports rejected clips and empty readings as deletions of all reference words. Scoring uses uppercase whitespace-separated words, normalizes curly apostrophes and retains punctuation.

The current tracker smooths the mouth position relative to the face across up to 13 frames and follows head translation each frame. The patch extends four more pixels toward the chin. When the first detector misses a frame, a half-resolution pass can recover large faces. `recovered_frames` counts those observations. Input still requires a single face, at least 80% tracking coverage and no more than nine consecutive missing observations. At 25 analysis frames per second the minimum available footage is now 12 frames. For such brief clips, check the estimate particularly carefully.

See [the evaluation notes](VIDEO-RESULTS.md) and [per-clip scores](video-results.csv). Test media is excluded from this repository.
