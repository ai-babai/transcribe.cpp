# GigaAM Multilingual-v2 E2E RNN-T porting log

## Source and conversion

The working checkpoint is `ai-sage/GigaAM-Multilingual-v2` at
`c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8`. The reference uses
`salute-developers/GigaAM` at `e9bbf2e773eedd217c6f0d3b89b9728c41332b7d`.
The checkpoint config declares F32, but the safetensors header contains
620 F16 and 29 F32 tensors. Torch loads them into CPU F32 modules, and
the converter expands weights into the F32 accuracy GGUF. The pinned
snapshot and the later revision `c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36`
resolve to identical config, both tokenizer binaries and safetensors bytes.

Conversion used `scripts/convert-gigaam-zapformer.py` at
`87cbeb54c3775c18696769dfd8abc8d19bc93af8` from `ai-babai/transcribe.cpp`.
The F32 GGUF contains 625 F32 tensors, is 3,104,463,008 bytes, and has
SHA-256 `830c0e8c77ea45bb59059d419f4cdc779ec7d6c41775394eb992af83eeb5bf0f`.

For the F32 conversion, run from the converter checkout with `SOURCE` and
`F32` set to the snapshot directory and GGUF output path.

```bash
uv run --no-project --python 3.12.11 \
    --with numpy==2.2.6 --with gguf==0.19.0 \
    --with safetensors==0.8.0 --with sentencepiece==0.2.3 \
    scripts/convert-gigaam-zapformer.py "$SOURCE" "$F32" \
    --head e2e --repo-id ai-sage/GigaAM-Multilingual-v2
```

## Intake findings

- The generic intake and preflight tools look for standalone frontend and
  tokenizer configs. Upstream nests frontend settings under `cfg.preprocessor`
  and ships head-specific SentencePiece binaries. The intake records the
  verified frontend values and E2E token IDs directly.
- The E2E port uses the author model's language embedding, FiLM and late
  fusion. Auto selects row zero, while the explicit tags use rows 1–21.
  The API returns transcription text without a language classification.
- This validation checks short offline speech. The publisher's reported
  multilingual WER uses an unspecified corpus and is informational.

## Observed validation

The CPU run used Apple arm64, macOS 15.8.1, author Torch/torchaudio 2.10.0,
and one thread per implementation. The static CLI came from runtime
`be031163319649a34b0c1770df7d1b3ff7ae5206`, an offline batch follow-up to
`1219a29f22884c530162125e4183fabdaa37c205`. Its SHA-256 was
`a17b7fa8c67d094b93ca801234daac9abc33e081f12db39ff772513603bda313`.

- Gate A exited 0 with WARN. The pinned config dtype agreed. The standalone
  preprocessor is absent, and GGUF capabilities are checked at Gate B.
  Gate A's tokenizer status does not verify the binary SentencePiece file.
- Gate B passed all five checks on the F32 GGUF. It had 4027 token entries
  including blank 4026 and all 21 languages.
- `validate.py all --report` passed 24 of 24 tensor comparisons and matched
  all four transcripts exactly. Both implementations computed their own mel.

| Case | Hint | Encoder frames | Mel max abs | Post-fusion max abs | Post-fusion mean abs |
|---|---|---:|---:|---:|---:|
| `jfk` | Auto | 275 | 4.747e-3 | 2.345e-3 | 6.947e-5 |
| `fleurs-en` | `en` | 264 | 1.106e-4 | 1.988e-3 | 7.214e-5 |
| `ru` | `ru` | 113 | 1.631e-4 | 9.753e-4 | 6.571e-5 |
| `fleurs-de` | `de` | 279 | 7.820e-5 | 1.378e-3 | 8.186e-5 |

Generic comparison limits flagged 11 of the 24 tensors, despite exact text.
For JFK, 142 of 70,336 mel entries exceeded 1e-3 absolute error. The worst
error was at mel bin 57, frame 70 (zero-based), with Torch log-energy
`-16.3995`. Injecting the Torch mel reduced the subsampler max error from
1.356e-4 to 1.049e-5 and changed the post-fusion max from 2.345e-3 to
2.325e-3. The diagnostic isolates residual encoder arithmetic drift from
frontend drift. The v2 profile uses 1.5 times each stage's worst observed
max and mean errors, rounded up, and requires all six dump names.

The runtime team separately verified auto and all 21 explicit conditioning
slots, exact serial/batch text on one- and two-utterance inputs, and the CPU
GigaAM workspace-release smoke. Its CPU CTest run recorded 66 passes and 30
fixture-dependent skips. Golden parity covers short clips in this F32 CPU
regime. The runtime team's mixed-language diagnostic observed dropped
English spans in auto mode. The acceptance corpus and multilingual WER
remain outside this numerical gate.
