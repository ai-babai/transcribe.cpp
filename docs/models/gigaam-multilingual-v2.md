# GigaAM Multilingual-v2 E2E RNN-T

This offline variant produces cased, punctuated transcripts in 21 languages.
It uses the E2E head of the [GigaAM Multilingual-v2 checkpoint](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8).
The [downstream GGUF repository](https://huggingface.co/ai-babai/gigaam-multilingual-v2-gguf)
contains four weight files. Handy defaults to Q8_0. Q4_K_M is the smallest download, and F32 is the numerical reference.

## Transcribe

Build the CLI from the downstream source, then download the Q8_0 GGUF and
transcribe a mono 16 kHz PCM16 WAV. The second example sets a Kazakh hint.

```sh
git clone --branch handy-v2-runtime https://github.com/ai-babai/transcribe.cpp
cd transcribe.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_EXAMPLES=ON
cmake --build build --config Release --target transcribe-cli --parallel

model=gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf
hf download ai-babai/gigaam-multilingual-v2-gguf "$model" --local-dir ./weights
build/bin/transcribe-cli -m "weights/$model" samples/jfk.wav
build/bin/transcribe-cli -m "weights/$model" --language kk kazakh.wav
```

Omitting the language selects the checkpoint's automatic conditioning slot.
An explicit hint can help on short or ambiguous recordings. The public C API
accepts a null language pointer for automatic conditioning. The model returns
a transcript without a detected-language label.

| Supported language | Code | Supported language | Code | Supported language | Code |
| --- | --- | --- | --- | --- | --- |
| Armenian | hy | Azerbaijani | az | Bashkir | ba |
| Belarusian | be | Dutch | nl | English | en |
| French | fr | Georgian | ka | German | de |
| Italian | it | Kazakh | kk | Kyrgyz | ky |
| Polish | pl | Portuguese | pt | Romanian | ro |
| Russian | ru | Spanish | es | Tajik | tg |
| Tatar | tt | Turkmen | tk | Uzbek | uz |

For long recordings, split at speech boundaries before transcription. The
engine accepts a whole file, but a single call on a 32-minute mixed Russian
and English recording omitted speech. Use short dictation segments when
transcript completeness matters. The GGUF contains the E2E
decoder and its vocabulary. The upstream checkpoint also contains a raw-text
head and supports streaming modes.

## Accuracy and download size

Each format was tested on the same 126 short recordings on an Apple M4 Pro CPU,
once in Auto and once with the recorded language. All 1,008 transcriptions
produced text. The FLEURS columns below show word error rate and the number of
word edits on 1,422 reference words, using 16 recordings each in English,
Russian, Kazakh, Kyrgyz and Uzbek. The final column compares literal output
with the original PyTorch model across all 252 runs for that format.

| GGUF | Download size | FLEURS WER, Auto | FLEURS WER, language hint | Exact text vs. PyTorch |
| --- | ---: | ---: | ---: | ---: |
| [F32](https://huggingface.co/ai-babai/gigaam-multilingual-v2-gguf/blob/main/gigaam-multilingual-v2-e2e-rnnt-F32.gguf) | 3,104.5 MB | 4.92% (70) | 4.99% (71) | 252/252 |
| [F16](https://huggingface.co/ai-babai/gigaam-multilingual-v2-gguf/blob/main/gigaam-multilingual-v2-e2e-rnnt-F16.gguf) | 1,558.3 MB | 4.92% (70) | 4.99% (71) | 252/252 |
| [Q8_0](https://huggingface.co/ai-babai/gigaam-multilingual-v2-gguf/blob/main/gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf) | 833.5 MB | 5.13% (73) | 4.85% (69) | 242/252 |
| [Q4_K_M](https://huggingface.co/ai-babai/gigaam-multilingual-v2-gguf/blob/main/gigaam-multilingual-v2-e2e-rnnt-Q4_K_M.gguf) | 466.4 MB | 4.64% (66) | 4.64% (66) | 206/252 |

Q4_K_M had four fewer word errors than F32 in Auto and five fewer with
a language hint on this FLEURS sample. The paired 95% intervals for the
WER difference include zero in both modes. On the Bashkir and Tatar subset,
Q4_K_M with a hint had one additional error.

For F16, the standard quantizer stores 240 tensors in F16 and retains 385
in F32. Q8_0 uses Q8_0 for the same 240 tensors. In the mixed Q4_K_M
preset, 209 use Q4_K, 31 use Q8_0 and the remaining 385 retain F32.
Download sizes use decimal MB.

| Evaluation subset | Hint | Reference words | F32 | F16 | Q8_0 | Q4_K_M |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Common Voice 22.0, 16 Bashkir and 16 Tatar clips | auto | 214 | 6.54% (14) | 6.54% (14) | 6.54% (14) | 6.54% (14) |
| Common Voice 22.0, 16 Bashkir and 16 Tatar clips | explicit | 214 | 4.67% (10) | 4.67% (10) | 4.67% (10) | 5.14% (11) |
| One recording for each of the 21 languages | auto | 166 | 3.01% (5) | 3.01% (5) | 3.01% (5) | 3.61% (6) |
| One recording for each of the 21 languages | explicit | 166 | 3.01% (5) | 3.01% (5) | 3.01% (5) | 3.61% (6) |

The subsets overlap. Each percentage uses the upstream text normalizer and
word-level edit distance. The one-clip-per-language check exercises all
language hints. The [results and source pins](gigaam-multilingual-v2-qa.json)
include the denominator, per-language Bashkir and Tatar counts, audio hashes
and the recordings with output differences from PyTorch.

## Warm decoding speed

Apple M4 Pro, four threads, engine `1219a29f`. Each pass decoded the same five
utterances (RU, EN, KK, BA and TT), 34.992 seconds in total. Values are audio
duration divided by median wall time over three passes after one warm-up.
Model loading is excluded. A larger value means faster transcription.

| GGUF | CPU | Metal |
| --- | ---: | ---: |
| F32 | 12.87× | 71.27× |
| F16 | 5.90× | 74.57× |
| Q8_0 | 17.75× | 72.73× |
| Q4_K_M | 13.34× | 71.73× |
