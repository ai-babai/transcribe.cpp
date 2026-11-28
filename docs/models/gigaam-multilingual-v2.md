# GigaAM Multilingual-v2 E2E RNN-T

This offline variant produces cased, punctuated transcripts in 21 languages.
It uses the E2E head of the [GigaAM Multilingual-v2 checkpoint](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8).
The [downstream GGUF repository](https://huggingface.co/ai-babai/gigaam-multilingual-v2-gguf)
hosts the Q8_0 model for dictation and the F32 model for numerical comparison.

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

## CPU validation

The 126 unique recordings below produced 252 tests per GGUF on an Apple M4
Pro. Each clip was decoded twice, using automatic conditioning and its
recorded language. All 504 runs produced text. F32 reproduced the upstream
PyTorch transcript in all 252 cases. Q8_0 reproduced it in 242 cases.

| Public evaluation subset | Files | Reference words | PyTorch / F32 / Q8_0 errors, auto | PyTorch / F32 / Q8_0 errors, explicit |
| --- | ---: | ---: | ---: | ---: |
| FLEURS (RU, EN, KK, UZ, KY) | 80 | 1,422 | 70 / 70 / 73 | 71 / 71 / 69 |
| Common Voice 22.0 (BA, TT) | 32 | 214 | 14 / 14 / 14 | 10 / 10 / 10 |
| One public utterance per supported language | 21 | 166 | 5 / 5 / 5 | 5 / 5 / 5 |

The subsets overlap. Counts use the upstream text normalizer followed by
word-level edit distance. The one-clip-per-language check verifies language
handling. See the [per-recording results and source pins](gigaam-multilingual-v2-qa.json)
for audio hashes and corpus identifiers.
