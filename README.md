# Music Generator Transformer

An encoder-decoder transformer that writes a piano accompaniment for a melody. It is built from scratch in TensorFlow/Keras, trained on POP909, and runs in the browser with ONNX.

**Try it:** the model powers the accompaniment game on my portfolio. Write a melody and the model infers the chords and plays a piano part under it: [felipe-mestre.vercel.app](https://felipe-mestre.vercel.app/#machine-learning).

## Data

[POP909](https://github.com/music-x-lab/POP909-Dataset) has 909 pop songs as MIDI piano arrangements. Each song has three tracks, `MELODY`, `BRIDGE` (a secondary melody) and `PIANO` (the accompaniment), plus annotated beats, downbeats and chords.

- **Split by song:** 727 train, 90 validation, 92 test, so no song appears in two splits.
- **Input and target:** the melody goes into the encoder; the decoder learns to write the piano.
- **More variety, training only:** every epoch draws new windows of 4 to 8 bars with a random offset and shifts each song by a random key (±3 semitones). `BRIDGE` is also used as a second melody, and 1,256 alternative arrangements from the dataset's `versions/` folders are added when they fit the song's beat grid.
- **Validation and test:** fixed 8-bar windows, melody only, no transposition, so the metric is comparable between runs.

## Tokenization

Notes are placed on a sixteenth-note grid taken from the song's beat annotations, so the model sees the pulse instead of seconds. Each step of a sequence is a **compound token**: one bar, chord or note, written as a row of 7 fields.

| Field | Values | Used by |
|---|---|---|
| `type` | START, END, BAR, CHORD, NOTE | every step |
| `beats` | bar length, 1–8 beats | BAR |
| `position` | sixteenth within the bar, 0–31 | CHORD, NOTE |
| `pitch` | MIDI pitch | NOTE |
| `duration` | 1–32 sixteenths | NOTE |
| `velocity` | 8 levels | NOTE |
| `chord` | 12 roots × 8 qualities, or no chord | CHORD |

A bar of piano looks like this:

```
BAR    4 beats
CHORD  pos 0   A:min
NOTE   pos 0   A2   dur 16  vel 3
NOTE   pos 0   E3   dur 8   vel 3
CHORD  pos 8   F:maj
NOTE   pos 8   F2   dur 8   vel 3
```

- **The melody (encoder)** has BAR and NOTE steps only. The user never provides chords.
- **The piano (decoder)** opens every bar with the chord sounding at its start and adds one at every change, before the notes. The model therefore learns to infer and plan the harmony first, then write the notes over it.
- **Length:** a note is one step instead of 3–4 REMI tokens, so eight bars of piano take a median of 121 steps instead of 368 tokens. Sequences are 128 steps for the melody and 384 for the piano, which cover 99.9% of the windows.

## Architecture

| | |
|---|---|
| Encoder / decoder layers | 2 / 2 |
| Model width (`d_model`) | 256 |
| Attention heads | 4 |
| Feed-forward width | 1024 |
| Dropout | 0.1 |
| Parameters | 4.5 M |

- **Input:** one embedding per field, summed, plus a learned position embedding.
- **Encoder:** self-attention over the whole melody window.
- **Decoder:** causal self-attention over the piano written so far, and cross-attention to the melody.
- **Output:** one head per field, chained so each note stays coherent:

```
decoder state  ──► type
    + type     ──► beats, position
    + position ──► chord, pitch
    + pitch    ──► duration, velocity
```

- **Training:** the loss is the sum of the 7 cross-entropies, each over the steps that use that field. Adam (1e-4), batch size 32, mixed precision.
- **Generation:** sampling goes field by field, keeping the step grammar. The accompaniment has exactly the melody's bars and bar lengths, every bar opens with a chord, and positions never go back in time.
- **Export:** the model is exported to ONNX in three parts, so the browser runs the encoder once per melody. `encoder.onnx` reads the melody, `decoder.onnx` gives the state of each step, and the small `heads.onnx` samples the fields.

## Results

Trained on a Colab T4 for 27 epochs (63 min, early stopping at the best validation loss, epoch 22). Test accuracy per field:

| type | beats | position | pitch | duration | velocity | chord |
|---|---|---|---|---|---|---|
| 0.949 | 0.994 | 0.861 | 0.751 | 0.587 | 0.658 | 0.467 |

In the browser (onnxruntime-web, WASM), a step takes about 18 ms, so an 8-bar accompaniment takes about 2 seconds.

## Repository

| File | Contents |
|---|---|
| `compound_transformer.ipynb` | Current version: evaluation of v1, design of v2, training, generation and export |
| `compound.py`, `compound_model.py` | Compound tokenizer; model, losses and constrained sampling |
| `tokenization.py`, `dataset.py` | Beat grid and chord parsing; POP909 loading and the `tf.data` pipelines |
| `transformer.py` | Encoder and decoder layers shared by both versions |
| `export_compound_onnx.py` | ONNX export, checked against Keras |
| `my_own_transformer.ipynb` | First version (REMI tokens, 4-bar windows) |
| `test_*.py` | Tests: `pytest` |

The notebooks run on Google Colab: they clone this repository, download POP909 and keep checkpoints on Google Drive.
