# chrom-seg

`chrom-seg` segments chromosomes with a single two-step model:

1. Optional accessory-track HSMMs call regions such as 5S, 45S, NUMT, and
   NUPT.
2. A jointly trained three-state Student-t HSMM calls ARM, PERI, and CENT while
   accessory calls are masked from its emissions.
3. Accessory calls replace the structural labels at the same coordinates.

The accessory models are fixed rather than fitted. Each converts its configured
raw threshold and `transition_width` into continuous presence likelihoods, then
uses a binary HSMM to decode the sequence. There is no post-decoding raw-signal
gate.

## Commands

Generate a training YAML from the packaged template, then train one model
jointly across its samples:

```bash
chrom-seg init-train --prompt --output train.yaml
chrom-seg train --config train.yaml --output model.json
```

The only training output is `model.json`. It contains track transformations,
the fitted robust center and scale, all Student-t emissions, transitions,
duration probabilities, accessory settings, and display colors.

Generate a prediction YAML from the packaged template, then write a headerless
BED9 file:

```bash
chrom-seg init-predict --model model.json --prompt --output predict.yaml
chrom-seg predict \
  --config predict.yaml \
  --model model.json \
  --output col0.segments.bed
```

For CPU numerical parallelism, set Torch's thread pool explicitly on either
command. `--threads` is an alias for `--torch-threads`:

```bash
chrom-seg train --config train.yaml --output model.json --torch-threads 8
chrom-seg predict --config predict.yaml --model model.json --output col0.segments.bed --threads 8
```

This calls `torch.set_num_threads(8)` before HSMM work begins. Leave the option
unset to retain Torch's existing default; a value near the number of physical
CPU cores is a sensible starting point.

Commands report their progress to standard error at `INFO` level, including
track loading, masking, fitting iterations, and output paths. Use
`--log-level DEBUG` for per-chromosome accessory-mask counts, or
`--log-level WARNING` to suppress normal progress messages.

The BED `name` field contains the state and `itemRgb` contains its color. IGV
can display the colors when **Color by → itemRGB** is enabled.

`init-train` and `init-predict` always use the matching Jinja template shipped
with `chrom-seg`; there is no template-path or context-file option. Use
`--prompt` for guided entry. `init-predict --model` reads the model JSON to
prepopulate the expected core and accessory track names.

For scripting, provide values as repeated YAML-valued `--set` arguments. The
training initializer has standard centromeric/TE/methylation core-track and
model defaults, so only sample names and one `{sample_name}`-wildcard path
pattern per track normally need overriding. The template expands each pattern
once for every sample:

```bash
chrom-seg init-train \
  --output train.yaml \
  --set 'samples=[col0, tah0, yeg1, zin9]' \
  --set 'sample_track_patterns.centromeric=data/{sample_name}.centromeric.smoothed.bw' \
  --set 'sample_track_patterns.transposable_elements=data/{sample_name}.transposable_elements.smoothed.bw' \
  --set 'sample_track_patterns.cg=data/{sample_name}.cg.smoothed.bw' \
  --set 'sample_track_patterns.chg=data/{sample_name}.chg.smoothed.bw' \
  --set 'sample_track_patterns.chh=data/{sample_name}.chh.smoothed.bw'
```

For example, the 5S pattern `data/{sample_name}.5s_rdna.smoothed.bw` becomes
`data/col0.5s_rdna.smoothed.bw` and `data/tah0.5s_rdna.smoothed.bw` for those
two samples. Every training pattern must contain `{sample_name}`.

Nested `--set` keys use dot notation, for example:

```bash
chrom-seg init-train \
  --output train.yaml \
  --set 'samples=[col0]' \
  --set model.max_iterations=50 \
  --set 'model.min_segment_bp={ARM: 200000, PERI: 500000, CENT: 500000}'
```

For non-interactive prediction initialization, provide the sample name and a
mapping of paths; expected track names come from `--model`:

```bash
chrom-seg init-predict \
  --model model.json \
  --output predict.yaml \
  --set sample=zin9 \
  --set 'tracks={centromeric: data/zin9.centromeric.bw, transposable_elements: data/zin9.transposable_elements.bw, cg: data/zin9.cg.bw, chg: data/zin9.chg.bw, chh: data/zin9.chh.bw}'
```

To generate a core-only prediction YAML from a model with accessory tracks,
add `--set 'accessory_tracks=[]'` and supply only the core paths.

The initializer validates that all required samples/paths are present and that
the rendered document is a top-level YAML mapping before writing it.

## Training YAML

Important fields in the rendered YAML are:

- `bin_size`: prediction resolution in base pairs; stored in the model.
- `chromosomes`: optional chromosome subset. When omitted, chromosomes come
  from the first core BigWig.
- `core_tracks`: logical track names and required normalization strategies.
- `accessory_tracks`: optional logical output labels, transformations, raw
  thresholds, transition widths, and binary-HSMM duration settings.
- `samples`: one or more samples with a BigWig path for every declared track.
- `initialization`: identifies the core centromere signal and the signals whose
  joint enrichment seeds PERI. `pericentromere_seed_quantile` sets the
  enrichment percentile used for that initial PERI seed (default `0.65`); raise
  it to seed PERI from more focal enrichment. This fixes the biological meaning
  of the three otherwise unsupervised states.
- `model`: structural HSMM fitting and duration settings. `min_segment_bp`
  is a mapping with one duration for ARM, PERI, and CENT; a scalar is accepted
  as backwards-compatible shorthand for the same duration in every state. It
  applies only to ARM/PERI/CENT, never to accessory states. By default,
  `allowed_start_states` and `allowed_end_states` are both `[ARM]`, giving
  ARM a strong boundary prior (relative weight 1.0 versus 0.001 for the other
  states). This favors the expected ARM → … → ARM chromosome topology while
  retaining a small non-zero probability for exceptional boundaries.

Every training sample must have exactly the same logical track names. Paths are
resolved relative to the YAML file.

Supported normalization strategies are:

- `none`
- `log1p`, with a positive `scale`
- `logit`, with an `epsilon` between zero and 0.5

Core tracks are robustly standardized after the configured transformation. The
fitted median and interquartile range are stored in the JSON and reused during
prediction.

## Prediction YAML

The rendered prediction YAML sample must provide
all core tracks expected by the model. Accessory tracks are all-or-none: omit
all of them to skip accessory prediction and produce only ARM/PERI/CENT calls.
Track normalization and thresholds are read from the model JSON, not repeated
in the prediction YAML.

## Python environment

The project requires Python 3.11+, NumPy, pandas, PyTorch, pomegranate,
pyBigWig, PyYAML, and Jinja2. In the project environment:

```bash
conda activate chrom_seg
python -m pip install -e .
```
