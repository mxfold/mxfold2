# MXfold2
RNA secondary structure prediction using deep learning with thermodynamic integration

## Installation

### System requirements
* python (>=3.10)
* pytorch (>=2.4.1)
* C++17 compatible compiler (tested on Apple clang version 12.0.0 and GCC version 7.4.0) (optional)
* cmake (>= 3.15) (optional)

### Install from source (development)

For development, we recommend using `uv` for dependency management:

    % uv pip install -e .

To install with development dependencies:

    % uv pip install -e ".[dev]"

### Install from wheel

We provide the wheel python packages for several platforms at [the release](https://github.com/mxfold/mxfold2/releases). You can download an appropriate package and install it as follows:

    % pip3 install mxfold2-0.2.0-cp310-cp310-linux_x86_64.whl

### Install from sdist

You can build and install from the source distribution downloaded from [the release](https://github.com/mxfold/mxfold2/releases) as follows:

    % pip3 install mxfold2-0.2.0.tar.gz

To build MXfold2 from the source distribution, you need a C++17 compatible compiler.

## Prediction

You can predict RNA secondary structures of given FASTA-formatted RNA sequences like:

    % mxfold2 predict test.fa
    >DS4440
    GGAUGGAUGUCUGAGCGGUUGAAAGAGUCGGUCUUGAAAACCGAAGUAUUGAUAGGAAUACCGGGGGUUCGAAUCCCUCUCCAUCCG
    (((((((........(((((..((((.....))))...)))))...................(((((.......)))))))))))). (24.8)

By default, MXfold2 employs the parameters trained from TrainSetA and TrainSetB (see our paper).

We provide other pre-trained models used in our paper. You can download [``models-0.2.0.tar.gz``](https://github.com/mxfold/mxfold2/releases/download/v0.2.0/models-0.2.0.tar.gz) and extract the pre-trained models from it as follows:

    % tar -zxvf models-0.2.0.tar.gz

Then, you can predict RNA secondary structures of given FASTA-formatted RNA sequences like:

    % mxfold2 predict @./models/TrainSetA.conf test.fa
    >DS4440
    GGAUGGAUGUCUGAGCGGUUGAAAGAGUCGGUCUUGAAAACCGAAGUAUUGAUAGGAAUACCGGGGGUUCGAAUCCCUCUCCAUCCG
    (((((((.((....))...........(((((.......))))).(((((......))))).(((((.......)))))))))))). (24.3)

Here, ``./models/TrainSetA.conf`` specifies a lot of parameters including hyper-parameters of DNN models.

### Full pair matrices

With no distance limit, `predict` automatically reduces the peak memory of the
dense pair network. This applies to both Zuker and LinFold, including when
the requested distance covers the whole sequence. In Python, use
`model.eval()` together with `torch.no_grad()` or `torch.inference_mode()`.
The same checkpoints work unchanged.

The CNN builds one direction at a time and scores blocks of cells. The
`symmetric` head mirrors the final scores, `0_1_1` skips an unused CNN branch,
and `fixed` computes both branches sequentially. Bilinear joins use row blocks.
Single-sequence CPU inputs up to 64 positions including the leading dummy
retain the original CNN batch shape to limit rounding differences. Other
sizes can show small floating-point differences from the older implementation.
The dense pair network still takes O(N²) memory and time.

For training, add `--checkpoint-pair-cnn` to recompute dense 2D CNN blocks
during backward. It preserves Dropout random states and reduces activation
memory at the cost of additional computation. This option is off by default,
is saved in the model configuration, and has no effect on banded inputs,
bilinear joins or prediction without gradients.

### Switch folding algorithms by sequence length

Use `--fold Auto` with `Mix` or `Positional` for both training and prediction.
For example, to use the original full Zuker calculation through 512 bases
and switch to LinFold with a neural radius of 256 for longer sequences, run

    % mxfold2 predict @mxfold2/models/TrainSetAB.conf --fold Auto --full-matrix-max-length 512 --beam-size 100 --max-pair-distance 256 test.fa

Auto requires a positive beam size and a nonnegative distance D. The default
cutoff is the smaller of the beam size and D. Length excludes the dummy base.

* At or below the cutoff, Zuker uses full pair matrices, global attention
  and unrestricted neural scores, even when the cutoff exceeds D.
* Above the cutoff, LinFold uses the configured beam. The neural network
  uses the band and local attention only when length exceeds D. For intermediate
  lengths up to D the network still uses full matrices.

With fixed LinFold, lengths at most both limits use full neural matrices
and require no beam pruning. Different folding implementations can still
differ in recurrences, tie breaking and numerical results. Use Auto when
short sequences need to match Zuker.

Auto shares the same trainable weights across lengths. A training dataset can
mix both routes. The standard loader processes one sequence per example.
When the folding model receives unequal lengths in one call, Auto builds
the parameters separately and preserves input order. Losses that expect
one example per call still need that batch size. Use the same routing
settings for evaluation and check accuracy on each side of the cutoff.

### Limit neural pair and attention distances

Use `--max-pair-distance D` to compute neural pair features and self-attention
only for `|i-j| <= D` (distance along the sequence, inclusive):

    % mxfold2 predict @mxfold2/models/TrainSetAB.conf --fold LinFold --max-pair-distance 256 test.fa

The option also works with `train` and is saved in the model configuration.
Omitting it keeps full pair matrices and global attention. Existing checkpoints,
including `TrainSetAB.conf` / `TrainSetAB.pth`, can be used unchanged.
Sequences with length at most `D` use the original computation and produce the
same scores and structures with dropout disabled (`model.eval()`).

For longer sequences, pair features and their 2D convolutions use a compressed
`N x (2D+1)` band instead of `N x N`, reducing GPU feature memory to
O(N(2D+1)). The convolution keeps the original `(i,j)` neighborhood; normalization
uses only valid cells in the band. Scores outside the band are zero, including
during perturb-and-MAP training. In the `Mix` model, each structural term whose
span exceeds `D` uses **Turner alone with weight 1**, regardless of the configured
mixing weights. The entire neural contribution to that term is disabled,
including learned loop-length/scalar scores and any in-band entries it would
otherwise read. Its neural counts and gradients are zero; its Turner counts
use weight 1. Terms within `D` retain the configured mixing weights.

Hairpins, single loops, multi-loop closing/branch terms and external paired
terms use the span of their associated pair. A grouped helix uses its outermost
pair, so a helix crossing the boundary falls back as a whole. Unpaired interval
terms use the span of the interval endpoints; local in-band terms in a structure
containing a distant pair can therefore still use neural scores. Long-range
base pairs remain available to the folding algorithm.

The final scores and folding counts stay in the same `N x (2D+1)` band on CPU.
The native folding code accesses that band directly, returning zero for distant
neural scores and discarding their counts. No full pair matrix is constructed,
including during perturbation, gradient computation, and SHAPE training.
Neural gradients still propagate back to the GPU.

Use **`--fold LinFold` with a positive `--beam-size`** (default: 100) for linear
CPU memory in Viterbi folding as well. With fixed band radius `D`, beam
size `b`, and loop limits, pair storage is O(N(2D+1)) and LinFold Viterbi state storage is
O(Nb). Tied scores also obey the beam limit; top-beam selection avoids sorting
all queued candidates. Long-range Turner pairs remain
available; the band restricts neural context, not structural pairing distance.
An unlimited beam (`--beam-size 0`) is rejected with this option. Zuker can also
read packed pair scores, but its exact dynamic-programming tables still require
O(N²) memory.

Self-attention after CNN/LSTM (`--num-att`) and every Transformer encoder layer
(`--num-transformer-layers`) use the same distance `D`. Queries are batched in
blocks of at most `min(D+1, 128)` positions, each attending only to its local
key/value window. A per-block mask enforces the exact distance and excludes
padding; no N x N attention scores or mask are allocated. Overlapping windows
are formed with a single unfold, so backward also avoids quadratic per-window
gradient buffers. Attention work and saved activations are O(N(D+1)).

With fixed `D`, `b`, batch size, layer widths/counts and loop limits, the **CNN/LSTM
or Transformer + banded pair network + LinFold Viterbi pipeline** uses O(N) memory on
both GPU and CPU and has expected O(N) runtime, including backward. Expected
runtime includes the usual costs of hash tables and top-beam selection.
This also applies to the attention-enabled bundled `TrainSetAB.conf` when the
option is specified. The Transformer positional encoding extends past 1000
positions without changing its checkpoint buffer shape.

The same bounds apply to LinFold prediction with `--bpp <directory>` under the
conditions above. The outside pass and probability calculation use only states
retained by the inside pass. Each output row lists partners with larger indices
in ascending order. The probability cutoff (default 0.01) applies after summing
all contributions to a pair. The sparse output can include pairs beyond `D`.

The distance limits each attention edge; several Transformer layers can pass
information across a wider region, and a bidirectional LSTM still processes
the full sequence. When the option is omitted, global attention retains its
quadratic runtime and potentially quadratic memory use.
For sequences longer than `D`, the restricted context and normalization can
change predictions; retraining with the same distance is appropriate when
using the band during training.

Use `--cpu-matrix-dtype float16` to keep large CPU neural pair features,
pair scores, and folding counts in FP16, for either dense or banded matrices:

    % mxfold2 predict @mxfold2/models/TrainSetAB.conf --fold LinFold --max-pair-distance 512 --cpu-matrix-dtype float16 test.fa

Switch back with `--cpu-matrix-dtype float32` (the default); `fp16` and `fp32`
are accepted aliases. This setting works in both prediction and training and
is saved in the model configuration. It can also be changed between calls via
`model.zuker.net.cpu_matrix_dtype = 'float16'` (or `model.net` for a positional
model), without modifying or reloading any checkpoint weights.

The 1D encoder, learned weights, Turner parameters, small loop-length tables,
and native DP arithmetic retain FP32. Large CPU pair activations use FP16;
convolutions and linear layers compute FP32 tiles and store FP16 outputs.
This avoids slow CPU FP16 kernels with large convolution workspaces. Banded
normalization also computes statistics and first-order gradients in FP32
chunks, avoiding a full FP32 feature-map copy. The native
folding code reads FP16 scores and writes FP16 counts directly, including
strided arrays, without expanding or converting whole matrices to FP32.
On GPU, this option chooses the CPU score/count storage; use `--use-amp`
independently to enable GPU mixed-precision neural computation.

FP16 rounding can change scores and predicted structures, even for short
sequences; the exact short-sequence compatibility guarantee above applies
when comparing the same precision. CPU FP16 kernel performance depends on
the processor and PyTorch build and can be slower than FP32. Switching back
to FP32 restores the original computation.

## Training

MXfold2 can train its parameters from BPSEQ-formatted RNA sequences. You can also download the datasets used in our paper at [the release](https://github.com/mxfold/mxfold2/releases/tag/v0.2.0). 

    % mxfold2 train --model MixC --param model.pth --save-config model.conf data/TrainSetA.lst

You can specify a lot of model's hyper-parameters. See ``mxfold2 train --help``. In this example, the model's hyper-parameters and the trained parameters are saved in ``model.conf`` and ``model.pth``, respectively.

## Web server

A web server is working at https://ws.sato-lab.org/mxfold2/.


## References

* Sato, K., Akiyama, M., Sakakibara, Y.: RNA secondary structure prediction using deep learning with thermodynamic integration. *Nat Commun* **12**, 941 (2021). https://doi.org/10.1038/s41467-021-21194-4
