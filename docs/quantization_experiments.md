# Data-blind vector quantization: findings and experiments

**Question:** At a fixed number of bytes per document, should EasyTiger spend bits on more
coordinates or on more precision per coordinate?

**Working answer:** For independent Gaussian coordinates, 1024d × 1 bit and 512d × 2 bits
are nearly tied **when both sides are quantized and both are evaluated against the original
1024d neighbors**. With a high-precision query, the model favors 1024d × 1 bit. Equal storage
is not a general law of equal recall. The next question is whether the higher-dimensional
representation still wins on real embeddings after centering, accounting for metadata, and
measuring the cost of reranking.

Design for a mutable index: use fixed constants or statistics computed from the individual
vector. Allow residuals against an existing center, but avoid fitting additional parameters
that must be updated when clusters split, merge, or drift.

**First priority: TLVQ.** Can we skip iterative interval fitting without increasing the number
of full-vector reads needed at a given recall? Run the four TLVQ experiments below before the
broader codec comparisons. Treat error calibration and adaptive reranking as acceptance criteria
from the first run, not as a final tuning step.

## TLVQ: what changes and what stays the same

The [TLVQ codec](../vectors/src/lvq.rs) already separates interval selection, packing,
integer dot-product correction and statistical error estimation. The first prototype should
change only interval selection. Keep the 16-byte header, packing, distance units and original
(possibly centered) norms. In particular, do **not** replace TLVQ1 with a zero-threshold sign
quantizer or TLVQ2 with a fixed zero-centered codebook.

### Grid-only encoding still uses per-vector statistics

For each input $x$ (the residual if centered), compute the existing min, max, mean $\mu$,
population standard deviation $\sigma$ and squared norm. For 1, 2 and 4 bits, use the same
initial interval as [the scalar optimizer](../vectors/src/lvq/scalar.rs):

```text
h = MINIMUM_MSE_GRID[bits - 1].upper   # 0.798, 1.493, 2.514 respectively
lower = clamp(mean - h * std_dev, min, max)
upper = clamp(mean + h * std_dev, min, max)
```

Skip the initial loss evaluation and up to five refinement steps. Keep the constant-vector
path, round endpoints to f16 **before** assigning codes, then pack and accumulate the same
component sum and error statistics. Leave the 8-bit min/max path unchanged. For a symmetric
Gaussian, the initial 2-bit levels are approximately $\pm0.498\sigma$ and $\pm1.493\sigma$
around the mean. They retain about 88.12% of component variance versus 88.25% for nonuniform
Lloyd–Max. That makes the initial grid a strong baseline, not proof that fitting never helps.

### Why separate code assignment from score correction?

Write $y$ for the raw decoded vector and $e=x-y$. The current loss is
$\|e_\parallel\|^2+\lambda\|e_\perp\|^2$ with $\lambda=0.1$. It penalizes squared parallel
error ten times as heavily as squared perpendicular error. For **fixed** integer assignments,
let $z$ be the least-squares fit of offset and step to those codes. With unconstrained
endpoints and a nonzero projection, the anisotropic fit is just
$z/[\lambda+(1-\lambda)\cos^2(x,z)]$. It changes scale, not direction. Reassigning codes
after moving the endpoints can change direction. The question is whether that change helps
ranking once the scorer also compensates for parallel error.

The current signed header value and the corresponding signal multiplier are

$$
p_x=\frac{x^T(x-y)}{\|x\|^2},\qquad
 g_x=\frac{1}{1-p_x}=\frac{\|x\|^2}{x^Ty}.
$$

**Change the correction arithmetic before changing the representation.** `correct_dot_uint`
uses $1+p_q+p_v$, the first-order approximation to $g_q g_v$. The existing f16 field can
still store $p_x$; derive $g_x$ in FP32, caching the query factor. Apply the product to the
decoded dot only, not to the original norms in the distance formula. This restores the
parallel signal coefficient in exact arithmetic, not the exact dot product. With an exact
query the old rule leaves a signal coefficient $(1+p_v)(1-p_v)=1-p_v^2$. For the initial
Gaussian binary grid, $p_v\approx0.363$ leaves about **13% attenuation**; for two bits,
$p_v\approx0.119$ leaves about **1.4%**. A constant factor can hide in uncentered rankings
while still distorting residual distances and error estimates.

Keep $p_x$ on disk for the first comparison. Replacing it with $g_x$ would change the meaning
of existing bytes even at the same header length, and f16 near one may lose small corrections.
Benchmark a precomputed factor only as a separate, versioned alternative. Test zero inputs,
collapsed intervals, nonpositive or tiny $1-p_x$ after f16 rounding, and nonfinite scales.
For a zero input the dot contribution is zero. For an unusable nonzero reconstruction, count
fallbacks and retain the candidate for exact scoring rather than reporting zero uncertainty.

### Evidence so far

A standalone simulation of the scalar TLVQ2 algorithm used 100,000 normalized 512d Gaussian
documents, 128 FP32 queries and exhaustive search. It omitted f16 header rounding and integer
query conversion. The numbers below are **not Rust codec benchmarks**.

| Document interval | Mean squared cosine | Recall@100, first-order | Recall@100, reciprocal |
|---|---:|---:|---:|
| Current anisotropic fit, $\lambda=0.1$ | 87.30% | 53.43% | 53.46% |
| Initial grid only | 88.19% | 54.83% | 54.69% |
| MSE fit, $\lambda=1$ | 88.31% | 54.87% | 54.80% |

The grid-only run gained about 1.4 percentage points with the current scorer. The reciprocal
alone did not materially improve uncentered recall here. Neither result answers whether the
estimator is calibrated on real residuals or how much reranking is needed.

## Priority experiments: TLVQ

Use paired queries, identical IDs, fixed tie breaking and the same candidate sets. Start with
exhaustive scoring of 100k documents, the Gaussian control and at least 1,000 held-out real
queries per dataset. Include [DBpedia](../README.md) and a second embedding distribution.
Repeat with rotation off/on and with no center, a global center and frozen local assignments.
Record seeds, preprocessing, commit, CPU and actual bytes. Repeat randomized trials with at
least three seeds and report paired 95% bootstrap intervals over queries. Tune on a separate
split. Apply the same protocol to the follow-up studies.

### 1. Does interval refinement pay for itself?

Hold query encoding and scoring fixed while changing document interval selection. Start with
TLVQ2 to reproduce the pilot, then TLVQ1 and TLVQ4. Compare the initial grid with both the
current optimizer and MSE fitting. If fitting helps only on skewed, unrotated inputs or only
at one bit depth, keep it there rather than paying its cost on every encode and re-encode.

- Run zero refinement, the production baseline and a sweep of $\lambda$ over
  `0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0`. Grid-only is **not** the same as $\lambda=1$.
- Log accepted iterations, fraction of codes changed from initialization, squared cosine,
  signed $p_x$, relative perpendicular error, encoding time and recall@10/100. Check scalar,
  NEON and AVX-512 paths where available. Keep min/max-only TLVQ8 as a control.
- Compare finalists again under experiment 2's reciprocal correction. Record candidate depth
  and top-k misses throughout; do not choose an encoder on raw recall alone.

### 2. Can we correct parallel error without refitting the codes?

Score the **same packed codes** with no correction, the current additive approximation and
$g_qg_v$. Cross these scorers with grid-only, MSE and anisotropic assignments. This separates
the effect of choosing the bins from that of restoring scale. Include aligned pairs and merged
lists: nearly constant shrinkage on random pairs can otherwise obscure a meaningful score bias.

- Compare FP64 reference factors computed from the actual decoded vectors, FP32 reciprocals
  of the stored f16 terms, and optionally precomputed f16 factors. Measure projection error
  $x^T(g_xy-x)/\|x\|^2$, signed distance bias near rank k, tail error and cost per candidate.
- Verify old headers remain readable, compare ADC and SDC, and test zero, constant, narrow-range
  and outlier-heavy inputs. Track the worst denominator and fallback frequency. Keep unscaled
  decoding distinct from scoring. Feed the **post-correction** uncertainty into experiment 3.

### 3. Can calibrated error estimates reduce reranking on easy queries?

A useful error estimate should keep the queue short when the winners are well separated and
expand it when many candidates could cross the cutoff. Compare estimators on the same scored
candidates before changing traversal. A global coverage percentage is not sufficient: the
expensive mistake is excluding a true neighbor near rank k. Select the estimator by the reads
needed at matched recall, especially on hard queries and in the latency tail.

- **Scale consistently.** Start with the current `ErrorBoundTerms` estimate. For reciprocal
  scoring, replace each raw perpendicular norm by $E_x=|g_x|\|e_{x,\perp}\|$. The header
  stores a ratio; deserialization already restores the absolute norm. Do not multiply twice.
  For centered inputs $u=q-c$, $r=v-c$, the leading independent, isotropic dot-error model is
  $\sigma_{ip}^2=(E_u^2\|r\|^2+E_r^2\|u\|^2)/(d-1)$. Convert standard deviation to the
  scorer's distance units: multiply by 2 for squared L2 or 0.5 for EasyTiger `Dot`.
- **Test refinements separately.** Compare the scaled model with an alignment factor
  $1-\cos^2(u,r)$ on the leading variance. Use true cosine only as an offline control, then
  test a clipped estimate with a variance floor. Test the error–error interaction separately
  for low-bit queries. Shared quantizers can produce correlated errors; include identical and
  near-duplicate pairs. Track bias from first-order correction and clipping separately from
  random spread. These are statistical intervals, not guaranteed bounds.
- **Check calibration.** Log signed $(\hat d-d)/\hat\sigma$ and both tails at 1, 1.96 and 3
  standard deviations. Count zero-width misses separately. Compare all pairs, exact top-k,
  approximate candidates and the cutoff neighborhood. Bucket queries by the exact gap
  $d_{k+1}-d_k$ for analysis only, and by observed interval overlap for an online proxy.
- **Measure work.** Sweep `--z-score` over `0, 0.5, 1, 1.96, 3` and compare with fixed depths
  $k,2k,4k,8k$. In [SPANN](../src/spann/search.rs), the queue keeps the best upper bounds
  plus overlapping candidates, then a separate cap limits reranking. Start with a nonbinding
  cap, then vary it. Separate misses from unprobed lists, queue pruning and the cap. Report
  pre-cap depth, actual reads, p50/p95/p99 depth and latency, fraction of queries missing any
  true neighbor, and reads at 95%, 99% and 99.9% recall where attainable. Confirm savings on
  held-out queries at the same recall, including the smallest-gap bucket.

### 4. Is query preparation worth simplifying independently?

Freeze document bytes and vary only the query path. TLVQ1 already uses a 4-bit bit-plane
query and popcount; TLVQ2/4/8 use an 8-bit query. Compare optimized and grid-only 4-bit queries
against 8-bit min/max and an FP32 reference. A cheaper query matters most for short lists or
when each center needs a distinct residual query. Measure those cases separately from a single
query scorer reused across many lists.

- Time setup, bit-plane conversion, kernel work and reranking separately at 32, 256 and 4096
  documents per list and 1, 8 and 64 lists. Include the actual number of scorer constructions.
  The exhaustive centered harness prepares one per query/center; the current SPANN posting
  loop constructs a single scorer outside the list loop.
- Recheck experiment 3's calibration for each query precision. Choose on total latency and
  full-vector reads at matched recall, not integer dot-product throughput alone. Treat unsupported
  query/document combinations as benchmark prototypes, not existing CLI options.

**Decision rule:** prefer grid-only when it reduces encode or query cost without increasing
rerank reads or tail latency at the target recall. If the fitted interval wins, identify whether
it changed the ranking, improved calibration, or both. Keep the current on-disk representation
unless a measured benefit warrants a migration.

## What the Gaussian model predicts

Start with independent standard normal components and normalize each vector to unit length.
At high dimension, multiplying a component by $\sqrt d$ approximately restores unit variance.
Let $r_b=\operatorname{Corr}(X,Q_b(X))$ for a standard normal $X$ and a $b$-bit scalar
quantizer. For independent queries and documents, the correlation of the two dot products
factors into the query and document correlations. This gives a useful approximation:

$$
\rho \approx \sqrt{d/D}\,r_b r_p,\qquad
 d_{\mathrm{eff}} = D\rho^2 \approx d\,r_b^2 r_p^2.
$$

Here $D$ is the original dimension, $d$ is the number of retained coordinates, and $p$ is
query precision. This assumes an isotropic source and a coordinate subset, not a learned
projection. **Effective dimensions** here means the number of independent full-precision
coordinates explaining the same fraction of score variance. It is neither intrinsic dimension
nor a recall percentage.

- **SDC (symmetric distance computation):** use the same quantizer on both sides, giving
  $d_{\mathrm{eff}}\approx d r_b^4$.
- **ADC (asymmetric distance computation):** keep a full-precision query, giving
  $d_{\mathrm{eff}}\approx d r_b^2$. A higher-precision but still quantized query is an
  intermediate case. An ADC API need not use FP32 arithmetic internally.

For Gaussian Lloyd–Max scalar quantizers, with 128 bytes of **codes only**:

| Document bits | Dimensions | $r_b^2$ | SDC effective dimensions | FP32 ADC effective dimensions |
|---:|---:|---:|---:|---:|
| 1 | 1024 | 0.6366 | 415 | 652 |
| 2 | 512 | 0.8825 | 399 | 452 |
| 3 | 341 | 0.9655 | 318 | 329 |
| 4 | 256 | 0.9905 | 251 | 254 |
| 8 | 128 | ~1 | 128 | 128 |

One sign bit retains $2/\pi$ of component variance. Two bits nearly double the **squared
score correlation** in SDC, paying for half as many dimensions. They do not double it in
ADC. A Gaussian Lloyd–Max 4-bit query retains about 99% of the FP32-query effective dimensions,
**not necessarily 99% of its recall**. Test actual integer query kernels rather than assuming
they implement this quantizer.

For a learned 512d prefix, measure $F=\operatorname{Corr}(S_{512},S_{1024})^2$ using exact
scores. If projection and quantization losses approximately factor, 512d × 2 bits beats
1024d binary when $F$ exceeds **52% for SDC** or **72% for FP32 ADC**. These are testable
predictions, not guarantees about Matryoshka embeddings or tail rankings.

### Pilot results, not production benchmarks

The exploratory simulation used 100,000 Gaussian documents, 128 independent queries,
1024 dimensions, and exhaustive search. The 512d representation was the renormalized first
half. Documents were sign- or Lloyd–Max-quantized and reconstructions renormalized. These are
results from the discussion, not measurements of the Rust codecs.

| Document | Query | Recall@100 vs original 1024d | Recall@100 vs own exact dimensions |
|---|---|---:|---:|
| 1024d × 1 | SDC | 11.3% | 11.3% |
| 512d × 2 | SDC | 10.8% | 40.0% |
| 1024d × 1 | FP32 ADC | 24.9% | 24.9% |
| 512d × 2 | FP32 ADC | 13.4% | 54.9% |

Changing the reference changes the question. The first column of results measures total loss
from projection and quantization. The second isolates quantization loss. Neither measures
semantic relevance. Gaussian neighbors are statistical extremes, so low absolute recall is
unsurprising. For a sanity check, approximate standardized scores by correlated normals
$(S,\hat S)$ with correlation $\rho$. At $t=\Phi^{-1}(1-k/N)$, predicted overlap is
$P(\hat S>t\mid S>t)$. Check this approximation against actual top-k overlap, especially
when binary scores tie.

## Two-bit design choices

[QuIVer](../vectors/src/quiver.rs) splits magnitudes at their per-vector mean and stores the
mean magnitude on each side of that split. This is one centroid update for a fixed partition,
not a converged Lloyd–Max iteration. For standard Gaussian components:

| Quantity | QuIVer limit | Gaussian Lloyd–Max |
|---|---:|---:|
| Magnitude threshold | 0.797885 | 0.981599 |
| Weak / strong reconstruction | 0.3783 / 1.3658 | 0.4528 / 1.5104 |
| Fraction strong | 42.5% | 32.6% |
| Squared correlation | 0.8749 | 0.8825 |

Two small changes isolate **partition quality** from **the value of adaptive levels**:

1. Multiply the existing mean-absolute threshold by `1.230252`, or use `0.981599 * RMS(v)`.
   Keep both empirical means. The two thresholds agree asymptotically for Gaussian inputs,
   but the RMS is more sensitive to outliers.
2. Hold the threshold fixed and replace empirical levels with `[-3, -10, 3, 10]` in the
   current decode order. The Lloyd–Max magnitude ratio is 3.3359, close to 10/3. This permits
   a shared integer decode table. It does **not** eliminate the need to recover scale when
   scoring residuals.

For empirical means, $r^Tz=\|z\|^2$ exactly before rounding, where $r$ is the input and $z$
its reconstruction. Each group's signed dot product is its count times its squared mean
magnitude. This is a useful test invariant. It does not generally hold for fixed levels.

## Residuals and what a scalar buys

For document $v$, query $q$, and center $c$, set $r=v-c$ and $u=q-c$. With unit original
vectors, ranking by dot product is equivalent to ranking by increasing squared distance:

$$
\|q-v\|^2=\|u\|^2+\|r\|^2-2u^Tr.
$$

Keep the query norm term when merging across centers. Cosine between normalized residuals
is **not** the original cosine. A shared positive multiplier on the residual contribution
in $q^Tc+\alpha q^Tz$ cannot change rankings within one center, but can change the merged
ranking. This invariance does not automatically hold for the squared-distance formula.

For a nonzero reconstruction $z$, compare these choices for $\hat r=\alpha z$:

| Scale | Formula | Objective |
|---|---|---|
| Least squares | $r^Tz/\lVert z\rVert^2$ | Minimize reconstruction MSE |
| Norm matching | $\lVert r\rVert/\lVert z\rVert$ | Restore length, not direction |
| Signal preserving | $\lVert r\rVert^2/(r^Tz)$ | Make $\hat r-r$ orthogonal to $r$ when $r^Tz>0$ |

Distinguish variation in **original residual length** from variation in **relative norm
retention** after restoring the quantizer's input scale. In the uncentered 512d Gaussian pilot,
2-bit reconstructed norms had mean 0.9398 and standard deviation 0.0156. Norm matching moved
own-reference recall@100 from 39.66% to 39.97% for SDC and 54.84% to 54.91% for ADC.
This does not establish that storing original residual length is unimportant.

With exact residual norm metadata and reconstruction error $e=\hat r-r$, the dot-product
score error from the distance identity is $u^Te$, versus $q^Te$ for direct reconstruction.
Under isotropic error with equal covariance, the variance ratio is $\|q-c\|^2/\|q\|^2$.
Measure it: real error can be directional, and rounding the norm introduces another error.

**EasyTiger baselines:** [RSLM](../vectors/src/rslm.rs) already stores the original norm,
signal-preserving scale, and perpendicular error in 12 bytes. Its scorer uses the distance
identity; decoding instead matches norms. RSLM2A uses a 16-entry **2D** codebook, not a
scalar 2-bit quantizer. Current QuIVer stores two means and a count in 12 bytes and computes
cosine using an i8 query. At 512d both are 140 bytes before external padding, not 128. Dropping
RSLM's error metadata also changes what reranking policies are available.

## Follow-up experiments after TLVQ

### 5. Is the QuIVer threshold worth changing?

QuIVer assigns about 42% of Gaussian coordinates to the strong group, compared with 33% for
Lloyd–Max. Raising the threshold reserves the strong level for larger values, but it also puts
more moderately sized values in the weak group. Change only the split and let QuIVer recompute
both group means as usual. If the new split reduces reconstruction error but does not improve
rankings near the retrieval cutoff, there is little reason to change the encoder. If it helps
only after rotation, the choice of threshold should depend on whether rotation is enabled.

- Run current QuIVer, `1.230252 * mean(abs(v))`, and `0.981599 * RMS(v)` with empirical
  levels, identical query preparation, and no centering. Test Gaussian data, a heavy-tailed
  control (e.g. Student-t with 5 degrees of freedom), and the [DBpedia embeddings](../README.md).
  Repeat with rotation off and on.
- Record fraction strong, reconstruction cosine, score error near the exact top-100 boundary,
  recall@10/100 and encoding time. Include zero vectors, equal magnitudes and empty bins in tests.
- Compare against exact floating-point scoring of the same codes to separate threshold effects
  from i8 rounding and clipping. Keep the simpler threshold if gains disappear on real data.

### 6. Can a fixed table replace adaptive levels?

A shared 3:10 table could save two per-document magnitude loads and let the scorer reuse one
integer decode table across a list. Compare the empirical levels with fixed Gaussian levels
first to measure the cost of giving up per-vector adaptation. Then compare the Gaussian levels
with 3:10 to isolate the cost of rounding their ratio. Finally, vary query precision without
changing the document codes. The practical question is whether a 4-bit query can match the
FP32 query’s recall at the same rerank depth while reducing total scoring time, including
query setup on short lists.

- At the same RMS threshold, compare empirical means, exact fixed Gaussian levels, and 3:10.
  First compare normalized whole-vector scores, then residual scores with matched scale policies.
  Cross-check scalar and SIMD kernels. Count all metadata, including any norm needed by cosine.
- With identical document codes, compare FP32, i8, 4-bit and 2-bit queries. Include true SDC
  as a control where supported. Measure query setup separately from scoring short and long lists.
  Pick the cheapest query precision that meets the recall and rerank targets.

### 7. Which residual metadata earns its bytes?

A residual’s original length tells us how far a document lies from its center. A correction
factor tells us how quantization changed its contribution to the score. Test the value of
these two quantities separately by holding the codes fixed and changing what the scorer knows.
If storing the original length improves merged rankings but a per-vector correction adds little,
spend the bytes on length alone, provided the decoder can recover scale from it. Compare that
choice with a fitted per-center correction offline to quantify the benefit forgone by keeping
mutable clusters free of additional quantizer state.

- Freeze assignments for each trial: no center, global mean, then 64 and 256 centers. Compare
  direct reconstructed dot products with residual squared distance using the **same codes**.
  Use the current RSLM2A scorer as a separate baseline. Do not use residual cosine as a proxy.
- Compare fixed scale after undoing input normalization, least-squares, norm and signal scales.
  Charge any stored input scale. Compare FP32 and FP16 norm/scale fields, and a fixed-range
  8-bit squared norm where bounded. Test zero residuals and near-zero denominators explicitly.
- Log norm retention, angular alignment, correction factors, score bias and error variance by
  query-to-center distance. Compare within-list recall with merged recall. As an offline control
  only, fit one multiplier per center on a separate split to estimate what avoiding that state costs.
- Replay inserts, splits and reassignments. Track re-encodes and recall versus a fresh rebuild.
  No learned cluster corrections does not mean codes survive a change of residual origin.

### 8. Does the equal-byte hypothesis survive real embeddings?

Start with the original 128-byte comparison: 1024 binary coordinates versus 512 two-bit
coordinates. The Gaussian model predicts a near tie under SDC and a binary advantage under
ADC, but a trained prefix may concentrate enough useful information in its first 512 coordinates
to reverse that result. Compare each learned prefix with a random subset of the same size from
the same embeddings. Check whether the measured fraction of score variance retained predicts
which encoding wins, and whether that winner also retrieves more relevant documents once
metadata counts against the budget.

- Reproduce the pilot with seed `20260401` and repeat across seeds. Sweep 32/64/128/256-byte
  budgets with 1/2/4-bit documents, first code-only, then including actual headers and alignment.
  Use the largest supported dimension that fits; report it and skip unavailable dimensions.
- Compare random coordinate truncation with trained Matryoshka prefixes. Renormalize prefixes;
  rotate **after** prefix selection. Measure $F$ and test the predicted crossover points.
- Keep three separate evaluations: common original neighbors, own-dimension exact neighbors,
  and nDCG@10 on labeled queries (e.g. BEIR SciFact and NFCorpus). Report recall@10/100 and
  coverage of the exact top-k at candidate depths $k,2k,4k,8k$. Do not regenerate the common
  reference from each prefix.

### 9. Choose on end-to-end performance

A faster scoring kernel can still make searches slower if recovering the same neighbors requires
reading more full vectors from storage. Take the best two or three configurations into SPANN
and first score identical lists to isolate that tradeoff. Then let each configuration use its
own probe budget and rerank depth to reach the same recall target. Prefer the simplest format
that meets the latency, storage and update requirements, especially if its advantage persists
when the index no longer fits in cache.

- Hold probed lists fixed, then sweep probe budgets and rerank depth. Separate warm-cache and
  memory-constrained runs.
- At matched recall, report p50/p95 latency, candidates scored per second, full-vector reads,
  bytes per document and update cost.

## Running the existing tools

[Quantization commands](../et/src/quantization.rs) include `loss`, `distance-loss`, `cluster`,
`rotate` and exhaustive `recall`. Example uncentered baseline using unit-normalized BigANN f16
inputs and a matching exact neighbor file (u32 IDs):

```sh
cargo run --release -p et -- quantization -v docs.f16bin recall \
  --query-vectors queries.f16bin --neighbors exact.u32bin --recall-k 10 \
  --format tlvq2 --similarity dot --rotation-seed 0 --k-mult 1 --z-score 1.96

cargo bench -p vectors --bench coding
cargo bench -p vectors --bench distance
```

In [exhaustive recall](../et/src/quantization/recall.rs), compare truncated recall with
untruncated candidate coverage and the queue-depth percentiles. For fixed-depth controls use
`--z-score 0` and vary `--k-mult`. [Distance loss](../et/src/quantization/distance_loss.rs)
already reports aggregate coverage; add cutoff and difficulty slices for experiment 3.
SPANN uses `--posting-rerank-z-score` and `--posting-rerank-budget` instead. The interval,
correction and estimator variants above require experimental code paths.

Omit `--rotation-seed 0` to use the default seeded rotation. Use `--format rslm2a` for the
RSLM baseline. `--quantize-query` requests a symmetric scorer; [the dispatch code](../vectors/src/lib.rs)
does not provide one for QuIVer or RSLM. New thresholds, query bit widths and residual QuIVer
scorers are proposed experiments, not existing CLI flags. Distinguish exact scores computed
from stored f16 inputs from ground truth computed before conversion to f16.

## Reading list

1. [QuIVer](https://arxiv.org/abs/2605.02171) and [RSLM](https://arxiv.org/abs/2608.30384).
   Compare the papers linked by the codecs with the local scale, codebook and scoring choices.
2. Max, [Quantizing for Minimum Distortion](https://doi.org/10.1109/TIT.1960.1057548), and
   Lloyd, [Least Squares Quantization in PCM](https://doi.org/10.1109/TIT.1982.1056489).
   Derive the Gaussian thresholds and the conditional-mean identity.
3. [RaBitQ](https://arxiv.org/abs/2405.12497) and [TurboQuant](https://arxiv.org/abs/2504.19874).
   Study rotation, inner-product estimation and the distinction between reconstruction and bias.
4. Guo et al., [Accelerating Large-Scale Inference with Anisotropic Vector Quantization](https://proceedings.mlr.press/v119/guo20h.html).
   Why errors on high-scoring pairs can matter more than average reconstruction error.
5. [Locally adaptive vector quantization (LVQ)](https://arxiv.org/abs/2304.04759).
   Compare per-vector adaptation and metadata costs in a changing index.
6. [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) and
   [BEIR](https://arxiv.org/abs/2104.08663). Test useful information per prefix and relevance
   separately from nearest-neighbor fidelity.
