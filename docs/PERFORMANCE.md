# Performance: methodology and the bottleneck investigation

> Gates are the project's milestones. Gate 1 is the baseline measurement on
> hardware, Gate 2 is ROS 2 integration and an end-to-end run, and Gate 3 is
> the bottleneck investigation and sustained load.
> **Status: Gates 1-3 measured.** The overload comparison comes from the
> synthetic simulation and is labelled `SIMULATED` in its own summary files.
> Where a number was inferred and not measured, the page says so.

## Methodology (fixed before any number is recorded)

Everything below is held constant across every configuration being compared:
baseline, optimised, and each admission policy.

**Generation policy** (all in `inference/config.py`, so there is one file to
check for differences):

| held constant | value |
|---|---|
| prompt | frozen; SHA-256 prefix recorded in every run summary |
| image resolution | 448 x 448 |
| max new tokens | 48 |
| decoding | greedy (`do_sample=False`), seed 0 |
| warmup runs discarded | 5 |

Generative latency depends mostly on how many tokens come out. A configuration
that gives a longer answer looks slower, which is easy to mistake for a system
effect. Fixing the prompt, resolution, output length and decoding removes that
confound.

**Limit of the guarantee.** GPU execution isn't bit-deterministic even with
greedy decoding and a fixed seed, because reduction orders in fused kernels
vary between runs. Small differences in output are expected and don't
invalidate the timing work. What is controlled is output *length* and
generation policy.

**Warmup.** The first few invocations pay for lazy CUDA context creation,
kernel autotuning and allocator growth. Including them would add a long tail
that describes startup, so five runs are discarded before measuring
steady-state service time.

**Environment.** `nvpmodel` mode 0 (15W) on a Jetson Orin Nano Super with
JetPack 6.2 / L4T 36.4.3, held fixed for every measurement (see
`docs/SETUP-jetson.md`). Results from two power modes can't be compared.

**Clock.** Every duration uses one monotonic source (`inference/clock.py`).

## Performance budget

> Set from the Gate 1 baseline measurement, as planned, and not before.

I call this a *performance budget* or *project target* and never an SLO. A
service-level objective comes from system or user requirements, and these
numbers come from what the hardware turned out to be capable of. Measuring
first and then setting a defensible target is normal when there is no external
requirement, as long as it is labelled that way.

The budget comes from Gate 1: 6088 ms inference p50 on SmolVLM2-2.2B at 15W,
and 30% invalid output over the probe set as it then stood. Every target below
is what this board was measured doing, plus room for the pipeline around it.

| budget | target | derived from | met? |
|---|---|---|---|
| result age p50 | <= 6.5 s | 6.088 s inference + one 33 ms frame interval + preprocessing and publish, with margin | **met**, 6.464 s |
| result age p90 | <= 6.6 s | 6.117 s baseline p90 plus the same pipeline overhead | **met**, 6.485 s |
| invalid-output rate | <= 35% | measured 30%, with room for scenes the probe set does not cover | **met**, 10% over varied frames |
| sustained 10 min | no `stalled` or `engine_dead`, and result age p50 within 10% first minute vs last | thermal and memory behaviour are unmeasured over that span | **met**, 0.34% drift, `healthy` throughout |

The result-age figures are from the sustained run in `results/sustained/`,
with 94 records on a representative scene. The first end-to-end run, 29
records on a sparser scene, came in at 6.163 s and is described under Gate 2
below.

**The invalid-output rate is 10%**, from `results/probe-varied`. That is ten
frames captured with the camera moved between shots, with frame means from
94.7 to 174.1 and answers covering `clear`, `blocked/left` and
`blocked/front_left`. One frame failed, with `blocked` and
`obstacle_location: none`.

Four earlier readings each measured something narrower: 30% (original probe
set, pre-correction tool), 0% (sustained run, one live scene), 100% (camera
face down) and 0% (ten frames from a stationary camera with identical answers,
so n~=1 reported as n=10, which is the error `--probe-dir` exists to prevent).
Ten varied frames is still a small sample, but it is the first that measures
generalisation instead of repetition.

**The budget is stricter than the method would now give, and it was still
met.** It comes from the 6088 ms baseline, which used a sparse frame. The
representative-scene baseline is 6355 ms, and the same derivation would give
about 6.8 s. I kept the target at 6.5 s. Re-deriving it would turn a 36 ms
margin into a comfortable one, and although that would be accurate, it would
look the same as moving the goalpost after the result.

This table used to say 5.5 s, from a 4.930 s baseline, and Gate 2 missed it by
12%. That baseline measured an input the pipeline never produces (see below),
and the budget inherited the error. I restated it from the corrected
measurement and left the old number here, so it's clear the target wasn't
relaxed to fit the result.

There is no p99 target. Under this overload a ten-minute run publishes 94
results, fewer than the 100 samples a nearest-rank p99 needs to mean anything,
so p90 is the tail I commit to.

A 35% ceiling on invalid output may look like accepting failure, but it isn't
a quality goal. The model emits unusable semantics on 10% of varied frames,
and the system's job is to classify each one and keep it from being published
as perception. The budget is there to catch a *regression* in that rate, which
would mean something changed in preprocessing, the prompt or the model.
Lowering the number is a model problem and out of scope.

## Baseline (Gate 1, single image, no pipeline)

SmolVLM2-2.2B-Instruct at `482adb5`, float16, 15W, with one probe frame
repeated 20 times and 5 warmup runs discarded.

| metric | p50 | p90 | max |
|---|---|---|---|
| inference latency | 6088 ms | 6117 ms | 6119 ms |
| time to first token | not exposed by this runtime | | |

There is no p99 because the nearest-rank p99 of 20 samples is rank 20, the
maximum. Quoting it would present the slowest single run as a tail statistic.

**Scene content moves this number.** 6088 ms is for a sparse frame. The same
model on a representative scene takes 6355 ms and gives 22 output tokens
instead of 19 (`results/baseline/model-2.2b-split.json`). Generation latency
follows output length, and while the frozen policy fixes the prompt,
resolution, token cap, decoding and seed, it can't fix what the camera sees.

| baseline | p50 | tokens |
| --- | --- | --- |
| sparse frame | 6088 ms | 19 |
| representative scene | 6355 ms | 22 |

**This replaces an earlier 4930 ms.** The first version of
`tools/gate1_baseline.py` opened the probe frame with PIL and gave the model a
640x480 image. That skipped `Preprocessor`, and with it the 448x448 resolution
held constant everywhere else in this document. The pipeline feeds 448x448, so
the two were never measuring the same input. The 25% gap between them, which I
chased through three wrong hypotheses below, was a bug in the measuring tool.

The spread was the clue. The old run had a 6134 ms maximum against a 4930 ms
p50, and I wrote off that 1.2 s outlier as leftover warmup. But
`VlmEngine.warmup` feeds `_blank_image(448, 448)`, so warmup tuned for one
tensor shape, the measured runs arrived with another, and the first of them
paid the cost again. With both at 448x448 the outlier is gone, and p50 and max
are 31 ms apart across 20 runs. That the distribution tightened once the
inputs matched is independent evidence that the inputs were the problem.

Time to first token would separate prefill (vision encoding and prompt
processing, one pass) from decode (autoregressive, per token), which have
different costs and different fixes. `transformers.generate` doesn't expose it
without instrumenting the generation loop, and I had decided beforehand to
skip it if that was needed. Gate 3 gets the same split from baselines at
different output lengths.

## Overload behaviour

The comparison table is only in the README, so CI has one copy to check
against `results/simulated/` (`tools/check_readme_matches_results.py`). To
reproduce it:

```bash
python3 tools/run_overload_sim.py --duration 240 --latency 6.09 --sigma 0.02 --deadline 15
```

There is no p99, because with 39 published results the nearest-rank p99 is the
maximum, and quoting it would present the single slowest result as a tail
statistic. Under this much overload a run publishes few results by design, so
p90 and max are what the data supports.

The simulation paces itself with real sleeps, so it isn't bit-reproducible.
Rerunning it moves these figures by a millisecond or so, which is why the
table and the committed summaries are regenerated together and checked against
each other in CI.

Every captured frame is accounted for:
`dropped + published + still queued at stop` equals `captured` exactly for all
three policies. The summaries include the queue depth at stop so you can
check.

**I derived the bound before measuring it.** `fifo_bounded(8)` saturates near
`(capacity + 1) x service time`, because a frame admitted to a full queue
waits behind eight others and then pays for its own inference. That predicts 9
x 6.084 = 54.76 s, against a measured p50 of 54.798 s. Under `latest`, result
age is one service time plus one inter-frame interval: 6.117 s predicted,
6.123 s measured. Under `fifo_unbounded` it grows for as long as the run
continues. 40 results served back to back at 6.084 s each is 243 s of service,
and the 243.046 s maximum is the oldest surviving frame, which waited for the
whole run.

**What the claim covers.** "Result age grows without bound" is only true of
the *unbounded* FIFO. A bounded FIFO fills up and starts dropping, so its age
is capped by its capacity. The unbounded case is a deliberately pathological
baseline and is labelled as one.

The bounded comparison is the useful one. At this overload ratio both policies
drop ~99% of frames and publish about the same number of results, yet one
answers in 6.1 s and the other in 54.8 s. The difference comes from **which**
frames survive.

## Gate 2 end to end

The full graph (camera, ROS 2, admission policy, SmolVLM2-2.2B, validation,
JSON out) runs on the Jetson at a 99.4% policy drop rate under a 183x overload
ratio, with middleware loss counted separately at 9.3%.

Twenty-nine consecutive published records in steady state:

| stage | p50 | range |
| --- | --- | --- |
| queue age | 0.020 s | 0.009 - 0.094 s |
| of which preprocess | 0.004 s | 0.003 - 0.005 s |
| inference | 6.136 s | 6.081 - 6.286 s |
| post-processing | 0.001 s | |
| **result age** | **6.163 s** | 6.120 - 6.317 s |

That leaves 0.34 s of margin against the 6.5 s budget on this scene. The
sustained run below, on a richer scene, leaves 36 ms.

A queue age of 20 ms against a 33 ms frame interval shows latest-frame
admission working as designed: the newest frame is taken almost as soon as it
arrives, and preprocessing accounts for 4 ms of the wait.

Inference takes 6.136 s in the pipeline and 6.088 s standalone. The 0.8%
difference is the ROS hop and the per-frame preprocess, so the pipeline adds
almost nothing on top of the model.

### The 25% gap that turned out to be a tool bug

This section used to report a 25% unexplained slowdown: 6.136 s in the
pipeline against 4.930 s standalone, on every sample. I tested three
hypotheses and all of them were wrong.

**GIL contention.** `py-spy` showed the decode loop holding the GIL between
CUDA launches while the executor thread deserialised 30 x 921,600 bytes per
second in the same process. Halving the publish rate to 15 fps ruled this out,
because inference stayed at 6.10 s. (I briefly read `vmstat` showing five of
six cores idle as evidence against contention. It isn't, because a GIL-bound
process uses about one core, so that reading supported the hypothesis.)

**Memory pressure.** There was 451 MB available with the model resident, and
swap was in use. The distribution ruled this out, since paging wouldn't keep
29 consecutive samples inside a 200 ms band.

**Thermal throttling.** Reading the clock mid-run ruled this out: it was at
612 MHz, exactly the 15W ceiling.

The cause wasn't in either process. The baseline tool was measuring 640x480
while the pipeline measured 448x448, so 4.930 s was never comparable to
anything. Measured again through the same `Preprocessor`, the baseline is
6.088 s and the gap is 0.8%.

All three hypotheses were plausible and were ruled out correctly, but none
could have led to the answer, because the measuring tool had created the
discrepancy. It needed the same scrutiny as the system and didn't get any for
two days.

### Sustained load: 12.5 minutes, every budget row met

94 published records over 599.5 s of steady state, with the camera at 30 fps,
in `results/sustained/`.

| quantity | p50 | p90 | max | budget |
| --- | --- | --- | --- | --- |
| queue age | 0.019 s | 0.035 s | 0.301 s | |
| of which preprocess | 0.003 s | 0.004 s | 0.114 s | |
| inference | 6.438 s | 6.455 s | 6.649 s | |
| post-processing | 0.0006 s | 0.0007 s | 0.003 s | |
| **result age** | **6.464 s** | 6.485 s | 6.804 s | <= 6.5 / 6.6 s |
| consumer age | 6.474 s | 6.493 s | 6.831 s | |
| invalid output | 0.0% | | | <= 35% |
| available memory | 425.6 MB | | 418.3 MB min | |

Result age p50 went from 6.4438 s in the first minute to 6.4659 s in the last,
a drift of **0.34% against a 10% budget**. Health stayed `healthy` for the
whole run, with no `degraded` or `stalled`. Memory stayed between 418 and 433
MB.

**The pipeline costs 12 ms per cycle.** That is the median gap between one
inference ending and the next starting, against 6.438 s of inference, for a
99.8% duty cycle. It covers everything outside the model: queueing,
preprocessing, validation and publishing.

**Result age matches what a consumer sees.** `consumer_age`, measured from
capture to a separate subscriber process, is 10 ms (0.15%) above `result_age`,
which ends at publish inside the inference node. This was worth checking,
because the forward hop needed `array.array` to get from 173 ms to 0.9 ms, so
I couldn't assume the hop back was free.

### What the scene costs, and what that means for the budget

The first attempt at this run produced 94 records and **every one failed
validation**, because the camera was face down. The model was being asked
whether a path was clear while looking at a desk. Two independent readings
agreed: `telemetry_node` reported 100% invalid, and `inference_node` went
`degraded` at exactly the record where its 20-sample window filled.

With the camera pointed at a scene, the invalid rate is 0% and latency is
higher:

| | face down | real scene |
| --- | --- | --- |
| result age p50 | 6.182 s | 6.464 s |
| result age p90 | 6.202 s | 6.485 s |
| invalid output | 100% | 0% |

Generation latency depends mostly on output length, and a featureless surface
is quick to describe. **Scene content therefore affects latency, and the
frozen generation policy doesn't control it.** The policy fixes the prompt,
resolution, token cap, decoding and seed, but not what the camera sees.

That leaves 36 ms of margin on the p50 budget, and it raises a similar doubt
about how the budget was derived. The 6.088 s baseline was measured on
`probe_00.jpg`, a single still frame. Deriving a budget from one scene and
testing it against another is a less obvious version of comparing a 640x480
baseline with a 448x448 pipeline. The number stands because it was met, but
the next derivation should use a baseline over the whole probe set.

### The startup outlier

An earlier version of this section reported preprocessing at 2.818 s from a
single published record, and three rounds of investigation followed from n=1.
The distribution above shows 4 ms.

The outlier is real and reproducible: **the first published record of every
run** shows about 2.7 s of preprocessing. Paging and contention have nothing
to do with it. `Preprocessor.run` called `_resolve()` inside its timed region,
and `_resolve()` lazily does `import cv2`, which takes roughly 2.7 s on this
board because OpenCV's libraries are read off an SD card. A one-time library
load was being charged to a per-frame metric.

`py-spy` never saw it because a one-time cost is rarely sampled, and a
separate probe process measured 4 ms because it imported cv2 at module scope,
before any timing started.

`Pipeline.start` now warms the preprocessor along with the engine. The
engine's first invocations were already discarded for this reason, and the
preprocessor had the same kind of cost.

I took two lessons from this. One sample isn't a measurement, which is the
same mistake the p99 reporting had made an hour earlier. And a stage timer
that includes lazy initialisation will report startup as throughput, once, and
look convincing.

## The bottleneck investigation (Gate 3)

### Step 1: hypothesis, written down before profiling

Being wrong here would have been a good outcome and a good README section.
These are the candidates and what each would look like in a trace:

| candidate | signature in the trace |
|---|---|
| CPU preprocessing | large CPU-side NVTX `preprocess` range with the GPU idle |
| host-to-device transfer | memcpy H2D dominating, especially if synchronous |
| vision encoder (prefill) | one large fused block before any decode step |
| autoregressive decode | many small kernels, low occupancy, gaps between them |
| synchronisation stalls | GPU idle gaps aligned with CPU-side waits |
| memory pressure | allocator churn, swap, or throttling under sustained load |

### Evidence already available from the sustained run

`tegrastats` ran at 1 Hz across the 12.5-minute sustained run at 15W. The log
is `results/sustained/tegrastats-sustained.log`, summarised by
`tools/summarize_tegrastats.py`. The file holds four runs, because
`tegrastats --logfile` appends and I reused the filename. The tool splits on
the time gaps, and this is run 4. The busy window is the 534 samples above 50%
GPU, with one trimmed from each end of each stretch, because tegrastats
reports the mean over its interval and a sample across the boundary averages a
working GPU with an idle one.

| quantity | busy p50 | busy range | idle p50 |
| --- | --- | --- | --- |
| GPU utilisation | **99%** | 56 - 100% | 0% |
| GPU clock | 611 MHz | p10 611, the 15W ceiling | 305 MHz |
| EMC clock | 2133 MHz, its cap | pinned | 204 MHz |
| EMC utilisation | 55% | 29 - 68% | 23% |
| CPU, busiest core | 38% | 15 - 86% | 33% |
| CPU, summed over 6 cores | 77% | 25 - 144% | 93% |
| system RAM used | 7069 MB of 7620 | 6708 - 7076 | 3851 MB |
| swap used | 533 MB | 437 - 536 | 174 MB |
| tj | 62.8 C | 51.2 - 63.8 | 49.9 C |
| VDD_IN | 15.7 W | 11.7 - 17.2 | 6.0 W |

This replaces three jtop screenshots taken at arbitrary moments. A screenshot
can't show whether the clock *held*, which is what the table is for, and
nobody else can regenerate one.

The idle column describes weight loading, so it isn't what an idle board looks
like. 115 of the run's 152 sub-50% samples are one contiguous stretch at the
start, CPU-bound at a median 88% summed, with the GPU parked at 305 MHz and
the module drawing 6 W. That is why "idle" CPU is higher than busy CPU.

These are the busy samples averaged in two-minute blocks across the run
(`blocks` in `results/sustained/tegrastats.json`):

| from | samples | tj | GPU clock | RAM used | swap used | VDD_IN |
| --- | --- | --- | --- | --- | --- | --- |
| 0 s | 97 | 57.1 C | 610 MHz | 7043 MB | 526 MB | 15.6 W |
| 120 s | 104 | 61.8 C | 611 MHz | 7068 MB | 533 MB | 15.8 W |
| 240 s | 97 | 62.8 C | 611 MHz | 7068 MB | 533 MB | 15.8 W |
| 360 s | 104 | 63.1 C | 611 MHz | 7069 MB | 533 MB | 15.8 W |
| 480 s | 100 | 63.2 C | 611 MHz | 7069 MB | 533 MB | 15.8 W |
| 600 s | 32 | 63.4 C | 611 MHz | 7069 MB | 533 MB | 15.9 W |

The first block includes warmup, when temperature, memory and swap are still
rising to their working values.

An earlier version of this section made the end-to-end claim from the table
below, which compares the first ten samples of the longest uninterrupted busy
stretch with its last ten. That stretch is only 48 samples. The once-per-cycle
dips below 50% split the run into 33 stretches, so the comparison shows that
nothing moves within one and says nothing about what happens across them. The
tool now reports both.

| quantity | first | last | delta |
| --- | --- | --- | --- |
| tj | 62.9 C | 63.0 C | +0.1 |
| GPU clock | 611 MHz | 611 MHz | 0 |
| system RAM used | 7069 MB | 7068 MB | -1 |
| swap used | 533 MB | 533 MB | 0 |
| VDD_IN | 15.9 W | 15.8 W | -0.1 |

**Thermal throttling is ruled out, now over twelve minutes.** The clock's 10th
percentile is 611 MHz against a 612 MHz high. One sample in 534 dipped to 509
and the rest held, and every two-minute block averages 610 or 611 MHz. tj
climbs 4.7 C in the first two minutes and 0.6 C over the last six. It has
flattened but is still creeping up by 0.1 to 0.2 C per block at the end, at
63.4 C, and the part throttles at a far higher temperature. In an earlier
two-minute run tj was still climbing steeply at the end, and this document
limited the claim to that length.

The same evidence rules out memory: after the first block, RAM moves under 2
MB in eight minutes and swap doesn't move at all.

Host-to-device transfer and synchronisation stalls are ruled out too. Both
would show as GPU idle gaps aligned with CPU-side waits, and the GPU reads
90-100% in 550 of 752 samples.

**CPU preprocessing is only partly ruled out, and this is the open lead.** Our
`Preprocessor` is measured at 3 ms, so it isn't the cost. But
`inference_latency` is one number covering both the engine's `processor` call
(tokenisation and image tensor preparation, on the CPU) and `generate` (on the
GPU), and nothing separates them. The log suggests there is something there:

- A window below 90% GPU recurs every 6.4 s, once per inference cycle, with a
  mode of 6 s over 87 occurrences.
- The deeper sub-50% dips recur every 19 s. That is the beat between a 6.45 s
  cycle and 1 Hz sampling, so it doesn't indicate a three-cycle period.
- For a one-second window to average 51%, the non-GPU phase inside it must be
  at least 0.44 s. Against a 6.44 s cycle that is **roughly 7% of inference
  spent off the GPU**.

(The arithmetic in that last step was off: 1 - 0.51 is 0.49 s, which is 7.6%.
I left the figures as first written, because step 4 reports this estimate as
the 7% that turned out wrong and quotes the corrected 490 ms.)

7% inferred from 1 Hz aliasing only gives a direction. Stamping either side of
the processor call would measure it directly, takes two lines, and splits the
headline number into CPU and GPU parts. That is the same question I wanted
time to first token for, and it can be answered without fighting the runtime.
It is step 2, ahead of NVTX.

What is left is on-GPU work: prefill, decode, or both. The arithmetic says to
check prefill first. If decode were the whole cost, 6088 ms for 19 output
tokens would be 320 ms per token. Decode re-reads the weights once per token,
so 4.4 GB against this mode's memory bandwidth bounds a token well under 100
ms. Decode alone doesn't explain the measurement. SmolVLM also tiles an image
into many vision tokens, all of which are processed in one prefill pass.

**Hypothesis:** prefill (vision encoding plus prompt processing) takes more
time than decode. Time to first token separates them, which is why it is a
reported metric. If TTFT is a large fraction of 6088 ms, the places to look
for a fix are image tiling, resolution and the vision tower. If it is small,
decode is slower than bandwidth explains and the fix is in the generation
path.

I wrote this before profiling, and being wrong would have been a good outcome.

### Step 4: the hypothesis held

This didn't need a profiler. GPU time is linear in output length, so a
least-squares line through several baselines gives the per-token cost as its
slope and prefill as its intercept:

    generate = prefill + per_token x tokens

`tools/decompose_inference.py` does this, and refuses any pair whose model or
generation policy differs, a guard I added after the resolution mistake. All
three runs use the same model at `482adb5`, 448x448, greedy, seed 0, and only
the scene differs.

One of the three points is derived. `model-2.2b.json` was taken before the
baseline tool reported the CPU and GPU phases separately, so its GPU time is
its 6.088 s inference less the 0.2665 s processor phase measured in the varied
run, which the tool borrows from the first run that reports one. The processor
phase depends on resolution and prompt, which are both frozen, and the two
runs that do measure it differ by 2.4 ms.

| run | GPU time | tokens |
| --- | --- | --- |
| `model-2.2b.json` | 5.821 s | 19 |
| `model-2.2b-varied.json` | 5.897 s | 20 |
| `model-2.2b-split.json` | 6.091 s | 22 |

The result is **91.0 ms per output token**, against the "well under 100 ms"
that the bandwidth arithmetic above predicted before any of it was measured.
The residuals are +6, -9 and +3 ms on a 6 s quantity, so the line holds to
0.15%.

| stage | | share of 6.355 s |
| --- | --- | --- |
| processor, CPU | 0.267 s | 4.2% |
| **prefill, GPU** | **4.090 s** | **64.4%** |
| decode, GPU | 2.002 s | 31.5% |

Prefill dominates, as predicted. A fix would have to come from image tiling,
resolution or the vision tower. The generation path matters less, and the CPU
phase is worth 267 ms at most.

**Two points weren't enough, and the third showed it.** With only the 19- and
22-token runs this gave 89.1 ms and 65.0% prefill; with the 19- and 20-token
runs, 75.3 ms and 71.2%. Pairwise slopes across the three committed points are
75.3, 89.9 and 97.2 ms. Two points always fit a line exactly, so a two-point
estimate can't be checked, and the earlier version of this section noted that
caveat and then relied on the estimate anyway. The fit now uses every run and
prints residuals, so the output itself tests whether per-token cost is flat
over this range.

A profiler would still measure the split directly. This shows where to point
one, for the price of two stamps and two extra baselines.

**The 7% that was wrong.** I read the utilisation log as implying ~7% of
inference off the GPU, since a one-second window averaging 51% needs ~490 ms
of non-GPU time. Measured, it is 4.2%. I had assumed without saying so that
the GPU was saturated the rest of the time. It isn't, because decode's many
small kernels leave real gaps, so `GR3D_FREQ` sits below 100% even with no CPU
phase.

### Also worth recording

The GPU sits at exactly the 15W mode's 612 MHz ceiling and EMC at its cap, so
this measurement is clock-limited by a deliberate choice. Mode 1 (25W) offers
918 MHz and 3199 MHz. That is a different operating point, and switching to it
would invalidate every measurement taken so far. The figure should be read as
"6088 ms at 15W".

### Step 2: NVTX ranges

Optional, and skipped if the instrumentation is awkward. When it is cheap,
annotate `capture`, `admission`, `preprocess`, `model_invoke`, `generate`,
`parse` and `publish`. Without NVTX ranges an Nsight trace only shows kernels,
and the question is which *application stage* they belong to.

### Step 3: profile (not run)

I wanted a profiler to show how much of inference is prefill and how much is
decode, and the three baselines at different output lengths answered that
above, to residuals of 9 ms on a 6 s quantity. An Nsight trace would confirm
the split and break prefill down further. That would be worth doing if the
next step were optimising prefill, which it isn't (see step 5).

This was a decision and not an oversight: the measurement I needed was
available more cheaply.

### Step 5: the one change (deliberately not made)

**Change: none.**

The evidence says prefill is 64% of inference and that a fix would come from
image tiling, resolution or the vision tower. Each of those changes what the
model sees, so each would invalidate the frozen generation policy that every
number in this document depends on, and the comparison would have to be
rebuilt from the baseline up.

That is affordable, but all it would add is one more latency number. The
project's claim is that a system can stay responsive and honest when a learned
component can't keep up with its sensor. The admission policy, the failure
taxonomy, the loss accounting and a bottleneck investigation whose prediction
held already support that, and a 20% faster prefill wouldn't strengthen any of
it.

This is the Day 10 rule in practice: the investigation is compelling, and the
remaining time is better spent on communication. I'm writing it down because
"we ran out of time" and "we decided not to" look identical in a repository.

### Step 6: re-measure, identical methodology

There is nothing to re-measure, since step 5 made no change. For anyone who
does make one, the method is to keep the same power mode, generation policy,
warmup, duration and seed, and vary only that change.

### Step 7: sustained load

Twelve and a half minutes continuous at `nvpmodel` mode 0, logging clocks,
memory and power. The artifacts are in `results/sustained/` and the full
write-up is in the Gate 2 section above.

| quantity | value |
|---|---|
| duration | 599.5 s of steady state, 94 published records |
| result age p50, first minute vs last | 6.4438 s -> 6.4659 s, **0.34%** |
| clock throttling observed | none; p10 611 MHz against a 612 MHz ceiling |
| memory, two-minute blocks after warmup | 7068 MB used -> 7069 MB; swap 533 -> 533 MB |
| median / peak power | 15.51 W / 15.59 W from the rails; 15.7 / 17.2 W by tegrastats |
| health state transitions | none; `healthy` throughout |
| tj, two-minute blocks | 61.8 C -> 63.4 C from the second block to the last; +0.3 C over the final four minutes |

The two power figures differ because they measure different things.
`telemetry_node` reads the INA3221 `VDD_IN` rail once per published record,
while tegrastats averages over its own interval including the idle gaps. I
recorded both, because picking one would hide the difference.

## Day 10 rule

If the system runs and the bottleneck investigation is compelling, **stop
engineering.** The remaining days are better spent on communication than on
another optimisation.
