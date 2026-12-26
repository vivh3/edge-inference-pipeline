# Architecture

## The problem this system solves

The camera produces ~30 frames/second, and a multimodal model on an 8 GB
Jetson takes about six seconds per frame. The system is therefore overloaded
by a factor of 183 all the time, and the design treats that as normal.

The questions it has to answer are **which frames get served, how old the
answer is when it arrives, and what the consumer is told when something goes
wrong.** Making the model faster is a separate problem.

Everything was measured on a Jetson Orin Nano Super with JetPack 6.2 / L4T
36.4.3, in `nvpmodel` mode 0 (15W), with a camera delivering a measured 30.027
fps.

## Dataflow

```
  USB webcam  (measured 30.027 fps, not the 30 the descriptor claims)
      |
      |  capture thread: stamps trusted frame_id + monotonic capture_ts
      v
  admission policy         <-- LatestFrameBuffer: capacity 1, newest wins
      |                        (baselines: BoundedFifo, UnboundedFifo)
      |  ~~~ thread boundary: capture never blocks on inference ~~~
      v
  preprocess               <-- fixed resolution, fixed colour order, timed stage
      |
      v
  model inference          <-- untrusted; runs at whatever rate is sustainable
      |                        per-frame deadline enforced inside generation
      v
  schema validation        <-- 6-way failure taxonomy; no retries
      |
      v
  metadata attachment      <-- TRUSTED frame_id + 4 monotonic timestamps
      |
      v
  structured JSON output   <-- explicit unknown states, always well-formed
      |
      v
  consumer_node            <-- advisory state at 10 Hz. Logged, never actuated.

  telemetry taps: queue age, inference latency, post-processing, result age,
                  drop rate, invalid-output rate, extraction rate, RSS, power,
                  health state
```

## ROS 2 topology and QoS

The diagram above is the logical pipeline. When deployed it becomes four
nodes, and the two topics between them use opposite QoS settings.

```mermaid
flowchart LR
    cam["USB webcam<br/>30.027 fps measured"]
    cap["capture_node<br/>stamps frame_id<br/>+ capture_ts"]
    inf["inference_node<br/>admission -> model<br/>-> validation"]
    tel["telemetry_node<br/>CSV + summary<br/>per record"]
    con["consumer_node<br/>decides at 10 Hz<br/>proceed / hold / no_data"]
    mw(["middleware loss<br/>9.3% of frames"])
    pol(["policy drop<br/>99.4% of arrivals"])

    cam -->|"UVC, MJPG 640x480"| cap
    cap -->|"/frames · StampedFrame<br/>BEST_EFFORT · KEEP_LAST 1"| inf
    inf -->|"/perception · String JSON<br/>RELIABLE · KEEP_LAST 100"| tel
    inf -->|"/perception"| con
    con -->|"/advisory · String JSON"| out["advisory<br/>logged, not actuated"]
    cap -.->|"never arrive"| mw
    inf -.->|"admitted and discarded"| pol
```

| topic | reliability | depth | why |
| --- | --- | --- | --- |
| `/frames` | BEST_EFFORT | 1 | A stale frame has negative value, so losing one is the design rather than a cost. |
| `/perception` | RELIABLE | 100 | A lost *record* removes a sample from the distribution being measured. Results arrive every 6 s against a queue of 100, so reliability is free here. |

**A RELIABLE subscriber never connects to a BEST_EFFORT publisher.** The
profiles are incompatible, so the subscriber receives nothing while every
process looks healthy and `ros2 node list` shows both. `ros2 topic info -v`
prints each endpoint's profile and will show the mismatch.

**Losses are counted in two places.** Frames can be lost before they reach the
policy or dropped by it, and a single number would blame the middleware's
losses on a design decision.

The figures below are from the twelve-minute run on a representative scene, in
`results/sustained/`.

- **Middleware loss** is 9.3% and happens before the policy sees the frame.
  The board can't deserialise 30 x 921,600 bytes per second, so DDS drops
  some. The count comes from gaps in the trusted `frame_id` sequence, which is
  why the publisher stamps that field.
- **Policy drop** is 99.4% of what arrives. This is deliberate: the buffer
  holds one frame and the newest overwrites it.

**Every frame is accounted for.** At the last report, 1678 of 17998 stamped
frames had been lost, leaving 16320 arrivals. Of those, 16225 were dropped, 93
published and 2 were in flight, which adds up to 16320.

The middleware loss rate isn't stable. With no change in configuration it was
6.4% in the first minute, peaked near 29%, and settled at 9.3% as the process
warmed up. A figure taken from the first minute alone would have been wrong
fourfold.

## The consumer decides faster than results arrive

`consumer_node` applies the same idea as the admission policy at the other
end. Results arrive every ~6.4 s and it decides at 10 Hz, so **on 98% of ticks
there is nothing new** and all it can ask is how old the newest record is.

| decision | when |
| --- | --- |
| `proceed` | fresh, valid, `clear` with no obstacle |
| `hold` | stale, or unusable semantics, or an obstacle reported |
| `no_data` | nothing yet, or the last record aged past the limit |

A record can go stale without any new input, so the fallback runs on a timer.
A consumer that only re-evaluated on arrival would treat a six-second-old view
as current for as long as the engine stayed quiet, which brings back the
original problem one hop downstream.

**Staleness is checked before semantics.** Age comes from `capture_ts`, which
the capture node stamps and the model never touches, so the check works even
when everything downstream of the camera is suspect. The semantics are only
read once the record has passed it.

`hold` and `no_data` are separate because they have different causes: `hold`
means the system told us something, and `no_data` means it has stopped telling
us anything. The node reports the *time* spent in each state, since a count at
10 Hz would mostly measure the tick rate.

**It doesn't actuate anything.** The advisory is published and logged.
`proceed` is not a claim that anything is safe, and there is no interlock
behind it. The node is there because writing a consumer is how you find the
gaps in a contract.

## The trust boundary

The most important line in the system runs between `RawModelOutput` and
`PublishedResult` in `inference/record.py`.

**The model only emits semantic content.** It doesn't produce identifiers,
timestamps or confidence.

- **`frame_id` is trusted metadata.** The capture stage assigns it and it
  travels *alongside* the model, never *through* it. If the model supplied the
  identifier used for latency accounting, a hallucinated or mangled value
  would silently attach a result to the wrong capture. That would look like
  jitter, and it would be measured, plotted and believed.
- **Every timestamp comes from one monotonic clock** (`inference/clock.py`).
  Wall-clock time is recorded once per record for people to read and is never
  used in a calculation, because an NTP step during an inference could corrupt
  a duration or make it negative.
- **Confidence is not in the schema.** When a VLM emits `"confidence": "high"`
  it has produced a token with no calibrated probability behind it, and
  publishing it would invite a consumer to threshold on it. These keys are
  stripped and counted.

Validation sits on this boundary, and nothing downstream of
`inference/schema.py:validate` reads model text.

## Admission policy

This is different from **backpressure**, which slows the producer. A camera
delivers frames at its own rate whether or not anything is ready for them, so
all we can do is choose which to admit and which to discard. That is an
**admission and drop policy**.

There are three policies in `inference/buffer.py`. They share one interface,
so an experiment can swap them without changing anything else:

| policy | on overload | result age | drop rate |
|---|---|---|---|
| `latest` | newest frame evicts the pending one | ~ one service time | high, and rising with overload ratio |
| `fifo_bounded(n)` | tail-drop: the incoming frame is refused | saturates near `(n + 1) x service time` | high |
| `fifo_unbounded` | never drops | grows without bound | zero |

The design uses `latest`. A stale frame has **negative** value for this
workload, because the consumer can't tell a 3-second-old view from a current
one by reading the semantics. Discarding stale work is correct, and the high
drop rate that follows is expected, so it is reported as a headline number.

`fifo_unbounded` is a **pathological baseline** and is labelled that way
everywhere. It is the only configuration where "result age grows without
bound" is literally true. A bounded FIFO fills up and then drops, so its age
is capped by its capacity.

Queue *depth* isn't reported, because in a one-slot buffer it is always 0 or
1. Queue **age** is the useful quantity.

## Threading model

There are three threads, with no shared mutable state outside two locks:

- The **capture thread** acquires a frame, stamps it, calls `policy.offer()`
  and returns. It only does bounded work, and
  `test_capture_is_not_blocked_by_a_slow_engine` checks this.
- The **inference worker** runs `policy.take()` -> preprocess -> engine ->
  validate -> attach -> publish, one frame at a time. Concurrency wouldn't
  help, because a single model on a single GPU is the serial resource and
  overlapping calls would raise result age to gain throughput.
- The **watchdog** tracks the time since the last publish and sets a health
  state. It reports but doesn't restart anything, since an automatic restart
  would hide the failures this project is meant to show.

The worker survives anything that happens to one frame. An exception in the
consumer is isolated and counted, and a crash in our own stages publishes a
`pipeline_error` record. If the worker died on the first unexpected exception,
that would be the kind of silent failure the output contract is there to
prevent.

Capture and inference need separate threads. If they shared one, the camera
driver's buffering would become the queue and the admission policy would have
nothing left to decide.

## The three metrics

They all use one monotonic clock, are reported separately, and can be derived
from the four timestamps on every published record:

| metric | definition | what it tells you |
|---|---|---|
| queue age | `inference_start_ts - capture_ts` | waiting, plus this frame's preprocessing: where the admission policy shows up |
| preprocess | `preprocess_s` | broken out of queue age so it stays attributable |
| inference latency | `inference_end_ts - inference_start_ts` | model execution alone; should be roughly invariant to the admission policy |
| post-processing | `publish_ts - inference_end_ts` | validation, serialisation, publish |
| **result age** | `publish_ts - capture_ts` | **primary**: the only one a downstream consumer experiences |

The parts add up exactly: `result_age == queue_age + inference_latency +
post_processing`, which `tests/test_pipeline.py` asserts. Preprocessing runs
before the engine stamps its start, so it falls inside queue age and is also
reported on its own. Keeping it and post-processing separate means the data
could support a conclusion like "the bottleneck was JSON parsing, not the
model".

## Failure handling

There are six failure modes, and each one is a published outcome
(`inference/schema.py`):

| failure | trigger |
|---|---|
| `malformed_json` | no parseable JSON object in the response |
| `schema_violation` | parses, but missing keys / wrong types / values outside the closed vocabulary |
| `unusable_semantics` | individually legal values that contradict each other (`blocked` with no location, `clear` with a location, `unknown` with a location) |
| `inference_timeout` | exceeded the per-frame deadline |
| `engine_error` | the engine raised, OOMed, or died |
| `pipeline_error` | a stage around the engine raised; our bug, not the model's |

On any failure the pipeline **still publishes a record**, with the semantics
set to the explicit unknown state and a trusted `validation` block naming the
cause. The consumer always gets a well-formed record, and by reading
`validation.failure` it can tell "the model says it does not know" from "the
model produced garbage".

**Inference is never retried to get parseable output.** A retry would distort
the latency figures, because one published result would silently cover two or
three model calls, and it would hide a real deployment problem inside a
healthy-looking average. The invalid-output rate is its own metric, broken
down by failure kind, because "8% invalid" and "8% timeouts" need different
fixes.

There is one documented exception, which is *not* a retry. If the response has
a JSON object wrapped in prose or a ```` ```json ```` fence, the first
balanced top-level object is extracted. The model is still called exactly
once. The rate at which extraction was *needed* is reported separately, so a
prompt that doesn't hold the output format stays visible and isn't averaged
into "valid".

## Why a VLM at all

The VLM is a *representative slow semantic workload*, chosen because it is
expensive. I'm not proposing a generative model for real-time obstacle
detection. The README says more about this.

## Layering

```
inference/   stdlib-only, hardware-independent core; the argument lives here
telemetry/   measurement, also stdlib-only
tools/       experiments and plotting
ros2_ws/     integration plumbing (Gate 2), a thin wrapper over the above
```

Gate 2 is the project milestone for ROS 2 integration and the first end-to-end
run on the board.

Nothing in `inference/` or `telemetry/` imports ROS, CUDA or a camera driver
at module scope. This matters because it let the admission policy, output
contract, failure taxonomy and telemetry be built and tested on a laptop with
no accelerator, then ported unchanged.
