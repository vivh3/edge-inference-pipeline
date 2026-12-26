# Edge Multimodal Perception on Constrained Robotics Compute

A perception pipeline for a vision-language model that is much slower than the
camera feeding it.

The camera gives 30 frames a second. SmolVLM2 2.2B, running on an 8 GB Jetson
Orin Nano Super, takes about six seconds to answer for one of them, so the
system is permanently overloaded by a factor of 183. This project is about how
to handle that: which frames to use, how old each answer is by the time it
arrives, and what to report when the model gets it wrong.

https://github.com/user-attachments/assets/32bd4b1f-f9e8-415e-b143-26a3918eb061

The live camera is at the top, and each line below it is one answer.
`if queued (calc.)` is calculated from the real publish times; there is no
second pipeline running.

I picked a slow model on purpose, as a stand-in for any expensive step a robot
runs now and then. For spotting obstacles, a small detector would do better.
This is a two-week personal project in Python and ROS 2, tagged `v0.1`, and it
isn't meant as a benchmark.

## What it does

- **Uses the newest frame and drops the rest.** You can't slow a camera down,
  so the only thing to decide is which frames to take. An old answer is worse
  than none, because nothing in "path clear" says how old the view was.
- **Attaches its own metadata.** Every answer carries a frame id and four
  timestamps from one monotonic clock, and the model never touches any of
  them. The model isn't allowed to report confidence, since the word "high"
  doesn't amount to a probability.
- **Names every failure.** There are six kinds: `malformed_json`,
  `schema_violation`, `unusable_semantics`, `inference_timeout`,
  `engine_error` and `pipeline_error`. Each is published as an explicit
  `unknown` along with its cause, and nothing is retried.
- **Counts two kinds of loss separately:** frames lost in the middleware, and
  frames the policy dropped on purpose.
- **Checks age before content.** The consumer runs on a timer and falls back
  when its newest answer gets too old, even if nothing new has arrived.

Here is a real record from the demo run. The model contradicted itself, so the
answer is published as `unknown` with the cause named, and the frame id and
times are still intact:

```json
{
  "frame_id": 7625,
  "capture_ts": 52621.484, "inference_start_ts": 52621.519,
  "inference_end_ts": 52627.405, "publish_ts": 52627.406,
  "semantic": { "path_status": "unknown", "obstacle_location": "unknown" },
  "validation": { "ok": false, "failure": "unusable_semantics" }
}
```

## Results

The main metric is **result age**, the time from capturing a frame to
publishing its answer, because that is the delay a consumer sees.

I ran three admission policies under the same overload for 240 s each:

| policy | captured | published | drop rate | result age p50 | p90 | max |
|---|---|---|---|---|---|---|
| `latest` | 7155 | 39 | 99.4% | **6.123 s** | 6.361 s | 7.919 s |
| `fifo_bounded(8)` | 7198 | 40 | 99.3% | 54.798 s | 55.185 s | 55.354 s |
| `fifo_unbounded` | 7198 | 40 | 0.0% | 121.312 s | 218.572 s | 243.046 s |

These figures are `SIMULATED`: the policy code is real, but the engine is a
stand-in set to the 6.09 s I measured on the board. `latest` and the bounded
queue both drop about 99% of frames and publish about the same number of
answers, yet one gives answers that are 6 s old and the other 55 s. I had
worked out both ages on paper before the run, as 6.117 s and 54.76 s. Every
captured frame is accounted for exactly. I don't quote a p99, because below
100 samples it is just the maximum.

```bash
python3 tools/run_overload_sim.py --duration 240 --latency 6.09 --sigma 0.02 --deadline 15
```

Measured on the Jetson over ten minutes, with 94 answers:

| | measured | budget |
|---|---|---|
| result age p50 | **6.464 s** | 6.5 s |
| result age p90 | 6.485 s | 6.6 s |
| drift, first minute to last | 0.34% | 10% |
| invalid output | 10% of ten varied frames | 35% |
| frames dropped by the policy | 99.4% of those that arrived | |
| frames lost in the middleware | 9.3%, counted separately | |
| pipeline overhead | 12 ms per 6.4 s cycle | |

The targets are a budget based on what I measured the board doing. They don't
come from a requirement, so I don't call them an SLO. What the camera sees
also affects latency: the model took 6.09 s on a sparse frame and 6.36 s on a
busier one, which gets a longer answer.

I worked out where the six seconds go from three baselines, without a
profiler:

| stage | time | share |
|---|---|---|
| processor, CPU | 0.267 s | 4.2% |
| **prefill, GPU** | **4.090 s** | **64.4%** |
| decode, GPU | 2.002 s | 31.5% |

I had written down beforehand that prefill would dominate, and it did. I
didn't optimise anything, because every fix for prefill changes what the model
sees and would undo the fixed settings the other numbers depend on.

The most useful bug was one that made the pipeline look 25% slower than the
standalone baseline. I tested three explanations and ruled them all out before
finding that the baseline tool was feeding the model a 640x480 image while the
pipeline fed it 448x448. Measured the same way, the gap is 0.8%.
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) covers the method and the other
wrong turns.

## Architecture

```mermaid
flowchart LR
    cam["USB webcam<br/>30 fps"]
    cap["capture_node<br/>stamps frame id<br/>+ capture time<br/>(trusted)"]
    inf["inference_node<br/>newest frame wins<br/>model, about 6.4 s (untrusted)<br/>validation, six failure kinds<br/>attaches metadata (trusted)"]
    tel["telemetry_node<br/>CSV + summary"]
    con["consumer_node<br/>proceed / hold / no_data<br/>at 10 Hz, nothing actuated"]
    mw(["lost in the middleware<br/>9.3% of frames"])
    pol(["dropped by the policy<br/>99.4% of arrivals"])

    cam --> cap
    cap -->|"/frames<br/>best-effort, depth 1"| inf
    inf -->|"/perception<br/>reliable, depth 100"| tel
    inf -->|"/perception"| con
    cap -.-> mw
    inf -.-> pol
```

There are four ROS 2 nodes around a plain-Python core. `/frames` is
best-effort because losing a stale frame is fine here, while `/perception` is
reliable because a lost answer would skew the statistics.
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) has the details.

## Run it

The core only needs Python 3.10+. You don't need a GPU, a camera or ROS.

```bash
git clone https://github.com/vivh3/edge-inference-pipeline.git
cd edge-inference-pipeline

python3 tools/run_overload_sim.py --duration 12 --latency 0.4    # quick look
pip install -e '.[dev]' && python3 -m pytest tests/ -q           # tests
```

On a Jetson, start with [`docs/SETUP-jetson.md`](docs/SETUP-jetson.md).

## Where things are

```
inference/   the core: admission policies, output contract, pipeline
telemetry/   metrics and CSV/JSON output
tools/       one script per measurement
ros2_ws/     four thin ROS 2 nodes over the core
tests/       the contract, the policies, the failure paths
results/     committed measurements; demo/ holds two terminal recordings
docs/        ARCHITECTURE, PERFORMANCE, SETUP-jetson, DEMO, LIMITATIONS
```

CI runs the tests and the simulation from a fresh clone, and fails if the
numbers on this page drift from the files in `results/`.

## Versions

| component | version |
|---|---|
| Python (core) | 3.10+, standard library only |
| JetPack / L4T | 6.2 / R36.4.3 |
| model id + revision/SHA | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` @ `482adb5` |
| model licence | Apache 2.0, [model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) |
| inference runtime | PyTorch 2.8.0, transformers 5.18.0 |
| baseline inference latency | 6088 ms p50, 6119 ms max (15W, float16) |
| overload ratio, measured | 183x against a 33.3 ms frame period |
| ROS 2 | Humble (Gate 2: ROS 2 integration on the board) |
| power profile | `nvpmodel` mode 0 (15W), held for every measurement |
| camera | j5create JVCU100, MJPG 640x480, measured 30.027 fps |

## Limits

The system isn't real-time and isn't a safety function, and the policy
comparison is simulated. The invalid-output rate comes from only ten frames.
The ROS 2 side is plumbing plus one QoS decision.
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) has the full list, along with
what would have to exist before output like this could move an actuator.

## How this was built

I designed the system, ran every measurement on a Jetson Orin Nano Super and
wrote the analysis, using Claude Code as a coding assistant.

## Licence

MIT, see [`LICENSE`](LICENSE). The model weights are Apache 2.0.
