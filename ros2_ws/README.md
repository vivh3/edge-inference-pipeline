# ROS 2 workspace (Gate 2)

Gate 2 is the project milestone for ROS 2 integration and the first end-to-end
run on the board. Gate 1, mentioned below, was the baseline measurement on
hardware.

There are four nodes, built and run end to end on the Jetson, and the scope is
fixed so it doesn't quietly grow. The sections follow the order the work
happened in: what I measured before designing the layout, the QoS decision,
and what the first runs found.

ROS 2 Humble is used here as **integration plumbing plus one considered QoS
decision**, and I don't claim more than that. The real depth in ROS 2 is in
executors, lifecycle nodes, transforms, composition and DDS internals, and
none of them is used here.

## Measured before building anything

Two questions had to be answered before designing the node layout. I tested
both on the Jetson at 15W, headless, with ROS 2 Humble from apt.

**Can one interpreter hold rclpy, torch and cv2 together?** Yes.
`import rclpy, torch, cv2` works with `/opt/ros/humble/setup.bash` sourced and
the project venv (`--system-site-packages`) active. This wasn't a given,
because rclpy is built against system Python 3.10 and lives outside the venv
while torch lives inside it. If it had failed, `inference_node` couldn't have
subscribed to frames and run the model in one process, and the two would have
had to talk over DDS.

**What do the nodes cost?** 108 MB for four. Four `rclpy` nodes that only
construct and spin moved system memory from 403 MB to 511 MB used, or about 27
MB each.

Gate 1 measured 519 MB available with SmolVLM2-2.2B loaded. Four nodes, plus
cv2 in the capture node and some frame buffers, leaves roughly 350 MB. That is
tight and worth watching during the end-to-end run, but the 2.2B stays.

## The nodes

The nodes are thin wrappers over `inference/` and `telemetry/`, which hold all
the behaviour. A node does message conversion and little else.

| node | does |
|---|---|
| `capture_node` | wraps `inference.capture.WebcamSource`; stamps `frame_id` and `capture_ts`, publishes `/frames` |
| `inference_node` | wraps `inference.pipeline.Pipeline` (admission policy, engine, validation); publishes `/perception` and counts both kinds of loss |
| `telemetry_node` | subscribes to `/perception`; writes one CSV row per record and a summary |
| `consumer_node` | decides `proceed` / `hold` / `no_data` at 10 Hz from the newest record; publishes `/advisory`, actuates nothing |

The topology and QoS table are in
[`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

## The QoS decision

The question is whether ROS 2's `KEEP_LAST` with `depth=1`, plus a suitable
reliability setting, already implements part of the latest-frame behaviour
that `inference/buffer.py` implements in the application. I wanted to be able
to defend the answer in a sentence.

It should be something like: *"the camera publishes faster than inference
consumes; I chose these history and reliability semantics because stale sensor
data is less useful than dropped sensor data for this workload."*

An application-level buffer may still be needed because of how the executor
works. A single-threaded executor won't deliver a newer message while a
callback is running, so the newest frame can sit in the middleware queue
behind work in progress. If so, **say that and explain why**, which is a
better answer than claiming QoS alone solved it.

Limit this to a few hours. It is one decision, and a full DDS study is out of
scope.

## Deliberately excluded

Lifecycle nodes, node composition, custom executors, custom message types
beyond what the pipeline needs, and any second middleware configuration.

## Why there is a custom message

`StampedFrame` exists because two pieces of trusted metadata have no standard
field.

ROS 2 removed `Header.seq`, so there is nowhere to put the capture sequence
number. `header.stamp` carries the ROS clock, which is system time by default,
while every duration in this project is a difference of CLOCK_MONOTONIC
readings so that an NTP step during an inference can't corrupt a latency or
make it negative. `StampedFrame` therefore carries `frame_id` and
`capture_ts_monotonic` alongside the image, and fills `header` in the usual
way for tools that expect it.

This is the only custom message, and the exclusions above still hold.

## Build and run

`colcon` is not part of `ros-humble-ros-base`:

```bash
sudo apt install -y python3-colcon-common-extensions
```

**Build with the venv active, and source ROS before it.** `ament_python`
writes whichever `python3` is on PATH into each node's launcher shebang, and
only the venv's interpreter can see ROS, torch and the core together. The venv
was created with `--system-site-packages` for that reason. System Python has
no torch, which `inference_node` needs. If you build with the venv
deactivated, the launchers re-exec `/usr/bin/python3` and fail with
`No module named 'inference'`, whatever you activate afterwards.

```bash
cd ~/edge-inference-pipeline
source .venv/bin/activate
pip install -e .                      # makes inference/ and telemetry/ importable

source /opt/ros/humble/setup.bash     # ROS first
source .venv/bin/activate             # then the venv, so python3 resolves to it
cd ros2_ws
colcon build
source install/setup.bash

python3 -m edge_perception.capture_node
```

Run nodes with `python3 -m` and avoid `ros2 run`. `ament_python` takes each
launcher's shebang from the interpreter that built the package, and colcon
from apt runs under `/usr/bin/python3` whatever is active, so `ros2 run`
starts the node under an interpreter that can't see the venv. `python3 -m`
uses the active interpreter, which is the only one that sees ROS, torch and
the core.

If a build ever picked up the wrong interpreter, run
`rm -rf build install log` before rebuilding. The shebangs are written at
install time and aren't regenerated otherwise.

In a second shell, with the same setups sourced:

```bash
ros2 topic hz /frames          # should sit near the measured 30.027 fps
ros2 topic echo /frames --field frame_id --once
ros2 topic info /frames -v     # confirms the QoS actually in force
```

`ros2 topic hz` is the most useful check. The camera measured 30.027 fps in
Gate 1, so anything well below that means the publish path has become the
bottleneck.

## What the first run found

`capture_node` slowed the camera from 30.027 fps to 5.64. `frame_id` is what
made this visible, because a probe subscribed to `/frames` can compare how
many frames capture *published* with how many *arrived*. `ros2 topic hz` can't
do that, since it only sees what arrived.

Timing each stage of the sink put the cost somewhere I wouldn't have guessed:

| | before | after |
| --- | --- | --- |
| convert to `sensor_msgs/Image` | 173.2 ms | **0.9 ms** |
| publish | 0.3 ms | 1.0 ms |
| inter-frame interval | 176.7 ms | **33.3 ms** |
| effective capture rate | 5.64 fps | **30.03 fps** |

The theory that "27 MB/s is too much for the middleware" was plausible and
wrong by two orders of magnitude, since publishing cost 0.3 ms. The time was
going into a single assignment. rclpy's generated setter for a `uint8[]` field
returns early for an `array.array`, but otherwise validates every element in a
Python loop under `__debug__`, and a 640x480 bgr8 frame has 921,600 of them.

The node now uses 1.9 ms of a 33.3 ms frame budget. That interval is 30.03
fps, which matches the camera's measured 30.027 fps inside ROS.

This resembles the capture-buffer bug in Gate 1, where work in the wrong place
slowed capture and nothing reported it. I found both by comparing frames
published with frames delivered, and neither would have shown up in a test.

## The subscriber saturates before inference is added

This is with `capture_node` publishing at a steady 30 fps and a subscriber
that only increments a counter:

| elapsed | received | published | lost in the middleware | probe RSS |
| --- | --- | --- | --- | --- |
| 10 s | 273 | 297 | 8.4% | - |
| 30 s | 681 | 897 | 24.2% | 57 MB |
| 60 s | 1276 | 1797 | 29.0% | 57 MB |
| 70 s | 1530 | 2097 | 27.1% | - |

RSS is flat and the loss levels off near 28%, so this is CPU saturation and
there is no leak. Deserialising 30 x 921,600 bytes per second is more than six
A78 cores at 15W can do alongside the publisher. Capture itself stayed steady
at exactly 300 frames per 10 s throughout.

**Those 28% are lost silently.** Nothing in ROS counts them, and
`ros2 topic hz` would report a healthy-looking 21 Hz with no sign that 500
frames had vanished. Only `frame_id` shows it, by letting a subscriber compare
what was published with what arrived.

This affects the telemetry. Drop rate here is computed against frames
captured, and once capture and inference are separate processes, frames can
disappear before the admission policy sees them. `inference_node` therefore
reports two losses under two names: frames the middleware dropped, recovered
from gaps in `frame_id`, and frames the admission policy dropped on purpose. A
single number would blame the middleware's losses on a design decision.

Whether to reduce the 28% is a separate question. Under overload
`inference_node` drops ~99% of frames by design, so middleware loss may not
affect the result. It should be measured in place before anyone optimises it.

## What to watch next

A 640x480 bgr8 frame is 921,600 bytes, so 30 fps is about 27 MB/s through the
middleware. On one host that should go through shared memory and skip the
network stack, but I haven't verified it. If `ros2 topic hz` comes in low, the
obvious next experiment is to publish compressed frames and decode them in the
subscriber, which would also move the JPEG decode cost from `capture_node`
into the node that already does the preprocessing.

Four empty nodes measured 108 MB, leaving roughly 350 MB with the 2.2B model
loaded. `capture_node` holds cv2 and frame buffers on top of that, so watch
`jtop` during the first end-to-end run.
