# Demo: what to record and what each shot should show

The video has one job, which is to show that:

> **A well-engineered system stays responsive and honest when an expensive
> learned component cannot keep pace with its sensor.**

Every shot below should support part of that sentence. Cut any shot that only
shows the thing working.

Aim for **90 seconds** after the edit. It doesn't need narration, because the
terminal output is enough. The raw recordings run to about seven minutes,
mostly shot 2 waiting for a queue to fill, which the edit speeds up.

---

## Install once

```bash
sudo apt install -y asciinema tmux
```

Record the terminal as text instead of filming a monitor. A cast stays legible
at any size, is only kilobytes, can be diffed, and lets a reader replay it at
their own speed and copy lines out of it.

---

# Recording 1: shots 1 and 2 (about 4.5 min raw)

This needs one pane and no hardware, only Python 3.10+ and pytest 7 or newer.
On the Jetson, use the venv, because apt's pytest is 6.2.5 and fails on
import.

**1.** Set up the shell and start the recording:

```bash
cd ~/edge-inference-pipeline && source env.sh
mkdir -p results/demo
export PS1='$ '
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cd /tmp && rm -rf demo-clone
tput cols; tput lines      # want at least 120 and 36; resize the window if not
asciinema rec ~/edge-inference-pipeline/results/demo/core.cast
```

The recording takes the size of the terminal it starts in. apt's asciinema on
JetPack is 2.1.0, which has no `--cols` or `--rows`, so size the window first.

`PYTEST_DISABLE_PLUGIN_AUTOLOAD` is needed because `env.sh` sources ROS, and
ROS Humble ships a pytest plugin, `launch_testing`, written for an older hook
signature than pytest 9 accepts. With it on the path, pytest stops before
collecting anything. The tests don't use plugins, so turning autoload off
costs nothing and the command in the shot stays a plain `pytest -q`.

`PS1` is reset because the recording captures the prompt, and the default one
shows the username and hostname. asciinema starts a new shell that brings the
default prompt back, so the first line to type in the recording is:

```bash
export PS1='$ ' && clear
```

`clear` hides the old prompt on screen but the cast still contains it, so I
trimmed the committed `core.cast` to start at the `clear` and end 4 s after
the table. Check any cast before committing it:

```bash
grep -c "$USER@" ~/edge-inference-pipeline/results/demo/core.cast    # want 0
```

**2.** For shot 1, type this and let it finish (about 12 s):

```bash
git clone --depth 1 https://github.com/vivh3/edge-inference-pipeline demo-clone
cd demo-clone && python3 -m pytest -q
```

Wait for the `passed` line, which says 133 in the committed recording. The
shot shows the tests passing with no accelerator, no ROS and no model
download. Don't scroll.

**3.** For shot 2, type this and let it finish (about 4 min; speed it up in
the edit):

```bash
python3 tools/run_overload_sim.py --policies latest fifo_bounded \
    --duration 120 --latency 6.09 --sigma 0.02 --deadline 15
```

This runs two policies for 120 s each. It has to be that long because an
8-deep queue takes nine service times, or 55 s, to fill, and until then a
bounded FIFO looks like an unbounded one. A 30 s run prints 18 s for
`fifo_bounded`, and the caption below wouldn't match the screen.

**4.** When the table prints, wait 4 s on it, then stop with `Ctrl-D`. Wait
for `asciinema: recording finished`, because anything typed before that still
goes into the cast.

Leave the keyboard alone while the simulation runs, since stray keys are
recorded.

**What to caption in the edit.** Skip the drop rate, since both policies drop
~99%. The point to make is that `latest` answers in 6.1 s and `fifo_bounded`
in 55 s while publishing the same number of results, and that *the difference
is which frames survive*. Also caption `SIMULATED`, because the engine is
synthetic and the policies are real. Quote the figures the recording shows;
the README's 54.798 s is from the 240 s run.

---

# Recording 2: shots 3, 4 and 5 (about 2 min raw)

This one is on the Jetson. The model takes ~100 s to load, so **warm the graph
first and record an attach**. That way the recording never waits for a load.

Open two terminals on the board. One will be recorded. The other is for
watching the pipeline while you move the camera.

### Before recording: start the graph

**1.** Start five stacked panes and the four nodes. Run this outside tmux:

```bash
cd ~/edge-inference-pipeline
tput cols; tput lines      # want at least 160 and 48
R='cd ~/edge-inference-pipeline && source env.sh && export PS1="$ " && clear && cd ros2_ws'
tmux new-session -d -s demo
for i in 1 2 3 4; do tmux split-window -t demo; tmux select-layout -t demo even-vertical; done
tmux send-keys -t demo.0 "$R && python3 -m edge_perception.telemetry_node --ros-args -p out_dir:=$HOME/edge-inference-pipeline/results/demo" Enter
tmux send-keys -t demo.1 "$R && python3 -m edge_perception.capture_node" Enter
tmux send-keys -t demo.2 "$R && python3 -m edge_perception.inference_node --ros-args -p use_mock_engine:=false" Enter
tmux send-keys -t demo.3 "$R && python3 -m edge_perception.consumer_node --ros-args -p stale_after_s:=13.5 -p no_data_after_s:=20.0" Enter
tmux send-keys -t demo.4 "$R && ros2 topic list > /dev/null; clear" Enter
```

From top to bottom the panes are telemetry (0), capture (1), inference (2),
consumer (3) and a spare (4) for the two commands typed during the recording.
They are stacked at full width because the report lines are about 150
characters long.

Always set `out_dir` on the telemetry node. It defaults to
`results/sustained`, so a demo run would overwrite the committed Gate 2 data.
(Gate 2 is the project milestone where the pipeline first ran end to end in
ROS 2 on the board.)

The stale limit is 13.5 s because of how old a record gets in normal
operation. It arrives 6.5 s old and the next one lands 6.45 s later, so every
record reaches about 12.9 s before it is replaced. With a lower limit, the
consumer would sit in `hold` for part of every cycle on a healthy pipeline,
which would hide the scene-driven transition in shot 3.

`ros2 topic list` in the spare pane starts the ROS command-line daemon. The
first `ros2` command in a session can run before the daemon has found the
topics, and then prints `does not appear to be published yet`. Running one
beforehand keeps that out of shot 4.

**2.** Watch the answers arrive in the second terminal:

```bash
tail -f ~/edge-inference-pipeline/results/demo/results.csv | cut -d, -f2,16,17,20,21
```

There is one line per result: time, valid, failure kind, `path_status`,
`obstacle_location`. Nothing prints until the model has loaded.

**3.** Find three camera positions and remember them:

| position | reads as | what worked here |
|---|---|---|
| clear | `True,none,clear,none` | open floor, nothing near the frame edges |
| blocked | `True,none,blocked,<where>` | a view with an object at one side |
| unusable | `False,unusable_semantics` | camera face down on the desk |

Hold each view for three lines before judging it, because the first line after
a move usually describes the old view. An object held close to the lens
doesn't read as an obstacle; the model called that `clear`.

**4.** Leave the camera on clear, wait for the consumer to report `proceed`,
and type the shot 4 command into the spare pane without running it:

```bash
tmux send-keys -t demo.4 "ros2 topic echo /perception --once --full-length"
tmux select-pane -t demo.4
```

Without `--full-length`, `ros2 topic echo` cuts the record off before the
`validation` block, which is the part this shot needs.

### Now record

Every answer lands 7 to 13 s after the camera moves, because the inference in
flight has to finish before the next one runs. Move the camera, keep still,
and wait for the line in the second terminal or the consumer pane before
moving again.

**5.** Start the recording in the first terminal:

```bash
asciinema rec -c "tmux attach -t demo" ~/edge-inference-pipeline/results/demo/graph.cast
```

Recording the attach keeps the shell prompt out of the cast, and the recording
ends when you detach.

**6. Shot 3.** Don't type anything. Wait for a new `records=` line in the
telemetry pane, which reports every 30 s. Then turn the camera to the blocked
position, wait for `proceed -> hold` in the consumer pane, turn it back, and
wait for `hold -> proceed`.

What the frame contains and what to caption:

| pane | the number |
|---|---|
| capture | `camera negotiated` at 30 fps, the rate the sensor offers |
| inference | `policy_dropped` past 98%, `middleware_lost` reported **separately**, `health=healthy` |
| telemetry | `result_age p50` flat **while the drop rate climbs**: 6.2 s in the committed take, 6.46 s on the richer scene of the sustained run |
| consumer | `proceed` / `hold` following the scene |

Caption the 183x overload, the two named losses, and result age staying near
one service time. Together they show the responsiveness claim.

**7. Shot 4.** Lay the camera face down. Wait for two
`False,unusable_semantics` lines in the second terminal, then press `Enter` in
the recorded window. The spare pane prints the next record in full:

```
"semantic": {"path_status": "unknown", "obstacle_location": "unknown"},
"validation": {"ok": false, "failure": "unusable_semantics", ...}
```

and the consumer pane shows `proceed -> hold: semantics unusable`. The model
contradicted itself, and the system published an explicit unknown, named the
cause, and kept the trusted `frame_id` and timestamps with it.

Caption that 10% of varied frames do this. **Most demos skip this shot.**

**8. Shot 5.** Point the camera back at clear and wait for `-> proceed`. Then
type this in the spare pane, press `Enter`, and don't touch anything for ~20
s:

```bash
pkill -9 -f edge_perception.inference_node
```

The inference pane prints `Killed`. The consumer pane then prints these two
lines, with nothing arriving to cause either:

```
proceed -> hold: last result 13.6s old, not a current view
hold -> no_data: last result 20.1s old, past the 20s limit
```

The ages land within a tick of the limits because the consumer decides at 10
Hz. The first line comes 1 to 7 s after the kill, depending on how old the
last record already was.

The consumer aged out its own last record. One that only re-evaluated on
arrival would still be reporting `proceed`.

Use the kill command, because `Ctrl-C` in the inference pane interrupts it
mid-inference and ends in a traceback and `Aborted (core dumped)`, which looks
like a crash.

Caption that the limits are 13.5 s and 20 s for the shot and that the defaults
are 13 s and 30 s. Thirty seconds of nothing is too long for a ninety-second
video, but it shouldn't imply that the defaults were recorded.

**9.** Detach to stop. The recording ends with it:

```
Ctrl-B d
```

Then run `tmux kill-session -t demo` to stop the nodes.

---

# Recording 3: the rig (30 s, phone)

Film the camera, the Jetson, and whatever the camera is pointed at. This is
the only shot of hardware. Shoot it last, once you know which scene shots 3
and 4 used, so the cut matches.

---

## Afterwards

```bash
cd ~/edge-inference-pipeline
git add results/demo/core.cast results/demo/graph.cast
git commit -m "Demo recordings"
```

Commit the `.cast` files. They are text, they can be diffed, and anyone can
replay them at their own speed. `.gitignore` keeps everything else out of
`results/demo/`, including the telemetry CSV the demo run writes there and
anything dropped in by hand. The phone video from recording 3 shows a room, so
it stays out of the repository for the same reason the probe frames do.

For something to embed in the README, `asciinema upload <file>.cast` gives a
link. You can also install [`agg`](https://github.com/asciinema/agg), which
isn't part of the `asciinema` package, and convert the cast:

```bash
agg results/demo/graph.cast results/demo/graph.gif
```

A gif is for the video edit and the README, and is the only other file type
`.gitignore` lets through. The `.cast` is the artifact to keep.

### If a shot goes wrong

Shots 1 and 4 can be repeated immediately, and shot 2 costs four minutes. Shot
5 kills the engine, so redoing it costs another ~100 s model load. For a
second take, rerun the inference line in pane 2, wait for the telemetry pane
to report again, and add `--overwrite` to `asciinema rec`.

---

## What not to claim

- **Real-time.** Nothing in this system guarantees a deadline. The right
  description of 6.46 s is "responsive under overload", and that only holds
  because the admission policy keeps result age near one service time.
- **Safety.** `consumer_node` actuates nothing and `proceed` isn't a safety
  function. Say so if the video shows the advisory at all.
- **A benchmark.** The latency figures describe this board at 15W with this
  model and this frozen generation policy. They say nothing general about the
  Jetson, SmolVLM or VLMs on edge devices.
- **"I built a perception system".** What I built is overload semantics,
  explicit failure handling, and one root-caused bottleneck. The model is a
  dependency that I chose and measured.
