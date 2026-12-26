# Jetson setup and Gate 1 runbook

Target: **NVIDIA Jetson Orin Nano Super Developer Kit**, 8 GB, JetPack 6.x.

Gate 1 is the project's first milestone on hardware. It checks feasibility and
leaves tuning for later. It answers three questions and then stops:

1. Does the model clear the output contract?
2. How much memory is left with it loaded?
3. How long does one inference take?

Work top to bottom. Steps 1–5 are setup and 6–10 are the milestone. Record
each measurement as you go. The tables at the end are the Gate 1 deliverable,
and they are filled in from this board.

> **Check version-specific details against NVIDIA's current documentation.**
> JetPack releases move, and the PyTorch install path in particular changes
> between them. Where this runbook says "check the current docs", the exact
> command isn't stable enough to write down here.

---

## 0. What you need on the desk

| item | note |
|---|---|
| Orin Nano Super Dev Kit + its power supply | Use the supplied adapter. An underpowered USB-C brick causes brownouts that look like random kernel panics. |
| microSD, 64 GB, U3/A2 | Slower cards make every step painful. |
| **DisplayPort** cable and a monitor | The dev kit has DisplayPort, **not HDMI**. A passive HDMI adapter usually will not work. This catches almost everyone. |
| USB keyboard and mouse | For first boot only. |
| Ethernet | Simpler than wifi for the first hour. |
| USB webcam (UVC) | Any boring one. Avoid CSI cameras: they add driver and GStreamer work that contributes nothing here. |

You can go headless over the USB-C serial console, but a monitor makes the
first bring-up much less confusing.

---

## 1. Flash JetPack

Download the **Jetson Orin Nano Developer Kit SD card image** for JetPack 6.x
from NVIDIA and write it with Balena Etcher or `dd`. Insert the card, connect
DisplayPort, keyboard and ethernet, then power on.

First boot goes through the usual Ubuntu setup (language, user, timezone) and
reboots once or twice on its own.

```bash
cat /etc/nv_tegra_release        # L4T version
lsb_release -a                   # Ubuntu 22.04 on JetPack 6
python3 --version                # 3.10, which matches this repo's floor
free -h                          # confirm ~8 GB total
```

- JetPack / L4T version: **6.2 / R36.4.3**, Python 3.10.12, 7.4 GB usable.

**Storage note.** The NVMe SSD is optional and only for model weights. Don't
move the root filesystem onto it unless that is trivial, since boot
configuration isn't part of this project.

**If you have a Super dev kit and the Super power modes are missing**, the
firmware may need updating before `nvpmodel` offers them. Check NVIDIA's
release notes for your JetPack version.

---

## 2. Fix one power profile and never change it

```bash
grep -E '^< POWER_MODEL' /etc/nvpmodel.conf   # the modes this board offers
sudo nvpmodel -q                              # the mode it is in now
sudo nvpmodel -m <N>                          # select one
sudo nvpmodel -q                              # confirm it took
sudo jetson_clocks --show                     # report clock state
```

`nvpmodel -q` only reports the current mode, so the `grep` is what lists them.

**Mode selected: `0` (`15W`).** Measured on an Orin Nano 8GB Super, JetPack 6.2
/ L4T R36.4.3, which offers `0: 15W`, `1: 25W`, `2: MAXN_SUPER`.

**I chose 15W because it is the only one of the three that also exists on the
non-Super Orin Nano.** Numbers published at 25W can't be reproduced on that
board at all, and this repository is meant to be reproducible from a fresh
clone. MAXN_SUPER is uncapped, so it throttles under sustained load. That
shows up as unexplained variance in the latency tail, which is where the
overload claim is made.

This is what the choice costs, from `jetson_clocks --show` in each mode:

| cap | mode 0 (15W) | mode 1 (25W) |
| --- | --- | --- |
| CPU max | 1497.6 MHz | 1344.0 MHz |
| GPU max | 612 MHz | 918 MHz |
| EMC max | 2133 MHz | 3199 MHz |

Both modes have six A78 cores online and 4 GPU TPCs active, with governor
`schedutil`.

The CPU cap really is *higher* in the lower-power mode. A power mode is a way
of dividing a budget, and 15W gives more of a smaller budget to the CPU and
less to the GPU and memory. The other two rows are the real cost. Token decode
re-reads the model weights once per token, so it is limited by memory
bandwidth more than arithmetic, and the 33% lower EMC ceiling is what will
show up in decode latency. Expect inference to be meaningfully slower than
this board can go. That is acceptable, because a wider gap between the 30 fps
sensor and the model makes the comparison clearer.

Only revisit this if Gate 1 is too slow to iterate against, and then retake
every measurement at the new mode.

**Keeping the mode fixed matters more than which one you pick.** Record it
once and hold it for every measurement in this repository: baseline, overload
comparison and post-optimisation. Results from two power modes can't be
compared.

---

## 3. Instrumentation

`pip3` isn't in the JetPack image, and the `jtop` service only exists once you
install it:

```bash
sudo apt install -y python3-pip
sudo pip3 install -U jetson-stats
sudo jtop --install-service
# log out and back in, then:
jtop
```

Confirm before continuing:

- [ ] power rails readable
- [ ] GPU clock readable
- [ ] memory total and used readable

Note the idle memory figure. GPU allocations come out of the same pool as the
OS, and there is no separate VRAM. Measured on this board, out of 7619 MB
total:

| state | used | available |
| --- | --- | --- |
| desktop running | ~2300 MB | ~5100 MB |
| `multi-user.target` | 380 MB | 7010 MB |

Run headless before loading a model, with
`sudo systemctl set-default multi-user.target` (use `graphical.target` to put
it back). Confirm SSH works first, because you'll need a monitor to recover a
headless board you can't reach.

This repo reads the INA3221 rails directly from `/sys`, so power lands in the
same CSV row as the latency measurement and you don't have to line up a
separate tool's timeline by hand. Check what it finds:

```bash
python3 -c "from telemetry.metrics import jetson_power_rail_names, read_jetson_power_w; \
print(jetson_power_rail_names(), read_jetson_power_w(), 'W')"
```

- Rails discovered: `['VDD_IN']`, on JetPack 6.2 / L4T 36.4.3.

The board exposes three channels, `VDD_IN`, `VDD_CPU_GPU_CV` and `VDD_SOC`,
but they overlap, because the last two are measured downstream of the first.
Only the input rail is reported. Summing all three counts the same current
twice, and summing the two children misses everything else on the board.
Cross-check against `jtop`: the figure should match its `VDD_IN` row and will
be lower than the sum of all the rows.

If the list is empty, the paths differ on your JetPack version. Compare
against `ls /sys/class/hwmon/hwmon*/` and
`grep -H . /sys/class/hwmon/hwmon*/in*_label`. Until it is fixed, use `jtop`
for power so you don't report zeros as measurements.

### Capturing clocks, power and temperature for a whole run

`jtop` is good for watching, but keep a log as evidence. A screenshot can't
show whether a clock held for the whole run, and nobody else can regenerate
it. In one shell:

```bash
sudo tegrastats --interval 1000 --logfile run.log
```

Run whatever you're measuring in another shell, then `sudo tegrastats --stop`
and:

```bash
python3 tools/summarize_tegrastats.py run.log --out summary.json
```

It splits samples into busy and idle by GPU utilisation, trims the ones across
each boundary, and reports whether the run had settled by the end.
`results/sustained/tegrastats-sustained.log` is the committed example.

**`--logfile` appends.** If you reuse a filename, the file ends up holding
several runs, and that example holds four. The summariser splits on the time
gaps, takes the last run and names the others, so it copes, but a fresh name
per run is simpler.

---

## 4. Get the repo and prove the core runs

### Every shell starts with one line

```bash
cd ~/edge-inference-pipeline && source env.sh
```

It activates the venv, sources ROS and the workspace overlay in that order,
and puts the repo root on `PYTHONPATH` so the nodes can import `inference` and
`telemetry` while running from `ros2_ws`. It prints what it found and warns
about anything missing without failing.

**You have to source it.** Running it activates the venv in a subshell that
exits immediately, so it looks as if the script did nothing. The script checks
for this and tells you.

Do this before touching a model or a camera. It takes two minutes and saves
you from wondering later whether a problem is the board or your code.

While the repository is private, clone over SSH. GitHub doesn't accept
password authentication for git, so the HTTPS URL only prompts and fails:

```bash
ssh-keygen -t ed25519            # then add ~/.ssh/id_ed25519.pub at github.com/settings/keys
ssh -T git@github.com            # expect "Hi <user>! You've successfully authenticated"

git clone git@github.com:vivh3/edge-inference-pipeline.git
cd edge-inference-pipeline

sudo apt install -y python3-pytest     # the only dependency, and only to run the tests
python3 -m pytest tests/ -q            # no GPU needed
python3 tools/run_overload_sim.py --duration 12 --latency 0.4   # quick shape check
```

Both should pass on a bare JetPack image, since the core only imports the
standard library and the test runner is the one addition. If they don't, stop
and fix that first.

The simulation writes into `results/simulated/`, overwriting the committed
summaries that the README table is checked against. Running it here only
checks that it reproduces, so discard the result afterwards:

```bash
git checkout -- results/
```

---

## 5. Find the webcam

```bash
sudo apt install -y v4l-utils
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
```

Plug the camera into a port on the Jetson itself. A hub shares bandwidth
across everything on it, which shows up as dropped and late frames in section
6, where you want to find out what the camera delivers.

In the `--list-formats-ext` output, look for the format that sustains 30 fps
at or above the model's input resolution. On the camera used here (j5 JVCU100)
that is **MJPG at 640x480**. YUYV is only offered at 1024x576 and above, and
only at 20 fps or less, so uncompressed capture can't reach 30 fps at any
useful size.

- Camera: `j5create JVCU100`, UVC, on `/dev/video0`.
- Format selected: `MJPG 640x480 @ 30 fps`, V4L2 backend, 2 capture buffers.
- Measured delivery: `30.027 fps`, interval p50 32.1 ms / p99 36.6 ms, no long gaps.

640x480 is the smallest MJPG mode at or above the model's 448x448 input, so
the frame reaches the model without upscaling, and USB bandwidth and JPEG
decode stay at a minimum. It is 4:3 and the model input is square, so
preprocessing stretches the image instead of cropping it. This was a choice.
It is the same for every frame, so it doesn't bias any comparison.

### One capture buffer halves the frame rate

I found this on this hardware, and it's worth repeating the test before
trusting any camera number.

`CAP_PROP_BUFFERSIZE` sets how many buffers the V4L2 driver gets. With exactly
one, the application holds the only buffer while it works on a frame, so the
sensor's next frame has nowhere to go and the driver drops it. The result is
exactly half the frame rate at every resolution:

```
buffersize 1: 12.5 fps        buffersize 3: 25.0 fps
buffersize 2: 25.0 fps        buffersize 4: 25.0 fps
```

The clue is that it doesn't depend on resolution, while bandwidth, sensor
readout and JPEG decode all scale with frame size. Streaming the same format
straight from the kernel (`v4l2-ctl --stream-mmap`, which defaults to four
buffers) reached ~28 fps on the same camera, which ruled out the camera
itself.

This matters beyond the frame rate, because the frames are discarded inside
the driver before capture stamps a `frame_id`. Nothing downstream can see or
count them, so a reported drop rate would silently describe half the input. A
single buffer looks like it minimises staleness, but it destroys frames
without any accounting, which is what this project argues against. Keep
driver-side queueing at the shallow minimum of two (one held, one filling) and
let the admission policy handle staleness, where the decision is explicit and
counted.

You can reproduce it with `--buffer-frames 1`.


JetPack ships an OpenCV built with GStreamer, and OpenCV prefers it. GStreamer
ignores the pixel format request, logs `unhandled property`, and may fail to
start a pipeline at all. That is why the capture code names the V4L2 backend
explicitly. If `measure_camera.py` prints GStreamer warnings, this is the
cause; `--backend v4l2` is already the default.

**Exposure is left on auto.** `v4l2-ctl --set-ctrl` changes reset on reboot,
so pinning exposure would mean a setup step to forget or a service to
maintain. It wouldn't gain anything here, because the frame rate was limited
by buffer starvation and no latency measurement depends on exposure. Auto also
adapts as the camera moves, which suits a varied probe set. Only set it
manually if a measurement turns out to depend on it, and write down that it
did.

MJPG costs a JPEG decode per frame. That decode is measured as part of
preprocessing, so it doesn't disappear into the queue wait. The Orin has
hardware JPEG decoders that OpenCV's `VideoCapture` doesn't use, which makes
this a candidate for the bottleneck investigation. Note it and move on.

Look at the formats. **MJPG usually reaches higher frame rates than YUYV** at
the same resolution, because YUYV is uncompressed and saturates USB bandwidth.
If 640x480 YUYV tops out at 10 fps, the limit is your camera and your code is
fine.

- Device and format chosen: **`/dev/video0`, MJPG 640x480**. OpenCV defaults
  to YUYV, which this camera doesn't offer at 640x480, so the fourcc has to be
  set explicitly and *before* the resolution.

---

## 6. Measure what the camera actually delivers

```bash
python3 tools/measure_camera.py --seconds 30 --device 0 --width 640 --height 480
```

This is the milestone's first real measurement. A cheap USB webcam won't hold
30 fps, especially in low light where exposure lengthens. **Drop rate in this
project is computed against frames that actually arrived**, so the real rate
is the denominator for every overload number you will report. Using a nominal
30 would invent drops that never happened.

| quantity | value |
|---|---|
| requested fps | 30 |
| **effective fps** | **30.027** over 28.5 s, 856 frames |
| interval p50 | 0.0321 s |
| interval p99 | 0.0366 s |
| long gaps (driver skips) | 0 against a 0.0481 s threshold |

The threshold is 1.5x the *measured* median. An earlier version used the
requested 33.3 ms and counted 100% of intervals as long gaps, which only
showed that the camera never hit its nominal rate and said nothing about
skips.

Put the effective figure in the README next to "nominal 30 fps". It is written
to `results/baseline/camera.json`.

---

## 7. Install PyTorch

**`pip install torch` from PyPI won't give you a working GPU build on
Jetson.** At best you get a CPU-only ARM wheel that silently runs everything
on the CPU at a fraction of the speed. This is the most common way to lose a
day here.

There are two ways to do it:

- **NVIDIA's Jetson wheels.** NVIDIA publishes PyTorch wheels built against
  the CUDA in your JetPack. Get the current index URL from NVIDIA's Jetson
  PyTorch install page for your exact JetPack version. It changes between
  releases, so a URL written here would go out of date.
- **A prebuilt container.** `jetson-containers` (dusty-nv) ships images with
  torch, torchvision and transformers already matched to your JetPack. It uses
  more disk but saves a lot of version hunting. If you've fought the wheel
  path for more than an hour, switch to this.

Then install the rest:

```bash
pip3 install "transformers>=4.45" accelerate pillow
```

**Verify this before going further**, because everything downstream depends on
it:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If that prints `False`, stop and fix it, or switch to the container. Otherwise
you'll be measuring CPU inference without noticing.

- torch version: `2.8.0` (torchvision `0.23.0`), from
  `https://pypi.jetson-ai-lab.io/jp6/cu126`
- transformers version: `5.18.0`, accelerate `1.15.0`
- numpy held at `1.21.5` (`<2`), cv2 `4.5.4` from apt, pillow `12.3.0` in the venv
- Verified: `cuda.is_available()` is true, the device is `Orin`, and a real
  GPU matmul ran

The exact pins and the two-step install are in
[`requirements-jetson.txt`](../requirements-jetson.txt). `pip install -r` on
its own doesn't reproduce it, and the file explains why.

---

## 8. Choose a model

Filter the candidates first, then measure. The project explainer has the full
reasoning; this is the short version:

- Open weights, **permissive licence** (Apache-2.0 or MIT are unambiguous)
- Loadable through `AutoProcessor` / `AutoModelForImageTextToText`
- Instruction-tuned (`-Instruct` / `-it` in the name)
- Fits 8 GB **with the OS, CUDA context and KV cache**. Start around 2B in
  float16 and only move up if headroom is real

Capture the probe set first, through the same camera the pipeline uses:

```bash
python3 tools/capture_probe_set.py --count 20 --interval 4
```

It counts down between shots so you can move the camera or the scene, and
records each frame's mean brightness so you notice an unusable set before
running a model comparison on it.

Composition matters more than count, and ten varied frames beat twenty easy
ones. Cover the clear case, each obstacle location in the vocabulary, two
scenes where `unknown` is the right answer (a blank wall at close range, a
dark corner), and a couple that are arguable. The `unknown` frames matter
most, because without them you can't tell a calibrated model from a confident
one.

With ten frames, a one-frame difference between two candidates is noise. That
is still enough to answer the Gate 1 question of whether a model clears the
output contract at all. Only capture more if two candidates come out so close
that the set has to choose between them.

The frames are photographs of a real room, so `results/probe/*.jpg` is ignored
and only `manifest.json` is committed. It records the negotiated capture
format and each frame's mean brightness, which is what a reader needs to judge
whether the set was usable. Anyone reproducing this should shoot their own set
using the guidance above.

Shooting these on a phone would compare candidates on pictures the pipeline
never sees, with a different sensor, resolution, JPEG encoder and colour
handling. The set is there to predict behaviour on *this* camera.

- Model id: `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- Revision / commit SHA: `482adb537c021c86670beed01cd58990d01e72e4`
- Licence: Apache 2.0, read on the model card at
  <https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct> on 2026-10-07
- Loads as: `AutoModelForImageTextToText` resolves to
  `SmolVLMForConditionalGeneration` (`model_type: smolvlm`), confirmed from
  `config.json` before downloading any weights

I chose it over Qwen2.5-VL because of the fallback, and quality wasn't the
deciding factor. SmolVLM2 ships at 2.2B, 500M and 256M with one architecture
and one loading path, so if 2.2B doesn't fit or is too slow to iterate
against, falling back only means changing a model id string. Nothing in
`inference/engine.py` changes, the generation policy stays the same, and the
measurements remain comparable in kind.

The card quotes 5.2 GB of GPU RAM, but that is for video inference holding
many frames. One image needs considerably less.

Loading it prints a transformers warning that `pad_token_id` 128002 falls
outside a sub-config's vocabulary. Nothing is padded at batch size 1, so it
has no effect here. I've noted it because it is the first thing to suspect if
generation starts producing garbage.

---

## 9. Run the baseline

```bash
python3 tools/gate1_baseline.py --model <org>/<model> --revision <sha> \
    --image results/probe/probe_00.jpg --runs 20 \
    --probe-dir results/probe
```

There is no camera, pipeline or ROS involved, so this measures only the
model's cost.

The two flags answer different questions. `--image` with `--runs` repeats one
scene, which keeps the input constant and the latency distribution clean.
Under greedy decoding its validation outcomes are the same answer twenty
times, so they only measure determinism. `--probe-dir` runs each probe frame
once, and that gives the contract rate. Reporting "20/20 valid" from the
repeated image would be reporting n=1 as n=20.

The script reports memory at three points (before load, after load and warmup,
and at steady state), because **weight size on disk is not runtime
footprint**. A 4B model at 4-bit is 3–4 GB on disk, but the vision encoder
activations, KV cache, CUDA context, image tensors and the OS all share the
same 8 GB. Memory on a Jetson is unified, so there is no separate device pool
to fall back on.

Measured at 15W on an Orin Nano Super, with one probe frame repeated 20 times.
Both columns come from the pre-correction baseline tool, which fed the model
640x480 instead of the frozen 448x448 (`docs/PERFORMANCE.md`). I kept them
because they are comparable to each other, which is enough for choosing a
model. The 2.2B's latency under the frozen policy is 6088 ms, and the 4930 ms
here is superseded. Re-measuring didn't change the contract rate at all (still
7/10, with the same three failures), so the selection stands.

| quantity | SmolVLM2-2.2B | SmolVLM2-500M |
| --- | --- | --- |
| inference latency p50 | 4930 ms | 3094 ms |
| inference latency max | 6134 ms | 3112 ms |
| output tokens per result | 19 | 19 |
| **contract rate over 10 probe frames** | **7/10** | **0/10** |
| failure kinds | 3 `unusable_semantics` | 4 `unusable_semantics`, 6 `schema_violation` |
| valid on one frame repeated 20x | 20/20 | 0/20 |
| system memory available, steady | 519 MB | 3819 MB |
| process memory (jtop) | 1.2 GB CPU + 5.1 GB GPU | 2.2 GB CPU + 1.7 GB GPU |
| swap in use during inference | 369 MB | 63 MB |
| mean VDD_IN | 15.1 - 16.4 W | 12.1 W |

**Selected: SmolVLM2-2.2B-Instruct.** It is the only one of the two whose
answers track the scene. Over the probe set it returned `clear`/`none`,
`blocked`/`left`, `blocked`/`front_center` and `blocked`/`front_left` on
different frames.

The 500M returned `obstacle_location: "left"` on all ten frames regardless of
content. Six of those also put `"none"` in `path_status`, which belongs to the
other field's vocabulary. It confuses the two fields and gives a near-constant
answer, and no prompt change fixes a model that says the same thing about an
empty floor and a blocked doorway.

The cost is 519 MB of headroom against 3819 MB, and swapping during inference.
Gate 2, the ROS 2 integration milestone, has to manage that, but it doesn't
justify shipping a model that can't see.

I have since measured four empty `rclpy` nodes at 108 MB, so the planned node
layout leaves roughly 350 MB with this model loaded. See
[`ros2_ws/README.md`](../ros2_ws/README.md).

The 500M has 4.4x fewer parameters but takes only 1.6x less time. If decode
dominated, latency would scale roughly with parameter count. It doesn't, so
there is a large fixed cost in front of decode, and vision encoding in prefill
is the likely candidate. This is independent support for the section 11
hypothesis, from an experiment run for another reason.

**The invalid-output rate was 30% here**, over the probe set as it then stood.
It is 10% over `results/probe-varied`, ten frames captured with the camera
moved between shots, and that is the figure in the README. The failures all
look the same: `blocked` with `obstacle_location: "none"`, meaning the model
saw an obstruction and wouldn't localise it. The prompt says `Use "none" for
obstacle_location only when path_status is "clear"`, so the rule enforces an
instruction the model was given and broke on three frames out of ten here, and
on one of ten over the varied set.

Don't relax a rule to make a model pass, because that fits the contract to the
model and defeats its purpose. If a rule is wrong, it should be wrong on its
own merits, and the model's output on the other seven frames is the evidence
either way.

The 30% invalid rate is a useful result. A real model on real frames produces
unusable output roughly a third of the time, and the system classifies each
case with a reason and doesn't publish it as perception. A pipeline that
couldn't tell the difference would have reported ten confident answers.

Written to `results/baseline/model-*.json`.

**Time to first token** is reported separately if the runtime exposes it
cleanly. It separates prefill (vision encoding, one pass) from decode
(autoregressive, per token), which have different costs and different fixes.
If getting it requires invasive instrumentation, skip it.

---

## 10. Gate 1 exit criteria

Gate 1 is done when all five hold:

- [ ] `jtop` reads power, clocks and memory
- [ ] One power profile selected and written down
- [ ] Effective camera fps measured
- [ ] The **probe set** clears `inference.schema.validate` at a rate you can
      state. Use the actual validator, since plausible-looking text doesn't
      count, and measure across varied frames. One image isn't a gate: the
      500M candidate here would have passed on a lucky frame while returning
      the same answer to every scene.
- [ ] Baseline latency and real memory headroom recorded

Then fill in the tables above, commit `results/baseline/`, and stop. Gate 1
doesn't include tuning, ROS or the pipeline.

---

## The rules that keep this to two weeks

**Day 2 escape hatch.** If the model isn't *boringly* working through
`transformers` by the end of day 2, switch model or runtime immediately, and
don't debug an exotic conversion path. This project studies one slow component
and doesn't need the best one.

**Day 3 freeze.** No model changes for performance reasons after day 3. From
then on the model is a fixed input, and swapping it invalidates every
measurement you have taken.

**Headroom is uncomfortable?** Move down a size. Nobody cares whether it was
2B or 4B, because the deliverable is the architecture.

---

## Common failures and their causes

| symptom | cause |
|---|---|
| No display at boot | HDMI adapter. The board needs DisplayPort. |
| Random freezes or reboots under load | Underpowered supply. Use the one in the box. |
| `torch.cuda.is_available()` is `False` | PyPI wheel instead of NVIDIA's Jetson build. See step 7. |
| Inference 10–50x slower than expected | Same cause. You are running on the CPU. |
| Killed mid-inference, no traceback | Out of memory. The OOM killer is silent. Watch `jtop` during a run. |
| Camera stuck around 10 fps | YUYV instead of MJPG, or low light lengthening exposure. |
| `jtop` says "service not running" | Needs `sudo jtop --install-service` and a re-login. |
| Power rails list is empty | Path layout differs on your JetPack. Check `/sys/class/hwmon/hwmon*/`. Use `jtop` meanwhile, do not report zeros. |
