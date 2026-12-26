# Limitations

## Known issues

- **The overload comparison is simulated.** `results/simulated/` comes from a
  synthetic engine whose service time is an input to the experiment, so it
  says nothing about any model's speed. The model and camera figures in
  `results/baseline/` are measured on hardware.
- **The deadline is enforced inside generation**, by a stopping criterion that
  checks the clock between tokens. A kernel that is already running can't be
  interrupted, so a deadline enforced from outside would only be noticed
  afterwards. If a single forward pass badly overruns, it is the watchdog that
  catches it.
- **The watchdog reports but doesn't restart anything.** This is deliberate,
  and restarting is out of scope.
- **Inference is single-threaded by design.** One model on one GPU is the
  serial resource, and overlapping calls would raise result age to gain
  throughput.
- **`fifo_unbounded` grows memory without bound.** It is a demonstration
  baseline, so don't run it for long.
- **ROS 2 use is integration plumbing plus one considered QoS decision.** The
  real depth is in executors, lifecycle nodes, transforms, composition and DDS
  internals, and this project uses none of them.
- **The `unusable_semantics` rules are a design choice.** They are written out
  so a reviewer can disagree with them.
- **The bounded FIFO tail-drops.** Dropping the oldest frame would converge on
  latest-frame as capacity falls to 1. I didn't implement it because it
  wouldn't add anything to the argument.

## Before this could affect actuation

Nothing here is safety architecture, and `consumer_node` only logs an
advisory, on purpose. Before output like this could move an actuator, it would
need at least:

- **A calibrated, validated confidence signal.** This project deliberately has
  none. Text that expresses certainty isn't a probability, so the schema
  refuses to publish it and give consumers a number to threshold on.
- **A freshness contract enforced at the consumer.** The consumer would reject
  any result older than a bound derived from vehicle dynamics and stopping
  distance, and default to the safe action when it has nothing fresh. Here,
  result age is measured but not enforced.
- **Independent cross-checking** against a modality that doesn't fail in the
  same way as the model. From inside this pipeline, a hallucinated `clear`
  looks the same as a correct one.
- **A defined consumer behaviour for every failure and for the degraded and
  stalled health states.** This system reports them and leaves the decision to
  others.
- **Validation appropriate to the hazard:** coverage of the operational design
  domain, evidence of how it behaves at the edges, and a way to detect
  distribution shift in the field.
- **Deterministic worst-case timing.** An autoregressive model's latency
  depends on the content of its own output, so it can't be bounded by
  construction.

## Scope

These are out of scope and will stay that way: a quantisation matrix, TensorRT
as a required box, Isaac Sim, training or fine-tuning, custom CUDA kernels, a
real robot or planner, a second model or runtime, ROS 2 lifecycle nodes or
custom executors, and process supervision beyond a basic watchdog.
