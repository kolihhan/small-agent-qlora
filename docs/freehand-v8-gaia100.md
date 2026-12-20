# v8 Step70 / GAIA100 paired harness comparison

Hypothesis: the minimal FreeHand-inspired harness may improve the same trained
agent by changing tool selection and recovery, not by changing model weights.
Compare baseline versus FreeHand only, preserving the frozen Evaluation100
cohort, 12-step budget, model, tools, scoring and inference settings. Both arms
load the same reconverted adapter on each shard, alternating arm order by shard.
This evaluates the bundle, not the isolated effect of any one harness component.

Original training run 44861054303, artifact 14693522324, checkpoint-70.
PEFT tensor SHA256 is pinned to the training receipt; converter commit is
pinned. The expired old GGUF is not assumed bit-identical to the reconversion.
Recovered PEFT and converted GGUF are retained independently; both weight and
adapter hashes must agree across the 20 paired shards. No training is performed.

## Evidence

- Prepare job: original artifact, checkpoint proof, hashes, conversion.
- Shard job logs: task start/end with pseudonymous task hash, metrics, and elapsed
  time. Shard artifacts: per-arm, per-task ordered event records, model call
  start/end and duration, tool operation, call index, within-task argument
  equality reference, outcome/error, duration, compaction and final stop.
- Aggregate: strict 100 matching task hashes, fixed level quotas, both scores,
  rescues/regressions. Compare the Base 15/21 prior run only as a secondary
  historical reference and only after checking cohort and protocol equivalence.
- Argument equality references are local to a task and arm, not shared between
  arms. Do not interpret them as cross-arm identity.
- No raw GAIA questions, answers, tool arguments, observations, file paths,
  hidden reasoning, or model-generated identifiers are uploaded.
