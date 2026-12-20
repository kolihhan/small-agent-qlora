# FreeHand-inspired harness ablation (experimental)

Source: [Microsoft FreeHand](https://github.com/microsoft/FreeHand). This is an inference-time harness experiment, not a QLoRA training change or a faithful port of unrestricted Bash. FreeHand reports that weaker models can perform worse with fewer harness constraints; that is the hypothesis for our 9B model.

## Treatment matrix

| Arm | System prompt | Execution surface | Model-directed history |
|---|---|---|---|
| baseline | existing | four native tools | no |
| freehand | descriptive | gateway + compact_context operation | yes |

The gateway dispatches exactly the same validated search/read/inspect/restricted Python operations. It is not Bash; no shell, new network capability, credentials or arbitrary filesystem access is added. Context compaction is explicit: the model supplies a bounded memory, earlier complete tool turns are removed from its context, the original question and current complete tool turn are retained, and the full audit trace remains. We do not replicate FreeHand's detached jobs, model-defined timeouts, token/cost meter or general shell execution. Duplicate blocking, terminal step, observation ceiling, model generation budget and scorer remain constant.

## Preregistered pilot

Use original synthetic policy v3 test seed `small-agent-policy-v3`, first task of each of eight capabilities (previously studied synthetic family, not fresh external validation). All search calls use deterministic fixtures (even unexpected searches fail without network). Two arms on the same runner/model for each task; rotate arm order by task index. Qwen3.5-9B Q4_K_M, pinned base and llama.cpp SHA256, temperature 0, max 512 generated tokens per call, 12 steps, 16,384 context. Report strict accuracy, completion, required-tool attempts, calls, errors, duplicates, actual compactions/removed messages, elapsed wall time and paired rescues/regressions. Do not promote on eight cases. This is an end-to-end harness comparison only; it does not isolate individual components.

The original v8 Step70 adapter conversion run currently returns no downloadable artifacts; v7/v3B/v3D conversions also return no available artifacts. The automated pilot therefore runs **Base only**. It is not evidence on tuned weights. To test the QLoRA interaction, restore the exact verified adapter GGUF and run the same script for each shard with the adapter loaded in llama-server and `--adapter-sha` set to its verified SHA256; compare the same task IDs. Never silently substitute new weights. The owner may choose a larger evaluation; no adapter gain is claimed until exact tuned weights are available. No default or training change.

## GAIA100 follow-up

Owner requested skipping Controlled200. Run exactly the original frozen `evaluation` partition (32/52/16 levels, pinned revision and seed), two arms only. Twenty five-case shards; alternate arm order by shard on the same physical runner, same pinned base model and llama.cpp, tools, scorer, generation budget and timeouts. Live search observations may vary by order/time; this is paired runtime evaluation, not replay of identical tool observations. No adapter is loaded. Export only hashed task IDs, score/latency/tool and compaction metrics; no gated question, attachment, raw answer or trace artifacts. Final aggregation requires all 20 shards, 100 matched unique IDs per arm and identical run configuration/selection hash.
