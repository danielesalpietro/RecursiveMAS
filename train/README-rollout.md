# Inference-aligned outer-link training (experimental)

`train_outer_rollout.py` is a variant of `train_outer.py` for the sequential styles. It is an
experiment of this fork, not part of the original project, and nothing here has been validated yet.

## Why

`outer/sequential.py` trains the outer links on hidden states read at the positions of the
teacher-forced dataset text (plan, refined plan, answer). At inference there is no such text: each
agent produces its latents with an autoregressive rollout from the prompt
(`inference_mas.autoregressive_latent_rollout`). The links are therefore trained on one kind of
input and used on another.

`outer/sequential_rollout.py` produces the latents during training the way inference does: Planner,
Critic and (in non-final rounds) Solver run the same rollout from the same prompts, and only the
final-round Solver reads the gold answer, to compute the cross-entropy loss. The `plan` and
`refined_plan` columns of the dataset are not used. Everything else (prompts, inner adapters, link
types, optimiser, schedule, checkpoint format) is unchanged, so the saved links load with the
unchanged inference code (`--ckpt_override outer=<dir>`).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--latent_length` | 32 | rollout steps per agent (the released sequential_light / math500 setting) |
| `--grad_rounds` | 1 | the rollouts of the last K rounds carry gradient. 0: only Critic->Solver is trained. 1: all three links get gradient through the final round. `num_recursive_rounds`: full backpropagation |
| `--rollout_cache` | 1 | 1: KV-cached rollout. 0: re-encode the whole sequence at every step, as the inference code does (slower, works with gradient checkpointing) |

All options of `train_outer.py --style sequential_light` are accepted. `--max_latent_tokens` is
ignored: the number of latents is `--latent_length`.

## Cost

Each training step runs up to `3 * num_recursive_rounds - 1` rollouts per sample instead of
single teacher-forced passes, so a step is several times slower than with `train_outer.py`.
Measure a few steps before a long run.
