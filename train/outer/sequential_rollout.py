"""Outer-link trainer for the sequential styles with inference-aligned latents.

outer/sequential.py hands the outer links the hidden states read at the positions of the
teacher-forced dataset text (plan, refined plan, answer; first --max_latent_tokens positions).
Inference never has that text: every agent produces its latents with an autoregressive rollout
from the prompt (inference_mas.autoregressive_latent_rollout), feeding its own last hidden state
back through the frozen inner adapter.

This trainer builds the latents the way inference does:

  * Planner, Critic and (non-final rounds) Solver: prompt only, --latent_length rollout steps.
  * Final-round Solver: prompt with the Critic latents in the slot + the gold answer, CE loss.
    This is the only place where dataset text other than the question is used.

The plan / refined_plan columns of the dataset are not used. Prompts, inner adapters, outer link
types, optimiser, schedule, loss and checkpoint format are the ones of outer/sequential.py, so the
saved links load with the unchanged inference code.

Extra options:
  --latent_length N   rollout steps per agent (default 32, the released sequential_light/math500 setting)
  --grad_rounds K     the agent rollouts of the last K rounds carry gradient (default 1).
                      K=0: no gradient through any rollout, only the Critic->Solver link is trained.
                      K=1: all three links receive gradient through the final round.
                      K=num_recursive_rounds: full backpropagation through every round.
  --rollout_cache 0|1 1 (default): KV-cached rollout (one prompt pass + one token per step).
                      0: re-encode the whole sequence at every step, as the inference code does.
                      Same mathematics; 0 is slower but works with gradient checkpointing.
"""
import argparse
import os
import time
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

from mas_prompt import (
    FEEDBACK_SLOT,
    PLANNER_SLOT,
    REFINED_SLOT,
    build_code_planner_prompt,
    build_code_planner_prompt_with_feedback_slot,
    build_code_refiner_prompt_with_slot,
    build_code_solver_prompt_with_slots,
    build_math_planner_prompt,
    build_math_planner_prompt_with_feedback_slot,
    build_math_refiner_prompt_with_slot,
    build_math_solver_prompt_with_slots,
)
from model import Adapter, CrossModelAdapter
from .common import (
    build_stage_with_slot,
    compute_solver_ce_loss,
    ids_to_embeds,
    load_inner_adapter,
    load_model_and_tokenizer,
    load_outer_training_dataset,
    render_chat_ids,
    render_chat_text,
    resolve_dtype,
    run_inner_adapter_preserve_input_grad,
    run_outer_adapter,
    split_rendered_text_by_slot,
    text_to_ids,
)
from .sequential import (
    activate_gc_runtime,
    normalize_outer_type,
    parse_args as parse_base_args,
    save_recursive_outer_checkpoint,
)


def parse_args(argv=None) -> argparse.Namespace:
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--latent_length", type=int, default=32)
    extra.add_argument("--grad_rounds", type=int, default=1)
    extra.add_argument("--rollout_cache", type=int, default=1, choices=[0, 1])
    known, rest = extra.parse_known_args(argv)
    args = parse_base_args(rest)
    args.latent_length = known.latent_length
    args.grad_rounds = known.grad_rounds
    args.rollout_cache = known.rollout_cache
    args.latent_source = "rollout"
    return args


def build_prompt_embeds(
    tokenizer,
    embedding_layer,
    user_prompt: str,
    slot_text: Optional[str],
    slot_embeds: Optional[torch.Tensor],
    enable_thinking: bool,
    device: torch.device,
    embed_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prompt-only input (generation prompt included, no assistant text), as inference builds it."""
    if slot_text is None:
        prompt_ids = render_chat_ids(tokenizer, user_prompt, assistant_text=None, enable_thinking=enable_thinking)
        embeds = ids_to_embeds(embedding_layer, prompt_ids, device=device, dtype=embed_dtype)
    else:
        rendered = render_chat_text(tokenizer, user_prompt, assistant_text=None, enable_thinking=enable_thinking)
        prefix_text, suffix_text = split_rendered_text_by_slot(rendered, slot_text)
        prefix = ids_to_embeds(embedding_layer, text_to_ids(tokenizer, prefix_text), device=device, dtype=embed_dtype)
        suffix = ids_to_embeds(embedding_layer, text_to_ids(tokenizer, suffix_text), device=device, dtype=embed_dtype)
        if slot_embeds.dtype != embed_dtype:
            slot_embeds = slot_embeds.to(embed_dtype)
        embeds = torch.cat([prefix, slot_embeds, suffix], dim=0)
    if embeds.size(0) == 0:
        raise RuntimeError("empty prompt")
    attention_mask = torch.ones((1, embeds.size(0)), dtype=torch.long, device=device)
    return embeds.unsqueeze(0), attention_mask


def latent_rollout(
    model: torch.nn.Module,
    inner: Adapter,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    steps: int,
    with_grad: bool,
    use_cache: bool,
) -> torch.Tensor:
    """Same recurrence as inference_mas.autoregressive_latent_rollout, optionally differentiable.

    Returns the (steps, hidden) final-layer states at the last position of each step. With
    with_grad=False the result carries no graph.
    """
    if steps <= 0:
        raise ValueError("latent_length must be positive.")
    try:
        decoder = model.get_decoder()
    except (AttributeError, NotImplementedError):
        decoder = getattr(model, "model", None)
    if decoder is None:
        raise RuntimeError("model has no standard decoder; latent rollout is not supported for it.")

    # Gradient checkpointing is gated by .training and cannot be combined with the KV cache.
    was_training = model.training
    if use_cache and was_training:
        model.eval()
    try:
        with torch.set_grad_enabled(with_grad):
            states: List[torch.Tensor] = []
            if use_cache:
                out = decoder(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=True,
                    return_dict=True,
                )
                past = out.past_key_values
                last_hidden = out.last_hidden_state[:, -1, :]
                mask = attention_mask
                for step in range(steps):
                    states.append(last_hidden.unsqueeze(1))
                    if step == steps - 1:
                        break
                    next_embed = run_inner_adapter_preserve_input_grad(
                        inner, last_hidden, out_dtype=inputs_embeds.dtype
                    ).unsqueeze(1)
                    mask = torch.cat([mask, mask.new_ones((mask.size(0), 1))], dim=1)
                    out = decoder(
                        inputs_embeds=next_embed,
                        attention_mask=mask,
                        past_key_values=past,
                        use_cache=True,
                        return_dict=True,
                    )
                    past = out.past_key_values
                    last_hidden = out.last_hidden_state[:, -1, :]
            else:
                embeds, mask = inputs_embeds, attention_mask
                for step in range(steps):
                    out = decoder(inputs_embeds=embeds, attention_mask=mask, use_cache=False, return_dict=True)
                    last_hidden = out.last_hidden_state[:, -1, :]
                    states.append(last_hidden.unsqueeze(1))
                    if step == steps - 1:
                        break
                    next_embed = run_inner_adapter_preserve_input_grad(
                        inner, last_hidden, out_dtype=inputs_embeds.dtype
                    ).unsqueeze(1)
                    embeds = torch.cat([embeds, next_embed], dim=1)
                    mask = torch.cat([mask, mask.new_ones((mask.size(0), 1))], dim=1)
    finally:
        if use_cache and was_training:
            model.train()
    return torch.cat(states, dim=1)[0]


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.mas_shape != "chain":
        raise ValueError("Only mas_shape=chain is supported.")
    if args.num_recursive_rounds <= 0:
        raise ValueError("--num_recursive_rounds must be positive.")
    if args.latent_length <= 0:
        raise ValueError("--latent_length must be positive.")
    if not 0 <= args.grad_rounds <= args.num_recursive_rounds:
        raise ValueError("--grad_rounds must be between 0 and --num_recursive_rounds.")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dtype = resolve_dtype(args.dtype)
    outer_dtype = resolve_dtype(args.outer_dtype)
    if model_dtype is None or outer_dtype is None:
        raise ValueError("Unsupported dtype configuration.")
    if device.type == "cpu" and model_dtype in {torch.float16, torch.bfloat16}:
        print("[warn] CPU + fp16/bf16 is unstable. Falling back model dtype to float32.")
        model_dtype = torch.float32
    if device.type == "cpu" and outer_dtype in {torch.float16, torch.bfloat16}:
        print("[warn] CPU + fp16/bf16 is unstable. Falling back outer dtype to float32.")
        outer_dtype = torch.float32

    torch.manual_seed(args.seed)
    enable_thinking = bool(args.enable_thinking)
    use_cache = bool(args.rollout_cache)
    solver_args = argparse.Namespace(solver_pre_question=args.solver_pre_question)

    models = []
    for name, path in (
        ("planner", args.agent1_model_name_or_path),
        ("refiner", args.agent2_model_name_or_path),
        ("solver", args.agent3_model_name_or_path),
    ):
        model, tok = load_model_and_tokenizer(
            path,
            device=device,
            dtype=model_dtype,
            trust_remote_code=args.trust_remote_code,
            agent_name=name,
            gradient_checkpointing=bool(args.gradient_checkpointing),
        )
        if str(getattr(model.config, "model_type", "")).lower() == "gemma3":
            raise ValueError("sequential_rollout does not handle gemma3 token_type_ids; use outer/sequential.py.")
        if bool(args.gradient_checkpointing):
            activate_gc_runtime(model, name)
        models.append((model, tok))
    (planner_model, planner_tok), (refiner_model, refiner_tok), (solver_model, solver_tok) = models

    planner_embed = planner_model.get_input_embeddings()
    refiner_embed = refiner_model.get_input_embeddings()
    solver_embed = solver_model.get_input_embeddings()
    planner_hidden = planner_embed.weight.size(-1)
    refiner_hidden = refiner_embed.weight.size(-1)
    solver_hidden = solver_embed.weight.size(-1)

    inner_1 = load_inner_adapter(
        args.agent1_inner_aligner_path,
        hidden_size=planner_hidden,
        device=device,
        dtype=model_dtype,
        fallback_adapter_type=args.inner_adapter_type_fallback,
    )
    inner_2 = load_inner_adapter(
        args.agent2_inner_aligner_path,
        hidden_size=refiner_hidden,
        device=device,
        dtype=model_dtype,
        fallback_adapter_type=args.inner_adapter_type_fallback,
    )
    inner_3 = load_inner_adapter(
        args.agent3_inner_aligner_path,
        hidden_size=solver_hidden,
        device=device,
        dtype=model_dtype,
        fallback_adapter_type=args.inner_adapter_type_fallback,
    )

    outer_12_type = normalize_outer_type(args.outer_12_type, args.outer_adapter_type)
    outer_23_type = normalize_outer_type(args.outer_23_type, args.outer_adapter_type)
    outer_31_type = normalize_outer_type(args.outer_31_type, args.outer_adapter_type)
    outer_12 = CrossModelAdapter(planner_hidden, refiner_hidden, outer_12_type).to(device=device, dtype=outer_dtype)
    outer_23 = CrossModelAdapter(refiner_hidden, solver_hidden, outer_23_type).to(device=device, dtype=outer_dtype)
    outer_31 = CrossModelAdapter(solver_hidden, planner_hidden, outer_31_type).to(device=device, dtype=outer_dtype)
    outer_12.train()
    outer_23.train()
    outer_31.train()

    params = list(outer_12.parameters()) + list(outer_23.parameters()) + list(outer_31.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.outer_lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    dataset = load_outer_training_dataset(args.dataset_name, args.dataset_split, args.dataset_json_field)
    missing = {"question", "answer"}.difference(set(dataset.column_names))
    if missing:
        raise ValueError(f"Dataset missing required fields: {sorted(missing)}")
    if args.shuffle:
        dataset = dataset.shuffle(seed=args.seed)
    if args.num_samples > 0:
        dataset = dataset.select(range(min(args.num_samples, len(dataset))))
    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    rows = [
        {
            "question": sample.get("question", ""),
            "answer": sample.get("answer", ""),
            "type": sample.get("type", "complete"),
            "fn_name": sample.get("fn_name", None),
        }
        for sample in dataset
    ]
    dataloader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=lambda x: x)
    if len(dataloader) == 0:
        raise ValueError("Dataloader is empty. Increase dataset size or reduce batch_size.")

    steps_per_epoch = len(dataloader)
    max_train_steps = args.max_steps if args.max_steps > 0 else args.num_train_epochs * steps_per_epoch
    if args.lr_scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=max_train_steps,
            num_cycles=0.5,
        )
    else:
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps)

    os.makedirs(args.save_dir, exist_ok=True)
    num_rounds = args.num_recursive_rounds
    latent_length = args.latent_length
    print(
        f"[rollout-train] latent_length={latent_length} rounds={num_rounds} grad_rounds={args.grad_rounds} "
        f"rollout_cache={int(use_cache)} gradient_checkpointing={args.gradient_checkpointing}",
        flush=True,
    )

    def through_links(inner: Adapter, outer: CrossModelAdapter, hidden: torch.Tensor, out_dtype) -> torch.Tensor:
        inner_out = run_inner_adapter_preserve_input_grad(inner, hidden, out_dtype=model_dtype)
        return run_outer_adapter(outer, inner_out, out_dtype=out_dtype)

    global_step = 0
    skipped_count = 0
    log_loss = 0.0
    log_count = 0
    start_time = time.time()

    while global_step < max_train_steps:
        for batch in dataloader:
            if global_step >= max_train_steps:
                break

            valid_count = 0
            batch_loss_sum = 0.0
            optimizer.zero_grad(set_to_none=True)

            for sample in batch:
                q = str(sample["question"]).strip()
                ans = str(sample["answer"]).strip()
                task_type = str(sample.get("type", "complete")).strip().lower() or "complete"
                fn_name = sample.get("fn_name", None)
                if not q or not ans:
                    skipped_count += 1
                    continue
                is_code = args.mas_task == "code"

                if is_code:
                    refiner_user = build_code_refiner_prompt_with_slot(q, task_type=task_type, fn_name=fn_name)
                    solver_user = build_code_solver_prompt_with_slots(
                        q, task_type=task_type, args=solver_args, mas_shape=args.mas_shape, fn_name=fn_name
                    )
                else:
                    refiner_user = build_math_refiner_prompt_with_slot(q)
                    solver_user = build_math_solver_prompt_with_slots(q, args=solver_args, mas_shape=args.mas_shape)

                try:
                    feedback_to_planner: Optional[torch.Tensor] = None
                    round_losses: List[torch.Tensor] = []

                    for round_idx in range(num_rounds):
                        is_last = round_idx == num_rounds - 1
                        grad_here = (num_rounds - round_idx) <= args.grad_rounds

                        # Planner: prompt only (round 0) or prompt with the Solver feedback in the slot.
                        if round_idx == 0:
                            if is_code:
                                planner_user = build_code_planner_prompt(q, task_type=task_type, fn_name=fn_name)
                            else:
                                planner_user = build_math_planner_prompt(q)
                            planner_inputs, planner_mask = build_prompt_embeds(
                                planner_tok, planner_embed, planner_user, None, None,
                                enable_thinking, device, planner_embed.weight.dtype,
                            )
                            planner_grad = False  # nothing trainable upstream of the first Planner pass
                        else:
                            if is_code:
                                planner_user = build_code_planner_prompt_with_feedback_slot(
                                    q, task_type=task_type, fn_name=fn_name
                                )
                            else:
                                planner_user = build_math_planner_prompt_with_feedback_slot(q)
                            planner_inputs, planner_mask = build_prompt_embeds(
                                planner_tok, planner_embed, planner_user, FEEDBACK_SLOT, feedback_to_planner,
                                enable_thinking, device, planner_embed.weight.dtype,
                            )
                            planner_grad = grad_here
                        planner_states = latent_rollout(
                            planner_model, inner_1, planner_inputs, planner_mask, latent_length, planner_grad, use_cache
                        )
                        planner_to_refiner = through_links(
                            inner_1, outer_12, planner_states, refiner_embed.weight.dtype
                        )

                        # Critic: prompt with the Planner latents in the slot.
                        refiner_inputs, refiner_mask = build_prompt_embeds(
                            refiner_tok, refiner_embed, refiner_user, PLANNER_SLOT, planner_to_refiner,
                            enable_thinking, device, refiner_embed.weight.dtype,
                        )
                        refiner_states = latent_rollout(
                            refiner_model, inner_2, refiner_inputs, refiner_mask, latent_length, grad_here, use_cache
                        )
                        refiner_to_solver = through_links(
                            inner_2, outer_23, refiner_states, solver_embed.weight.dtype
                        )

                        # Solver loss: the only teacher-forced text is the gold answer.
                        if is_last or not args.supervise_final_only:
                            solver_pack = build_stage_with_slot(
                                tokenizer=solver_tok,
                                embedding_layer=solver_embed,
                                user_prompt_with_slot=solver_user,
                                assistant_text=ans,
                                slot_text=REFINED_SLOT,
                                slot_embeds=refiner_to_solver,
                                enable_thinking=enable_thinking,
                                device=device,
                                embed_dtype=solver_embed.weight.dtype,
                                max_length=args.max_length,
                            )
                            solver_out = solver_model(
                                inputs_embeds=solver_pack.inputs_embeds,
                                attention_mask=solver_pack.attention_mask,
                                output_hidden_states=False,
                                use_cache=False,
                                return_dict=True,
                            )
                            loss_round = compute_solver_ce_loss(solver_out.logits, solver_pack.labels)
                            if torch.isnan(loss_round) or torch.isinf(loss_round):
                                round_losses = []
                                break
                            round_losses.append(loss_round)

                        # Solver feedback for the next round: rollout from the prompt, no answer text.
                        if not is_last:
                            solver_inputs, solver_mask = build_prompt_embeds(
                                solver_tok, solver_embed, solver_user, REFINED_SLOT, refiner_to_solver,
                                enable_thinking, device, solver_embed.weight.dtype,
                            )
                            solver_states = latent_rollout(
                                solver_model, inner_3, solver_inputs, solver_mask, latent_length, grad_here, use_cache
                            )
                            feedback_to_planner = through_links(
                                inner_3, outer_31, solver_states, planner_embed.weight.dtype
                            )

                    if not round_losses:
                        skipped_count += 1
                        continue

                    if args.supervise_final_only or len(round_losses) == 1:
                        loss = round_losses[-1]
                    else:
                        loss = round_losses[-1] + args.non_last_loss_weight * torch.stack(round_losses[:-1]).mean()

                    (loss / max(args.batch_size, 1)).backward()
                    valid_count += 1
                    batch_loss_sum += float(loss.item())
                except RuntimeError as exc:
                    if "sequence_too_long" in str(exc).lower():
                        skipped_count += 1
                        continue
                    raise

            if valid_count == 0:
                continue
            if valid_count != args.batch_size:
                grad_scale = args.batch_size / valid_count
                for param in params:
                    if param.grad is not None:
                        param.grad.mul_(grad_scale)
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1
            log_loss += batch_loss_sum / valid_count
            log_count += 1

            if global_step == 1:
                with_grad = [
                    name
                    for name, link in (("outer_12", outer_12), ("outer_23", outer_23), ("outer_31", outer_31))
                    if any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in link.parameters())
                ]
                print(f"[rollout-train] links with gradient at step 1: {', '.join(with_grad) or 'none'}", flush=True)

            if global_step % args.log_every == 0:
                print(f"step={global_step} loss={log_loss / max(log_count, 1):.4f}", flush=True)
                log_loss = 0.0
                log_count = 0

            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_recursive_outer_checkpoint(args.save_dir, global_step, outer_12, outer_23, outer_31, args)

    save_recursive_outer_checkpoint(args.save_dir, None, outer_12, outer_23, outer_31, args)
    print(
        f"[rollout-train] done: steps={global_step} skipped_samples={skipped_count} "
        f"elapsed_s={time.time() - start_time:.0f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
