# Diffusion Policy on PushT with LeRobot: reproduction and measurement

A diffusion policy trained on PushT with LeRobot 0.7.0 and scored against the published `lerobot/diffusion_pusht` policy, including what changed when the training config was matched to the published one.

## Reproduce

Tested with Python 3.12 and LeRobot 0.7.0 (`pip show lerobot`), on one NVIDIA Quadro RTX 6000.

```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
conda install -y ffmpeg -c conda-forge
pip install 'lerobot[training,pusht,diffusion]'
```

**Train (published config, EMA on).** `lerobot-train --policy.type=diffusion` alone uses LeRobot 0.7.0 defaults that differ from the published policy's config (see Results), so the five `--policy.`* overrides below set them explicitly:

```bash
lerobot-train \
  --policy.type=diffusion \
  --policy.horizon=16 \
  --policy.n_action_steps=8 \
  --policy.crop_shape='[84,84]' \
  --policy.use_group_norm=true \
  --policy.pretrained_backbone_weights=null \
  --dataset.repo_id=lerobot/pusht \
  --env.type=pusht \
  --steps=50000 \
  --batch_size=64 \
  --env_eval_freq=10000 \
  --eval.n_episodes=50 \
  --ema.type=warmup \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/diffusion_pusht_50k_paper_cfg
```

The earlier "defaults" runs in the table used the same command without the five `--policy.*` overrides. The first of them also left out `--ema.type=warmup`.

**Evaluate.** Each checkpoint folder holds `pretrained_model/` (raw weights) and `pretrained_model_ema/` (EMA weights):

```bash
lerobot-eval \
  --policy.path=outputs/train/diffusion_pusht_50k_paper_cfg/checkpoints/last/pretrained_model_ema \
  --env.type=pusht --eval.n_episodes=500 --eval.batch_size=10 --policy.device=cuda
```

The default seed is 1000, so every eval starts from the same initial states and two evals can be compared episode by episode.

**Evaluate the published policy.** With LeRobot 0.7.0, `--policy.path=lerobot/diffusion_pusht` fails because the Hub repo predates the separate processor files. The suggested migration script writes the processor files and then crashes while saving the config (`Couldn't encode 84`, tracked in [lerobot#4649](https://github.com/huggingface/lerobot/issues/4649)). The workaround is to finish the folder from the Hub download:

```bash
python -m lerobot.processor.migrate_policy_normalization \
  --pretrained-path lerobot/diffusion_pusht \
  --output-dir models/diffusion_pusht_migrated        # ends with the crash above
SNAP=$(ls -d ~/.cache/huggingface/hub/models--lerobot--diffusion_pusht/snapshots/*/ | head -1)
cp "$SNAP"config.json "$SNAP"model.safetensors models/diffusion_pusht_migrated/
lerobot-eval --policy.path=models/diffusion_pusht_migrated \
  --env.type=pusht --eval.n_episodes=500 --eval.batch_size=10 --policy.device=cuda
```

Loading the original weights prints an "Unexpected key(s)" warning about their old normalisation buffers, and the evaluation then runs.

**Results table and comparisons** come from the eval folders and their logs:

```bash
python scripts/summarise_evals.py stage0_results                          # one row per eval
python scripts/summarise_evals.py stage0_results --compare A B            # paired test between two evals
python scripts/summarise_evals.py stage0_results --episodes A             # outcomes of the rendered episodes
```

## Results

Success rate with a 95% Wilson interval. Evals use the default seed, so the 50-episode runs share initial states with each other and with the first 50 episodes of the 500-episode runs.

| Policy                                         | Training                | Eval episodes | Success         | 95% CI       | Avg max reward |
| ---------------------------------------------- | ----------------------- | ------------- | --------------- | ------------ | -------------- |
| Published `lerobot/diffusion_pusht` (migrated) | 175k steps (model card) | 500           | 57.2% (286/500) | 52.8 to 61.5 | 0.936          |
| Published `lerobot/diffusion_pusht` (migrated) | 175k steps (model card) | 50            | 54.0% (27/50)   | 40.4 to 67.0 | 0.925          |
| Mine, 0.7.0 defaults, raw weights              | 20k steps               | 50            | 44.0% (22/50)   | 31.2 to 57.7 | 0.897          |
| Mine, 0.7.0 defaults, raw weights              | 40k steps               | 50            | 48.0% (24/50)   | 34.8 to 61.5 | 0.914          |
| Mine, 0.7.0 defaults, raw weights              | 50k steps               | 50            | 30.0% (15/50)   | 19.1 to 43.8 | 0.884          |
| Mine, 0.7.0 defaults + EMA run, EMA weights    | 50k steps               | 500           | 42.4% (212/500) | 38.1 to 46.8 | 0.878          |
| Mine, 0.7.0 defaults + EMA run, EMA weights    | 50k steps               | 50            | 40.0% (20/50)   | 27.6 to 53.8 | 0.847          |
| Mine, 0.7.0 defaults + EMA run, raw weights    | 50k steps               | 50            | 42.0% (21/50)   | 29.4 to 55.8 | 0.838          |
| Mine, published config + EMA, EMA weights      | 50k steps               | 500           | 52.2% (261/500) | 47.8 to 56.5 | 0.935          |
| Mine, published config + EMA, EMA weights      | 50k steps               | 50            | 50.0% (25/50)   | 36.6 to 63.4 | 0.937          |
| Mine, published config + EMA, raw weights      | 50k steps               | 50            | 48.0% (24/50)   | 34.8 to 61.5 | 0.910          |
| Mine, published config + EMA, raw weights      | 50k steps               | 500           | 52.8% (264/500) | 48.4 to 57.1 | 0.930          |

The model card reports 65.4% over 500 episodes for the published policy ([model card](https://huggingface.co/lerobot/diffusion_pusht)), measured when the card was written, not with 0.7.0. In-training evals are separate 50-episode samples and can differ by a few episodes from standalone evals of the same checkpoint. The 2-episode gap between the in-training 50k eval (54.0%) and the standalone eval of the same checkpoint (50.0%) is well within the noise at n=50.

Success rate during training (50 episodes per point, EMA weights, 0.7.0 defaults run):

| Steps | 10k | 20k | 30k | 40k | 50k |
|---|---|---|---|---|---|
| Success | 24% | 32% | 38% | 32% | 40% |

Published-config run, same table:

| Steps   | 10k | 20k | 30k | 40k | 50k |
| ------- | --- | --- | --- | --- | --- |
| Success | 6%  | 44% | 56% | 54% | 54% |

### Findings

1. **The 0.7.0 defaults are not the published policy's config.** Plain `lerobot-train --policy.type=diffusion` trains with a prediction horizon of 64 and 32 executed actions per inference, no image crop, batch norm and ImageNet-pretrained weights. The published policy's [config.json](https://huggingface.co/lerobot/diffusion_pusht/blob/main/config.json) has horizon 16, 8 executed actions, an 84x84 crop, group norm and no pretrained weights. Both "0.7.0 defaults" training runs above used these defaults (confirmed from their saved `config.json`: horizon 64, n_action_steps 32).
2. **Policies trained on the defaults scored below the published policy.** The 0.7.0-defaults policies scored 30 to 48% at 50 episodes across checkpoints and 42.4% at 500 episodes (EMA weights, 50k steps), against 57.2% for the published policy at 500. On the same 50 initial states, the published policy succeeded on 17 episodes where the 30.0% run failed and the reverse happened on 5 (exact paired test, p = 0.017). Checkpoints of the defaults run at 20k, 40k and 50k are not distinguishable at 50 episodes.
3. **Matching the published config recovered most of the gap.** At 500 episodes the paper-config run (EMA weights) scored 52.2%, against 42.4% for the defaults run (paired McNemar test, p = 0.002) and 57.2% for the published policy. The remaining 5-point gap to the published policy is not significant (p = 0.095), so this run is neither shown to match it nor shown to trail it. The published policy trained for 175k steps against 50k here, and each configuration was trained once, so these p-values reflect episode sampling only and not training variance.
4. **EMA made no detectable difference.** Paper-config run, 500 episodes: 52.2% (EMA weights) against 52.8% (raw weights) from the same training run, paired McNemar test p = 0.88. Defaults run, 50 episodes: 40.0% against 42.0%. EMA is optional in LeRobot 0.7.0 (`--ema.type`) and off by default.
5. **The published policy measured lower than its model card.** At 500 episodes it scored 57.2% (52.8 to 61.5%), and the card's 65.4% falls outside that interval. The cause is not established. Two candidates are changes in LeRobot or the PushT environment since the card was produced, and the migration workaround above. Neither has been tested.
6. **Each configuration was trained once**, so run-to-run training variance is not measured.

## Failure analysis

**Failure: episode 8, published-config run (EMA weights), 50-episode eval.** Video: `stage0_results/eval/2026-12-08/16-58-12_pusht_diffusion/videos/PushT-v0_0/eval_episode_8.mp4`. The episode used all 300 steps (30 s) and ended with a max reward of 0.996, which is a peak coverage of about 94.6% against the 95% success threshold. Two things happened. About 3 to 4 s in, the policy began pushing the bottom side of the left bar of the T north, then switched to the top edge within a second of contact and pushed the block back southeast and eventually counterclockwise, which cost time. The block was nearly aligned by about step 240, but over the last five seconds its pose barely changes while the agent hovers on its right side, touching and leaving it without closing the final gap. So the policy stalled just short of the threshold. The early switch is consistent with the policy resampling a different push strategy at a replan boundary (a new 8-step chunk is sampled every 0.8 s), but this is an untested theory. The stall is also plausibly a precision limit, since the block's pose reaches the policy only through a 96x96 image (84x84 crop) and the remaining error is plausibly under one image pixel. A small buffer would therefore exist for block positions that look successful but actually fail  (I did not test this theory either). For comparison, the raw-weights policy on the same initial state (`2026-12-08/22-29-44_pusht_diffusion`, episode 8) succeeded after 238 steps, with no switch in strategy, no self-correction, and consistent progress until episode termination (no stall).

## Exploring the failures further

- Train for the card's length (its command uses 200k steps and the published checkpoint is at 175k) with the published config, to separate training length from the other differences.
- Work out why the published policy measures 57.2% here against 65.4% on its model card, e.g. by running the published policy under an older LeRobot release.
- Evaluate the intermediate checkpoints at 500 episodes, so the success-against-steps curve has tight intervals.
