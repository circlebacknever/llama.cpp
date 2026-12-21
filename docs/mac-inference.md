# Qwen on Metal

This fork speeds up speculative decoding for Qwen on Metal.

The Qwen4 GGUF we tested includes a multi-token prediction (MTP) head. With that head, the same model file supplies both the draft and the target. If your GGUF is split, keep the shards together and load the first one.

For standard MTP, pass `--spec-type draft-mtp`. The fork adds `--spec-draft-adaptive` to adjust how far ahead the MTP head predicts. With `--spec-draft-n-max 5`, the limit starts at two guesses per round. When Qwen regularly accepts both, the limit rises to five.

Longer drafts require larger verification batches. We cache a graph for each common batch size so llama.cpp can switch between them without rebuilding the graph each time.

[Unsloth Studio](#unsloth-studio) | [Drafting](#drafting) | [Verification](#verification) | [Graph reuse](#graph-reuse) | [Metal kernels](#metal-kernels) | [Measurements](#measurements) | [Rebase](#before-rebasing) | [Verify](#verify)

## Drafting

If Qwen rejects an early guess, it discards every later guess because each one depends on the rejected token. Shorter drafts waste less work when rejections are frequent.

On the [train prompt](#model-checks), `--spec-draft-adaptive` cut the number of guesses almost in half. Qwen accepted about the same number either way.

| Draft limit | Tokens proposed | Tokens accepted |
| --- | ---: | ---: |
| Fixed at five | 694 | 166 |
| Adaptive, two or five | 344 | 168 |

Both runs used the same experimental standalone draft at temperature 0.8 with reasoning off. The replies differed at the same seed. These counts measure the effect of draft length on that setup.

[`common_speculative_mtp_depth`](../common/speculative.h) tracks how often the target accepts the first two guesses. That gives us the same measure of success whether the draft proposed two tokens or five.

For each sequence, [the MTP draft](../common/speculative.cpp) resets `pair_rate` to 0.5 at the start of a prompt. Its `accept()` method updates the rate only when MTP itself proposed at least two tokens.

```text
hit = 1 if n_accepted >= 2 else 0
pair_rate += (hit - pair_rate) / 16
```

Two consecutive hits at the start of a prompt raise the rate to 0.561. That clears the 0.55 threshold for five proposals. If the rate drops below 0.55, the limit returns to two.

Regardless of the limit, `--spec-draft-p-min 0.4` stops the draft early if the best candidate falls below 40% probability.

## Verification

Both settings use llama.cpp's standard MTP verifier. Qwen still scores all 248,320 tokens with the original target weights and runs all eight selected experts per token. A guess counts as a match only if the target samples the same token.

For `n` guesses, the target evaluates `n + 1` rows. The first input is the last token the target sampled. Each row predicts the token after its input. If all guesses match, the final row supplies one extra token.

At the first mismatch, the [sampler](../common/sampling.cpp) returns the matching guesses followed by the target's replacement token. Only the matches count toward `n_accepted`.

- The [server](../tools/server/server-context.cpp) trims the rejected suffix and puts the last target token in `slot.sampled` for the next pass. If the recurrent state can't roll back far enough, the server restores a checkpoint and replays the accepted sequence.
- [`accept()`](../common/speculative.cpp) pairs that token with the hidden state from row `min(n_accepted, n_rows - 1)`. If only the first of two guesses matched, the draft needs row 1. Row 2 already includes the rejected guess.

We also added `--spec-draft-relax`. A positive threshold lets the sampler substitute a draft token that survives the target's filters and meets that threshold. Leave it at the [default of zero](../common/common.h) for strict verification.

## Graph reuse

Two guesses require three verification rows. Five require six. When the batch shrinks back to three rows, llama.cpp can reuse the first graph with the new inputs.

We added [`select_verify_graph`](../src/llama-context.cpp) to save up to six graphs per context. Each graph has its own scheduler. The target indexes the slots by output count. The draft uses slot one for prediction. When it only needs to update its cache, it selects the slot by input count plus one.

Batches of six or more rows share the last slot. To avoid reusing an incompatible graph, `process_ubatch` still checks `res->can_reuse` and `ggml_backend_sched_can_reuse`.

The schedulers share temporary buffers, so llama.cpp waits for the GPU to finish before switching graphs. `sched_reserve` clears the slots on reallocation.

These slots apply to a single Qwen4 sequence on Metal with MTP or recurrent rollback enabled. The scheduler bypasses them for parallel scheduling, evaluation callbacks and the expert cache.

We also tried sharing expert weights across guesses. That experiment made little difference to generation speed.

## Cache updates

### Draft catch-up

When the draft only needs to update its attention cache, [`graph_mtp`](../src/models/qwen4exp.cpp) writes the keys and values, then returns. Since the caller needs neither logits nor embeddings, we can skip the query, the feed-forward layer and the output projection.

### Attention pools

When Qwen can attend to every visible pool, ranking the pools can't change the selection.

[`build_qsa_mask`](../src/models/qwen4exp.cpp) uses the visibility mask directly when pool cells are available, `n_group == 0` and `n_pool <= indexer_top_k / kpool`. Later layers can reuse the same mask within the graph.

Each layer still has to write its own pooled keys before it returns. Once the context grows beyond the limit, Qwen needs those keys to rank the pools. A short prompt won't expose a missing write.

### Recurrent replay

[`build_recurrent_attn_replay`](../src/models/delta-net-base.cpp) can read pending inputs directly from the buffer for a single Qwen4 sequence with in-place F32 inputs on Metal. Metal finishes reading the old inputs before it writes the new ones. If upstream fuses those operations, keep the copy unless you can guarantee the same order.

## Metal kernels

### Token selection

The MTP sampler searches a row of 248,320 scores. To find the top ten, [the Metal kernel](../ggml/src/ggml-metal/kernels/argsort.metal) splits the row into 122 tiles of up to 2,048 scores each. It selects ten IDs per tile, then finds the best ten among those 1,220 candidates.

This gives the same result as a global search. Every discarded ID already has ten IDs ahead of it in its own tile. Both passes break ties in favor of the lower ID.

[`ggml_metal_op_top_k_vocab`](../ggml/src/ggml-metal/ggml-metal-ops.cpp) stores the tile winners after the output and waits for the first pass to finish before the second reads them. The second pass runs in one threadgroup, which limits it to 2,048 candidates.

The kernel requires a single contiguous row with at least 32,768 scores and `k <= 16`. At `k = 16`, 262,144 scores fit exactly. One more score requires another tile, so the dispatcher falls back to the standard implementation.

In isolation, the top-ten search took about 21 microseconds per row, down from 230.

### Expert projections

Q4_K_M mixes weight formats. [The Metal dispatcher](../ggml/src/ggml-metal/ggml-metal-device.cpp) chooses a kernel for each matrix based on its dimensions and weight type.

Qwen's Q4_K gate and up projections take 2,048 inputs and produce 512 outputs. We use the kernel that computes four rows at a time. The down projection reverses those dimensions, which leaves half the GPU lanes idle in the original kernel.

Each 512-element row spans two blocks of 256 weights. Each block needs eight lanes. That leaves 16 of the 32 lanes free to compute another four rows. We changed [`mul_mv.metal`](../ggml/src/ggml-metal/kernels/mul_mv.metal) so the two halves work independently.

Each half sums its own results with XOR offsets 1, 2, 4 and 8. An offset of 16 would mix the two sets of rows. The dispatcher doubles the row count per group only when the output divides evenly into complete groups.

For Q8_0 matrices with 2,048 inputs, more than 6,144 outputs and one input tile, we cap each group at two output tiles. This lets more groups run in parallel without changing the order of the partial sums.

### Scheduling

[`ggml_metal_graph_compute`](../ggml/src/ggml-metal/ggml-metal-context.m) now aims to submit the first 32 graph nodes as soon as they're ready. That lets the GPU start while the CPU prepares the next batch. Subsequent batches grow to 64, 128 and finally 256 nodes. Fused operations stay together. Capture and abort callbacks use the original schedule.

For up to eight tokens, [the convolution kernel](../ggml/src/ggml-metal/kernels/ssm.metal) assigns adjacent threads to adjacent channels in groups of 128. At nine tokens the dispatcher selects the batched kernel.

When two tensors have the same shape, [the copy kernel](../ggml/src/ggml-metal/kernels/quantize.metal) can use the same coordinates for both. It still uses each tensor's own strides to find the address.

## Measurements

In an earlier test with a standalone draft, the updated fork averaged 10.23 more tokens per second than the earlier fork. Both builds used the same four writing prompts, Q4_K_M target weights, draft and adaptive settings. The difference measures the graph, cache and Metal changes together.

| Writing test | Earlier fork (tokens/s) | Updated fork (tokens/s) |
| --- | ---: | ---: |
| Four scenes, two runs each, default reasoning | 70.05 | 80.28 |
| Four scenes, one run each, reasoning off at temperature 0.8 | 67.15 | 77.05 |
| One complete short story | 67.0 | 77.5 |

With the default settings, each run generated 384 tokens including reasoning. We reversed the order of the builds on the second run. All eight pairs of replies matched byte for byte. Both builds proposed and accepted the same number of tokens within each pair.

Peak memory use rose by 146 to 183 MiB. The tests show that the builds agreed on those prompts and seeds. They don't measure writing quality.

### Embedded MTP

We also compared the embedded MTP head with a smaller standalone draft on the train prompt. We kept the adaptive settings, target weights and seed the same. Each run generated 384 tokens at temperature zero with reasoning off. We reversed the order on the second pass.

| Draft | Run 1 (tokens/s) | Run 2 (tokens/s) | Mean (tokens/s) |
| --- | ---: | ---: | ---: |
| Embedded | 64.6 | 68.5 | 66.55 |
| Standalone | 73.9 | 74.9 | 74.40 |

The standalone draft used Q4_0 output weights and scored only the first 98,304 tokens. It averaged 7.85 more tokens/s on this prompt. The two drafts produced different text, so they didn't process identical continuations. The commands below use the embedded head, which comes with the model and scores the full vocabulary.

## Before rebasing

Run these commands in zsh from the repository root on your fork branch.

Keep the previous build so you can compare both versions after the rebase. Use the same GGUF files for both runs.

## Rebase

Run the remaining commands in the same shell. Check that you're on your fork branch with a clean working tree. The `upstream` remote should point to `ggml-org/llama.cpp`.

```zsh
git status --short --branch
git remote -v
```

If the upstream remote is missing, add it once with `git remote add upstream https://github.com/ggml-org/llama.cpp.git`.

Create a backup branch before you rebase. `--no-update-refs` prevents Git from moving that backup when it rewrites your commits. Stop if any command fails.

```zsh
git fetch upstream
base=$(git merge-base HEAD upstream/master)
backup="backup/mac-inference-$(date +%Y%m%d-%H%M%S)"
git branch "$backup" HEAD
git rebase --no-update-refs upstream/master
```

If Git stops at a conflict, `git status` lists the affected files. Use `git rebase --show-current-patch` to see what the original commit changed. Resolve each conflict, stage the file with `git add`, then run `git rebase --continue`.

To cancel a rebase in progress, run `git rebase --abort`.

Even if the rebase finishes without conflicts, compare the patches before and after. Inspect each changed (`!`) or dropped (`<`) patch. If upstream added a similar optimization, check when it runs and when it falls back to the original code.

```zsh
git range-diff "$base..$backup" "upstream/master..HEAD"
git diff --check upstream/master...HEAD
```

| If upstream changed | Check before you build |
| --- | --- |
| Sampling or rollback | Count only matching guesses. Pass the final target token to the next round. Verify that the target still scores the full vocabulary. |
| Graph allocation or replay | Wait for the GPU before switching schedulers. Keep each graph with its scheduler. Check that replay reads the old inputs before Metal overwrites them. |
| Metal dispatch or kernels | Check that the host and shader agree on rows per group. For top-k, check the size of the temporary buffer and the order of the two passes. |

## Rebuild

Build in a new directory so you can still run the previous version. Replace `build` in the first line with your previous build directory. You’ll need CMake, Ninja and Apple’s compiler with Metal support.

```zsh
previous=build
candidate="build-mac-$(git rev-parse --short HEAD)"
cmake -S . -B "$candidate" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$candidate" --target llama-cli llama-server \
  test-llama-archs test-arg-parser test-speculative-rejection-sampling \
  test-metal-graph-optimize test-backend-ops
```

## Verify

Check that both programs list `--spec-draft-adaptive` and `--spec-draft-relax`. The argument test checks the two draft limits and confirms that relaxed matching defaults to zero. The sampler test uses a small generated model. You'll still need the [Qwen tests](#model-checks) to check rollback and graph reuse together.

```zsh
bin="$candidate/bin"
"$bin/llama-cli" --help | grep -E 'spec-draft-(relax|adaptive)'
"$bin/llama-server" --help | grep -E 'spec-draft-(relax|adaptive)'
ctest --test-dir "$candidate" --output-on-failure \
  -R '^(test-arg-parser|test-speculative-rejection-sampling|test-metal-graph-optimize)$'
```

### Metal checks

Each command compares Metal results against the CPU. Check the number of cases that ran. A command can report success even when its filter selects zero cases. If that happens, check the device name and the [test cases](../tests/test-backend-ops/).

```zsh
"$bin/test-backend-ops" test -b MTL0 -o TOP_K \
  -p 'ne=\[(32767|32768|32769|248320|262144|262145),1,1,1\]'
"$bin/test-backend-ops" test -b MTL0 -o SSM_CONV \
  -p 'ne_a=\[((5|6|9|11|12),8192,1|(4|5|8|10|11),129,2),1\]'
"$bin/test-backend-ops" test -b MTL0 -o MUL_MAT_ID \
  -p 'type_a=q4_K,type_b=f32,n_mats=16,n_used=8,b=0,m=(2048|512),.*k=(512|2048),'
"$bin/test-backend-ops" test -b MTL0 -o MUL_MAT \
  -p 'type_a=q8_0,type_b=f32,m=(6145|12288),n=(2|3|6|8),k=2048,'
```

### Model checks

Set `model` to your local GGUF or its first shard. Both tests compare ordinary generation against adaptive MTP. At temperature zero, Qwen picks the highest-scoring token. `LLAMA_TRACE=1` shows how many guesses matched in each round.

```zsh
model="/path/to/model-00001-of-00002.gguf"
base_args=(--offline -m "$model" -c 4096 -t 5 -fa on -ngl 99)
mtp_args=(--spec-type draft-mtp --spec-draft-adaptive --spec-draft-n-max 5 --spec-draft-p-min 0.4 --spec-draft-relax 0)
story='Write the first 500 words of a mystery set aboard a silent train. Use first-person present tense. Start in the middle of an argument.'
for mode in plain adaptive; do
  flags=()
  if [[ $mode == adaptive ]]; then
    flags=("${mtp_args[@]}")
  fi
  LLAMA_TRACE=1 "$bin/llama-cli" "${base_args[@]}" "${flags[@]}" -st --simple-io \
    --temp 0 --reasoning off -n 384 --seed 271 --perf -v -p "$story"
done
```

Find a round where Qwen accepted the first guess but rejected the second. Compare what both runs wrote next. If every guess matched, try another prompt.

The copy test below encourages five guesses per round. On this model the prompt used 1,922 tokens. Another 192 tokens took it past 2,048, where Qwen can start ranking attention pools. Check the prompt length if the chat template changes.

```zsh
long_story='Copy the final 24 lines exactly, including the line numbers. Start with line 157. Do not add commentary.'
for i in {1..180}; do
  long_story+=$'\n'"Line $i: red green blue."
done
for mode in plain adaptive; do
  flags=()
  if [[ $mode == adaptive ]]; then
    flags=("${mtp_args[@]}")
  fi
  LLAMA_TRACE=1 "$bin/llama-cli" "${base_args[@]}" "${flags[@]}" -st --simple-io \
    --temp 0 --reasoning off -n 192 --seed 271 --perf -v -p "$long_story"
done
```

Look for a round where Qwen accepted all five guesses. Use the train prompt to measure writing speed. Copying predictable text gives the draft an unusually high acceptance rate.

If the replies differ, find the first token where they disagree. A change in batch size can tip a close decision through rounding. If the first difference repeatedly follows a rejection, check which hidden state the draft kept and how far the server rolled back.

To check whether graph reuse contributes, repeat the run with `LLAMA_GRAPH_REUSE_DISABLE=1` before `"$bin/llama-cli"`. This disables graph reuse throughout llama.cpp.

### Speed check

Compare the previous build with the new one. The loop uses the model and flags from the previous tests. It reverses the run order on the second pass.

```zsh
for dir in "$previous" "$candidate" "$candidate" "$previous"; do
  echo "$dir"
  "$dir/bin/llama-cli" "${base_args[@]}" "${mtp_args[@]}" -st --simple-io -n 384 --seed 271 --perf -v -p "$story"
done
```

Look for `creating MTP draft context against the target model` at startup. Compare the replies and the `Generation:` rates. If the new build is consistently slower, two counters can help narrow down the cause.

- If `draft acceptance` falls, check the model revision and sampler settings.
- If acceptance stays steady but `graphs reused` falls, check the scheduler. The counter includes graphs outside verification, so a drop alone doesn't identify the cause.

## Unsloth Studio

Studio runs `llama-server` directly. In **Settings**, choose **Custom llama.cpp folder** and select the directory that contains the fork's `llama-server`. This setting affects other GGUF models too.

To print the directory from the repository root, run the command below. It uses the build from [Rebuild](#rebuild) or defaults to `build` in a fresh shell.

```zsh
printf '%s\n' "$PWD/${candidate:-build}/bin"
```

1. Select a Qwen4 GGUF with an embedded MTP head. Set **Parallel Slots** to **1** so the fork can reuse verification graphs. Use a 4,096-token context to match the terminal tests.
2. In **Extra Arguments**, replace any previous speculative decoding flags with one line from the table. Remove any separate draft path. Studio passes the flags directly to the server.
3. Reload the model. Look for `creating MTP draft context against the target model` in the server log. If the server rejects `--spec-draft-adaptive`, check that Studio loaded the fork's binary.

| Mode | Extra Arguments |
| --- | --- |
| Adaptive MTP | `--spec-type draft-mtp --spec-draft-adaptive --spec-draft-n-max 5 --spec-draft-p-min 0.4 --spec-draft-relax 0` |
| Standard MTP | `--spec-type draft-mtp` |

To restore Studio's default runtime, remove the custom arguments, select **Use bundled** and reload the model. Llama.app uses its own executable.

## Rollback

If the new build fails, point Studio back to the previous `bin` directory and reload the model. For terminal chat, run `"$previous/bin/llama-cli" "${base_args[@]}" "${mtp_args[@]}"` in the shell you used for the model checks.

To inspect the old source after a completed rebase, start with a clean working tree and run `git switch --detach "$backup"`. Use `git switch -` to return.
