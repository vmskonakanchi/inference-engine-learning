## Quest 01: Attention (done)
- Implemented scaled dot-product attention in NumPy: scores, √d scaling,
  optional causal mask, max-subtracted softmax, weighted sum of V.
- Verified against torch F.scaled_dot_product_attention on random inputs,
  causal and non-causal (all match).
- Tests: row sums = 1, zeros above diagonal when causal, row 0 = [1,0,0],
  no NaN on large scores.
- Concepts: Q/K/V come from X @ W_q/W_k/W_v; scores are (T, T) so cost is
  quadratic in T; causal masking is what makes K/V caching possible.
- Bug lesson: Colab runs the last-executed definition, so re-run the cell
  after editing.
- Rebuilt the function from a blank cell.

## Quest 02: Tiny Transformer (code done, No-Cheating Test pending)
Decision: single sequence, no batch dimension. Shapes are (T, D), heads are
(H, T, d_head), logits are (T, V). Batching (B, padding, per-sequence masks)
moves to Quest 07. Plan edited accordingly.
Config: V=50, D=16, H=2, FFN hidden=4D=64, 2 layers, max_len=32.
Total params: 8626.

### Milestone 1: PyTorch attention (done)
- Ported attention to PyTorch, (T, D) in and out.
- Checked with independent Q, K, V (Q=K=V hides K/V mix-ups).
- Max diff vs reference: 2.4e-07 causal, 6e-08 non-causal (float32 noise).
- weights shape (5, 5), rows sum to 1, triu(w, 1).max() = 0.0.
- Concept: scores[i, j] = how well token i's query matches token j's key.
  (T, T) = every token paired with every token, hence O(T^2). In decode,
  Q is (1, d) so scores is (1, T).

### Milestone 2: Multi-head attention (done, Red, written without AI)
- W_q, W_k, W_v, W_o as nn.Linear(D, D, bias=False) = 4 x 256 = 1024 params.
  project (T,D) -> view (T,H,d_head) -> transpose (H,T,d_head)
  -> loop heads through my attention() -> cat dim=-1 (T,D) -> W_o.
- Tests: output (5, 16); params 1024; causality holds.
- Reference check vs F.scaled_dot_product_attention on column slices
  [:, :8] and [:, 8:] with the same weights: max diff 5.96e-08.
- Concepts:
  - view regroups, never duplicates: (T, D) -> (T, H, d_head), not
    (T, D, H). The total count of numbers must stay equal.
  - Transpose changes strides, not memory, so the result is non-contiguous.
    Cut columns with view first, then reorder axes.
  - Split happens after W_q/W_k/W_v, so each head still sees a learned view
    of the full token.
  - attention() has no parameters. The four Linears are the only learnable
    numbers. Q=K=V=x gives symmetric, self-biased scores.
  - W_o mixes the heads; without it each half of the output depends on one
    head only.
  - Each head has its own K and V, so the KV cache is H x d_head numbers per
    token per layer (Quest 05).

### Milestone 3: FeedForward + Block (done)
- FeedForward: Linear(D, 4D) -> GELU -> Linear(4D, D), with biases.
  Hand count: fc1 1024+64 = 1088, fc2 1024+16 = 1040, total 2128.
- Block (pre-norm): x = x + attn(ln1(x)); x = x + ffn(ln2(x)).
  Params: attention 1024 + FFN 2128 + 2 LayerNorms 64 = 3216.
- Tests: FFN changes only the edited row (no token mixing); Block keeps
  causality (out[:3] unchanged, out[3:] changed); no NaNs.
- Concepts:
  - Attention gathers info across tokens; FFN computes on each token alone.
  - GELU stops two Linears from collapsing into one matrix.
  - Bias = one learned number per output. Linear params = in x out + out.
  - LayerNorm works per row: subtract mean, divide by std, then learned
    gamma and beta (2D params). ln(x * 100) == ln(x), ln(x + 3) == ln(x).
  - Residual needs matching shapes, so every sublayer returns (T, D).

### Milestone 4: Embeddings + positions (done)
- tok_emb Embedding(50, 16) = 800; pos_emb Embedding(32, 16) = 512; total 1312.
- nn.Embedding is a row lookup (weight[ids]), not a multiply.
- Same token at two positions: identical token rows, different sums.
- Concepts:
  - Attention scores come from each token's own vector, so swapping tokens
    changes no pairwise score. Position must be added to the vector.
  - A flat "+index" is erased by LayerNorm (constant shift), so position
    must be a learned pattern of D numbers.
  - max_len = max number of tokens (context limit), not token length.

### Milestone 5: Full model (done)
- Embeddings -> 2 Blocks (ModuleList) -> final LayerNorm -> lm_head
  Linear(D, V).
- Param count: 1312 + 2 x 3216 + 32 + 850 = 8626 (matches sum(p.numel())).
- Tests: logits (6, 50); no NaNs; causality at model level (changing ids[3]
  leaves logits[:3] identical). Rebuilt the class from a blank file.
- Concepts:
  - Logits are raw scores, not probabilities. Row i scores the next token
    after position i using tokens 0..i. Column v = vocab word v.
  - V is fixed at both ends (embedding rows, head columns): no 51st word.
  - Generation uses only the last row. Old tokens can skip lm_head but not
    the Blocks, because later attention needs their K and V.

### Milestone 6: Trace one token (done)
- Traced position 3 of a 6-token input through emb, each block's attn/ffn/
  residual, final LN and logits. Manual loop matches model(ids)
  (allclose True). Untrained argmax at pos 3 = 0 (noise).
- Only attention mixes information between tokens; every other stage is
  per-row. This is why only K and V need caching (Quest 05).

### Evidence left behind
- Code and passing tests for all milestones.
- Mermaid pipeline diagram with residual skips and shapes.
- Parameter table (total 8626).
- One-token trace output.

### Bug lessons (all caught by review or tests)
- Linear(D, H) was wrong: second arg is output size.
- Layers are called self.W_q(x), not x @ self.W_q. Modules need
  super().__init__().
- A layer defined in __init__ but never called is a silent bug (W_o, and
  max_len / max_layers arguments that were ignored).
- Create layers in __init__, not in forward (LayerNorm(x) in forward was
  wrong twice: wrong argument, and fresh untrained weights every call).
- Typo forware instead of forward gives NotImplementedError.
- Block loop read the embeddings instead of the previous block's output, so
  block 0 was ignored and every test still passed. Proof: zero block 0's
  weights and check that logits change.
- lm_head was a LayerNorm instead of Linear(D, V).
- Hand count: the LayerNorm pair is 64 once, not twice (3216, not 3280).
- Comments must describe the data shape, not the weight shape
  (lm_head output is (T, V), not (D, V)).

## Quest 03: Tokenizer + Sampling (code done, diagram + predictions pending)
- Tokenizer: char-level, vocab 30 (<pad>=0, <unk>=1, <eos>=2, space, a-z),
  must stay <= V=50. encode maps unknown chars to <unk> (int 1); decode skips
  <pad>/<eos>, keeps <unk> visible, handles IDs 30-49 (valid model outputs).
- Length policy: serving layer + generation loop own it. Prompt > max_len is
  rejected (not truncated). Loop stops at 32 TOTAL tokens, or max_new_tokens,
  or <eos>.
- softmax: max-subtraction (shift invariance makes it legal).
- greedy / temperature / top-k: all return a token ID (int), never a value.
  T=0 -> greedy; K=1 -> greedy; K>=V -> plain sampling. Ties at the top-k
  threshold are kept (strict <).
- Measured: entropy/argmax-rate/distinct table on peaked vs flat logits.
  Temperature rescales gaps, so it does little on flat logits; top-k caps
  the tail (K=5 on flat -> entropy ~ln 5).
- Tests: 10 tokenizer, 9 softmax, 14 sampling, 10 generate (stub + real model).
- Untrained model output is gibberish with ~40% <unk> (IDs 30-49): expected.
- Observed: the model input grows by 1 each step (calls = [2,3,4,5,6]),
  so every step recomputes the whole sequence. Quest 05 fixes this.
- Milestone 6 done: generate() with stub-model tests (exact call counts)
  and real-model invariants. Diagram saved (three zones + loop).

### Bug lessons
- Returned the max value instead of its index (argmax vs max).
- Fallback of the wrong type: string where an int was needed, int where a
  string was needed. Output looked right by accident.
- Softmax without max-subtraction passed on friendly random inputs.
- torch.topk returns (values, indices); the threshold is values[-1].
- Loop bound <= max_len allows 33 tokens; check len(ids) < max_len.
- Iterating a tensor gives 0-d tensors that never match dict keys.

## Quest 04: Prefill vs Decode (done; cache-speedup prediction skipped)

### Setup
- Timing lives inside generate(): optional `stats` list, one record per model
  call: (step, tokens fed, seconds). Step 0 = prefill, steps 1+ = decode.
  `stop_on_eos=False` in benchmarks so every run has the same step count.
- Benchmark: 3 warm-ups discarded, 20 reps, median per step, fixed sampling
  seed, assert on record count. Sweep P = 4, 8, 16, 32, 64; 15 new tokens.
- Counting: tokens fed is counted BEFORE sampling (work in the call).
  Timer covers model call + sampling. Step 0 produces token 1, so N generated
  tokens = 1 prefill call + (N-1) decode calls. One model call per GENERATED
  token; each call can carry many FED tokens.
- Configs (V=50, 8 layers, max_len=256, FFN 4D): D=512/H=8 = 25,386,034
  params; D=256 = 6,401,586 params. Both match the hand count.
- Threads: every table records torch.get_num_threads(). Official baseline =
  1 thread. 6-thread tables are secondary.

### Official baseline: 1 thread (median ms; N/1 = last decode step / first)
D=512
| P  | fed0 | fedN | TTFT  | dec1  | decN  | N/1  | tok/s |
|----|------|------|-------|-------|-------|------|-------|
| 4  | 4    | 18   | 3.403 | 3.425 | 3.968 | 1.16 | 273.1 |
| 8  | 8    | 22   | 3.464 | 3.492 | 4.021 | 1.15 | 264.4 |
| 16 | 16   | 30   | 3.808 | 3.876 | 4.319 | 1.11 | 245.0 |
| 32 | 32   | 46   | 4.313 | 5.245 | 5.635 | 1.07 | 185.0 |
| 64 | 64   | 78   | 6.380 | 7.297 | 7.728 | 1.06 | 133.3 |

D=256
| P  | fed0 | fedN | TTFT  | dec1  | decN  | N/1  | tok/s |
|----|------|------|-------|-------|-------|------|-------|
| 4  | 4    | 18   | 1.558 | 1.579 | 2.000 | 1.27 | 574.1 |
| 8  | 8    | 22   | 1.663 | 1.671 | 2.083 | 1.25 | 526.8 |
| 16 | 16   | 30   | 1.954 | 1.992 | 2.204 | 1.11 | 478.7 |
| 32 | 32   | 46   | 2.227 | 2.458 | 2.749 | 1.12 | 382.7 |
| 64 | 64   | 78   | 3.269 | 3.541 | 3.849 | 1.09 | 271.8 |

### Secondary: 6 threads (default)
D=512
| P  | TTFT   | dec1   | decN   | N/1  | tok/s |
|----|--------|--------|--------|------|-------|
| 4  | 6.894  | 6.990  | 7.503  | 1.07 | 137.5 |
| 8  | 6.973  | 7.130  | 7.528  | 1.06 | 135.9 |
| 16 | 7.250  | 7.407  | 7.755  | 1.05 | 132.3 |
| 32 | 7.791  | 8.678  | 10.035 | 1.16 | 112.7 |
| 64 | 10.589 | 11.996 | 12.303 | 1.03 | 82.4  |
D=256
| P  | TTFT   | dec1   | decN   | N/1  | tok/s |
|----|--------|--------|--------|------|-------|
| 4  | 4.915  | 4.957  | 5.353  | 1.08 | 195.5 |
| 8  | 4.928  | 4.947  | 5.345  | 1.08 | 194.2 |
| 16 | 5.138  | 5.235  | 5.441  | 1.04 | 187.7 |
| 32 | 5.497  | 5.870  | 7.158  | 1.22 | 166.0 |
| 64 | 7.471  | 7.716  | 7.999  | 1.04 | 127.5 |

### Tokens fed over 15 generated tokens (noise-free baseline)
| P  | No cache (15P+105) | With cache (P+14) | Ratio |
|----|--------------------|-------------------|-------|
| 4  | 165                | 18                | 9.2x  |
| 8  | 225                | 22                | 10.2x |
| 16 | 345                | 30                | 11.5x |
| 32 | 585                | 46                | 12.7x |
| 64 | 1065               | 78                | 13.7x |
Quest 05: measure the wall-clock speedup and compare with this token ratio.

### Predictions vs results
1. TTFT vs P: grows with P. Not flat, not quadratic. Shape = large fixed
   floor plus a small per-token slope. (The apparent "bend" at 6 threads was
   mostly the exp step below, not gradual growth.)
2. Step 14 vs step 1: I predicted ~15x slower. Work ratio is (P+14)/(P+1)
   (3.6x at P=4, 1.2x at P=64). Measured time ratio was 1.03-1.27x.
3. Tokens per call: matched exactly (P at prefill, P+k at decode step k
   without a cache; 1 with a cache).

### Findings
- No cache: TTFT and decode step 1 are nearly identical at P=4 (D=512,
  1 thread: 3.403 vs 3.425 ms). Prefill and decode are the same operation on
  slightly different inputs. The contrast needs the cache (Quest 05).
- Time per call is a fixed cost plus a small per-token cost. D=256, P=4 row:
  ~1.4 ms fixed + ~0.032 ms per fed token (D=512: ~3.2 ms + ~0.040).
  The line fitted on the P=4 row predicts the P=64 last step within ~1.2%
  (3.90 ms vs 3.849 measured). Per-token part is ~8% of a call at 4 tokens,
  up to ~30% at 18. That is why 3.6x more tokens changed time by ~1.3x.
- The fixed part = weights streamed memory -> cores once per call (every
  token in the call reuses them) + Python/PyTorch dispatch of many tiny
  per-head ops. This data cannot separate the two. Profiler: triu/max/exp
  are 39-55% of self time; matmuls ~18-20%.
- Crossover where attention's T^2 term overtakes the linear terms is
  T ~ 6D. All sweeps are far below it, so linear terms dominate.
- Threads: 6 threads lost to 1 thread at D=256 and D=512 and at every prompt
  length 4-64. 1T vs 6T TTFT speedup: D=512 2.0x (P=4) / 1.7x (P=64);
  D=256 3.2x / 2.3x. The loss shrank with model size and prompt length.
  Larger models NOT tested; no break-even found.
- Model call counts verified from profiler (64 triu/max/exp, 160 mm, 17
  addmm/layer_norm, 8 gelu): no layer skipped.

### P=32 investigation (closed)
- 6 threads: step at fed=46 (~+1.2 ms). Profiler: aten::exp 4 -> 19.6 us/call.
- Micro-test, 6 threads: torch.exp 1.54 us at n=2048 -> 17.62 us at n=2049
  (~11x). 1 thread flat (1.3-1.9 us) across 1500-3000. Verified: cliff at
  2048/2049, multi-thread only. Scores at T=45 have 2025 elements, T=46
  has 2116. Mechanism (grain-size parallel dispatch) is consistent with the
  data, not proven. Tested on a 1D tensor, not the (T, T) scores.
- 6 threads lost to 1 even at n=5000 (19.1 vs 2.75 us).
- 1 thread: no jump at fed=46 at either size. Chain complete.

### Open items
- Step 0 -> step 1 gap at P>=32 (D=512 ~0.9 ms, D=256 ~0.25 ms), absent at
  P<=16, persists at 1 thread, not tied to a fixed token count. Cause unknown.
  Next: time isolated forward passes at T = 32, 33, 64, 65 if it matters.
- Cache-speedup prediction (Q05): NOT recorded. Reference only, unmeasured:
  cached call extrapolates to ~1.43 ms (1.4 + 0.032 x 1).
- Fix candidates, NOT applied (to keep the Q05 baseline): build the causal
  mask once per forward; batch heads instead of looping. If batched, an
  (H, T, T) scores tensor with H=8 crosses 2048 elements at T=17 (untested).

### Explanation (my words, reviewed)
- Prefill: one call with P tokens. P logit rows computed, only the last row
  used, 1 token out. Tokens are processed in parallel.
- Decode: one call per generated token. No cache: step k feeds P+k tokens
  (P=5, 5 calls: 5+6+7+8+9 = 35 total). With a cache: 1 token per call
  (5+1+1+1+1 = 9 total). Each token needs the previous sampled one, so decode
  is sequential.
- With a cache, prefill is limited by compute (large matmuls over all P
  tokens; the principle, not something my tiny runs reached). Decode is
  limited by memory bandwidth: every call reads all the weights plus the
  whole KV cache from memory into the cores for one token's arithmetic.
- Timings missed the work ratio because each call pays a large fixed cost and
  each extra token adds a small one.
- Wrong assumption: expected step 15 ~15x slower than step 1. Work ratio is
  (P+14)/(P+1), and fixed cost per call dominated, so time barely moved.

### Bug lessons
- `is_prefill = False` was set before the `if is_prefill:` check, so the
  branch never ran. No error, no output. Put a counter or assert on any
  branch you rely on.
- Folded the fixed cost into the per-token multiplier (answers of ~8 ms and
  ~35 ms vs measured 2 ms and 3.8 ms). Sanity-check hand arithmetic against
  the tables.
- Confused final sequence length (10) with tokens fed (35). Keep "generated"
  and "fed" separate, and "per call" and "total" separate.
- Two earlier explanations of the timing floor were overturned by later
  measurements (Python overhead -> thread overhead -> many tiny ops). Label
  causes "unverified" until a test isolates them.
- Benchmarks must record the thread count; results differ by 2-3x.

### Evidence left behind
- Timing harness (generate stats + bench_one + sweep), 1-thread and 6-thread
  tables, token-total table, profiler outputs, exp micro-test, written
  explanation.

## Next
- Quest 05: KV cache. Pin torch.set_num_threads(1) for evidence runs.
  Compare cached and uncached steps at the same position, and keep step 0
  separate. Before building, write the speedup prediction (per call and
  whole generation) and compare with the token ratios above.

## Quest 05: KV Cache (done; Red, written without AI)

### Setup
- Cache = per-request state created in generate(): a list of NL slots, one per
  layer. Each slot is None until first use, then a mutable list [K, V]. Each of
  K and V is shaped (H, T, d_head); appended on dim=1 (the T axis) each decode
  step. All cache handling lives inside MultiHeadAttention; attention() is the
  unchanged Q04 math function (no cache argument).
- Threading: generate() -> Transformer.forward(ids, cache, start_pos) ->
  Block.forward(x, cache, layer) -> MHA.forward(x, cache, layer). The Transformer
  routes cache[layer] to each block; MHA mutates the slot in place so the change
  is visible back in generate() (rebind would not persist; in-place mutation does).
- Position: Embeddings.forward(ids, start_pos) uses arange(start_pos, start_pos+T).
  Prefill start_pos=0; decode start_pos = len(ids)-1 (position of the one fed token).
- Mask: need_causal = (T > 1). Prefill (many rows) masks; decode (one row) does
  not, because the single new query sits at the end with no future token to hide.
- generate() refactor: prefill once (feed P tokens, start_pos=0, recorded as step
  0 with tokens_fed=P), then one new token per decode step (feed [new_id],
  start_pos=len(ids)-1, tokens_fed=1). Default behaviour otherwise unchanged
  (stats, stop_on_eos, max_len). Timer wraps the model call only.

### Correctness (mandatory gate, passed)
- Oracle = uncached: feed full sequence each step with a throwaway [None]*NL cache
  (empty cache -> prefill branch -> Q04 behaviour), never reused.
- Cached vs oracle on "abcd", seed 0, T=0.8/K=10, 10 steps: logits allclose at
  every step and identical sampled tokens.
  - step 0 (prefill): max|diff| = 0.0 (bit-identical).
  - steps 1-9: max|diff| ~1e-7 (float32 noise from cat vs recompute order);
    sampled tokens identical.
- generate() cross-check: output == hand-derived cached path (same seed), and
  stats = 1 prefill (fed=P) + N decode (fed=1), steps 0..N.

### Speedup: cached vs uncached, same position, last decode step at P+14
Protocol: 1 thread, 3 warm-ups discarded, median of 20 reps, G=15 generated
tokens. Uncached = feed full (P+G) sequence; cached = build cache then time the
final 1-token step only. Config = Q04 benchmark models (V=50, H=8, 8 layers,
max_len=256).

D=256 (speedup = uncached decN / cached decN)
| P   | uncached (ms) | cached (ms) | speedup |
|-----|---------------|-------------|---------|
| 4   | 2.120         | 0.879       | 2.41x   |
| 16  | 2.215         | 0.891       | 2.49x   |
| 64  | 3.847         | 0.918       | 4.19x   |
| 128 | 6.926         | 1.077       | 6.43x   |
| 192 | 11.211        | 1.116       | 10.04x  |
| 240 | 14.255        | 1.153       | 12.37x  |

D=512
| P   | uncached (ms) | cached (ms) | speedup |
|-----|---------------|-------------|---------|
| 4   | 4.018         | 1.424       | 2.82x   |
| 16  | 4.401         | 1.447       | 3.04x   |
| 64  | 7.806         | 1.614       | 4.84x   |
| 128 | 12.853        | 1.718       | 7.48x   |
| 192 | 18.935        | 1.766       | 10.72x  |
| 240 | 23.149        | 1.807       | 12.81x  |

### Predictions vs results
1. Worksheet (built on the Q04 D=256 model 1.4ms fixed + 0.032ms/token):
   predicted 1.38x at P=4 and ~2.7x at P=64 (last decode step).
   Measured D=256: 2.41x at P=4, 4.19x at P=64 -> HIGHER than predicted.
   Cause: the cached 1-token step measured ~0.88 ms, BELOW the 1.4 ms Q04 "fixed
   cost" floor. So part of what Q04 called fixed was actually per-token attention
   work (K/V over the whole sequence) that the cache removes. The floor was less
   fixed than the linear fit implied. (Third overturn of the Q04 timing-floor
   story; consistent with data, mechanism not isolated further.)
2. Ramp prediction: "P grows -> speedup grows; D grows -> speedup grows."
   - P: CONFIRMED. Speedup climbs 2.4x -> 12.4x (D=256). Cached time nearly flat
     (0.88 -> 1.15 ms over a 60x change in P, decode feeds 1 token always);
     uncached grows linearly. Still far below the work ratio ((P+14)/1 ~ 254 at
     P=240), so fixed cost still caps it hard.
   - D: CONFIRMED but weak. D=512 beats D=256 at every P (e.g. 2.82 vs 2.41 at
     P=4), but by tenths of an x. (Assistant predicted flat-D and was wrong: the
     cached step is overhead-bound and grows slower with D than the uncached
     matmul-bound step, so the ratio rises. Minor effect next to P.)

### Memory growth
- Hand derivation (D=256, NL=8, float32): bytes/token = 2 (K,V) x NL x D x 4
  = 2 x 8 x 256 x 4 = 16384 B = 16 KiB/token. (H x d_head = D, so per head per
  token is d_head numbers; summed over H heads = D numbers for K, D for V.)
- Measured (sum K.numel()+V.numel() over layers x element_size): flat 16384
  B/token at 1, 10, 50, 100, 200 tokens. Integer-exact match, linear growth.
- Scale: 4 MiB per full sequence (256 tokens); 100 concurrent full sequences
  = 400 MiB of KV cache before weights. This is the Quest 06 (paged attention)
  problem.

### Findings
- Cached decode is nearly independent of P (feeds 1 token); uncached decode is
  linear in P. The speedup therefore grows with sequence length and is the whole
  point of the cache.
- Speedup is real but capped well below the work ratio by a large fixed per-call
  cost (weight streaming + op dispatch) that the cache cannot remove.
- Correctness came down to position and append discipline, not the matmul.

### Open items
- Carried from Q04, still open: step-0 -> step-1 gap at P>=32 (cause unknown);
  larger-model thread behaviour untested.
- Fix candidates still NOT applied (deliberately, to keep this baseline stable):
  build causal mask once per forward; batch heads instead of looping. If heads
  are batched, an (H, T, T) scores tensor with H=8 crosses 2048 elements at
  T=17 (the measured torch.exp multithread cliff; untested here, 1 thread anyway).
- Cache-build loop in the benchmark is a Python per-token loop (outside the
  timer); fine for evidence but not representative of a batched/vectorised fill.

### Explanation (my words)
<!-- TODO (learner, own words, assistant closed): Explain in your own words:
     - what the cache stores and why only K and V (not Q, not the attention output)
     - prefill vs decode: tokens fed, mask or not, and why decode needs no mask
     - why the wall-clock speedup is smaller than the token-count work ratio
     - the memory tradeoff and why it becomes the bottleneck at scale -->

### Bug lessons (my words)
<!-- TODO (learner, own words): the bugs you actually hit and the mechanism of each:
     - rebind vs in-place mutation (None slot never persisted)
     - tuple vs list for the cache slot (item assignment)
     - layer indexing on both sides of the concat (cache[layer][...])
     - position bug: one-token decode defaulted to position 0 (start_pos fix)
     - step number != position index (same bug reappeared inside the test harness)
     - "I ran it" is not evidence; the saved output is -->

### Evidence left behind
- Cache implementation in MHA (append on dim=1, per-layer slots).
- Correctness harness (oracle vs cached, step-by-step allclose + token match).
- generate() verification cell (output match + stats sanity).
- Speedup sweep (P x D grid, 1 thread, median) with tables above.
- Memory-growth cell (measured bytes vs hand formula, integer-exact).
- No-Cheating Test passed (shapes, fixed-cost cap, benchmark protocol).

### Next
- Quest 06: paged attention / KV-cache memory management. The 4 MiB-per-sequence
  figure and the growing per-request cache are the motivation. Carry the open
  Q04 timing-floor and thread items forward.

## Quest 06: Request Queue (done; Yellow — queue is non-critical impl, learner-designed)

### Setup
- First serving quest. Shift from "one sequence through the model" to "many
  clients, one worker, who waits and in what order."
- `GenRequest`: carries prompt + params (temp, top_k, max_tokens) and its own
  three timestamps. State transitions stamp them:
  - `update_in_queue(id)`: status IN_QUEUE, arrival_time = perf_counter(), id set.
  - `update_processing()`: status PROCESSING, start_time, in_queue_time = start - arrival.
  - `update_done()`: status DONE, end_time, execution_time = end - start,
    total_time = end - arrival.
- `RequestManager`: holds a `deque` of pending requests, the model, the tokenizer,
  and a completed list. `add()` guards `max_req` (raises QueueFullError), stamps
  arrival, enqueues. `run()` drains FIFO: popleft -> stamp start -> generate() ->
  stamp done -> append to completed. Per-request generator seeded by id
  (reproducible per request).
- `RequestCounter`: class-level id source (get_and_increment).
- Scope: single worker, single-threaded burst (add N, then run()). "Concurrent
  clients" = simulated concurrent arrivals, not real threads. All timing uses
  perf_counter() (switched from time.time()).

### The latency split (definition of done)
- queue_wait = start - arrival
- execution  = end - start
- total       = end - arrival = queue_wait + execution
- Why the split matters: total latency alone hides the cause. Same 5s total can be
  slow compute (fix: faster model / batching) or long queue wait (fix: more
  workers / scheduling). Measuring the two separately tells you which lever to pull.

### Results (N=5, tiny model D=16/H=2/2 layers, 1 thread, prompt "abc")
| id | queue_wait (ms) | exec (ms) | total (ms) | status |
|----|-----------------|-----------|------------|--------|
| 0  | 0.13            | 2.89      | 3.01       | DONE   |
| 1  | 3.03            | 2.56      | 5.59       | DONE   |
| 2  | 5.59            | 1.94      | 7.53       | DONE   |
| 3  | 7.54            | 2.28      | 9.82       | DONE   |
| 4  | 9.82            | 1.68      | 11.51      | DONE   |

### Predictions vs results
- Prediction: with 1 worker and N requests arriving together, the Nth request's
  total latency = (N-1)*E + E; queue wait grows linearly (O(N)), execution flat
  (O(1) per request).
- CONFIRMED. Queue wait climbs 0.13 -> 9.82 ms monotonically; execution stays
  ~1.7-2.9 ms with no trend vs position; total = wait + execution every row.
- Observation: request k's wait ~= cumulative execution of requests 0..k-1 (e.g.
  request 2 waited 5.59 ms ~= 2.89 + 2.56 of the two ahead). A request's wait IS
  the sum of everyone's compute ahead of it.

### Tests (6, all passed)
1. All N complete, queue drained, all status DONE.
2. Timestamp ordering arrival <= start <= end per request.
3. Split sums: |queue_wait + execution - total| < 1e-6.
4. Queue wait non-decreasing with arrival order, last strictly > first.
5. Execution does not scale with queue position (max < 3x min).
6. QueueFullError on exceeding max_req (11th add to a 10-queue).

### Open items / limitations (not bugs)
- Single worker, single-threaded simulated burst. Real concurrency (threads /
  async / network clients) is deferred to Q13/Q15.
- `RequestCounter.__total_requests` is name-mangled, so the test's
  `RequestManager._total_requests = -1` reset line is dead code; ids climb across
  runs. Harmless to the asserts (they don't depend on exact ids). Should be a
  per-instance counter or a correctly-named reset.
- `run()` has no try/except: a request that errors mid-generation would crash the
  drain loop and starve everything behind it. A real serving loop isolates
  per-request failures.
- top_k/temp are per-request; max_req is per-manager. Fine, slightly inconsistent.

### Explanation (my words)
<!-- TODO (learner, own words, assistant closed):
     - what problem the queue solves when N clients hit 1 worker (order + holding
       of contention for a scarce worker; NOT a memory problem at this stage)
     - the request lifecycle and where each timestamp is stamped
     - why measuring queue wait and execution SEPARATELY matters (which lever to pull)
     - why the queue manages contention but the single worker is the bottleneck -->

### Bug lessons (my words)
<!-- TODO (learner, own words):
     - time.time() vs perf_counter() for durations (monotonic, right tool)
     - queue_wait = start - arrival (later minus earlier; the sign slip)
     - class-level counter couples instances through global state (name-mangling
       made the reset silently do nothing)
     - "I ran it" is not evidence; the saved output is -->

### Evidence left behind
- GenRequest + RequestManager + RequestCounter (queue, FIFO drain, timestamps).
- Test cell (6 asserts) with the per-request wait/exec/total table.
- No-Cheating Test passed (after re-answering "what problem" and "the distinction").

### Next
- Quest 07: Continuous Batching. Q06 proved the single worker is the bottleneck;
  Q07 runs many requests per model call. The batch dimension, padding, and
  per-request start_pos (the Q02-deferred shape change) enter here.
