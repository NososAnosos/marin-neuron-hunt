# Lens fit: SelfIE adapter for Marin 32B

**Request:** `selfie-adapter-001` (type E, custom), revision 5 (pilot implementation for review)
**Lens:** selfie-adapter
**Follows:** SelfIE, Chen, Vondrick and Mao 2024 (https://arxiv.org/abs/2403.10949); adapter training on interpretability artifacts with unit-norm inputs and an injection-scale search, Pepper et al. (https://arxiv.org/abs/2602.10352); faithfulness controls after Patchscopes (https://arxiv.org/abs/2401.06102) and Faithful-Patchscopes (https://arxiv.org/abs/2602.00300)
**Model:** marin-community/marin-32b-base @ f19b3466 (Qwen3 architecture, d_model 5120, MLP width 27648, 64 layers)
**Atlas snapshot:** main @ 8b59654 (1,434 explanation files, 1,485 sides with status `explained`)
**Revision 2 design session:** ds_ydtTDbknVzOzX6gF6EdtQa. The pilot implementation below incorporates the December maintainer comments.

### What changed in revision 2, and why

Review on PR #241 (likelytobelaura, 2026-11-29) found that the sae-64k pairs did not fit the adapter and did not exist yet, that the compute estimate left out the GPU backward pass and most arms, and that 19 held-out neurons could not carry the thresholds. This revision:

- **Trains on the atlas explanations themselves, split by neuron id.** Main has 1,434 explanation files, not 19 explained neurons. That removes the sae-64k auto-labeling job entirely (no labeler, no Gemini access needed), matches the claim's wording about Marin's existing artifacts, and makes training and evaluation units the same kind of object: one neuron side's write direction.
- **Fixes the vector question.** sae-64k reads MLP activations (`cfg.json`: `d_in: 27648`) and a neuron's activation is a scalar. The unit vector is now the neuron's `down_proj` column (d_model 5120), signed by side, normalized to unit L2 norm, and scaled per layer.
- **Injects into the residual stream after the side's home layer L**, not into the token embedding slot, so the vector enters where the neuron writes it.
- **Gives the untrained SelfIE baseline its own tuned scale**, so the adapter cannot win just by fixing norms.
- **Splits labels into input (what the side detects) and output (what it writes)** and reports margins for each, because many atlas explanations quote logit-lens or steering tokens that a lens can recover without reading anything new.
- **Sets thresholds from the measured standard error** on about 188 (pilot) and 466 (full run) held-out sides, and removes the "+10 counts as SUPPORTED" zone.
- **Re-estimates compute** on GPU with every arm counted.
- **Fixes the internal contradictions** ("14 trained-on and 5 held-out", and `pilot.bar` vs `pass_rule`).

### What changed in revision 4, and why

The rev 3.1 pilot stopped at the positive-control gate, as registered: 3 of 50
concept words named at layer 40 against a gate of 30. Nothing was concluded
about the claim. A concept-control sweep over the three candidate fixes named
in review (early-layer injection, injection at several consecutive layers, a
frame whose next token depends on the placeholder) was run under a plan
written before the run, with the contributor's decision rule fixed in advance:
whichever option clears the gate at layer 40 becomes the registered design
change, the strongest count wins, ties broken by the summed count over layers
32, 48 and 56. The pilot configuration reproduced exactly in the sweep
(2/3/0/0/0), so the comparison is clean.

- **The injection site moves to after block 8 of the interpretation pass.**
  Every early-layer variant (blocks 2 to 8) named 44 to 50 of 50 at layer 40;
  injection at several consecutive layers near the source layer scored 2, the
  pilot's failure repeated; the repeated-placeholder frame alone cleared only
  at layers 32 and 40. Four variants tied at 50/50 at layer 40; the
  pre-registered tie-break selects A8s (149 over layers 32, 48, 56, ahead of
  A4s and ACrep at 148 and A8 at 145): inject after block 8, rescaled to the
  layer-8 median residual norm. Injection is still replace-style at the
  placeholder position, prefill only, with the same frame, placeholder and
  48-token greedy decode. Wherever earlier revisions say the vector is placed
  after the side's home layer L, or scaled by the layer-L median residual
  norm, revision 4 supersedes: the site is block 8 for every arm and for the
  positive control, and the scaling norm is the layer-8 median.
- **The bias is sized relative to the scale.** The replacement vector is now
  `median_norm[8] * a * (u + b)` in place of `median_norm[L] * (a * u + b)`.
  Under the old form, the rev 3.1 bias learning-rate fix sized the bias at
  scale 1, so at a chosen scale of 8 the bias sat at 1/8 of its intended size
  relative to the direction and the trained adapter could barely differ from
  the untrained baseline. The new form keeps the bias's relative size at any
  scale the grid or the fit selects. Scale and bias norm are logged at every
  step, as before. One knock-on: with a single injection site, the b-only
  descriptive arm is one generation per run instead of one per layer; it
  remains descriptive only and never decides.
- **Echo outputs in the positive control are expected.** Under A8s, 43 of the
  50 layer-40 control outputs repeat the frame with the word in the
  placeholder's place rather than describing it. The gate counts names, so an
  echo is a pass under the rule as registered, and revision 4 records it as
  expected behaviour of the control: the control is a pipeline check that the
  vector gets through and is read, not evidence about description quality.
  Whether adapted neuron directions also echo, and what that does to the
  template margin, is measured by the pilot's judged scores, not assumed.
- **Contingency, declared in advance.** If the pilot or the full run lands in
  Refuted on the template rule (the input-label rate failing to beat the
  logit-lens template by 10 points), the next step is a control-only sweep
  identical to this one except for the injection site, after block 16. Its
  result decides whether a further revision is proposed. No other mid-course
  change follows from a template-rule failure.

The sweep plan, code and all 3,750 generations are saved at
`marin-neuron-atlas:/runs/selfie-adapter-001-sweep` (`summary.json`,
`sweep.jsonl`). GPU time was about 5 minutes on one H200.

### What changed in revision 5, and why

The revision 4 pilot (run by the maintainer, 2026-12-13) stopped at the
positive-control gate again: 13 of 50 words named at layer 40 against a gate
of 30, so no adapter was fitted and nothing was concluded about the claim.
The cause was the baseline's tuned scale. The control runs at the tuner's
chosen alpha, and the tuner picked 0.25, a scale the concept-control sweep
never tested. The maintainer then ran the same control at every grid scale:
0.5 named 48 of 50, 1 named 50, 2 named 50, 4 named 50, 8 named 49, while the
tuner's word-overlap scores barely differed across the grid (0.102 to 0.115).
At 0.25 the output is mostly the model's generic completion, which shares
common words with the labels, so word overlap rewards the scale that injects
least.

- **The tuner may only choose among scales that clear the gate.** Alpha is
  chosen from the grid {0.25, 0.5, 1, 2, 4, 8} restricted to the scales whose
  positive control clears the run's gate at the gating layers (pilot: at
  least 60% named at layer 40; full run: at least 60% at each of layers 32,
  40, 48 and 56). Among the clearing scales, the same word-overlap score on
  the 100-side dev slice picks, as before. The gate itself is unchanged, and
  no scale outside the grid is admitted. The contributor registered this
  choice on 2026-12-13, before the rerun: it constrains the tuner by the
  gate rather than moving the gate.

### Round 1 of the design session (contributor's answers, folded in)

- **Prediction and walk-away (q1):** the pilot input-label margin over tuned untrained SelfIE, each arm net of its own random-vector rate, is predicted at +20 points, 80% interval 5 to 40. The full run is skipped if the pilot margin is below 10 points or its 95% interval includes zero.
- **Logit lens against input labels (q2):** the logit-lens template is scored against input labels too, and the adapter's input-label match rate must beat the template's by at least 10 points, 95% interval above zero.
- **Lens-free input labels (q3):** a gain carried only by next-token sides is not support. Results are reported by `cue_type`, and the verdict also needs a positive margin on lens-free input labels, sides whose `fires_on` names none of that side's top-10 logit-lens tokens or steered tokens.
- **Per-arm netting and a bias-only arm (q4):** random vectors go through every arm (the adapter, untrained SelfIE at its tuned alpha, the shuffled adapter), and each arm is netted against its own false-match rate. A bias-only arm shows how far b alone pushes outputs toward atlas-style text.
- **Positive control (q5):** before any neuron direction is read, residual states of 50 known concept words are injected at layers 32, 40, 48, 56 and 63 through untrained SelfIE, and the pipeline counts as working only if at least 60% are named.

### Round 2 of the design session (contributor's choices, folded in)

- **Lens-free subset size (q1):** counted on snapshot 8b59654, 53 of the 188 pilot-band held-out sides are lens-free (54 of 190 with the two out-of-band check sides; 0 of 19 next-token sides qualify). On about 53 sides the paired SE is roughly 7 to 10 points, so the pilot requires only a lens-free margin above zero as a point estimate, reported with its interval. The full run (about 130 lens-free sides) requires the interval above zero.
- **Leakage (q2):** the 0.3 threshold stays in both spaces, measured against all 466 held-out sides. Run on the snapshot, 317 of the 445 pilot training sides survive (vector space removes 4, TF-IDF label space removes 126), above the 300 floor.
- **Bias-only interval (q3; superseded by round 3 q1 below):** the 10-point rule stays on the b-only arm, with an interval from a layer-level bootstrap over its generations (8 in the pilot). The adapter's random-vector arm (a * r + b, about 188 draws) is reported beside it as a supporting check with its neuron-cluster interval but does not decide the verdict. The contributor may later move the rule to that arm.
- **Shuffled permutations (q4):** the shuffled adapter is fitted on 3 label permutations in the pilot and 5 in the full run. The pilot only screens whether the full run is worth doing; the full run decides the claim, so it gets the tighter estimate of the shuffled margin.
- **Judge calibration (q5):** the 60 calibration items come only from the 100-side dev slice of the training split. Judges are frozen before any held-out generation is scored.

### Round 3 of the design session (contributor's answers, folded in)

- **Bias rule (q1):** the adapter's random-vector arm (a * r + b, about 188 draws in the pilot) decides the bias rule: the adapter must beat it by at least 10 points with the neuron-cluster 95% interval above zero. The 8 b-only generations are reported descriptively with their layer-level bootstrap and never decide. There is no option to switch arms later. This replaces the round 2 wording above.
- **Judge match rule (q2):** an item counts as a match only if both judges say yes; a split counts as no match in every arm. The contributor's blind adjudication of splits is a reported sensitivity analysis only, and per-arm disagreement rates are published.
- **Outcome zones (q3):** checked in a fixed order, first match wins: broken pipeline, unsettled, refuted, inconclusive, real but smaller, supported. Refuted means a point estimate of zero or below, or a failed shuffled, template, bias or check-neuron rule; the "interval entirely below 10" clause now lives in the walk-away.
- **Unsettled fit (q4):** split-half disagreement beyond the allowed gap puts the pilot in a new "unsettled" zone: no verdict and no full run, and any change to the fit goes through a new design review before anything reruns.
- **Pilot publication (q5):** a pilot that misses the bar publishes the same outputs as the full run; a pilot stopped at the positive-control gate publishes the positive-control table, the protocol and the manifest.
- **Least-trusted rule (own):** the pilot lens-free rule, on 53 sides with an SE of roughly 7 to 10 points and only a point estimate; the full run's lens-free interval and the by-cue_type tables are what the verdict leans on.

## Claim

A scalar affine adapter (d_model + 1 parameters, Marin 32B frozen), trained on Marin's existing atlas explanations, makes Marin's SelfIE self-interpretations of held-out neuron write directions match the atlas description of what those neurons detect (their input labels) more often than untrained SelfIE with its own tuned injection scale, and by more than an adapter trained on shuffled labels, on the full-run verdict set at layers 32 to 56. Layers 57 to 63 are reported separately. This is a readout the atlas logit lens cannot give, since the logit lens only lists the tokens a direction pushes.

## Unit and metric

The unit is one explained side of one atlas neuron, not a text passage. Its vector is u = s * W_down[L][:, i] / ||W_down[L][:, i]||, with s = +1 for the positive side and -1 for the negative side. Its labels are taken verbatim from the explanation YAML:

- **Input label:** the side's `fires_on` text (what the side detects).
- **Output label:** the tokens the explanation says the side pushes, from the steering sentence ("it raised ...") or the quoted logit-lens tokens. About 1,420 of the 1,485 explained sides name such tokens (rough count by text match; the manifest gives the exact one); sides without them have no output label.

No model writes, edits or tags the labels, and `cue_type` from the YAML is reported alongside as a stratum. The request file's passage fields count sides; 128 tokens is the training sequence budget, including the prompt and target.

- **Passage length (tokens):** 128 (training sequence budget; the fitting units are sides, above)
- **Number of passages (pilot / full run):** 633 sides in layers 40 to 47 (about 445 training before leakage exclusion, about 188 held out) / 1,471 sides in layers 32 to 63 (about 1,005 training before exclusion, about 466 held out)
- **Metric for "the fit has settled":** two adapters fitted on disjoint halves of the training sides, scored on the held-out sides, agree within the larger of 5 points and twice the bootstrap SE of their difference
- **Metric for "the lens is good":** blind match rate: the percentage of held-out sides whose generated description two judges rate as matching the label. Computed separately against input labels (the verdict) and output labels (reported), as the margin over tuned untrained SelfIE, with each arm net of its own random-vector rate. Also computed on the lens-free input-label subset (below) and reported by `cue_type`.
- **Lens-free input labels:** held-out sides whose `fires_on` text contains none of that side's top-10 logit-lens tokens and none of the tokens named in its steering or logit-lens sentence (case-insensitive whole-word match after stripping the leading space; the list of lens-free sides is fixed in the pair manifest before anything is generated). This is the subset where an input-label match cannot come from pushed-token content.

## Controls

- **Baseline:** untrained SelfIE under the identical protocol (same prompt, placeholder, layer, decoding), injecting alpha * u * (median residual norm at layer 8), placed after block 8 like every arm (revision 4). alpha comes from the grid {0.25, 0.5, 1, 2, 4, 8}, chosen on a 100-side dev slice of the training split, never on held-out sides. Under revision 5 the choice is restricted to the scales whose positive control clears the run's gate. This isolates what the fitting bought beyond choosing a good scale.
- **Shuffled-pairs adapter:** the identical adapter, data and training steps, with labels permuted across training sides within each layer, fitted on independent permutations (seeds in the fit log): 3 in the pilot, which only screens, and 5 in the full run, which decides. The shuffled margin is the mean over that run's permutations, and its interval resamples both held-out sides (neuron clusters) and permutations, so it carries the between-permutation spread. The real adapter's gain counts as reading the vectors only if its margin over the baseline exceeds the mean shuffled margin by at least 10 points, with that difference's 95% interval above zero. Otherwise the gain goes to label style and common topics.
- **Random-vector baseline, per arm:** random unit vectors drawn at the same layers go through every arm: the trained adapter, untrained SelfIE at its tuned alpha, and each shuffled adapter (3 in the pilot, 5 in the full run), scored the same way. Each arm's random-vector match rate is its own false-match rate on content-free states, and each arm is netted against its own rate before margins are taken.
- **Bias rule (a * r + b arm decides):** the adapter's random-vector arm, a * r + b with one random unit vector r per held-out side (about 188 draws in the pilot, about 466 in the full run), contains the bias b plus content-free input. It decides the bias rule: the adapter's input-label match rate must beat this arm's rate by at least 10 points, with the neuron-cluster 95% interval of the difference above zero. Otherwise the gain is credited to the bias, not to reading the vectors. There is no option to switch to another arm later. Under revision 4 the arm's injected vector is median_norm[8] * a * (r + b), placed after block 8.
- **b-only generations (descriptive):** the adapter's bias b injected with nothing else (u = 0): the vector median_norm[8] * a * b, placed after block 8 like every arm (revision 4). Because the injection site no longer varies by layer, there is one b-only generation per run, scored against every held-out label. This shows how far b alone pushes outputs toward atlas-style text. Its rate is the share of held-out sides matched by the b-only generation, reported with a bootstrap interval over held-out sides (2,000 resamples). It is descriptive only and never decides the verdict.
- **Unpatched run:** the same greedy completion for each of the 40 identical unpatched prompts, so descriptions driven by the prompt's priors are visible and discounted.
- **Logit-lens readout:** the top-10 tokens of W_U applied to the final-normed write direction, printed beside every description. As a template description ("pushes: t1, t2, ..."), it is scored against both the input labels and the output labels by the same judges. The claim is that the adapter gives a readout the logit lens cannot, so the adapter's input-label match rate must beat the template's input-label match rate by at least 10 points, with the 95% interval above zero. Many atlas explanations were written with the logit lens in view (see `analyses/lens-neuron-explanations`), so an adapter that only matches labels as well as this template has not shown a new readout.
- **Positive control (pipeline check, runs first):** 50 concept words in five groups of ten. Places: Paris, London, Tokyo, Egypt, Brazil, Canada, Texas, Africa, Mexico, India. Sports and games: basketball, football, tennis, golf, baseball, soccer, chess, swimming, boxing, hockey. Foods: pizza, coffee, chocolate, cheese, bread, banana, rice, sushi, apple, wine. Animals: elephant, dog, cat, horse, shark, eagle, snake, tiger, whale, bee. Things: guitar, piano, bicycle, computer, money, music, rain, fire, church, hospital. For each word, the residual state at the word's last token in the fixed context "My favorite thing to talk about is <word>" is taken at layer L, normalized and injected exactly like a neuron vector, through untrained SelfIE at its tuned alpha, except that under revision 4 the injection site is after block 8 of the interpretation pass for every source layer, rescaled to the layer-8 median residual norm (the sweep's A8s configuration, which named 50/50 at layer 40 at both alpha 1 and alpha 8). Source layers remain 32, 40, 48, 56 and 63 (250 generations). An output that repeats the frame with the word in the placeholder's place counts as naming the word, as any other appearance does; such echoes are expected at this stage (see revision 4 notes) and are reported in the positive-control table. A word counts as named if it, or its plural, appears as a whole word (case-insensitive) in the 48 generated tokens; no judge is used. Gate, stated per run: the gate layers are specified separately for each run. **Pilot (layers 40 to 47):** layer 40 is the only control layer in the band, so the pilot proceeds only if at least 60% of the 50 words are named at layer 40. Layers 32, 48, 56 and 63 are run and reported but do not gate the pilot. **Full run:** at least 60% must be named at each of layers 32, 40, 48 and 56. Layers 57 through 63 remain descriptive and are excluded from every full-run verdict statistic. The training split and leakage exclusions still cover the original range. If a gating layer falls short, the run stops and the injection site or scaling is fixed before any arm is generated. The concept words are not atlas labels and never enter training.

## Data

- **Fitting text, and why:** no fitting text. The fitting units are the training-split explained sides of the atlas snapshot at main 8b59654. These are Marin's existing artifacts, they need no labeling pass, and they are the same kind of unit the lens is evaluated on. sae-64k is no longer used: it reads MLP activations rather than residual vectors, it has no feature labels, and only 16,327 of 65,536 latents are alive at layer 42 (`stats.json`).
- **Held-out evaluation text:** a neuron is held out if md5(neuron id) mod 10 < 3. Also held out regardless of hash: every explanation whose `by` says `method: human` (54 files, 59 sides), reported as a separate subset because no model family wrote those labels, and the 5 check neurons. Both sides of a neuron always share a split. That is about 466 held-out sides in layers 32 to 63 and about 188 in the pilot band.
- **Filters applied:** only sides with status `explained`; `unclear` and `silent` sides are dropped. Leakage exclusion, in both spaces: a training side is dropped if its unit vector has cosine 0.3 or higher with any held-out side's unit vector, or if its label has TF-IDF cosine 0.3 or higher (content words, fitted on all labels) with any held-out label. Both exclusions compare against all 466 held-out sides (layers 32 to 63), in the pilot as well as the full run. Every exclusion and its reason goes in the pair manifest. Counted on snapshot 8b59654 before anything runs: of the 445 pilot-band training sides, 4 are excluded in vector space and 126 in label space, leaving 317. If fewer than 300 training sides survive in the pilot band, the fit stops and the design falls back to a tuned lens.
- **Layer range:** the atlas's explained sides sit almost entirely in layers 32 to 63 (1,471 of 1,485). The 14 sides below layer 32 (layers 1, 6, 10, 16, 20 and 24) are read and reported descriptively but are not in the verdict. The pilot uses layers 40 to 47 (633 sides, the densest band).
- **Who wrote the labels:** about 95% of the explanation files are by Claude-family agents (1,312 by claude-fable-5-2 in tumanian's sweep, plus other Claude models), 54 by people, and a handful by other families. Neither judge comes from the Anthropic family, so no judge can reward a description for copying the label writer's phrasing.
- **Tokenizer and BOS choice:** Marin tokenizer; BOS prepended (bos: true), fixed as part of the published protocol.

## Noise

Each arm (adapter, tuned untrained SelfIE, shuffled adapter) is netted against its own random-vector false-match rate before any margin is taken, because the adapter's shared bias can raise only its own false-match rate. All uncertainty comes from a neuron-cluster bootstrap over held-out sides (2,000 resamples; both sides of a neuron resampled together), paired across arms on the same items. On binomial grounds alone, the SE of one match rate near 50% is about 3.6 points on 188 sides and about 2.3 points on 466. The SE of a paired difference between two arms is at most about 5.2 and 3.3 points. So the 15-point bar is about three SEs in the pilot, and every threshold also requires the bootstrap interval to clear zero rather than relying on a fixed point gap.

Fit-to-fit variation: the adapter is refitted on two disjoint halves of the training sides (seeds in the fit log), and both fits are scored on the held-out sides. They must agree within the larger of 5 points and twice the bootstrap SE of their difference.

Prompt sensitivity is removed by fixing one interpretation prompt and publishing it. Judge noise is controlled by blind presentation (judges do not know the arm), two judges from different non-Anthropic families with pinned versions, and a strict match rule: an item counts as a match only if both judges say yes, and a split counts as no match in every arm, so no tiebreak enters any margin. The contributor adjudicates splits blind to arm and to held-out status, but only as a reported sensitivity analysis, and the disagreement rate is published for each arm. There is also a calibration gate: the contributor scores a blind sample of 60 items first, and the judges count only once they agree with him on at least 80% of it. The 60 items are drawn only from generations on the 100-side dev slice of the training split (alpha-grid and adapter outputs), never from held-out sides. The judge prompt, judge models and versions are frozen after calibration and before any held-out generation is scored. He re-audits a random slice of held-out items in the full run; the re-audit only reports agreement and never changes the judges.

## Readout

### Pilot

- **Passages:** 633 explained sides in layers 40 to 47 (about 445 training before leakage exclusion, 100 of them the baseline's dev slice; about 188 held out), plus the 5 check neurons at their own layers
- **Settings (layers, batch, precision):** scalar affine adapter (shared scale a, bias vector b, d_model + 1 parameters), model frozen in bf16. The injected state is a * (u + b) times the layer-8 median residual norm, placed in the residual stream after block 8 at the placeholder position; the pass continues from block 9. The injection site is block 8 for every arm, whatever layer the side or state comes from (revision 4). Trained with cross-entropy on label tokens (input label, then output label where present), gradients only to a and b. Greedy decoding, 48 new tokens, BOS prepended. Untrained baseline: alpha * u with alpha tuned on the dev slice.
- **Estimated compute:** GPU only. Training backpropagates through the frozen 32B, so it needs one H200 or two 80 GB H100s. That is six fits (real, 3 shuffled permutations, two split halves) on about 317 training sides for 3 epochs, about 5,700 forward-backward passes in total. Generations come to about 3,150: the adapter, tuned baseline, 3 shuffled adapters and two split-half refits on 188 held-out sides, plus random vectors through the adapter, the baseline and each shuffled adapter (about 2,250), a 600-generation alpha grid, 40 unpatched, 1 bias-only and 250 for the positive control. Judge calls come to about 13,100 (2 judges x 2 labels, including the bias-only arm and the logit-lens template). About 5.5 GPU-hours, up to 11 with margin.
- **Bar to pass before the full run:** the positive control has passed its pilot gate first (at least 60% named at layer 40). Then, on input labels: the adapter beats tuned untrained SelfIE by at least 15 points, each arm net of its own random-vector rate, with the 95% interval above zero; its margin exceeds the shuffled-pairs adapter's by at least 10 points, interval above zero; its match rate beats the logit-lens template's by at least 10 points, interval above zero; it beats its own a * r + b random-vector arm by at least 10 points, neuron-cluster interval above zero (b-only generations reported descriptively); and its margin over tuned SelfIE on lens-free input labels is above zero as a point estimate (reported with its interval; the interval requirement applies in the full run). Non-degenerate descriptions on at least 4 of the 5 check neurons, and split-half agreement as above.
- **What the runner should save and publish, whatever the outcome:** a pilot that runs its arms publishes the same outputs as the full run, whether it passes, misses the bar or lands in any other zone: adapter weights, the per-side readout table, the margin table by arm with each arm's random-vector rate and per-arm judge disagreement rates, the positive-control table, the pair manifest with split, exclusions and lens-free list, the alpha grid results, every generated description and judge score, and the fit logs. A pilot stopped at the positive-control gate publishes the positive-control table, the interpretation protocol and the pair manifest, since no arm has run

### Outcome zones, declared in advance

The zones are checked in this fixed order, and the first one that applies is the verdict. Each run (pilot, full run) gets exactly one.

1. **Broken pipeline:** the positive control misses 60% at a gating layer (layer 40 for the pilot; 32, 40, 48 and 56 for the full run). No arm is read and nothing about the claim is concluded.
2. **Unsettled:** the two split-half adapters disagree by more than the allowed gap (the larger of 5 points and twice the bootstrap SE of their difference), whatever the margins say. No verdict on the claim and no full run. Everything from the pilot is published. Any change to the fit (more epochs, more training sides, another form) goes back through a new design review before anything reruns; there is no refit without one.
3. **Refuted:** the net input-label margin over tuned untrained SelfIE is zero or below as a point estimate, or any of these rules fails: the shuffled rule (the real margin beats the mean shuffled margin by at least 10 points, interval above zero), the template rule (the input-label rate beats the logit-lens template's by at least 10 points, interval above zero), the bias rule (the input-label rate beats the a * r + b arm's by at least 10 points, interval above zero), or the check-neuron rule (descriptions match the unpatched run on 3 or more of the 5 check neurons). A check neuron fails when its description is degenerate: generic or prompt-driven text matching the unpatched run. Counts map to exactly one outcome: 0 or 1 failing passes the check-neuron rule, exactly 2 failing is Inconclusive (zone 4), and 3, 4 or 5 failing is Refuted. Failing the template rule is reported as a logit-lens re-verbalization, not a new readout. In the full run, a lens-free margin whose interval does not clear zero also lands here: the gain is then a pushed-token effect, reported by `cue_type`, not support for reading what the side detects.
4. **Inconclusive:** the input-label margin's 95% interval includes zero. Exactly 2 of the 5 check neurons failing (with every margin rule passing) also lands here, in the pilot and the full run. In the pilot, a lens-free margin at or below zero as a point estimate (with every other rule passing) also lands here, because 53 sides cannot carry a refutation. Neither support nor refutation; the design is revisited before any full run.
5. **Real but smaller than claimed:** the input-label margin's interval is above zero but the point estimate is below 15 points. It does not support the claim as stated. Walk-away: the full run is skipped if the margin is below 10 points (this absorbs the old "interval entirely below 10" clause). Between 10 and 15, the result is reported and the contributor decides before any full run.
6. **Supported:** every rule in the bar is met; in the pilot, the full run proceeds.

**Prediction on record (contributor, round 1):** +20 points, 80% interval 5 to 40. Skip the full run if the pilot margin is below 10 points or its 95% interval includes zero. Example: a pilot margin of +5 with a 95% interval of 1 to 9 is "real but smaller than claimed", and the full run is skipped.

### Full run

- **Passages:** 1,471 explained sides in layers 32 to 63 (about 1,005 training before leakage exclusion, about 466 held out); the 14 sides below layer 32 are read descriptively
- **Settings, and what changes from the pilot:** the same adapter form, protocol and alpha rule, fitted on every training side in layers 32 to 63; only the layer range and the held-out set grow
- **When the fit stops:** every held-out side in layers 32 to 63 has been generated and scored by both judges, and all control arms are complete
- **Estimated compute:** eight fits (real, 5 shuffled permutations, two split halves) on about 1,000 training sides; about 8,400 generations (including 5 shuffled permutations with their random-vector draws, 1 bias-only and the 250-generation positive control, rerun as the first step) and about 36,100 judge calls on the same hardware; about 11 GPU-hours, up to 22 with margin. Budget the two judges separately on Modal for about 49,000 decisions across both runs
- **Bar you are aiming for:** the pilot rules hold on the full held-out set: at least 15 points over tuned untrained SelfIE on input labels (each arm net of its own random-vector rate), at least 10 points over the shuffled margin, at least 10 points over the logit-lens template on input labels, at least 10 points over the a * r + b random-vector arm (neuron-cluster interval above zero; b-only generations descriptive), and a lens-free margin with its 95% interval above zero, after the positive control passes at layers 32, 40, 48 and 56; every other interval above zero
- **The lens failed if:** the full run lands in Refuted under the zone order above (checked after broken pipeline and unsettled), or its input-label margin falls below the pilot bar. A change within the 5 named check neurons alone (3 of 5 after a pilot 4 of 5) is one flip and does not by itself fail the run.
- **What the runner should save and publish:** adapter weights; the interpretation protocol (prompt, placeholder, injection rule, layer-norm table, alpha grid and choice, decoding, judge versions); the fit logs; the pair manifest (snapshot commit, split, exclusions); every description and judge score; the per-side readout table for all held-out sides; the positive-control table (each concept word at each of the five layers), and the baseline comparison table split by input labels, lens-free input labels, output labels, human-written subset, cue type and layer band, with each arm's random-vector rate, per-arm judge disagreement rates, the blind-adjudication sensitivity analysis, and the b-only and logit-lens-template rows

### Check on explained neurons

- **Neurons:** L42-N5277 (positive: fringe-belief talk, semantic topic), L32-N24138 (negative: outcome of a test or check comes next, discourse structure, confirmed), L40-N10819 (positive: reciprocal "each" phrases, grammar, confirmed), L44-N10594 (both sides: American football vs basketball, semantic topic), L49-N22962 (positive: "let" before "alone", next-token). All five are held out, and the same five are in the request file's `neurons` field. Each is read on its explained side or sides.

## Pilot execution

Laura has offered to run the pilot on one H200 on Station House's Modal account.
The full run requires a passing pilot. The contributor scores 60 blinded dev
items between generation and held-out judging.

The pinned open-weight judges are
`Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` and
`mistralai/Mistral-7B-Instruct-v0.3@c170c708c41dac9275d15a8fff4eca08d52bab71`.
Load each tokenizer at the model revision. Run the judges sequentially on
Modal. Each must clear 48 agreements on the 60 contributor labels.

The replacement vector is `median_norm[8] * a * (u + b)` (revision 4). Measure the median L2 norm across token positions including BOS after block 8 on the unpatched interpretation prompt. That single norm serves every arm and every source layer, because the injection site is always block 8.

Run the offline CPU mechanics test with `python requests/selfie-adapter-001/selfie.py smoke`
(torch and transformers with Qwen3 support). It uses seeded random weights.

### Revision 3.1: optimizer settings (maintainer review, 2026-12-08, before any run)

Two settings in revision 3 would have decided the verdict for tuning reasons.
The scale a started at 1.0 and AdamW at learning rate 0.001 moves it by about
0.001 per step, so at most about 0.95 over 951 steps, while the baseline
chooses alpha from 0.25 to 8; a now starts at the tuned alpha. Adam also moves
every coordinate of b by about its learning rate, while a unit u has
coordinates of about 1/sqrt(5120) = 0.014; at learning rate 0.001, a simulated
5120-wide b reached ||b|| of about 2 on pure-noise gradients and about 7 to 19
when 10 to 30 percent of the gradient was shared across sides, against
||a * u|| = 1, which would make every description mostly b and fail the bias
rule. b now uses learning rate 0.001 / sqrt(5120), so ||b|| can grow by at most
about 0.001 per step. Nothing had run, so this is not a refit under the
unsettled zone. The claim, arms, data, judges and readout are unchanged.

### Fixed completion and training target

The contributor selected `The following symbol represents a feature: X.\nDetects:`
with a literal newline before `Detects:`. With a single BOS and the pinned
Marin tokenizer, the prompt has 13 tokens and the intervention replaces token
8 (zero-based, decoded text ` X`). Each arm uses the same selected frame.

Teacher-forced continuation: one space, verbatim `fires_on`, then
`\nWrites: ` and the verbatim output label when available, then EOS. Omit the
Writes line when the side has no output label. Mask the prefix from the loss.
Record any target truncation at the 128-token sequence budget.

### Running the pilot

Use Python 3.11 on the H200. Install `requirements.txt` from this directory,
using a CUDA-enabled PyTorch build compatible with the host. The H200 process
needs access to the pinned model and tokenizer downloads and to a Git clone
containing the registered atlas commit. The atlas clone can be separate from the PR checkout.
Reserve a persistent output directory on Modal so generations survive the
handoff for human calibration. From this request directory run:

```bash
python selfie.py smoke
python -m unittest -v test_pilot
python selfie.py pilot --atlas /path/to/marin-neuron-hunt --output /results/selfie-pilot
```

The runner archives the explanations from commit
`8b59654853b1607fc56237ca128bf8fbdba6525d`, regardless of the checked-out
branch. It extracts quoted output tokens after steering or logit-lens cues,
publishes those tokens and the lens-free flag in the manifest, and records
each exclusion. Label similarity uses scikit-learn's English stop words.
The 100 dev sides are sampled with seed 241. The baseline selects the alpha
with the highest average case-folded word-token F1 against the dev input
labels across six scales. Ties select the smallest alpha. This is a
judge-independent tuning metric. Each adapter trains for three epochs with
AdamW and no weight decay. The scale a starts at the tuned alpha and uses
learning rate 0.001; the bias b starts at zero and uses learning rate
0.001 / sqrt(5120), about 1.4e-5 (see revision 3.1 below). The fit log records
the loss, a and ||b|| at every step. Both halves split by neuron.
All arms reuse the same deterministic random direction for a given side.
Greedy decoding on the identical unpatched prefix is deterministic, so the
single saved completion serves every unpatched comparison. The output target
is truncated to the remaining sequence budget, retaining EOS.

A completed concept control writes all 250 descriptions and each layer's
hit count. Fewer than 30 named words at layer 40 stops the pilot before
fitting, with exit code 2. Fewer than 300 eligible training sides also stops
the pilot and records the manifest and reason.

Once generation completes, return only `calibration.json` to Kristopher for
blind labeling. Fill each `match` with true or false in a copy. Run:

```bash
python selfie.py judge --output /results/selfie-pilot --labels /results/calibration-returned.json
```

Each judge compares the conditional probabilities of the complete Yes and No
answers. Both judges must reach at least 48/60 before any held-out scoring.
Disagreement counts as a non-match. Return `blind-splits.json` for the
separate sensitivity analysis. For `check-neurons.json`, compare each
adapter description with the unpatched completion. Mark a side degenerate if
its description is generic or repeats the prompt-driven content of the
unpatched run. A neuron fails if any of its assessed sides fails. Enter
booleans in copies of the two files. Use:

```bash
python selfie.py report --output /results/selfie-pilot --checks /results/checks-returned.json --splits /results/splits-returned.json
```

`report.json` includes the primary verdict, per-arm match and disagreement
rates, paired bootstrap margins, and sensitivity estimates. The report uses
2,000 neuron-cluster bootstrap draws. The shuffle comparison resamples the
three permutations as well. The check neurons outside layers 40–47 contribute
to the five-neuron check only. Keep the entire output directory for review,
including on an early stop. The entry point implements the pilot. A full run
is a separate decision after Laura and the contributor review the pilot.
