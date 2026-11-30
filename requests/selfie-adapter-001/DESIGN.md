# Lens fit: SelfIE adapter for Marin 32B

**Request:** `selfie-adapter-001` (type E, custom), revision 2
**Lens:** selfie-adapter
**Follows:** SelfIE, Chen, Vondrick and Mao 2024 (https://arxiv.org/abs/2403.10949); adapter training on interpretability artifacts with unit-norm inputs and an injection-scale search, Pepper et al. (https://arxiv.org/abs/2602.10352); faithfulness controls after Patchscopes (https://arxiv.org/abs/2401.06102) and Faithful-Patchscopes (https://arxiv.org/abs/2602.00300)
**Model:** marin-community/marin-32b-base @ f19b3466 (Qwen3 architecture, d_model 5120, MLP width 27648, 64 layers)
**Atlas snapshot:** main @ 8b59654 (1,434 explanation files, 1,485 sides with status `explained`)
**Design session:** ds_ydtTDbknVzOzX6gF6EdtQa (round 1 answers folded in below)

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

### Round 1 of the design session (contributor's answers, folded in)

- **Prediction and walk-away (q1):** the pilot input-label margin over tuned untrained SelfIE, each arm net of its own random-vector rate, is predicted at +20 points, 80% interval 5 to 40. The full run is skipped if the pilot margin is below 10 points or its 95% interval includes zero.
- **Logit lens against input labels (q2):** the logit-lens template is scored against input labels too, and the adapter's input-label match rate must beat the template's by at least 10 points, 95% interval above zero.
- **Lens-free input labels (q3):** a gain carried only by next-token sides is not support. Results are reported by `cue_type`, and the verdict also needs a positive margin on lens-free input labels, sides whose `fires_on` names none of that side's top-10 logit-lens tokens or steered tokens.
- **Per-arm netting and a bias-only arm (q4):** random vectors go through every arm (the adapter, untrained SelfIE at its tuned alpha, the shuffled adapter), and each arm is netted against its own false-match rate. A bias-only arm shows how far b alone pushes outputs toward atlas-style text.
- **Positive control (q5):** before any neuron direction is read, residual states of 50 known concept words are injected at layers 32, 40, 48, 56 and 63 through untrained SelfIE, and the pipeline counts as working only if at least 60% are named.

## Claim

A scalar affine adapter (d_model + 1 parameters, Marin 32B frozen), trained on Marin's existing atlas explanations, makes Marin's SelfIE self-interpretations of held-out neuron write directions match the atlas description of what those neurons detect (their input labels) more often than untrained SelfIE with its own tuned injection scale, and by more than an adapter trained on shuffled labels, at layers 32 to 63, where the atlas has its explanations. This is a readout the atlas logit lens cannot give, since the logit lens only lists the tokens a direction pushes.

## Unit and metric

The unit is one explained side of one atlas neuron, not a text passage. Its vector is u = s * W_down[L][:, i] / ||W_down[L][:, i]||, with s = +1 for the positive side and -1 for the negative side. Its labels are taken verbatim from the explanation YAML:

- **Input label:** the side's `fires_on` text (what the side detects).
- **Output label:** the tokens the explanation says the side pushes, from the steering sentence ("it raised ...") or the quoted logit-lens tokens. About 1,420 of the 1,485 explained sides name such tokens (rough count by text match; the manifest gives the exact one); sides without them have no output label.

No model writes, edits or tags the labels, and `cue_type` from the YAML is reported alongside as a stratum. The request file's passage fields count sides; the interpretation context is fixed at 128 tokens.

- **Passage length (tokens):** 128 (the fixed interpretation context; the fitting units are sides, above)
- **Number of passages (pilot / full run):** 633 sides in layers 40 to 47 (about 445 training before leakage exclusion, about 188 held out) / 1,471 sides in layers 32 to 63 (about 1,005 training before exclusion, about 466 held out)
- **Metric for "the fit has settled":** two adapters fitted on disjoint halves of the training sides, scored on the held-out sides, agree within the larger of 5 points and twice the bootstrap SE of their difference
- **Metric for "the lens is good":** blind match rate: the percentage of held-out sides whose generated description two judges rate as matching the label. Computed separately against input labels (the verdict) and output labels (reported), as the margin over tuned untrained SelfIE, with each arm net of its own random-vector rate. Also computed on the lens-free input-label subset (below) and reported by `cue_type`.
- **Lens-free input labels:** held-out sides whose `fires_on` text contains none of that side's top-10 logit-lens tokens and none of the tokens named in its steering or logit-lens sentence (case-insensitive whole-word match after stripping the leading space; the list of lens-free sides is fixed in the pair manifest before anything is generated). This is the subset where an input-label match cannot come from pushed-token content.

## Controls

- **Baseline:** untrained SelfIE under the identical protocol (same prompt, placeholder, layer, decoding), injecting alpha * u * (median residual norm at L). alpha comes from the grid {0.25, 0.5, 1, 2, 4, 8}, chosen on a 100-side dev slice of the training split, never on held-out sides. This isolates what the fitting bought beyond choosing a good scale.
- **Shuffled-pairs adapter:** the identical adapter, data and training steps, with labels permuted across training sides within each layer. The real adapter's gain counts as reading the vectors only if its margin over the baseline exceeds the shuffled adapter's margin by at least 10 points, with that difference's 95% interval above zero. Otherwise the gain goes to label style and common topics.
- **Random-vector baseline, per arm:** random unit vectors drawn at the same layers go through every arm: the trained adapter, untrained SelfIE at its tuned alpha, and the shuffled adapter, scored the same way. Each arm's random-vector match rate is its own false-match rate on content-free states, and each arm is netted against its own rate before margins are taken.
- **Bias-only arm:** the adapter's bias b injected with nothing else (u = 0), scaled and placed the same way, one generation per layer, scored against every held-out label at that layer. This shows how far b alone pushes outputs toward atlas-style text. If the bias-only input-label match rate comes within 10 points of the adapter's, the gain is credited to the bias, not to reading the vectors, and the claim fails.
- **Unpatched run:** the interpretation prompt with nothing injected (40 samples), so descriptions driven by the prompt's priors are visible and discounted.
- **Logit-lens readout:** the top-10 tokens of W_U applied to the final-normed write direction, printed beside every description. As a template description ("pushes: t1, t2, ..."), it is scored against both the input labels and the output labels by the same judges. The claim is that the adapter gives a readout the logit lens cannot, so the adapter's input-label match rate must beat the template's input-label match rate by at least 10 points, with the 95% interval above zero. Many atlas explanations were written with the logit lens in view (see `analyses/lens-neuron-explanations`), so an adapter that only matches labels as well as this template has not shown a new readout.
- **Positive control (pipeline check, runs first):** 50 concept words in five groups of ten. Places: Paris, London, Tokyo, Egypt, Brazil, Canada, Texas, Africa, Mexico, India. Sports and games: basketball, football, tennis, golf, baseball, soccer, chess, swimming, boxing, hockey. Foods: pizza, coffee, chocolate, cheese, bread, banana, rice, sushi, apple, wine. Animals: elephant, dog, cat, horse, shark, eagle, snake, tiger, whale, bee. Things: guitar, piano, bicycle, computer, money, music, rain, fire, church, hospital. For each word, the residual state at the word's last token in the fixed context "My favorite thing to talk about is <word>" is taken at layer L, normalized and injected exactly like a neuron vector, through untrained SelfIE at its tuned alpha, at layers 32, 40, 48, 56 and 63 (250 generations). A word counts as named if it, or its plural, appears as a whole word (case-insensitive) in the 48 generated tokens; no judge is used. The pipeline counts as working only if at least 60% of the 50 words are named at each of the five layers. If any layer falls short, the run stops and the injection site or scaling is fixed before any arm is generated. The concept words are not atlas labels and never enter training.

## Data

- **Fitting text, and why:** no fitting text. The fitting units are the training-split explained sides of the atlas snapshot at main 8b59654. These are Marin's existing artifacts, they need no labeling pass, and they are the same kind of unit the lens is evaluated on. sae-64k is no longer used: it reads MLP activations rather than residual vectors, it has no feature labels, and only 16,327 of 65,536 latents are alive at layer 42 (`stats.json`).
- **Held-out evaluation text:** a neuron is held out if md5(neuron id) mod 10 < 3. Also held out regardless of hash: every explanation whose `by` says `method: human` (54 files, 59 sides), reported as a separate subset because no model family wrote those labels, and the 5 check neurons. Both sides of a neuron always share a split. That is about 466 held-out sides in layers 32 to 63 and about 188 in the pilot band.
- **Filters applied:** only sides with status `explained`; `unclear` and `silent` sides are dropped. Leakage exclusion, in both spaces: a training side is dropped if its unit vector has cosine 0.3 or higher with any held-out side's unit vector, or if its label has TF-IDF cosine 0.3 or higher (content words, fitted on all labels) with any held-out label. Every exclusion and its reason goes in the pair manifest. If fewer than 300 training sides survive in the pilot band, the fit stops and the design falls back to a tuned lens.
- **Layer range:** the atlas's explained sides sit almost entirely in layers 32 to 63 (1,471 of 1,485). The 14 sides below layer 32 (layers 1, 6, 10, 16, 20 and 24) are read and reported descriptively but are not in the verdict. The pilot uses layers 40 to 47 (633 sides, the densest band).
- **Who wrote the labels:** about 95% of the explanation files are by Claude-family agents (1,312 by claude-fable-5-2 in tumanian's sweep, plus other Claude models), 54 by people, and a handful by other families. Neither judge comes from the Anthropic family, so no judge can reward a description for copying the label writer's phrasing.
- **Tokenizer and BOS choice:** Marin tokenizer; BOS prepended (bos: true), fixed as part of the published protocol.

## Noise

Each arm (adapter, tuned untrained SelfIE, shuffled adapter) is netted against its own random-vector false-match rate before any margin is taken, because the adapter's shared bias can raise only its own false-match rate. All uncertainty comes from a neuron-cluster bootstrap over held-out sides (2,000 resamples; both sides of a neuron resampled together), paired across arms on the same items. On binomial grounds alone, the SE of one match rate near 50% is about 3.6 points on 188 sides and about 2.3 points on 466. The SE of a paired difference between two arms is at most about 5.2 and 3.3 points. So the 15-point bar is about three SEs in the pilot, and every threshold also requires the bootstrap interval to clear zero rather than relying on a fixed point gap.

Fit-to-fit variation: the adapter is refitted on two disjoint halves of the training sides (seeds in the fit log), and both fits are scored on the held-out sides. They must agree within the larger of 5 points and twice the bootstrap SE of their difference.

Prompt sensitivity is removed by fixing one interpretation prompt and publishing it. Judge noise is controlled by blind presentation (judges do not know the arm), two judges from different non-Anthropic families with pinned versions, and the contributor resolving disagreements. There is also a calibration gate: the contributor scores a blind sample of 60 items first, and the judges count only once they agree with him on at least 80% of it. He re-audits a random slice in the full run.

## Readout

### Pilot

- **Passages:** 633 explained sides in layers 40 to 47 (about 445 training before leakage exclusion, 100 of them the baseline's dev slice; about 188 held out), plus the 5 check neurons at their own layers
- **Settings (layers, batch, precision):** scalar affine adapter (shared scale a, bias vector b, d_model + 1 parameters), model frozen in bf16. The injected state is (a * u + b) times the layer-L median residual norm, placed in the residual stream after layer L at the placeholder position; the pass continues from layer L+1. Trained with cross-entropy on label tokens (input label, then output label where present), gradients only to a and b. Greedy decoding, 48 new tokens, BOS prepended. Untrained baseline: alpha * u with alpha tuned on the dev slice.
- **Estimated compute:** GPU only. Training backpropagates through the frozen 32B, so it needs one H200 or two 80 GB H100s. That is four fits (real, shuffled, two split halves) of about 5,400 forward-backward passes in total. Generations come to about 2,400: the adapter, tuned baseline, shuffled adapter, two split-half refits and random vectors through each of the three arms on 188 held-out sides (about 1,500), a 600-generation alpha grid, 40 unpatched, 8 bias-only and 250 for the positive control. Judge calls come to about 10,000 (2 judges x 2 labels, now including the bias-only arm and the logit-lens template against input labels). About 5 GPU-hours, up to 10 with margin.
- **Bar to pass before the full run:** the positive control has passed first. Then, on input labels: the adapter beats tuned untrained SelfIE by at least 15 points, each arm net of its own random-vector rate, with the 95% interval above zero; its margin exceeds the shuffled-pairs adapter's by at least 10 points, interval above zero; its match rate beats the logit-lens template's by at least 10 points, interval above zero; it beats the bias-only arm by at least 10 points; and its margin over tuned SelfIE on lens-free input labels is positive with the 95% interval above zero. Non-degenerate descriptions on at least 4 of the 5 check neurons, and split-half agreement as above.
- **What the runner should save:** adapter weights, the pair manifest with split and exclusions, the alpha grid results, every generated description, every judge score, the fit logs

### Outcome zones, declared in advance

- **Supported:** the pilot bar is met; the full run proceeds.
- **Real but smaller than claimed:** the input-label margin is positive with its interval above zero but below 15 points. Reported as such. It does not support the claim as stated. The full run is skipped if the margin is below 10 points (the walk-away); between 10 and 15 the result is reported and the contributor decides before any full run.
- **Prediction on record (contributor, round 1):** +20 points, 80% interval 5 to 40. Skip the full run if the pilot margin is below 10 points or its 95% interval includes zero.
- **Inconclusive:** the interval includes zero. Neither support nor refutation; the design is revisited before any full run.
- **Refuted:** the net margin is zero or below, or its interval lies entirely below the 10-point walk-away, or the shuffled adapter matches the real one (gap under 10 points, or the gap's interval includes zero), or descriptions match the unpatched run on 3 or more of the 5 check neurons.
- **Output labels only:** if the adapter beats the baseline on output labels but not on input labels, or does not beat the logit-lens template on input labels by 10 points, the result is reported as a logit-lens re-verbalization, not as a new readout.
- **Next-token sides only:** if the input-label gain is carried by sides whose `cue_type` is next-token and the lens-free margin is not above zero, that is not support for reading what the side detects; it is reported by `cue_type` as a pushed-token effect.
- **Bias only:** if the bias-only arm comes within 10 points of the adapter on input labels, the gain is credited to the bias, and the claim fails.
- **Broken pipeline:** if the positive control misses 60% at any of its five layers, no arm is read and nothing about the claim is concluded.

### Full run

- **Passages:** 1,471 explained sides in layers 32 to 63 (about 1,005 training before leakage exclusion, about 466 held out); the 14 sides below layer 32 are read descriptively
- **Settings, and what changes from the pilot:** the same adapter form, protocol and alpha rule, fitted on every training side in layers 32 to 63; only the layer range and the held-out set grow
- **When the fit stops:** every held-out side in layers 32 to 63 has been generated and scored by both judges, and all control arms are complete
- **Estimated compute:** about 4,700 generations (including the 250-generation positive control, rerun as the first step) and about 21,000 judge calls on the same hardware; about 9 GPU-hours, up to 18 with margin. Judge API cost for both runs estimated under $75
- **Bar you are aiming for:** the pilot rules hold on the full held-out set: at least 15 points over tuned untrained SelfIE on input labels (each arm net of its own random-vector rate), at least 10 points over the shuffled margin, at least 10 points over the logit-lens template on input labels, at least 10 points over the bias-only arm, and a positive lens-free margin, every interval above zero
- **The lens failed if:** the refuted conditions above trigger on the full held-out set, or the input-label margin falls below the pilot bar. A change within the 5 named check neurons alone (3 of 5 after a pilot 4 of 5) is one flip and does not by itself fail the run.
- **What the runner should save and publish:** adapter weights; the interpretation protocol (prompt, placeholder, injection rule, layer-norm table, alpha grid and choice, decoding, judge versions); the fit logs; the pair manifest (snapshot commit, split, exclusions); every description and judge score; the per-side readout table for all held-out sides; the positive-control table (each concept word at each of the five layers), and the baseline comparison table split by input labels, lens-free input labels, output labels, human-written subset, cue type and layer band, with each arm's random-vector rate and the bias-only and logit-lens-template rows

### Check on explained neurons

- **Neurons:** L42-N5277 (positive: fringe-belief talk, semantic topic), L32-N24138 (negative: outcome of a test or check comes next, discourse structure, confirmed), L40-N10819 (positive: reciprocal "each" phrases, grammar, confirmed), L44-N10594 (both sides: American football vs basketball, semantic topic), L49-N22962 (positive: "let" before "alone", next-token). All five are held out, and the same five are in the request file's `neurons` field. Each is read on its explained side or sides.

## Open question for the maintainers

Custom requests never auto-run, and training needs a GPU backward pass through the 32B. Which GPUs can Station House allocate for this (one H200 or two H100s, about 5 GPU-hours for the pilot and about 9 for the full run, with 2x margin), and who would run it?
