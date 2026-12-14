# Ordered memory reader ablation

The frozen DeepSeek-based experimental model and the same synthetic training
cases were used to compare the ordered-slot reader. Each head used seed 37741,
2,048 steps and teacher-forced training. The available slot count is derived
from the provided slot mask; it is not an independently inferred answer length.
Generation did not receive a target output index or explicit answer length.

| Count input | Gate loss weight | Single exact | Pair exact | Phrase exact |
| --- | ---: | ---: | ---: | ---: |
| no | 0 | 5/16 | 0/16 | 9/16 |
| yes | 0 | 10/16 | 3/16 | 9/16 |
| no | 2 | 4/16 | 0/16 | 9/16 |
| yes | 2 | 10/16 | 3/16 | 9/16 |

These are matched cases, not independent trials or a statistically established
effect. Adaptive hard negatives evolved differently across runs. The earlier
writer and head were developed with exposure to the held vocabulary; some held
token IDs also appeared among sampled negatives. Facts, their answer spans and
the correct slots are supplied by the experiment. The examples do not establish
autonomous retrieval, persistent personal identity, natural dialogue quality or
generalization to arbitrary memory lengths.

For the count-plus-gate head, teacher-forced diagnostics on 16 held pairs gave
10 correct first-token predictions and 4 correct second-token predictions; the
model predicted EOS at the second position in 4 cases. Mean attention to the
first slot at position one and the second slot at position two both exceeded
0.99999. This is a diagnostic association, not proof that attention caused the
output. Free-generation pair exactness was 3/16.

The count-only and gate-only comparisons were reloaded from saved artifacts.
The existing reload script also checks three no-memory prompts and source file
hashes. See the respective `runs/deepseek-spora-attentive-*-reload-20261116.json`
and diagnostic output for detailed examples, hashes and limitations. Those run
artifacts are local and may be ignored by Git.

Next, evaluate fresh values and relations that were not used to select the
writer or heads, include incorrect and absent memory controls, and investigate
whether the writer preserves the second value token independently of the
decoder. Do not promote this research reader to a persistent-memory interface
until free generation and interference checks are satisfactory.

## Follow-up probes

On 16 previously used held pairs, replacing only the second slot by a vector
for the same token extracted from a single-token fact improved teacher-forced
second-token top-1 from 4 to 7. Its rank improved in 9 cases and worsened in
none; mean paired/isolated vector cosine was 0.908. The analogous train result
was 10 to 11, with six rank improvements. This changes both the input context
and token position, so it does not isolate which feature matters; it also does
not establish a free-generation gain.

A second probe selected character pairs outside the recorded writer and reader
train/held lists, using two new names and two relations. In eight drink cases,
the correct memory gave zero exact answers and two correct first tokens. In
eight residence cases it gave zero exact answers and zero correct first tokens.
Correct versus absent memory changed the output in all cases; substituting an
incorrect memory changed it in 7/8 drink and 3/8 residence cases. Changing an
answer is not the same as retrieving the right fact. The pairs are synthetic,
were not verified against all earlier experiments, and may have been sampled
as negative tokens. The oracle still selects the facts, spans and slots.

Detailed local results: `runs/deepseek-spora-writer-position-probe-20261116.json`
and `runs/deepseek-spora-fresh-slot-probe-20261116.json`. Further work should
separate position from preceding-token context, diversify writer training and
evaluate independently held-out natural facts before making stronger claims.

## Writer consistency experiment

A copy of the writer was trained for 512 steps using 256 aligned training
pairs per name. For the second token, its output on a paired fact was aligned
to the frozen original writer's output on an isolated-token fact. The first
token was simultaneously constrained to preserve the original paired-fact
output. The base model, replaced layers and reader were frozen. This trains
toward the old writer's representations rather than verified facts.

In the previously used 16 held pairs, free-generation exactness changed from
3/16 to 2/16 and first-token correctness from 10/16 to 8/16. On the separate
synthetic probe, exactness remained 0/8 for each of the drink and residence
relations. First-token correctness was unchanged at 2/8 for drink and changed
from 0/8 to 1/8 for residence. These are too few examples to establish a
general effect. The unchanged reader was trained against the old writer, so
this result cannot distinguish writer quality from compatibility with that
reader. The candidate should not be promoted on this evidence.

Artifacts are in `runs/deepseek-spora-writer-context-consistency-20261116/`
and `runs/deepseek-spora-fresh-slot-context-writer-20261116.json`. Both are
research outputs with source hashes; the original checkpoint remains unchanged.

## Reader adaptation experiment

The attentive reader was retrained from the same initial adaptive head using
the consistency-trained writer, the original training cases, seed and 2,048
steps. Dynamic hard negatives differed between runs. On the earlier held set,
single exact was 8/16, pair exact 3/16, and phrase exact 9/16. The original
count-plus-gate combination scored 10/16, 3/16 and 9/16 respectively. With
the pair slots reversed, the adapted combination produced the reversed pair
exactly in 6/16 cases versus 0/16 for the original combination. This is a
small, previously inspected synthetic set, not a basis for a general claim.

On the separate new-value probe, exact pair recall remained 0/8 for both
relations; first-token correctness was 2/8 and 1/8. Answers changed for all
cases when correct memory was injected, but this is not correct recall. The
new reader and writer remain experimental and must not replace the earlier
artifacts based on these results. Reloaded artifacts, matched baseline outputs,
source hashes, and limitations are recorded in
`runs/deepseek-spora-attentive-context-adapted-reload-20261116.json` and
`runs/deepseek-spora-fresh-slot-context-adapted-20261116.json`.

## Research context

- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
  proposes a neural long-term memory module complementing attention. Its
  sequence and long-context results motivate testing learned memory updates;
  they do not validate this project's small oracle-slot implementation.
- [End-To-End Memory Networks](https://arxiv.org/abs/1503.08895) trains a
  recurrent attention mechanism over memory end-to-end. It motivates optimizing
  writing and reading against the downstream task, rather than treating vector
  similarity alone as success. The paper's external-memory setting differs from
  this project's goal of a persistent individual integrated into the model.

Next evaluate a jointly trained writer and reader against distinct natural
facts, absent and conflicting memories, and retention after updates. Include a
matched original-model baseline and verify that adapting memory does not damage
ordinary language behavior. These checks are prerequisites, not completed work.

## Joint writer and reader experiment

The frozen model supplied shallow fact states and teacher-forced answer states.
The writer and reader were updated jointly for 2,048 steps on the same synthetic
cases as the frozen-writer reader, with a cosine anchor to the initial writer.
The writer received nonzero gradients; the base model and replaced layers were
not trained. During generation, token positions and relevant fact slots were
still provided by the experiment.

On the previously inspected held set, single exact was 10/16, pair exact 4/16,
and phrase exact 9/16, compared with 10/16, 3/16, and 9/16 for the original
count-plus-gate reader. Reversing pair slots yielded 0/16 exact reversed pairs.
For the newer synthetic pairs, the drink and residence relations both remained
0/8 exact, with first tokens correct in 2/8 and 0/8 respectively. These small
results do not establish a meaningful gain or reliable recall. The held tokens
were previously used during development and some appeared as sampled negatives;
the fresh pairs may also have been negative samples. There was one seed, and
dynamic hard negatives differed. This is not a test of natural facts, autonomous
routing, persistent updates, or conflict resolution.

Details and provenance are in `runs/deepseek-spora-attentive-joint-20261116/`,
`runs/deepseek-spora-attentive-joint-reload-20261116.json` and
`runs/deepseek-spora-fresh-slot-joint-20261116.json`. Six focused unit tests
passed, including explicit writer-gradient and masked-slot checks. Three
memory-off prompts matched the frozen model with replaced layers; this narrow
check does not establish general chat preservation.

## Natural-language fact comparison

Eight hand-selected fictional facts were attempted. Two city cases were
excluded because the value tokens inside the fact did not match standalone
tokenization; the interface requires exact alignment. On the six remaining
cases, the unmodified DeepSeek baseline saw the correct fact in its prompt and
its output contained the target value in 6/6 cases. It was capped at 32 new
tokens and ended with EOS in only 3/6, so this condition is not a reliable
completed-answer score. Without the fact, neither the original base nor the
model with replaced layers produced the target value in these cases.

With oracle-selected correct memory slots and no fact in the prompt, the
original writer/reader emitted exactly the value and EOS in 2/6 cases, and
the jointly trained pair did so in 3/6. Both failed the two city cases; the
two-token drink `柠檬水` was truncated to `柠檬`. When given deliberately
wrong slots, the jointly trained pair output a string containing that wrong
value in 4/6 cases. This tests sensitivity to a supplied wrong slot, not
conflicting-memory resolution. Target-containing text and exact token answers
are different metrics; substring presence can also count negated mentions.

The examples, skipped cases, actual outputs, resource use and input hashes are
stored in `runs/deepseek-spora-natural-fact-comparison-20261116.json`. Six
selected cases are insufficient to compare architectures generally. They also
do not test learning, persistence, natural conversation or autonomous selection.

## Boundary Retokenization

In the two excluded city cases, the correct values were aligned; the wrong
values `北京` and `上海` merged with the preceding `在` into contextual tokens.
The original strict function correctly rejected treating these merged tokens as
standalone values. A separate research fallback tokenizes the prefix, explicitly
identified value and suffix independently, checks exact decoded text, and rejects
missing or ambiguous spans. This changes the model's token sequence and requires
an oracle boundary; it is not autonomous fact extraction.

With this fallback, all eight comparisons ran. The original base with the fact
in its prompt mentioned the target in 8/8 outputs but reached EOS in only 5/8
at the 32-token cap. The joint memory model emitted the bare correct value and
EOS in 3/8 cases, identical to its previous three successes; all four city cases
failed. For the two newly included cases, the fallback was applied only to the
wrong facts, and neither wrong value was reproduced. The result therefore
demonstrates broader test coverage, not a solution to city recall or memory
conflict. The strict path stays unchanged. Details are in
`runs/deepseek-spora-natural-fact-retokenized-20261116.json`.

## Multiple Relation Training

The writer and reader were jointly trained for 2,048 steps on 2,048 synthetic
single- and two-token cases with two names and two relation templates: drink
preference and residence. Oracle-boundary retokenization was allowed for
unaligned training examples. A separate natural-fact probe used different
names and values; its fruit relation was not among the two training templates.
The learned writer/reader is still given the relevant fact span and slot.

Exact bare-answer results with correct slots were 3/4 for drink, 0/4 for city,
and 2/4 for the unseen fruit relation. The unmodified base with the fact in the
prompt included its value in 12/12 cases, but 4/12 outputs did not reach EOS
within the limit; substring presence and bare-answer exactness are different
metrics. Wrong-slot outputs contained the wrong value in 7/12 cases. On the
previous held synthetic drink set, single, pair and phrase exactness was
10/16, 4/16 and 9/16, respectively, matching the preceding joint run. Some
held token IDs were also used as sampled negatives. These tiny hand-selected
samples cannot establish generalization, and the prior writer and evaluation
data have development exposure.

Files: `runs/deepseek-spora-attentive-multirelation-20261116/`,
`runs/deepseek-spora-natural-fact-multirelation-20261116.json`, and
`runs/deepseek-spora-attentive-multirelation-reload-20261116.json`. Next check
the training distribution and token-level ranks for real city values; avoid
assuming a relation-template addition alone addresses the failure.

## Read Strength Diagnostic

For the 12 earlier natural cases, none of the first target token IDs were among
the recorded positive reader-training targets. On the four city examples,
memory moved target rank from 35149, 2084, 9996 and 2592 without memory to 22,
2, 41 and 4 respectively, but none reached first place at gain 32. This is
first-token ranking, not complete generation. A diagnostic direction derived
directly from the correct output-head weight ranked all 12 targets first; it
uses the answer and bypasses learned attention and gates, so it is not a memory
method or a proof of the precise cause of errors.

An exploratory sweep on those same cases found gain 64 made all 12 first-token
targets rank first. The fixed setting was then tested on a separate small set
of 12 fictional natural facts (four drink, four city, four fruit) against the
same model at gain 32. With an oracle-selected correct slot, complete bare-value
outputs followed by EOS improved from 7/12 at 32 to 12/12 at 64; city results
changed from 1/4 to 4/4. With deliberately wrong slots, the wrong value was
contained in 4/12 outputs at 32 and 12/12 at 64. Both settings ended all 12
correct-slot cases within the limit. The incorrect-memory condition supplies a
wrong slot directly and does not test competing memories, provenance, retrieval,
conflict resolution, or the ability to abstain. The gain magnifies wrong input
as well as correct input; do not promote it without those evaluations.

These are hand-selected and partially retokenized facts, not a broad independent
benchmark; prior pretraining and sampled-negative exposure are not excluded.
The base with the fact in its prompt contained the value in 12/12 outputs but
only 6/12 reached EOS at the cap. Full diagnostics and generation outputs:
`runs/deepseek-spora-natural-rank-gain-sweep-20261116.json`,
`runs/deepseek-spora-natural-gain32-new-cases-20261116.json`, and
`runs/deepseek-spora-natural-gain64-new-cases-20261116.json`.

## Dense Routing Diagnostic

Existing structured-text records accept explicit entity and relation addresses;
the caller supplies those addresses, and replacement does not preserve history.
An exploratory alternative compared frozen-model cosine representations of
full facts and questions without providing the correct record ID to selection.
It searched eight hand-authored records covering four people and two relations.
Early-layer mean vectors ranked the right record first on 8/8 positive
development questions. An optimistically chosen threshold on those same 14
questions still admitted one of six negative questions: an unrecorded person.

Holding that threshold fixed on eight new records, paraphrased queries and eight
negative questions gave 4/8 correctly routed and accepted positive questions,
four false rejections and one false acceptance. The false acceptance was an
explicit instruction not to query, showing that similarity does not establish
intent or permission. Raw ranking alone was 8/8 for the positives, but without
a reliable abstention rule that number is not sufficient for deployment.

Two controlled conflicts contained the same subject and relation with different
values; swapping which value was labeled newest changed the selected result
from new to old. No time or update metadata was supplied to the vectors, so
this is not a valid mechanism for choosing the latest fact. These experiments
do not write persistent memories or generate answers. Do not attach this
uncalibrated selector to the high-gain reader. A suitable next experiment must
independently evaluate query intent, entity/relation selection, unknown records,
and ordered updates, including distractors and ambiguous cases.

Results: `runs/deepseek-spora-dense-route-diagnostic-20261116.json` and
`runs/deepseek-spora-dense-route-generalization-20261116.json`.

## Intent Gate Probe

A small linear intent gate was trained over frozen final-layer features using
104 synthetic examples. Calibration used 21 different examples and names,
including 12 negative examples; the threshold excluded all 12 negatives while
retaining all 9 positives in that small calibration set. The gate was then
combined with the previously fixed early-layer similarity threshold on the 16
already-inspected generalization queries. It routed and accepted 4/8 known
questions, rejected the other 4, and falsely accepted 1/8 missing-or-nonread
queries. The false acceptance remained `不要查小琴喜欢喝什么。`; its intent
probability was about 0.08, above the 0.036 threshold. This did not improve the
prior combined routing outcome. The audit questions had already been inspected,
and a small synthetic calibration set cannot establish reliability.

The gate does not determine whether the person, relation or current fact exists;
nor does it resolve temporal updates. It remains an offline research artifact,
not an installed guard. Full scores and provenance are recorded in
`runs/deepseek-spora-route-intent-probe-20261116/result.json`.

## Contrastive Intent Probe

A second intent experiment used paired affirmative/negative requests, different
names and different complete sentences in the training, calibration and test
splits: 144, 48 and 56 examples respectively. Three frozen-feature probes were
compared using the same small calibration set; the selected early-layer probe
accepted 19 calibration positives and no calibration negatives. On the test
set it accepted 23/24 positives and incorrectly accepted 4/32 negatives. Those
four errors were the same multi-person template applied to four names, so they
are correlated. This is a synthetic template test, not proof of general intent
understanding; choosing both the feature and threshold on the same calibration
set may overfit it.

Combining the gate with the earlier fixed similarity threshold on the 16
previously inspected routing cases gave 4/8 correct accepted routes, 4/8 false
rejections and 0/8 false acceptances, versus one false acceptance before the
gate. The same test names occurred in the gate test split, although wording was
different, and these cases have been examined during development. The result
does not test memory reading, timestamp choice, actual storage, or adversarial
language. Neither this gate nor the selector is installed in the user-facing
model.

Artifacts: `runs/deepseek-spora-intent-contrast-20261116/` and
`runs/deepseek-spora-intent-contrast-route-audit-20261116.json`.

## Entity Span Probe

A token-level linear probe was trained with annotated name spans on 64
synthetic questions, calibrated on 32 examples with different names and
wording, and tested on 36 additional questions. Two frozen feature layers
and the threshold were selected using the same small calibration set. The
selected final-layer probe located all 16 test single-name spans exactly and
did not treat any of 20 two-name test questions as a single span. These are
highly correlated templates and do not establish open-world name recognition.

A separate 20-case hand-authored stress probe used unseen names and added
multiple names, no-name questions, pronouns and repeated mentions of one name.
It located 5/8 single-name spans exactly; in the other three it identified
only the first character of a two-character name. None of the 12 cases marked
unsupported produced exactly one predicted span. Repeated mentions and
pronouns were deliberately treated as unsupported. A single partial span is
still unsafe for entity routing; this probe must not be installed as a guard.
The span detector also does not distinguish a read request from a negation or
an update request. Tests do not include actual memory selection or generation.

Artifacts: `runs/deepseek-spora-entity-span-probe-20261116/` and
`runs/deepseek-spora-entity-span-stress-20261116.json`.

## Boundary And Offline Composition

A low-confidence neighboring-token expansion was calibrated on the original
32 examples plus 24 newly authored boundary cases. With zero multi-object
false singles required, the best calibration result tied the original rule,
so the conservative tie-break retained the original threshold. On the earlier
20-case stress set, exact single spans stayed 5/8; on 14 newly authored cases
they were 6/6, with no unsupported cases accepted as single. The older stress
set and the choice of development patterns were informed by prior failures;
the new set is small and some names appeared in earlier experiments. This does
not establish robust name boundaries. Detailed thresholds and outputs are in
`runs/deepseek-spora-entity-boundary-probe-20261116.json`.

An offline end-to-end probe combined the contrast intent gate, token-span gate,
frozen dense selector and gain-64 reader over eight supplied natural facts. It
did not receive a record ID at query time. It generated the exact expected
answer and EOS for 4/8 known queries, rejected the other 4, and rejected all
8 missing-or-nonread questions. This is useful integration evidence, not an
independent end-to-end benchmark: questions, names and thresholds had already
been inspected, the experiment supplied the fact values and boundaries, and
the detected query span was counted but not bound to the selected identity.
No updates, competing versions, persistence or autonomous writing were tested.
The source, actual generated answers and hashes are in
`runs/deepseek-spora-offline-routed-memory-20261116.json`. The experimental
chain is not installed as an interactive model.

## Entity Binding Audit

An offline probe constructed entity vectors from explicitly annotated names in
the stored facts. At query time the earlier token-span detector supplied a span,
and early-layer features were compared to those entity vectors without using a
query-side string match. A threshold was calibrated on four unknown-name cases
from a separate four-person bank. In a second four-person bank, all 8 known
questions mapped to the expected entity, while 1/6 unknown-name questions was
incorrectly accepted. These are small hand-authored examples, with some names
and question shapes used earlier during development.

The false acceptance was `小悠然喜欢喝什么？`: the span detector returned
`小悠`, an existing entity's name, and its vector had similarity approximately
1.0 to the existing entity. An identity-similarity threshold alone cannot
distinguish the resulting truncated representation. This is a concrete reason
not to connect the selector to high-gain answer generation until boundary
completeness and ambiguity rejection are independently verified. The record
name spans were oracle supplied, and no intent, relation, persistence, update
or generation was tested. Results and source hashes are in
`runs/deepseek-spora-entity-binding-audit-20261116.json`.

## Lookahead Span Experiment

A token classifier using the current and next two frozen decoder states was
trained on short names paired with longer names sharing a prefix. This lookahead
is only for locating a name in an already available question, not for causal
answer generation. On 24 synthetic held single-name cases it located 18 exactly,
versus 19 for the earlier probe; on 16 two-name cases it accepted none as a
single span, versus one for the earlier probe. On the previously inspected
`小悠然` case it still produced a partial span, `悠然`. The development and
test sentences are hand-authored, with limited name and template diversity.

Recalibrating identity matching with this locator gave a threshold above the
largest normalized cosine observed for known examples, because an unknown name
was truncated to an existing name. It consequently rejected all 8 known and all
4 unknown calibration queries, and all 14 test queries. The threshold slightly
exceeded 1 due to floating-point rounding; it is an abstain-all result, not a
successful unknown-name detector. This candidate is not usable and must not be
installed. Details are in `runs/deepseek-spora-span-lookahead-20261116/` and
`runs/deepseek-spora-entity-binding-lookahead-20261116.json`.

## News-Domain Span Audit

Both recent synthetic-question span probes were evaluated on 70 locally
available CLUENER validation texts: 30 annotated with one name, 20 with multiple
names and 20 without names. Selection excluded exact training texts and the two
earlier specifically audited sets; other prior use of the validation split or
pretraining overlap is possible. News is not conversational memory data.

The earlier token probe exactly located 10/30 single-name cases; the lookahead
probe located 1/30. A single predicted span appeared in 1/20 versus 2/20
multiple-name cases, and 11/20 versus 8/20 no-name cases. These are spans, not
proven identities; a false single span cannot be treated as a successful or
safe memory route. Character precision and recall, token-boundary
representability, hashes and per-case diagnostics are in
`runs/deepseek-spora-span-cluener-audit-20261116.json`.

The results contradict relying on template-only scores for this component.
No candidate is promoted. The local mirror declares Apache-2.0; original news
rights were not independently verified, and the audit report does not include
source text. Labels may be incomplete. Evaluate a broader independently held
out conversational dataset and identity binding before integration.

## News Training With Replay

A copy of the current locator was trained on 119 token-representable examples
from 120 selected CLUENER training rows, together with 64 earlier synthetic
questions as replay. Forty other training-split rows served as calibration;
exact validation texts were excluded from selection. The same previously
inspected 70 news validation cases and 20 synthetic stress cases were retained
for development comparison. Model layers and original probe were frozen.

Requiring zero single-span outputs on all calibration multi-person and no-name
cases produced a threshold above 1 and rejected every name. An exploratory
threshold chosen on calibration by rewarding exact single names and penalizing
false singles changed exact single-name news recognition from 10/30 to 13/30;
on multiple-name news, single-span outputs rose from 1/20 to 5/20, while on
no-name news they fell from 11/20 to 3/20. On the earlier 20 synthetic stress
cases, exact single names changed from 5/8 to 6/8, with zero unsupported single
outputs for both. Fixed 0.5 gave 16/30 exact on news but 11/20 false singles
on no-name news. These are tradeoffs, not evidence of a reliable selector.

The training/calibration and validation texts are disjoint by exact text, but
names and pretraining exposure may overlap; labels can be incomplete. The
evaluation cases were used before the experiment and thresholds were selected
on a small development sample. No identity binding, user-facing generation,
or durable update was evaluated. The original probe and model were not changed.
See `runs/deepseek-spora-span-news-replay-tradeoff-20261116/` for hashes,
thresholds and metrics; the output omits source news text.

## Consensus News Audit

The original and news-replay locators were evaluated on a further 70 CLUENER
validation texts, excluding the three specified earlier audited samples and
exact training texts. The candidate used its calibration-set tradeoff threshold;
the original retained its previous threshold. On 30 single-name cases, the
original accepted 8 and exactly matched 3 annotated names; the news candidate
accepted 16 and exactly matched 5. Requiring the two to produce an identical
single token span accepted only 3, of which only 1 matched the full annotated
name. On 20 multiple-name and 20 no-name cases, consensus accepted none.

The two accepted but incorrect single-name spans demonstrate that agreeing
heads can share a boundary error. These heads share model features and the same
initial weights; the results do not establish independent error rates. This
news-domain development test is not a conversational identity or memory test;
annotation errors, other validation exposure and pretraining overlap remain
possible. No method was promoted. Source hashes and row metrics, without source
text, are in `runs/deepseek-spora-span-consensus-news-audit-20261116.json`.
