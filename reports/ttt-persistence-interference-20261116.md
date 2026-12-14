# Fast-Weight Persistence And Interference Probe

An earlier DeepSeek-based test-time-training reader could answer some isolated
one-fact examples. This follow-up uses its saved adapter and a single shared
fast-weight state. It sequentially writes three authored facts: one preference
for each of two people, followed by a correction to the first person's value.
Fact/value boundaries are supplied by the experiment. Each read provides only
the question and fast weights; the fact sentences are not appended to the query.

| Stage | First person | Second person | Unrecorded person |
| --- | --- | --- | --- |
| After first write | First value | First value | First value |
| After second write | Second value | Second value | Second value |
| After correction | Corrected value | Corrected value | Corrected value |

The second write overwrote the first answer, the correction contaminated the
other person, and the system did not reject a query for an unrecorded person.
This shows that the tested shared state and reader do not provide reliable
entity-specific memory on this sequence. The observed behavior is not proof
that all fast-weight methods or the broader SPORA architecture must fail.

The final fast-weight state was serialized as a separate 110,102,104-byte
research artifact. An independent process reloaded it with the same base and
adapter, and all three generated token sequences matched the prior process.
This demonstrates exact reload for this one artifact, including reproduction
of the incorrect answers. It does not demonstrate crash recovery, durable
transactions, or stable behavior across library versions. The original base
and prior adapter hashes were checked before and after each run.

The value boundaries were oracle supplied, fact features were taken from the
frozen model without activating earlier fast weights, and the chosen values
were used in adapter development. The state is separate from the original
checkpoint and must accompany it when loaded; it is not evidence that the base
model alone contains the learned facts. No autonomous write, natural identity
routing, confidence rejection, long-term retention or self-learning is shown.

Local results and hashes: `runs/deepseek-spora-ttt-persistence-interference-20261116/`.
Next test whether entity-conditioned or separated weight states prevent this
interference, while explicitly measuring state growth, unknown rejection and
the cost of routing; do not present oracle-selected states as autonomous memory.

## Write-Key Diagnostic And Protected Update

The two people in this specific sequence had write-key cosine similarity about
0.933 at layer 6 and 0.818 at layer 12. The two updates to the first person
used effectively identical keys, because their sentence prefixes were the same.
After the second write, the first key's relative target error increased from
0.501 to 0.653 at layer 6 and from 0.502 to 0.539 at layer 12. The reconstructed
final fast weights exactly matched the earlier saved state. This shows interference
at these write keys; it does not alone explain all language-output behavior.

An isolated follow-up explicitly supplied entity labels and projected each
update away from keys belonging to other people. In this same three-fact
sequence, the first and second people were answered correctly after the second
write and after the correction; the unrecorded person's answer still copied
another person's value. Protected-key read changes were below 7e-6 in this run.
The tested reader was not retrained for the modified update. This is a
mechanistic demonstration on one sequence, not an autonomous identity system:
entity labels, value boundaries and protected key grouping were provided by the
experiment. It has not been tested on independent records, many simultaneous
keys, persistence, crash recovery, or unknown-person rejection.

As the number or similarity of protected keys grows, the available independent
write direction may shrink; the research helper rejects nearly dependent keys.
Any future design must measure memory and compute cost, scalable retention,
correct updates, and robust selection before use. Details are in
`runs/deepseek-spora-ttt-key-interference-20261116.json` and
`runs/deepseek-spora-ttt-protected-write-probe-20261116.json`.
