# Example-conditioned slot lookup: protocol

Freeze the published Alice/Oz seed-1501 distilled schema readers. Remove explicit field markers from the external input. Each labeled demonstration provides a physical three-token record, an ordered (entity, property) query and its answer, on symbols that exclude the current query tokens and both possible target answers. No gold schema is passed to the reader: the resolver first tests each of six field layouts for consistency, then emits an internal header only for a unique candidate. Report answer and Top-1 over all cases, answer among accepted cases, wrong-answer count, abstention rate, and candidate-set agreement.

Cases share 256 fresh base contexts, each with paired hidden schemas (512 queries per base/seed):
- one distinct-symbol, unambiguous example;
- one ambiguous example with entity=property, which cannot distinguish the two paired tasks;
- two ambiguous but complementary examples (entity=property in one; property=value in the other), whose candidate sets each have size two and intersect in exactly one schema;
- a reversed but internally consistent example, interpreted as evidence for the opposite answer;
- two contradictory unambiguous examples, yielding no common schema;
- no examples, leaving all six candidate layouts possible.

Compare exact symbolic consistency, a learned token-match classifier trained on all nine symbols, and the same classifier trained with two symbol identities held out. Train only token equality per pair using frozen embeddings, never schema labels or main-task answers. Test all pathways using the same frozen reader and report each matching classifier seed (1501/1517/1531). Include the previous gold explicit header as ceiling only. The deterministic rule abstains for zero or multiple candidates; this is a structural guard, not a calibrated model confidence probability. Contradictory and misleading evidence are distinct: a consistent but false supplied example can rationally cause a wrong answer relative to the hidden reference.

Do not call exact consistency “unconstrained in-context learning”: the search knows the three field names, the candidate family, the ordered query format, and how to read demonstration answers. The learned arm tests when the exact token matching step is replaced with a trained matcher. No default change.
