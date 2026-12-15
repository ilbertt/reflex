# Transferring the numerical action language

## Shared transformer

Cache human tokens at the input of the final two coding-transformer blocks. Learned 26-opcode and three field embeddings plus a positional embedding enter these blocks on the same residual stream. The model consumes a start symbol and shifted prior numerical rows. A causal attention mask prevents access to later numerical inputs. Base language weights stay frozen. Train rank-eight residuals in query, value, output and feed-forward down projections of both blocks. An ordinary text forward pass through the same updated layers measures the effect on conventional programming.

The semantic initialization experiment encodes short programming terms through the unadapted lower stack once to initialize the operation matrix. No operation string or source decoder is used for subsequent numerical generation. Random initialization removes that association. A distinct control randomizes the frozen coding backbone. A label-conditional dynamic pointer scores the preceding definition states using their types and slots. The finite graph and checker restrict memory, control references, branch arity, type compatibility, arithmetic and fuel. The decoder has to predict all edges, operations, literals and value dependencies.

## Representations under consideration

R1 uses the existing six-word symbolic vocabulary. Label numbers follow first mention and producers follow local definition order. R2 omits declaration identifiers from supervision. The builder assigns them in declaration order. Edges and calls use signed displacements and local producer zero names the most recent definition. Both tapes use the same elementary instructions, deterministic destination allocation, optional identifiers and existing checked R16 lowering. Neither representation supplies a traversal or an algorithm. Unsupported programs must be reported. Measure reference distributions and field entropy before deciding whether removing explicit declarations is worth the changed target encoding.

## Diagnostics

The behavioral contract is a partial typed input/output relation at eight fixed anchor inputs. Each integer output and next state has 31 exact buckets from −15 through 15, two tail buckets and an overflow class. The predictor reads the initial numerical state before receiving any gold history. Exact field accuracy does not identify a unique algorithm. E replaces the human request by the given behavioral contract and an invariant scale from a fixed neutral prefix. Source-to-numerical translation and this specification-to-graph track have their own diagnostic fits.

The plan intervention sets declaration and control rows and constrains non-control operation slots. It supplies the correct layout including the output length. G sets the operations and non-producer fields, leaving live value selection to the model. Teacher-forced predictions on reference prefixes are distinct from aligned free predictions and the post-hoc hybrid checks. The VM independently verifies each final claim.

## Safety and scope

The primary path has no retrieval, secondary proposal or public execution feedback. A learned local edit policy estimates conditional success frequencies from verified repairs of actual wrong executable development drafts. Invalid drafts cannot be edited by this policy and remain in the denominator. Its one-edit candidates use the prior type-checked mutation generator, with no proposal execution before choosing the edit. A fixed order and observation permutation are controls. If no verified local repairs are found the learner ties with its deterministic fallback and cannot demonstrate a learned correction. Keep source, oracle and behavioral contract inputs outside the guest and the deployment path.

The independent v21 replay logs pre-clipping norms and exact checkpoint behavior at five points. Center the 256 first decoder states, square their singular values and normalize to unit mass. Exponentiating their entropy gives an effective rank. Also count distinct predicted graphs and the most frequent valid flow. These are diagnostics for gross collapse, not mechanistic causal explanations. Additional post-lock v22 tests compare reference translation at the direct and progressive checkpoints, predicted versus supplied behavioral buckets, and removal of the local opcode-order mask while retaining typed producer checks. The request interface and primary metric remain unchanged.
