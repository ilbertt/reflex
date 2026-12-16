# R0 through R6

The laboratory uses signed checked i32 with one read-only array and one scalar state. A return supplies a value and next state. An intermediate overflow rolls back both inputs, returns zero and produces VM status six. Boolean results convert to zero or one. Numerical boolean operators consume both inputs eagerly. The paired source generator restricts boolean combinations to pure nontrapping comparisons so that Python short-circuit evaluation cannot change the observed result. Selection uses conditional early return or an update to an initialized variable.

| Stage | Unit | Allocation |
|---|---|---|
| R0 | Restricted Python source | User-assigned parameter and local names |
| R1 | Normalized Python source | Parameters xs, s, assigned locals a through c and loop indices i and j |
| R2 | Functional prefix forms | Explicit scope and delimiters |
| R3 | Typed instruction, scope depth and producer positions | Local reads point at their lexical binding, including loop entry |
| R4 | Numerical postfix action | Assignment and loop slots explicit, intermediate expression values implicit |
| R5 | G18 six-word SSA rows | Local definitions, typed block parameters and edge transfers |
| R6 | Checked R16 execution rows | Register allocation and branch relocation |

R4 allows 96 symbols before STOP. A literal from zero to 15 occupies one action. Actions 1 and 2 read state and length. Actions 3–7 read a, b, c, i and j. Actions 8 and 9 load an indexed value and call absolute value. Actions 10–16 encode addition, subtraction, multiplication, less than, equality, greater than and inequality. Actions 17–19 are boolean negation, conjunction and disjunction. Actions 20–22 bind a scalar. Action 23 opens a conditional, 24 closes a scope, 25 and 26 open bounded loops over the supplied limit, 27 breaks, 28 returns, and 32–47 are literals. Zero is STOP. Other IDs are unavailable.

The model chooses every computational operator, argument order, constant, branch predicate, loop bound, body, break, state change and return. The compiler builds data nodes directly from numeric IDs, verifies scope, lowers range iteration into index initialization, comparison, increment and back edge, synthesizes the fixed absolute-value helper only on explicit call, and handles common expressions, SSA placement and edge copies. It cannot infer missing operations from intent. Its structural prior includes bounded ranges and standard control forms. No algorithm is a single opcode. No emitted conventional source is executed.

Serialization counts are conditional on what is held fixed. Formatting alone permits infinitely many R0 forms. Each normalized tree has one canonical spelling under the converter at R1–R4, and one deterministic lowering for this compiler version. Other trees can agree behaviorally. Swapping already computed commutative operands gives a constructive lower bound at R5. Total equivalent programs are not enumerated. Prefix and typed encodings are offline transcription inputs. Token counts are not directly interchangeable with rows, learned actions or executable instructions.
