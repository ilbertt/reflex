# Independent request wording for v22

The Codex wording author wrote two requests for each of 72 goals in a separate checkout. The only task material supplied was the panel author's ID and behavior list in `specs.json` and shared conventions for read-only inputs, ordered checked arithmetic and persistent state. The author saw no other request versions, programs, examples, evaluation results or implementation files. Each pair in `wording.json` contains a direct request (W2) followed by a conversational request with incidental context (W3). Both are synthetic.

The author manually compared the requests with the behaviors, checking arithmetic grouping and order, starting values, empty and short lists, strict comparisons, stopping points, fallback priority, overlapping matches, mirror positions and whether the result replaces the saved value. The numerical limits and overflow handling follow the common task conventions. This review did not run any programs for the goals or test model interpretations.

Lightweight file checks covered JSON syntax, exact ID coverage, two distinct nonempty requests per goal, uniqueness across requests and a 140-character ASCII limit for the final eight W2 requests.
