"""Strict, scripted UI contract fixture. Never loaded by the normal app."""
import argparse
import threading

from ..native_modality_v24 import service
from .service import TalkServer


class Fixture:
    def __init__(self, extended=False):
        steps = ["Answer", "Ask for", "Define", "reading", "signed", "Insert", "37", "Finish"]
        if extended:
            steps.extend(["Subscribe", "free position 1", "resource", "Finish",
                          "Notify", "2", "Notify", "0"])
        self.steps = iter(steps + ["Construct", "last", "multiplication", "record field",
                                 "reading", "integer literal", "3", "Triple", "Set its trigger",
                                 "10:", "on append", "Finish"])

    def choose(self, messages, choices, cancelled):
        if "interruption check" in messages[1]["content"]:
            cancelled.wait(20)
            raise InterruptedError
        if choices[0].startswith("Independent request"):
            label = "Independent request"
        else:
            label = next(self.steps, None)
        if not label:
            raise ValueError("End of fixture")
        matches = [i for i, choice in enumerate(choices) if choice.startswith(label)]
        if len(matches) != 1:
            raise ValueError("Diverged from fixture")
        return dict(index=matches[0], prefill=0, reused=0, ms=0, ids=list(range(len(choices))),
                    scores=[7 if i in matches else -4 for i in range(len(choices))])

    def answer(self, mode, turns, cancelled):
        return {"answer": "A sensor reading is a measurement taken at a particular time.",
                "clarify": "Which reading should I keep?"}[mode]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    fixture = Fixture()
    with service.Server(fixture, args.port) as score, TalkServer(fixture, args.port+1) as talk:
        threading.Thread(target=talk.serve_forever, daemon=True).start()
        print("Scripted fixture only", flush=True)
        timer = threading.Timer(600, score.shutdown)
        timer.daemon = True
        timer.start()
        try:
            score.serve_forever()
        finally:
            talk.shutdown()
            timer.cancel()


if __name__ == "__main__":
    main()
