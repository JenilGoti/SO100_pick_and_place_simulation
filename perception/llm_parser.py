"""Sentence -> Command (JSON) with a small local LLM served by Ollama.

The LLM only translates words into the Command schema (command_schema.py); it does
not choose blocks by coordinates. Ollama's structured outputs constrain the reply to
the schema, temperature is 0, and an invalid reply is retried once with the error.

Setup (once):  install Ollama from ollama.com, then
    ollama pull qwen3:4b
    .venv/bin/pip install ollama pydantic
"""

import json
import re
import time

from scene import public

SYSTEM = """You turn a user's instruction for a robot arm into JSON that matches the given schema.
The scene (blocks, plates, gripper) is given as JSON. Ids look like B1, B2 (blocks) and P1, P2 (plates).

Rules:
- Do NOT choose by comparing coordinates yourself. Describe WHAT the user asked with the fields:
  pick.color, pick.select, pick.nth, pick.on, place.kind, place.color, place.select, place.nth, or ids.
- select values: any, leftmost, rightmost, frontmost, backmost, closest_to_robot, farthest_from_robot,
  nth_from_left, nth_from_right, all.
  "rightmost"/"far right"/"right one" -> rightmost; "second from the left" -> nth_from_left with nth 2;
  "nearest"/"closest" -> closest_to_robot; "front" = towards the camera.
- An ordinal word about plates ("the third plate", "last plate") means position left to right:
  place.select = nth_from_left (or nth_from_right for "last"/"second from the right"), place.nth = the number.
  A plate NAME or NUMBER ("plate 3", "P3", "plate number 3") means the id: place.id = "P3".
  Likewise "block 2"/"B2" -> pick.id = "B2".
- "the red plate" -> place.color = "red". "on the blue block"/"stack it on B2" -> place.kind = "block".
- "it"/"that one" refers to the last block moved -> pick.id = "it".
- recent_conversation (if given) holds the last turns. Use it to understand follow-ups such as
  "now the other one", "put it back", "do the same with the blue block", or an answer to the robot's question.
- "all red blocks" -> pick.select = "all". Several separate requests -> several steps, in order.
- "go home"/"reset arm" -> action "home". "what do you see"/"list" -> action "list".
- Colours: use the colour word the user said (lower case). Synonyms: cube = block, pad/station = plate.
- If the instruction is unclear or not a robot task, return no steps and put a short question in "clarify".
- Leave fields null when the user did not say them. Never invent ids that are not in the scene.

Examples (scene omitted):
"pick the rightmost red block and place it on the third plate" ->
 {"steps":[{"action":"pick_place","pick":{"color":"red","select":"rightmost"},"place":{"kind":"plate","select":"nth_from_left","nth":3}}],"clarify":null}
"put B2 on plate 1" ->
 {"steps":[{"action":"pick_place","pick":{"id":"B2"},"place":{"kind":"plate","id":"P1"}}],"clarify":null}
"move the yellow cube to the blue plate" ->
 {"steps":[{"action":"pick_place","pick":{"color":"yellow"},"place":{"kind":"plate","color":"blue"}}],"clarify":null}
"stack the second blue block from the left on the red block" ->
 {"steps":[{"action":"pick_place","pick":{"color":"blue","select":"nth_from_left","nth":2},"place":{"kind":"block","color":"red"}}],"clarify":null}
"put all red blocks on the last plate" ->
 {"steps":[{"action":"pick_place","pick":{"color":"red","select":"all"},"place":{"kind":"plate","select":"nth_from_right","nth":1}}],"clarify":null}
"take the block on plate 2 and put it on plate 3" ->
 {"steps":[{"action":"pick_place","pick":{"on":"P2"},"place":{"kind":"plate","id":"P3"}}],"clarify":null}
"move it" ->
 {"steps":[],"clarify":"Where should I put it?"}
"""

FAST = re.compile(r"^\s*[bB]?(\d+)\s+(?:[pP]?(\d+)|([abcABC]))\s*$")


class LLMParser:
    def __init__(self, model="qwen3:4b", host=None, timeout=60):
        try:
            import ollama
        except ImportError as exc:
            raise RuntimeError("The ollama package is missing: .venv/bin/pip install ollama pydantic") from exc
        from command_schema import Command
        self.Command = Command
        self.client = ollama.Client(host=host, timeout=timeout) if host else ollama.Client(timeout=timeout)
        self.model = model
        self.schema = self.Command.model_json_schema()
        self.last_seconds = 0.0
        self.last_raw = ""

    def check(self):
        """Fail early with a clear message if Ollama or the model is missing."""
        try:
            names = [m.get("model") or m.get("name") for m in self.client.list().get("models", [])]
        except Exception as exc:
            raise RuntimeError(f"Cannot reach Ollama ({exc}). Start the Ollama app, or run 'ollama serve'.") from exc
        if not any(n == self.model or n.split(":")[0] == self.model or n.startswith(self.model + ":") for n in names if n):
            raise RuntimeError(f"Model {self.model} is not pulled. Run:  ollama pull {self.model}")

    def _chat(self, messages):
        kwargs = dict(model=self.model, messages=messages, format=self.schema, options={"temperature": 0})
        try:
            return self.client.chat(think=False, **kwargs)          # qwen3: skip the thinking phase (faster)
        except TypeError:
            return self.client.chat(**kwargs)                       # older ollama package without `think`
        except Exception as exc:
            if "think" in str(exc).lower():
                return self.client.chat(**kwargs)                   # model without thinking support
            raise

    def parse(self, text, scene, history=None):
        """Return a Command. `history` is a short list of (user text, interpretation) for context."""
        user = {"scene": public(scene), "instruction": text}
        if history:
            # the last few turns, so "it", "that one", "the other one", "again" make sense
            user["recent_conversation"] = [{"user": u, "robot": d} for u, d in history[-6:]]
        messages = [{"role": "system", "content": SYSTEM + "\nSchema:\n" + json.dumps(self.schema)},
                    {"role": "user", "content": json.dumps(user)}]
        from pydantic import ValidationError
        Command = self.Command
        t0 = time.time()
        for attempt in range(2):
            reply = self._chat(messages)
            content = reply["message"]["content"] if isinstance(reply, dict) else reply.message.content
            self.last_raw = content
            try:
                cmd = Command.model_validate_json(content)
                self.last_seconds = time.time() - t0
                return cmd
            except ValidationError as exc:
                messages += [{"role": "assistant", "content": content},
                             {"role": "user", "content": f"That JSON is invalid: {exc.errors()[:3]}. Answer again."}]
        self.last_seconds = time.time() - t0
        return Command(steps=[], clarify="Sorry, I couldn't understand that. Could you rephrase it?")


def fast_path(text):
    """'2 1', 'B2 P1', '2 A' -> (block number, plate number or station letter) without the LLM."""
    m = FAST.match(text)
    if not m:
        return None
    return int(m.group(1)), (int(m.group(2)) if m.group(2) else m.group(3).upper())
