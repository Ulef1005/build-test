# Build test harness, v1

An AI model (LLM) gets a box of bricks and one instruction picture per step, and builds the model by calling tools. A separate program scores the result. v1 runs offline with a mock LLM; the paid client exists but is never called by a test.

## Rules

- Python 3.13, `numpy`, `scipy`, `pillow`; `node` and `three` only for pictures. Tests with `pytest`.
- Package `buildtest/`, one command per program: `python -m buildtest.prep`, `.build`, `.score`.
- Paths come from the environment: `LDRAW_DIR` (the parts library: `parts/`, `p/`, `LDConfig.ldr`) and `BUILDTEST_MODELS` (private folder with the test models). Never write an absolute home path into the code.
- **The builder must not be able to see the solution.** `build.py` and everything it imports read only the public part of a model folder (`task.json`, `steps/*.png`). Only `prep.py` and `score.py` read `truth.ldr`. A test proves it: the builder runs in a folder without `truth.ldr`.
- No model file, picture of a model, run result or key is ever committed. Tests use small builds made up in the test code. A test that needs `BUILDTEST_MODELS` skips when it is not set.
- Plain, readable code with normal names and one statement per line.

## Units and the placement format

Files use LDraw units (LDU): a stud is 20 wide, a plate 8 high, a brick 24 high, -y is up.

The LLM places a brick like this:

    {"brick": "3622", "colour": 1, "x": 4, "z": 2, "y": 3, "yaw": 90}

- `x`, `z`: the low corner of the *turned* brick's body, in studs. `y`: the height of its underside, in plates, 0 is the ground. Decimals are allowed. Studs on top are not part of the body.
- `yaw`: turn about the upright axis in degrees, +x turns towards +z. `pitch` and `roll` (default 0) as in `ldraw.py` `rot`.
- `place()` and `unplace()` convert to and from the LDraw position and matrix. Round trip within 0.05 LDU for every yaw.

The prompt holds this text with exactly one worked example, built from bricks that are not in the test model.

## Programs

### 1. prep: a Studio `.io` file (zip, member `model.ldr`) to a model folder

`python -m buildtest.prep FILE.io --name house --drop wheelbarrow --out DIR`

- Flattens sub-models (their steps are placed before the step that uses them), follows `~Moved to` parts, drops the sub-models and parts named with `--drop`, removes empty steps and numbers the rest from 1.
- Writes `truth.ldr` (flat, `0 STEP` lines) and `task.json`: `name`, `steps` (number), `bricks` (a list of part number, colour number, colour name, title from the library, size in studs and plates, quantity for the whole build) and nothing about places or steps.
- Writes `steps/001.png` and so on: the build after that step, seen from the front and from the back, the new bricks in pink, and a parts strip as in a printed manual (picture of each new brick, "2x" and its part number, so that the test is about placing bricks and not about guessing part numbers).
- Stops with a clear message when a part has no shape in the library, and says which.
- `--check` replays the steps through the physics check and prints every complaint. It also names every new brick that can hardly be seen in either view. A model is usable only with none.

### 2. build: the LLM builds

`python -m buildtest.build DIR --llm mock:oracle|mock:random|openrouter:MODEL_ID --run 1 --out RUNS [--max-cost USD]`

The whole run is one conversation. Bricks are built on bricks, so the model needs to remember how it read the earlier pictures; keeping its own reasoning, earlier answers and earlier pictures does that. Caching keeps the cost down: every request starts with the same messages as the one before (messages already sent are never changed), and the OpenRouter client sends one `session_id` per start of the program, and `cache_control` for `anthropic/` models, so that the provider can reuse them.

The first step's user message holds: the rules with the worked example; the box of bricks, with how many of each are left; the LLM's own placements so far; a picture of its build so far with arrows for +x and +z; the instruction picture of the step. Each later step adds a user message with the same, but without the rules (they are given once). Every tool call is answered before the next user message, also when a step ends.

Tools:

- `look_at_brick(brick)`: a rendered picture with x and z arrows, and its size.
- `read_brick_data(brick)`: the part file's raw text, at most 20000 characters.
- `place_bricks(placements)`: all bricks of this step. Calling it again replaces this step's placements. It returns a picture of the build (front and back) and the physical problems, never whether a brick is right. At most 3 calls per step (the first and 2 corrections).
- `next_step()`: keeps what is placed and goes on. If the placements in the same reply were refused and a try is left, it is not run and the step stays open.

Further rules:

- A step ends on `next_step`, after the third `place_bricks`, or after 12 turns without either. Whatever is placed then stays, and the next step builds on it.
- Broken input (unknown brick, not in the box, not a number) is answered with a clear message and counts as one of the 3 calls.
- At most 10 calls of the two looking tools per step; after that they answer "limit reached".
- Physical problems: bricks that overlap; bricks not held by anything; bricks left over after the last step.

Written to `RUNS/<model folder>/<llm>/<run>/`:

- `conversation.json`: `{"step_ends": [...], "messages": [...]}`, the whole conversation (pictures as data URLs); `step_ends[i]` is the number of messages at the end of step i+1. Written atomically after every finished step, before `build.ldr`, `attempts.json` and `summary.json`, and not for an unfinished step. A resume cuts it to the last step in `summary.json` and is refused when the file is missing, unreadable or inconsistent.
- `build.ldr`, with `0 STEP` lines, playable in any LDraw viewer. Saved after every step.
- `log.jsonl`: never cut, so money spent in a failed step stays counted. One `reply` line per reply (raw message, model, provider, finish reason, usage, tokens, cost, seconds), then one line per tool call (step, tool, arguments, answer).
- `attempts.json`: the placements of every `place_bricks` call per step, so that the scorer can tell whether a correction fixed a mistake.
- `summary.json`: totals: cost, tokens (in, out, `tokens_cached`, `tokens_cache_written`), seconds, bricks opened, calls, replies cut off at the token limit, resumes, stop reason.
- `run.json`: what was run: date, code version, hashes of task, pictures and rules, limits, versions, and `"memory": "whole run"`. A resume is refused when task, pictures, rules, code, AI model or memory differ (so a run made before the conversation was kept cannot be resumed).
- A run that stops part way (cost limit, error) can go on from its last finished step with `--resume`.

LLM clients share one small interface. `mock:oracle` and `mock:random` get their placements from a file given with `--script`, made by `score.py --make-script`, so the builder itself still never reads the truth. `openrouter:` uses the chat completions API with tools and images, the key only from the environment variable `OPENROUTER_API_KEY`, retries on 429 and 5xx, and stops before a call when `--max-cost` is reached. It logs the cost the API returns. Tests cover it with a fake HTTP server.

### 3. score

`python -m buildtest.score DIR RUN_FOLDER`

Find the shift and quarter turn that fit the whole build best, then match brick to brick; same body in the same place (95th percentile of the distances both ways). No alias table: the box lists the exact part numbers of the truth, so two parts are the same when their numbers match after `~Moved to`.

`score.json` holds:

- `right` (part, colour, place, turn), `right_place` (any colour), `of`, each for tolerances of 4, 8 and 20 LDU. 4 counts.
- `steps_before_first_mistake`: how many steps from the start have every brick fully right.
- `mistakes`: every placed or missing brick that is not right, with one type: wrong brick, wrong colour, wrong place, wrong turn, missing, extra.
- `corrections`: tried, fixed a mistake, made it worse, no change.

`score.py --make-script DIR --kind oracle|random --seed N` writes the mock's placements: the truth in the placement format, or the right bricks per step at random whole-stud places within the build's bounds.

## Pictures

One renderer for everything: headless Chrome with `three` and its LDraw loader, parallel projection, same camera direction in every picture of a run (instruction pictures and the LLM's own build). Own small server on a free port, own browser profile in a temporary folder, stopped at the end even after an error. Chrome's path can be set with `CHROME`.

Pictures are cached by content, so repeated runs do not draw the same brick again. `--no-pictures` runs without Chrome for fast tests.

## Physics check

- **Overlap:** for plain bricks, plates and tiles by their boxes, when both stand upright at a quarter turn. Do not report a doubtful case for other shapes.
- **Held:** stud contact, plus contact for parts that clip or hang on a hinge (for example shutters 3582 on window 3581, windows and doors in their frames). A round brick on a stud counts as held.
- The rule that matters: the right answer draws no complaint at any step.

## Done when

1. Every made-up test build scores 100 percent against itself, also after a shift and a quarter turn, and loses exactly what it should for: one brick moved a stud, one a plate too high, one in a wrong colour, one slope turned round, one symmetric plate turned round (no loss), only the first steps built.
2. With `BUILDTEST_MODELS` set, the house (`550-2-back-b.io`, `--drop wheelbarrow`) gives 106 bricks in 16 steps, `--check` prints no complaint, `mock:oracle` scores 106 of 106 through the whole builder, and `mock:random` scores near 0.
3. `pytest` passes without Chrome, without the network and without the private models.
