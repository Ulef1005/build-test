# Build Test

**Can AI models follow building instructions?** This project uses builds from LEGO® sets to evaluate the performance of large language models (LLMs).

An AI model gets a box of bricks and one instruction picture per step. It builds the model brick by brick with tool calls, sees its own build after each try and may correct itself twice per step. Mistakes stay in the build, as on a real table. A separate program then compares the result with the original, brick by brick.

The test shows how well an AI model can

- read a picture and find what is new in it,
- turn that into exact places and directions in space,
- notice and fix its own mistakes,
- stay accurate over many steps that build on each other.

**First results:** [ulef1005.github.io/build-test](https://ulef1005.github.io/build-test/)

**Status:** early version. Eight AI models have built the first test build, a house of 106 bricks, one to four times each. That is too little for a ranking.

## How it works

1. `buildtest.prep` turns a 3D file into a box of bricks, one picture per step (front and back view, new bricks in pink) and the solution.
2. `buildtest.build` lets an AI model build. It reads only the box and the pictures, never the solution. It tells the AI model about physical problems, such as overlapping bricks, but never whether a brick is right.
3. `buildtest.score` compares the build with the solution.

## What is scored

- **Right bricks:** right part, colour, place and turn, within 4 LDraw units (a stud is 20 wide). Results for 8 and 20 units are listed too. Where the whole build stands does not matter.
- **Steps before the first mistake.**
- **Kinds of mistakes:** wrong brick, colour, place or turn, missing, extra.
- **Corrections:** how often a second try fixed a mistake or made it worse.

A fake player that knows the solution must score 100 percent. One that puts the right bricks in random places shows what luck gives.

## Known limits

- The original 3D files can be downloaded by anyone, so an AI model may have seen them in training.
- The physics check finds overlaps only between plain bricks, plates and tiles.
- The files of the test builds are not part of this repo. `docs/` holds the results page with pictures of them; these and the house design are not covered by the MIT licence.

## Setup

1. Python 3.13, then:

       python3.13 -m venv .venv
       .venv/bin/pip install -e '.[dev]'

2. For pictures: Node.js and the `three` package (`npm install` in the repo).
3. Environment variables:
   - `LDRAW_DIR`: the LDraw parts library (read only). Needed by prep, the
     physics check and the tests that use real parts.
   - `BUILDTEST_MODELS`: the folder of private models. Never committed.
   - `CHROME` (optional): path to Chrome, for pictures.
   - `BUILDTEST_CACHE` (optional): picture cache folder.
   - `OPENROUTER_API_KEY`: only for the paid client. Tests never need it.

## Commands

Prepare a model (writes `truth.ldr`, `task.json`, `steps/NNN.png`):

    .venv/bin/python -m buildtest.prep <FILE.io> --name <NAME> --drop <PART> --out <DIR> --check

Same, without pictures (no Chrome needed):

    .venv/bin/python -m buildtest.prep <FILE.io> --name <NAME> --out <DIR> --no-pictures

Run the builder with a mock LLM (placements come from a script file):

    .venv/bin/python -m buildtest.build <DIR> --llm mock:oracle --script <FILE.json> --run 1 --out <RUNS>

Run the builder with the paid client (calls a paid service; `--max-cost` is required):

    .venv/bin/python -m buildtest.build <DIR> --llm openrouter:<MODEL_ID> --max-cost <USD> --run 1 --out <RUNS>

Make a mock script from the truth (`oracle` or `random`):

    .venv/bin/python -m buildtest.score --make-script <DIR> --kind oracle --seed 0 --out <FILE.json>

Score a run:

    .venv/bin/python -m buildtest.score <DIR> <RUN_FOLDER>

The gate, also run on GitHub: `scripts/check.sh`.

Tests (tests that need Chrome, the library or private models skip when they are missing):

    LDRAW_DIR=<path> .venv/bin/python -m pytest -q

## Output

- prep: `truth.ldr` (flat, with `0 STEP` lines), `task.json`, `steps/NNN.png`.
- build: `RUNS/<model>/<llm>/<run>/` with `build.ldr` (saved after each step),
  `conversation.json` (the whole conversation, the AI model keeps it from step to step),
  `log.jsonl` (every reply and tool call), `attempts.json`, `summary.json` and `run.json` (code version,
  hashes of task, pictures and rules, limits). `--resume` continues an unfinished run from
  its last finished step and refuses when the task, the pictures, the rules, the memory setting, the code or
  the AI model differ.
- score: `score.json` in the run folder.

## Export

Export finished one-answer runs into a drop folder outside the repository:

    .venv/bin/python -m buildtest.export --out <DROP> --builds <BUILDS.toml>

`BUILDS.toml` lists `[[build]]` entries (`build_id`, `name`, `model_dir`, and build metadata) and nested `[[build.run]]` entries (`model_id`, `model_name`, `provider`, `effort`, `n`, `dir`, `run_date`, and optional `price_basis` defaulting to `"batch"`). Outputs:

- `DROP/builds.json` and `DROP/models/<build_id>.ldr` (copy of `truth.ldr`).
- `DROP/runs/<run_id>.json` (`cells`, `verdict`, `left_out`, `cost` in USD, `price_basis`, `tokens_in`, `tokens_out`, `status`).
- `DROP/models/<run_id>.ldr`: the run's `build.ldr` after the best-fit move, without `0 STEP` lines.

## Credits

Part shapes come from the [LDraw](https://www.ldraw.org/) parts library (CC BY 4.0).

The house is by T, published on [Back of the Box Builds](https://www.backoftheboxbuilds.com/550-2-back-b/) and used with the site's permission. The results page uses IBM Plex (SIL Open Font License, `docs/fonts/OFL-IBMPlex.txt`) and the look of [Brick Work](https://brick-work.app/).

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or endorse this project.
