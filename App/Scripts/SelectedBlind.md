# Selected review blind handoff

This is a strict, synthetic handoff-card check. It measures raw first answers to real SelectedReview requests. It does not measure UI replay, real delivery, free-form writing quality or a speed improvement. No model is launched here.

## Prepare and freeze

Use one new run name, such as `rc4`. Run commands from the checkout root. Keep the eight-case cohort intact. The evaluator alone retains the full run directory. To reuse an already prepared cohort, transfer its untouched pre-freeze directory to the same relative location in the integration checkout. Compare the plan and commitment digests to the original handoff and skip preparation.

```sh
python3 -B App/Scripts/SelectedBlind.py prepare rc4
```

Prepare creates `scratch/SelectedBlind/rc4` exclusively. The script generates fresh near-neighbor lots and independent memo and table orderings. It covers each target row once per calculation and balances signed changes. It saves salted per-field commitments in a private file outside the request tree. These are integrity checks, not encryption. Isolation depends on withholding this directory from generation and tuning. Do not review any answers before all attempts are closed.

The build owner runs this model-free capture once in the designated test window. It uses the real selection and prompt renderer, the SelectedPilot request type and a scripted engine solely to collect the request. The run name is opt-in. Existing pilot fixtures and environments are unnecessary.

```sh
MFERENCE_SELECTED_BLIND=rc4 Scripts/test.sh -j 4 --package-path App --disable-automatic-resolution --filter SelectedBlindTests
```

## First attempts

Give the inference operator only the exact bytes of each `inputs/01/request.json` through `inputs/08/request.json`. Use the separately authorized headless runner and preserve the frozen model, messages, token limits, thinking setting and empty tools. Do not retry, select candidates or change the prompt. Record runner revision, model artifact, environment and any deviations independently. Return one raw SelectedPilot Response JSON per request, with the SHA-256 of the exact request bytes and ordered event times in seconds. Preserve failures and cancellations. No conversion from reasoning or partial text into answers is allowed.

The evaluator immediately records each original response via standard input. The example uses an independently captured file. Repeat for each case with its matching two-digit number. Record even malformed output. Leave a missing attempt absent. The first write reserves that case and the receipt binds its bytes. The workflow relies on the inference operator supplying the true first attempt.

```sh
python3 -B App/Scripts/SelectedBlind.py record rc4 01 < /path/to/original-response.json
```

After every attempt is closed, grade once. The report is exclusive and closes further recording. Compare the report plan and commitment digests to the originals.

```sh
python3 -B App/Scripts/SelectedBlind.py grade rc4
```

## Interpreting report.json

Every metric uses all eight cases. Missing, changed, invalid, failed, cancelled, empty, truncated and tool-bearing streams earn no credit. Only completed stop content is scored. Correctness checks exact field values, ignoring case and surrounding whitespace. Row lookup and calculation are also broken out. Evidence checks one correct ordinal per field independently of the value. Thus a source swap can fail evidence while preserving correctness. Action checks the explicit unsent status and delivery language. Extra lines, duplicated labels and commentary cannot pass. This deliberately narrow format can reject valid paraphrases.

Timing stays in a separate per-case object. Terminal elapsed time includes failures. First content excludes reasoning, preparatory events and whitespace. Missing streamed text has no first-content time. Elapsed time never improves a grade. The report contains neither answers nor expected values. Reserved raw artifacts remain evaluator-only.

The isolated Python contract checks use disposable fixtures and no model. Run with `python3 -B App/Scripts/SelectedBlindTests.py`.
