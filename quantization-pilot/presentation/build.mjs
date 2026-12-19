import fs from "node:fs/promises";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const RUNTIME_NODE_MODULES = process.env.RUNTIME_NODE_MODULES
  ?? "/Users/spencer/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules";
const RUNTIME_PYTHON = process.env.RUNTIME_PYTHON
  ?? "/Users/spencer/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3";
const SKILL_DIR = process.env.SKILL_DIR
  ?? "/Users/spencer/.codex/plugins/cache/openai-primary-runtime/presentations/26.1005.12141/skills/presentations";
process.env.RUNTIME_NODE_MODULES = RUNTIME_NODE_MODULES;

const artifactToolEntry = path.join(
  RUNTIME_NODE_MODULES,
  "@oai/artifact-tool/dist/artifact_tool.mjs",
);
const { FileBlob, Presentation, PresentationFile } = await import(
  pathToFileURL(artifactToolEntry).href
);
const { finalizePresentation } = await import(
  pathToFileURL(path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs")).href
);

const OUTPUT_PPTX = path.join(HERE, "quantization-pilot-meeting-equations.pptx");
const OUTPUT_PDF = path.join(HERE, "quantization-pilot-meeting-equations.pdf");
const OUTPUT_MONTAGE = path.join(HERE, "quantization-pilot-meeting-equations-montage.webp");
const SLIDES_DIR = path.join(HERE, "equation-slides");
const BUILD_DIR = path.join(HERE, ".build-equations");
const STAGING_DIR = path.join(BUILD_DIR, "staging");
const VALIDATED_DIR = path.join(BUILD_DIR, "validated");
const LAYOUT_DIR = path.join(BUILD_DIR, "layouts");
const CANDIDATE_PPTX = path.join(STAGING_DIR, "candidate.pptx");
const VALIDATED_PPTX = path.join(VALIDATED_DIR, "quantization-pilot-meeting-equations.pptx");
const VALIDATED_PDF = path.join(VALIDATED_DIR, "quantization-pilot-meeting-equations.pdf");
const VALIDATED_MONTAGE = path.join(VALIDATED_DIR, "quantization-pilot-meeting-equations-montage.webp");
const VALIDATED_SLIDES_DIR = path.join(VALIDATED_DIR, "equation-slides");
const RECEIPT_PATH = path.join(STAGING_DIR, "quantization-pilot-meeting-equations.validation.json");

const FONT = "Helvetica Neue";
const FONT_POLICY = { basis: "design", families: [FONT] };
const SLIDE_COUNT = 15;
const EXPECTED_SLIDE_SIZE_EMU = "12192000,6858000";
const EXPECTED_CATEGORY_COUNTS = {
  simple_python: 10,
  parallel: 5,
  irrelevance: 5,
};
const VARIANTS = ["fp16", "q4"];
const CATEGORY_LABELS = {
  simple_python: "Simple Python",
  parallel: "Parallel",
  irrelevance: "Irrelevance",
};
const VARIANT_LABELS = { fp16: "FP16", q4: "Q4_K_M" };

const C = {
  navy: "#0B172A",
  ink: "#14213D",
  blue: "#2563EB",
  cyan: "#0891B2",
  orange: "#EA6A21",
  green: "#0F8A6C",
  red: "#B5475C",
  muted: "#52627A",
  line: "#D7DEEA",
  paleBlue: "#EAF1FF",
  paleCyan: "#E7F7FA",
  paleOrange: "#FFF0E7",
  paleGreen: "#E8F5F1",
  paleRed: "#FBECEF",
  bg: "#F6F8FC",
  white: "#FFFFFF",
  black: "#07101E",
};

const METHOD_SOURCES = {
  visualInspiration: "https://www.maartengrootendorst.com/blog/quantization/",
  kQuantPr: "https://github.com/ggerganov/llama.cpp/pull/1684",
  q4Layout: "https://github.com/ggml-org/llama.cpp/blob/d81235049/ggml/src/ggml-common.h#L322-L337",
  q4Implementation: "https://github.com/ggml-org/llama.cpp/blob/d81235049/ggml/src/ggml-quants.c#L1458-L1553",
  q6Layout: "https://github.com/ggml-org/llama.cpp/blob/d81235049/ggml/src/ggml-common.h#L357-L367",
  q6Implementation: "https://github.com/ggml-org/llama.cpp/blob/d81235049/ggml/src/ggml-quants.c#L1870-L1966",
  mixedPreset: "https://github.com/ggml-org/llama.cpp/blob/d81235049/src/llama-quant.cpp#L452-L652",
};

const PRIMARY_SOURCES = [];

function fail(message) {
  throw new Error(`Quantization pilot presentation: ${message}`);
}

function invariant(condition, message) {
  if (!condition) fail(`result integrity check failed: ${message}`);
}

async function exists(filePath) {
  return fs.stat(filePath).then((stat) => stat.isFile()).catch(() => false);
}

async function readRequiredJson(relativePath, absentHint = "") {
  const filePath = path.join(ROOT, relativePath);
  if (!(await exists(filePath))) {
    fail(
      `real benchmark output is required; missing ${relativePath}. ${absentHint || "Run scripts/run_pilot.py successfully before building. No deck was generated."}`,
    );
  }
  try {
    return JSON.parse(await fs.readFile(filePath, "utf8"));
  } catch (error) {
    fail(`${relativePath} is not valid JSON (${error.message})`);
  }
}

async function readRequiredText(relativePath) {
  const filePath = path.join(ROOT, relativePath);
  if (!(await exists(filePath))) fail(`missing required evidence file ${relativePath}`);
  return fs.readFile(filePath, "utf8");
}

async function readJsonLines(relativePath) {
  const textValue = await readRequiredText(relativePath);
  return textValue
    .split(/\r?\n/u)
    .filter((line) => line.trim())
    .map((line, index) => {
      try {
        return JSON.parse(line);
      } catch (error) {
        fail(`${relativePath}:${index + 1} is not valid JSON (${error.message})`);
      }
    });
}

function isFiniteNonnegative(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function equalJson(left, right) {
  return JSON.stringify(left) === JSON.stringify(right);
}

function canonicalServerCommand(command) {
  invariant(Array.isArray(command), "server_command must be an array");
  const copy = [...command];
  for (const flag of ["--model", "--log-file"]) {
    const index = copy.indexOf(flag);
    invariant(index >= 0 && index + 1 < copy.length, `server command is missing ${flag}`);
    copy[index + 1] = `<${flag.slice(2).toUpperCase()}>`;
  }
  return copy;
}

function expectedIds() {
  return Object.fromEntries(
    Object.entries(EXPECTED_CATEGORY_COUNTS).map(([category, count]) => [
      category,
      Array.from({ length: count }, (_, index) => `${category}_${index}`),
    ]),
  );
}

function validateInputs(summary, cases, hardware, modelArtifacts, runtimeMetadata, tokenizerArtifacts, frozenIds, adapterPatch) {
  invariant(summary?.schema_version === 1, "summary.json schema_version must be 1");
  invariant(summary.protocol && typeof summary.protocol === "object", "summary protocol is missing");
  invariant(summary.variants && typeof summary.variants === "object", "summary variants are missing");
  invariant(equalJson(Object.keys(summary.variants).sort(), [...VARIANTS].sort()), "summary must contain exactly fp16 and q4 variants");
  invariant(summary.protocol.model === "Qwen/Qwen3-1.7B", "unexpected model registry base");
  invariant(summary.protocol.registry === "Qwen/Qwen3-1.7B-FC", "unexpected BFCL registry model");
  invariant(summary.protocol.benchmark_commit === "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8", "unexpected BFCL commit");
  invariant(summary.protocol.thinking === false, "thinking must be disabled");
  invariant(summary.protocol.temperature === 0, "temperature must be zero");
  invariant(summary.protocol.context_tokens === 8192, "context must be 8192 tokens");
  invariant(summary.protocol.concurrency === 1, "concurrency must be one");
  invariant(equalJson(summary.protocol.order, ["fp16", "q4"]), "run order must be FP16 then Q4");
  invariant(summary.protocol.timing_repeats === 1, "timing repeat count must be one");
  invariant(summary.protocol.warmup_requests_per_variant === 1, "each variant must have one warmup request");
  invariant(summary.protocol.official_checker_modified === false, "official checker must be unmodified");
  invariant(equalJson(summary.protocol.case_ids, expectedIds()), "summary case IDs differ from the frozen 20-case protocol");
  invariant(equalJson(frozenIds, expectedIds()), "test_case_ids_to_generate.json differs from the frozen protocol");

  for (const key of ["platform", "product_version", "build_version", "architecture", "chip", "physical_cpu_cores", "logical_cpu_cores", "memory_bytes", "memory_gib"]) {
    invariant(summary.hardware?.[key] === hardware?.[key], `summary hardware field ${key} differs from hardware.json`);
  }

  invariant(Array.isArray(cases) && cases.length === 20, "case-comparisons.json must contain exactly 20 cases");
  const allExpectedIds = Object.values(expectedIds()).flat();
  const caseById = new Map(cases.map((entry) => [entry.id, entry]));
  invariant(caseById.size === 20, "case-comparisons.json contains duplicate IDs");
  invariant(allExpectedIds.every((id) => caseById.has(id)), "case-comparisons.json is missing a frozen case ID");

  const paired = {
    both_correct: 0,
    both_incorrect: 0,
    fp16_only_correct: 0,
    q4_only_correct: 0,
  };
  const correctByVariant = { fp16: 0, q4: 0 };
  const categoryCorrect = Object.fromEntries(
    VARIANTS.map((variant) => [variant, Object.fromEntries(Object.keys(EXPECTED_CATEGORY_COUNTS).map((category) => [category, 0]))]),
  );

  for (const entry of cases) {
    invariant(CATEGORY_LABELS[entry.category], `unknown category for ${entry.id}`);
    invariant(expectedIds()[entry.category].includes(entry.id), `case ${entry.id} is not in its declared category`);
    invariant(entry.variants && typeof entry.variants === "object", `case ${entry.id} has no variants`);
    for (const variant of VARIANTS) {
      const result = entry.variants[variant];
      invariant(result && typeof result === "object", `${entry.id}/${variant} is missing`);
      invariant(typeof result.correct === "boolean", `${entry.id}/${variant} correct is not boolean`);
      invariant(typeof result.response === "string", `${entry.id}/${variant} response is not a string`);
      invariant(isFiniteNonnegative(result.latency_seconds), `${entry.id}/${variant} latency is invalid`);
      invariant(isFiniteNonnegative(result.output_tokens), `${entry.id}/${variant} output tokens are invalid`);
      invariant(isFiniteNonnegative(result.input_tokens), `${entry.id}/${variant} input tokens are invalid`);
      if (result.correct) {
        correctByVariant[variant] += 1;
        categoryCorrect[variant][entry.category] += 1;
      }
    }
    invariant(
      entry.variants.fp16.input_tokens === entry.variants.q4.input_tokens,
      `${entry.id} input-token counts differ between variants`,
    );
    invariant(
      entry.variants.fp16.inference_log !== null && entry.variants.fp16.inference_log !== undefined,
      `${entry.id} recorded input prompt is absent`,
    );
    invariant(
      equalJson(entry.variants.fp16.inference_log, entry.variants.q4.inference_log),
      `${entry.id} recorded input prompts differ between variants`,
    );
    const fp16Correct = entry.variants.fp16.correct;
    const q4Correct = entry.variants.q4.correct;
    const transition = fp16Correct && q4Correct
      ? "both_correct"
      : !fp16Correct && !q4Correct
        ? "both_incorrect"
        : fp16Correct
          ? "fp16_only_correct"
          : "q4_only_correct";
    invariant(entry.transition === transition, `${entry.id} transition does not match its verdicts`);
    paired[transition] += 1;
  }

  for (const variant of VARIANTS) {
    const metrics = summary.variants[variant];
    invariant(metrics.total === 20, `${variant} total must be 20`);
    invariant(metrics.correct === correctByVariant[variant], `${variant} correct count disagrees with case-comparisons.json`);
    invariant(Number.isSafeInteger(metrics.model_file_bytes) && metrics.model_file_bytes > 0, `${variant} model file bytes are invalid`);
    invariant(typeof metrics.model_sha256 === "string" && /^[a-f0-9]{64}$/u.test(metrics.model_sha256), `${variant} model SHA-256 is invalid`);
    invariant(isFiniteNonnegative(metrics.median_latency_seconds), `${variant} median latency is invalid`);
    invariant(isFiniteNonnegative(metrics.total_request_latency_seconds), `${variant} total request latency is invalid`);
    invariant(isFiniteNonnegative(metrics.total_output_tokens), `${variant} total output tokens are invalid`);
    invariant(isFiniteNonnegative(metrics.total_input_tokens), `${variant} total input tokens are invalid`);
    invariant(
      isFiniteNonnegative(metrics.memory_measurement?.max_sampled_rss_bytes),
      `${variant} sampled RSS is absent; the requested memory comparison cannot be shown honestly`,
    );
    invariant(metrics.memory_measurement?.not_gpu_vram === true, `${variant} memory metadata must identify RSS as not GPU VRAM`);
    invariant(Array.isArray(metrics.server_command), `${variant} server command is missing`);
    for (const [category, total] of Object.entries(EXPECTED_CATEGORY_COUNTS)) {
      const score = metrics.categories?.[category];
      invariant(score?.total_count === total, `${variant}/${category} total is invalid`);
      invariant(score?.correct_count === categoryCorrect[variant][category], `${variant}/${category} correct count disagrees with cases`);
    }
  }

  invariant(equalJson(summary.paired_outcomes, paired), "summary paired outcomes disagree with case transitions");
  invariant(
    equalJson(canonicalServerCommand(summary.variants.fp16.server_command), canonicalServerCommand(summary.variants.q4.server_command)),
    "server commands differ by more than model and log-file paths",
  );

  invariant(summary.variants.fp16.model_file_bytes === modelArtifacts.fp16?.size_bytes, "FP16 bytes disagree with model-artifacts.json");
  invariant(summary.variants.fp16.model_sha256 === modelArtifacts.fp16?.sha256, "FP16 SHA-256 disagrees with model-artifacts.json");
  invariant(summary.variants.q4.model_file_bytes === modelArtifacts.q4_k_m?.size_bytes, "Q4 bytes disagree with model-artifacts.json");
  invariant(summary.variants.q4.model_sha256 === modelArtifacts.q4_k_m?.sha256, "Q4 SHA-256 disagrees with model-artifacts.json");
  invariant(modelArtifacts.fp16?.verification === "PASS", "FP16 checksum verification did not pass");
  invariant(modelArtifacts.q4_k_m?.quantization === "Q4_K_M", "Q4 quantization type is not Q4_K_M");
  invariant(modelArtifacts.q4_k_m?.parent_sha256 === modelArtifacts.fp16?.sha256, "Q4 ancestry does not point to the verified FP16 artifact");
  invariant(modelArtifacts.q4_k_m?.quantization_exit_status === 0, "local quantization did not complete successfully");
  invariant(runtimeMetadata?.upstream_version === "0.6.0" && runtimeMetadata?.build === 11429, "unexpected llama.cpp runtime metadata");
  invariant(tokenizerArtifacts?.repository === "Qwen/Qwen3-1.7B", "unexpected tokenizer repository");
  invariant(typeof tokenizerArtifacts?.revision === "string" && tokenizerArtifacts.revision.length >= 12, "tokenizer revision is missing");
  invariant(adapterPatch.includes("<think>\\n\\n</think>\\n\\n"), "recorded non-thinking prefix patch is missing");
  invariant(Array.isArray(summary.limitations) && summary.limitations.length === 6, "summary must contain the six recorded limitations");

  return { paired, caseById };
}

function parseEnvironmentRecord(textValue) {
  const get = (key) => {
    const match = textValue.match(new RegExp(`^${key}=([^\\n]+)$`, "mu"));
    invariant(match, `environment.txt is missing ${key}`);
    return match[1].trim();
  };
  invariant(textValue.includes("qwen-agent 0.0.34"), "environment.txt is missing the qwen-agent version");
  invariant(textValue.includes("soundfile 0.14.0"), "environment.txt is missing the soundfile runtime fix");
  invariant(textValue.includes("bfcl_eval_editable.pth"), "environment.txt is missing the editable-checkout .pth wiring");
  return {
    python: get("python"),
    transformers: get("transformers"),
    bfclDistribution: get("bfcl_distribution"),
  };
}

function formatInteger(value) {
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(value);
}

function formatGiB(bytes) {
  return `${(bytes / (1024 ** 3)).toFixed(2)} GiB`;
}

function formatSeconds(value) {
  if (value < 1) return `${value.toFixed(3)} s`;
  if (value < 10) return `${value.toFixed(2)} s`;
  return `${value.toFixed(1)} s`;
}

function signedInteger(value) {
  if (value === 0) return "0";
  return `${value > 0 ? "+" : "−"}${formatInteger(Math.abs(value))}`;
}

function signedPercent(current, baseline) {
  if (baseline === 0) return current === 0 ? "0%" : "n/a";
  const value = ((current / baseline) - 1) * 100;
  if (Math.abs(value) < 0.05) return "0.0%";
  return `${value > 0 ? "+" : "−"}${Math.abs(value).toFixed(1)}%`;
}

function shortHash(value) {
  return `${value.slice(0, 8)}…${value.slice(-6)}`;
}

function compactWhitespace(value) {
  return String(value).replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/gu, " ").replace(/\s+/gu, " ").trim();
}

function excerpt(value, maxLength = 340) {
  const compact = compactWhitespace(value);
  if (!compact) return "[empty completion]";
  if (compact.length <= maxLength) return compact;
  return `${compact.slice(0, maxLength - 1).trimEnd()}…`;
}

function chooseAcceptedValue(value) {
  if (!Array.isArray(value)) return value;
  if (value.length === 0) return value;
  const nonempty = value.find((entry) => entry !== "" && entry !== null && entry !== undefined);
  return nonempty === undefined ? value[0] : nonempty;
}

function formatCallValue(value) {
  const selected = chooseAcceptedValue(value);
  return JSON.stringify(selected);
}

function formatGroundTruth(groundTruth) {
  invariant(Array.isArray(groundTruth) && groundTruth.length > 0, "selected relevant example has no ground truth");
  const calls = groundTruth.map((call) => {
    const entries = Object.entries(call);
    invariant(entries.length === 1, "ground-truth call must contain one function");
    const [name, args] = entries[0];
    return `${name}(${Object.entries(args).map(([key, value]) => `${key}=${formatCallValue(value)}`).join(", ")})`;
  });
  return calls.join("; ");
}

function failureSummary(payload) {
  if (!payload) return "none";
  const errorType = payload.error_type ?? payload.error?.error_type ?? "checker_failure";
  const rawMessage = payload.error_message ?? payload.error?.error_message ?? payload.error;
  const message = Array.isArray(rawMessage)
    ? rawMessage.map((entry) => compactWhitespace(entry)).join(" ")
    : typeof rawMessage === "string"
      ? compactWhitespace(rawMessage)
      : rawMessage
        ? compactWhitespace(JSON.stringify(rawMessage))
        : "";
  return message ? `${errorType}: ${message}` : errorType;
}

function outcomeNarrative(summary) {
  const fp16 = summary.variants.fp16.correct;
  const q4 = summary.variants.q4.correct;
  const delta = q4 - fp16;
  const changed = summary.paired_outcomes.fp16_only_correct + summary.paired_outcomes.q4_only_correct;
  if (delta === 0 && changed === 0) return `Same overall score (${fp16}/20); no case changed checker verdict.`;
  if (delta === 0) return `Same overall score (${fp16}/20), but ${changed} paired verdict${changed === 1 ? "" : "s"} changed.`;
  return `Q4 finished ${delta > 0 ? "+" : "−"}${Math.abs(delta)} correct vs FP16; ${changed} paired verdict${changed === 1 ? "" : "s"} changed.`;
}

function transitionLabel(transition) {
  return {
    both_correct: "both correct",
    both_incorrect: "both incorrect",
    fp16_only_correct: "FP16 only correct",
    q4_only_correct: "Q4 only correct",
  }[transition];
}

function selectExample(cases) {
  const transitionGroups = [
    new Set(["fp16_only_correct", "q4_only_correct"]),
    new Set(["both_incorrect"]),
    new Set(["both_correct"]),
  ];
  const categoryPriority = { simple_python: 0, parallel: 1, irrelevance: 2 };
  for (const transitions of transitionGroups) {
    const candidates = cases
      .filter((entry) => transitions.has(entry.transition))
      .sort((left, right) => {
        const categoryDelta = categoryPriority[left.category] - categoryPriority[right.category];
        if (categoryDelta !== 0) return categoryDelta;
        const leftLength = left.variants.fp16.response.length + left.variants.q4.response.length;
        const rightLength = right.variants.fp16.response.length + right.variants.q4.response.length;
        return leftLength - rightLength || left.id.localeCompare(right.id);
      });
    if (candidates.length) return candidates[0];
  }
  fail("no case is available for the paired example slide");
}

async function loadCaseEvidence(selectedCase) {
  const dataPath = `gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_${selectedCase.category}.json`;
  const records = await readJsonLines(dataPath);
  const record = records.find((entry) => entry.id === selectedCase.id);
  invariant(record, `selected case ${selectedCase.id} is absent from ${dataPath}`);
  const userMessage = record.question?.flat?.(3)?.find?.((entry) => entry?.role === "user")?.content;
  invariant(typeof userMessage === "string" && userMessage.trim(), `selected case ${selectedCase.id} has no user question`);
  if (selectedCase.category === "irrelevance") {
    return {
      dataPath,
      answerPath: null,
      question: userMessage,
      expected: "No tool call — the offered function is irrelevant to the request.",
      expectedFull: "No decoded tool call.",
    };
  }
  const answerPath = `gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_${selectedCase.category}.json`;
  const answers = await readJsonLines(answerPath);
  const answer = answers.find((entry) => entry.id === selectedCase.id);
  invariant(answer, `selected case ${selectedCase.id} has no possible-answer record`);
  const formatted = formatGroundTruth(answer.ground_truth);
  return {
    dataPath,
    answerPath,
    question: userMessage,
    expected: excerpt(formatted, 350),
    expectedFull: formatted,
  };
}

function textBox(slide, value, x, y, width, height, size = 22, options = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    name: options.name ?? `text-${compactWhitespace(value).slice(0, 42)}`,
    position: { left: x, top: y, width, height },
    fill: options.fill ?? "none",
    line: options.line ?? { style: "solid", fill: "none", width: 0 },
    borderRadius: options.borderRadius,
  });
  shape.text = String(value);
  shape.text.style = {
    typeface: FONT,
    fontSize: size,
    color: options.color ?? C.ink,
    bold: options.bold ?? false,
    italic: options.italic ?? false,
    alignment: options.alignment ?? "left",
    verticalAlignment: options.verticalAlignment ?? "top",
    insets: options.insets ?? 0,
    autoFit: "shrinkText",
    wrap: "square",
  };
  return shape;
}

function rect(slide, x, y, width, height, options = {}) {
  const geometry = options.geometry ?? "roundRect";
  const shape = {
    geometry,
    name: options.name ?? "surface",
    position: { left: x, top: y, width, height },
    fill: options.fill ?? C.white,
    line: options.line ?? { style: "solid", fill: C.line, width: 1 },
    shadow: options.shadow,
  };
  if (["rect", "textbox", "roundRect"].includes(geometry)) {
    shape.borderRadius = options.borderRadius ?? "rounded-xl";
  }
  return slide.shapes.add(shape);
}

function pill(slide, value, x, y, width, fill, color = C.ink) {
  rect(slide, x, y, width, 30, {
    fill,
    line: { style: "solid", fill, width: 0 },
    borderRadius: "rounded-full",
    name: `pill-${compactWhitespace(value).slice(0, 28)}`,
  });
  return textBox(slide, value.toUpperCase(), x + 12, y + 5, width - 24, 20, 12, {
    color,
    bold: true,
    verticalAlignment: "middle",
    name: `pill-label-${compactWhitespace(value).slice(0, 24)}`,
  });
}

let slideNumber = 0;
const tableOwners = new Set();

function addFooter(slide, sourceLabel = "Actual pilot data") {
  textBox(slide, sourceLabel, 48, 680, 1030, 18, 12, { color: C.muted, name: `footer-source-${slideNumber}` });
  textBox(slide, String(slideNumber), 1180, 677, 52, 22, 13, {
    color: C.muted,
    bold: true,
    alignment: "right",
    name: `footer-number-${slideNumber}`,
  });
}

function contentSlide(title, section, sourceLabel = "Actual pilot data") {
  slideNumber += 1;
  const slide = presentation.slides.add();
  slide.background.fill = C.bg;
  rect(slide, 0, 0, 1280, 8, {
    geometry: "rect",
    fill: C.blue,
    line: { style: "solid", fill: C.blue, width: 0 },
    borderRadius: 0,
    name: `accent-rule-${slideNumber}`,
  });
  textBox(slide, section.toUpperCase(), 48, 31, 620, 24, 13, {
    color: C.blue,
    bold: true,
    name: `section-${slideNumber}`,
  });
  textBox(slide, title, 48, 62, 1150, 60, 36, {
    color: C.navy,
    bold: true,
    name: `heading-slide-${slideNumber}`,
  });
  addFooter(slide, sourceLabel);
  return slide;
}

function setNotes(slide, value) {
  slide.speakerNotes.text = String(value).replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/gu, " ");
  slide.speakerNotes.setVisible(true);
}

function nativeTable(slide, rows, options = {}) {
  const table = slide.tables.add({
    rows: rows.length,
    columns: rows[0].length,
    left: options.x ?? 48,
    top: options.y ?? 170,
    width: options.width ?? 1184,
    height: options.height ?? 400,
    columnWidths: options.columnWidths,
    values: rows,
  });
  table.styleOptions = { headerRow: false, bandedRows: false };
  table.borders.assign({ style: "solid", fill: C.line, width: 0.8 });
  const rowHeight = (options.height ?? 400) / rows.length;
  for (let row = 0; row < rows.length; row += 1) {
    table.rows[row].height = rowHeight;
    for (let column = 0; column < rows[0].length; column += 1) {
      const cell = table.getCell(row, column);
      cell.fill = row === 0 ? C.navy : row % 2 === 0 ? C.paleBlue : C.white;
      cell.text.style = {
        typeface: FONT,
        fontSize: row === 0 ? (options.headerSize ?? 17) : (options.fontSize ?? 17),
        color: row === 0 ? C.white : C.ink,
        bold: row === 0 || (options.boldFirstColumn && column === 0),
        verticalAlignment: "middle",
        alignment: column === 0 ? "left" : (options.numericColumns?.includes(column) ? "right" : "left"),
        insets: { left: 12, right: 10, top: 7, bottom: 7 },
        autoFit: "shrinkText",
        wrap: "square",
      };
    }
  }
  tableOwners.add(slideNumber);
  return table;
}

function arrow(slide, x, y, width = 26, height = 24, color = C.blue) {
  return rect(slide, x, y, width, height, {
    geometry: "rightArrow",
    fill: color,
    line: { style: "solid", fill: color, width: 0 },
    borderRadius: 0,
    name: "flow-arrow",
  });
}

function stepCard(slide, number, title, detail, x, y, color) {
  rect(slide, x, y, 572, 98, { fill: C.white, name: `step-${number}` });
  rect(slide, x + 16, y + 17, 54, 54, {
    geometry: "ellipse",
    fill: color,
    line: { style: "solid", fill: color, width: 0 },
    borderRadius: 0,
    name: `step-number-${number}`,
  });
  textBox(slide, number, x + 16, y + 28, 54, 30, 21, {
    color: C.white,
    bold: true,
    alignment: "center",
    verticalAlignment: "middle",
    name: `step-number-label-${number}`,
  });
  textBox(slide, title, x + 88, y + 15, 462, 28, 19, { bold: true, color: C.navy });
  textBox(slide, detail, x + 88, y + 48, 462, 36, 14, { color: C.muted });
}

function sourceLink(slide, label, url, x, y, width) {
  const labelShape = textBox(slide, label, x, y, width, 28, 18, { color: C.blue, bold: true });
  labelShape.text.get(label).link = { uri: url, isExternal: true };
  textBox(slide, url, x, y + 31, width, 32, 11, { color: C.muted });
}

const summary = await readRequiredJson(
  "summary.json",
  "The benchmark has not produced summary.json yet. Run scripts/run_pilot.py successfully; this generator refuses to invent results.",
);
const cases = await readRequiredJson(
  "case-comparisons.json",
  "The benchmark has not produced case-comparisons.json yet. Run scripts/run_pilot.py successfully; this generator refuses to invent examples.",
);
if (!(await exists(path.join(ROOT, "results.csv")))) {
  fail("real benchmark output is incomplete; results.csv is missing. No deck was generated.");
}
const [hardware, modelArtifacts, runtimeMetadata, tokenizerArtifacts, frozenIds, adapterPatch, environmentText] = await Promise.all([
  readRequiredJson("hardware.json"),
  readRequiredJson("setup-logs/model-artifacts.json"),
  readRequiredJson("setup-logs/runtime-metadata.json"),
  readRequiredJson("setup-logs/tokenizer-artifacts.json"),
  readRequiredJson("test_case_ids_to_generate.json"),
  readRequiredText("generation-adapter.patch"),
  readRequiredText("environment.txt"),
]);
const verification = await readRequiredJson("verification.json");
invariant(equalJson(verification.complete_real_runs, VARIANTS), "verification.json does not record both completed real runs");
invariant(verification.cases_per_variant === 20, "verification.json case count is not 20 per variant");
invariant(verification.identical_input_prompts === true, "verification.json does not confirm identical prompts");
invariant(verification.official_scorer_accounting_validated === true, "verification.json does not confirm scorer accounting");
invariant(
  typeof verification.irrelevance_outputs_manual_review === "string"
    && verification.irrelevance_outputs_manual_review.includes("without malformed tool-call blocks"),
  "verification.json does not record the required irrelevance-output inspection",
);
const environment = parseEnvironmentRecord(environmentText);
validateInputs(summary, cases, hardware, modelArtifacts, runtimeMetadata, tokenizerArtifacts, frozenIds, adapterPatch);
const selectedCase = selectExample(cases);
const selectedEvidence = await loadCaseEvidence(selectedCase);

PRIMARY_SOURCES.push(
  {
    label: "BFCL source and official checker",
    url: `https://github.com/ShishirPatil/gorilla/tree/${summary.protocol.benchmark_commit}/berkeley-function-call-leaderboard`,
  },
  {
    label: "Pinned FP16 GGUF artifact",
    url: `https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/tree/${modelArtifacts.fp16.download_revision}`,
  },
  { label: "Qwen3-1.7B model card", url: "https://huggingface.co/Qwen/Qwen3-1.7B" },
  {
    label: `llama.cpp quantize @ ${runtimeMetadata.commit}`,
    url: `https://github.com/ggml-org/llama.cpp/tree/${runtimeMetadata.commit}/tools/quantize`,
  },
  {
    label: `llama.cpp server @ ${runtimeMetadata.commit}`,
    url: `https://github.com/ggml-org/llama.cpp/tree/${runtimeMetadata.commit}/tools/server`,
  },
);

await fs.rm(BUILD_DIR, { recursive: true, force: true });
await Promise.all([
  fs.mkdir(STAGING_DIR, { recursive: true }),
  fs.mkdir(VALIDATED_DIR, { recursive: true }),
  fs.mkdir(LAYOUT_DIR, { recursive: true }),
  fs.mkdir(VALIDATED_SLIDES_DIR, { recursive: true }),
]);

const mark = spawnSync(
  process.execPath,
  [
    path.join(SKILL_DIR, "container_tools/mark_artifact_operation_started.mjs"),
    "--operation-kind", "create",
    "--expected-output-count", "1",
    "--output-format", "pptx",
  ],
  { cwd: SKILL_DIR, env: process.env, stdio: "inherit" },
);
if (mark.status !== 0) fail("presentation authoring marker failed; authoring did not start");

const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });

// 1 — Cover
{
  slideNumber += 1;
  const slide = presentation.slides.add();
  slide.background.fill = C.navy;
  rect(slide, 0, 0, 14, 720, {
    geometry: "rect",
    fill: C.cyan,
    line: { style: "solid", fill: C.cyan, width: 0 },
    borderRadius: 0,
    name: "cover-accent",
  });
  pill(slide, "Executed local pilot • actual results", 64, 56, 298, C.paleCyan, C.cyan);
  textBox(slide, "What changed when we compressed the same small model?", 64, 132, 930, 150, 52, {
    color: C.white,
    bold: true,
    name: "heading-slide-1",
  });
  textBox(
    slide,
    "Qwen3-1.7B • verified FP16 GGUF vs locally derived Q4_K_M • 20 frozen BFCL cases",
    68,
    306,
    1040,
    78,
    23,
    { color: "#C7D4E8", name: "cover-subtitle" },
  );
  rect(slide, 64, 436, 1152, 112, {
    fill: "#12243F",
    line: { style: "solid", fill: "#29405F", width: 1 },
    name: "hardware-band",
  });
  const hardwareItems = [
    [hardware.chip, "CHIP"],
    [`${hardware.physical_cpu_cores} cores`, "CPU"],
    [`${hardware.memory_gib} GiB`, "MEMORY"],
    [`${hardware.platform} ${hardware.product_version}`, "OS"],
  ];
  hardwareItems.forEach(([value, label], index) => {
    const x = 90 + index * 280;
    textBox(slide, label, x, 459, 240, 20, 12, { color: C.cyan, bold: true });
    textBox(slide, value, x, 488, 240, 36, 23, { color: C.white, bold: true });
  });
  textBox(slide, "Research question", 68, 596, 210, 26, 14, { color: C.cyan, bold: true });
  textBox(
    slide,
    "How did a controlled local Q4_K_M conversion affect BFCL checker outcomes and measured serving efficiency?",
    68,
    626,
    1120,
    48,
    21,
    { color: C.white, bold: true },
  );
  setNotes(slide, [
    "Open with the research question, not an assumed conclusion. Every result later in this deck is read from summary.json or case-comparisons.json after the completed pilot.",
    `Measured host: ${hardware.chip}, ${hardware.physical_cpu_cores} physical / ${hardware.logical_cpu_cores} logical CPU cores, ${hardware.memory_gib} GiB memory, ${hardware.platform} ${hardware.product_version} (${hardware.build_version}), ${hardware.architecture}. Source: hardware.json.`,
    "Q4_K_M is a mixed-precision llama.cpp quantization format; it must not be described as exactly four bits for every weight.",
    `Model artifact evidence: setup-logs/model-artifacts.json. BFCL source: ${PRIMARY_SOURCES[0].url}`,
  ].join("\n\n"));
}

// 2 — Math bridge
{
  const slide = contentSlide("A numerical perturbation can become a discrete decision", "Motivation / math bridge", "Mechanism, not an observed causal claim");
  rect(slide, 48, 150, 555, 432, { fill: C.white, name: "math-surface" });
  pill(slide, "Weight change", 72, 174, 145, C.paleBlue, C.blue);
  textBox(slide, "Ŵ = W + ΔW", 78, 226, 470, 64, 42, { color: C.blue, bold: true });
  textBox(slide, "ẑ = Ŵx = z + ΔWx", 78, 309, 470, 64, 36, { color: C.cyan, bold: true });
  textBox(
    slide,
    "Quantization changes stored weight values. The resulting logit shift may be small, but decoding and parsing are discrete boundaries.",
    78,
    406,
    470,
    112,
    20,
    { color: C.ink },
  );
  textBox(slide, "This is the bridge from arithmetic to behavior — not proof that any pilot case flipped.", 78, 532, 470, 40, 15, {
    color: C.muted,
    italic: true,
  });

  const chainX = 670;
  const chainWidth = 510;
  const chain = [
    ["Quantized weights", "Q4_K_M mixed-precision representation", C.paleBlue, C.blue],
    ["Shifted logits / tokens", "Different values can alter greedy token choices", C.paleCyan, C.cyan],
    ["Parsed tool call", "Name, arguments, count, or no decoded call", C.paleOrange, C.orange],
    ["Checker verdict", "Official BFCL AST / irrelevance decision", C.paleGreen, C.green],
  ];
  chain.forEach(([title, detail, fill, accent], index) => {
    const y = 148 + index * 112;
    rect(slide, chainX, y, chainWidth, 84, { fill, line: { style: "solid", fill: accent, width: 1 }, name: `bridge-${index + 1}` });
    textBox(slide, title, chainX + 22, y + 14, 200, 25, 19, { color: accent, bold: true });
    textBox(slide, detail, chainX + 230, y + 14, 250, 48, 16, { color: C.ink });
    if (index < chain.length - 1) {
      rect(slide, chainX + 238, y + 88, 34, 17, {
        geometry: "downArrow",
        fill: C.line,
        line: { style: "solid", fill: C.line, width: 0 },
        borderRadius: 0,
        name: "bridge-down-arrow",
      });
    }
  });
  setNotes(slide, [
    "Connect the prior neural-network arithmetic work to this experiment. Quantization can be represented abstractly as W-hat = W + delta W. For a fixed activation vector x, the pre-activation or logit change includes delta W times x.",
    "Greedy decoding and the BFCL parser/checker create discrete boundaries. A small numeric shift can matter near a boundary, but this slide deliberately does not claim that the pilot observed a causal flip. The paired results and real example later show what actually happened.",
    `The Q4 artifact is locally derived from the exact verified FP16 GGUF. Source path: setup-logs/model-artifacts.json. llama.cpp quantization source: ${PRIMARY_SOURCES[3].url}`,
  ].join("\n\n"));
}

// 3 — Four-bit teaching example
{
  const slide = contentSlide("A weight becomes a small integer", "Quantization method", "Teaching example; chosen scale and offset");
  pill(slide, "Teaching map • not measured", 48, 129, 220, C.paleOrange, C.orange);
  textBox(
    slide,
    "Qwen3-1.7B • FP16 → Q4_K_M • illustrated 4-bit codes: 0…15",
    286,
    135,
    946,
    18,
    16,
    { color: C.muted, bold: true, alignment: "right" },
  );

  rect(slide, 48, 168, 622, 320, {
    fill: C.white,
    line: { style: "solid", fill: C.line, width: 1 },
    name: "affine-q4-number-line-panel",
  });
  textBox(slide, "AFFINE Q4-STYLE RECONSTRUCTION", 72, 181, 330, 18, 12, {
    color: C.blue,
    bold: true,
  });
  textBox(slide, "Illustrative range [−2, 5.5] • 16 codes, 15 gaps", 72, 204, 430, 18, 13, {
    color: C.muted,
    bold: true,
  });

  textBox(slide, "FP16 w", 72, 247, 62, 18, 12, {
    color: C.navy,
    bold: true,
    alignment: "right",
  });
  rect(slide, 146, 259, 492, 3, {
    geometry: "rect",
    fill: C.navy,
    line: { style: "solid", fill: C.navy, width: 0 },
    borderRadius: 0,
    name: "floating-weight-number-line",
  });
  textBox(slide, "4-bit q", 72, 326, 62, 18, 12, {
    color: C.red,
    bold: true,
    alignment: "right",
  });
  rect(slide, 146, 336, 492, 3, {
    geometry: "rect",
    fill: C.red,
    line: { style: "solid", fill: C.red, width: 0 },
    borderRadius: 0,
    name: "unsigned-code-number-line",
  });

  const teachingMarkers = [
    { x: 146, weight: "−2", code: "0", width: 40, color: C.green, fill: C.paleGreen },
    { x: 277.2, weight: "0", code: "4", width: 34, color: C.orange, fill: C.paleOrange },
    { x: 474, weightX: 479.248, weight: "3.08", code: "10", width: 54, color: C.blue, fill: C.paleBlue },
    { x: 638, weight: "5.5", code: "15", width: 46, color: C.cyan, fill: C.paleCyan },
  ];
  for (const marker of teachingMarkers) {
    const weightX = marker.weightX ?? marker.x;
    rect(slide, weightX - 1, 266, 2, 34, {
      geometry: "rect",
      fill: marker.color,
      line: { style: "solid", fill: marker.color, width: 0 },
      borderRadius: 0,
      name: `mapping-connector-upper-${marker.code}`,
    });
    rect(slide, Math.min(weightX, marker.x) - 1, 298, Math.abs(weightX - marker.x) + 2, 2, {
      geometry: "rect",
      fill: marker.color,
      line: { style: "solid", fill: marker.color, width: 0 },
      borderRadius: 0,
      name: `mapping-rounding-shift-${marker.code}`,
    });
    rect(slide, marker.x - 1, 298, 2, 33, {
      geometry: "rect",
      fill: marker.color,
      line: { style: "solid", fill: marker.color, width: 0 },
      borderRadius: 0,
      name: `mapping-connector-lower-${marker.code}`,
    });
    rect(slide, weightX - marker.width / 2, 225, marker.width, 26, {
      fill: marker.fill,
      line: { style: "solid", fill: marker.color, width: 1 },
      borderRadius: "rounded-full",
      name: `weight-chip-${marker.code}`,
    });
    textBox(slide, marker.weight, weightX - marker.width / 2, 225, marker.width, 26, 13, {
      color: marker.color,
      bold: true,
      alignment: "center",
      verticalAlignment: "middle",
      name: `weight-chip-label-${marker.code}`,
    });
    rect(slide, weightX - 6, 254, 12, 12, {
      geometry: "ellipse",
      fill: marker.color,
      line: { style: "solid", fill: C.white, width: 1 },
      borderRadius: 0,
      name: `weight-marker-${marker.code}`,
    });
    rect(slide, marker.x - 6, 331, 12, 12, {
      geometry: "ellipse",
      fill: marker.color,
      line: { style: "solid", fill: C.white, width: 1 },
      borderRadius: 0,
      name: `code-marker-${marker.code}`,
    });
    rect(slide, marker.x - marker.width / 2, 348, marker.width, 24, {
      fill: marker.fill,
      line: { style: "solid", fill: marker.color, width: 1 },
      borderRadius: "rounded-full",
      name: `code-chip-${marker.code}`,
    });
    textBox(slide, marker.code, marker.x - marker.width / 2, 348, marker.width, 24, 13, {
      color: marker.color,
      bold: true,
      alignment: "center",
      verticalAlignment: "middle",
      name: `code-chip-label-${marker.code}`,
    });
  }

  rect(slide, 72, 385, 574, 84, {
    fill: C.paleBlue,
    line: { style: "solid", fill: C.blue, width: 1 },
    name: "worked-affine-q4-path",
  });
  textBox(slide, "WORKED PATH   3.08 → 10 → 3.00", 90, 396, 530, 18, 12, {
    color: C.blue,
    bold: true,
  });
  textBox(slide, "(3.08 − (−2)) / 0.5 = 10.16 → round + clip → q = 10", 90, 418, 532, 22, 15, {
    color: C.ink,
    bold: true,
  });
  textBox(slide, "ŵ = −2 + 0.5 × 10 = 3.00", 90, 444, 532, 22, 18, {
    color: C.green,
    bold: true,
  });

  rect(slide, 686, 168, 546, 96, {
    fill: C.white,
    line: { style: "solid", fill: C.line, width: 1 },
    name: "step-size-derivation-panel",
  });
  rect(slide, 686, 168, 6, 96, {
    geometry: "rect",
    fill: C.orange,
    line: { style: "solid", fill: C.orange, width: 0 },
    borderRadius: 0,
    name: "step-size-accent",
  });
  textBox(slide, "1 • STEP SIZE", 708, 178, 492, 17, 12, { color: C.orange, bold: true });
  textBox(slide, "s = (5.5 − (−2)) / 15 = 0.5", 708, 199, 492, 27, 20, {
    color: C.navy,
    bold: true,
  });
  textBox(slide, "4 bits → 2⁴ = 16 codes → 15 equal gaps.", 708, 230, 492, 22, 14, {
    color: C.muted,
    bold: true,
  });

  rect(slide, 686, 273, 546, 101, {
    fill: C.white,
    line: { style: "solid", fill: C.line, width: 1 },
    name: "encode-derivation-panel",
  });
  rect(slide, 686, 273, 6, 101, {
    geometry: "rect",
    fill: C.blue,
    line: { style: "solid", fill: C.blue, width: 0 },
    borderRadius: 0,
    name: "encode-accent",
  });
  textBox(slide, "2 • ENCODE", 708, 283, 492, 17, 12, { color: C.blue, bold: true });
  textBox(slide, "q = clip(round((w − m) / s), 0, 15)", 708, 304, 492, 25, 18, {
    color: C.blue,
    bold: true,
  });
  textBox(slide, "subtract m → start at zero; divide by s → count steps\nround nearest; clip to a valid code from 0…15", 708, 332, 492, 34, 13, {
    color: C.muted,
    bold: true,
  });

  rect(slide, 686, 383, 546, 105, {
    fill: C.white,
    line: { style: "solid", fill: C.line, width: 1 },
    name: "reconstruct-derivation-panel",
  });
  rect(slide, 686, 383, 6, 105, {
    geometry: "rect",
    fill: C.green,
    line: { style: "solid", fill: C.green, width: 0 },
    borderRadius: 0,
    name: "reconstruct-accent",
  });
  textBox(slide, "3 • RECONSTRUCT", 708, 393, 492, 17, 12, { color: C.green, bold: true });
  textBox(slide, "ŵ = m + s × q", 708, 414, 492, 25, 20, {
    color: C.green,
    bold: true,
  });
  textBox(slide, "multiply by s → restore weight units\nadd m → restore the offset", 708, 442, 492, 31, 13, {
    color: C.muted,
    bold: true,
  });

  rect(slide, 48, 505, 1184, 100, {
    fill: C.white,
    line: { style: "solid", fill: C.line, width: 1 },
    name: "affine-symbol-legend",
  });
  textBox(slide, "WHAT EACH SYMBOL MEANS", 70, 516, 260, 15, 11, { color: C.muted, bold: true });
  const legendItems = [
    { symbol: "w", x: 70, y: 538, chipWidth: 28, textX: 106, textWidth: 180, definition: "original FP16 weight", fill: C.paleBlue, color: C.blue },
    { symbol: "q", x: 290, y: 538, chipWidth: 28, textX: 326, textWidth: 220, definition: "stored 4-bit integer code", fill: C.paleRed, color: C.red },
    { symbol: "s", x: 550, y: 538, chipWidth: 28, textX: 586, textWidth: 280, definition: "step size (weight units per code)", fill: C.paleOrange, color: C.orange },
    { symbol: "m", x: 870, y: 538, chipWidth: 28, textX: 906, textWidth: 294, definition: "offset: −2 (weight at q = 0)", fill: C.paleGreen, color: C.green },
    { symbol: "ŵ", x: 70, y: 570, chipWidth: 34, textX: 112, textWidth: 258, definition: "reconstructed / approximate weight", fill: C.paleCyan, color: C.cyan },
    { symbol: "round", x: 396, y: 570, chipWidth: 62, textX: 466, textWidth: 178, definition: "nearest integer", fill: C.paleOrange, color: C.orange },
    { symbol: "clip", x: 680, y: 570, chipWidth: 44, textX: 732, textWidth: 185, definition: "limit to 0…15", fill: C.paleRed, color: C.red },
  ];
  for (const item of legendItems) {
    rect(slide, item.x, item.y, item.chipWidth, 22, {
      fill: item.fill,
      line: { style: "solid", fill: item.color, width: 0 },
      borderRadius: "rounded-full",
      name: `legend-chip-${compactWhitespace(item.symbol)}`,
    });
    textBox(slide, item.symbol, item.x, item.y, item.chipWidth, 22, 11, {
      color: item.color,
      bold: true,
      alignment: "center",
      verticalAlignment: "middle",
      name: `legend-symbol-${compactWhitespace(item.symbol)}`,
    });
    textBox(slide, item.definition, item.textX, item.y + 2, item.textWidth, 18, 13, {
      color: C.ink,
      bold: true,
      name: `legend-definition-${compactWhitespace(item.symbol)}`,
    });
  }

  rect(slide, 48, 617, 1184, 35, {
    fill: C.paleOrange,
    line: { style: "solid", fill: C.orange, width: 1 },
    name: "q4-teaching-caveat",
  });
  textBox(
    slide,
    "Illustrative weights and range—not measured Qwen data. Actual Q4_K fits and packs scales/offsets per block.",
    64,
    625,
    1152,
    18,
    14,
    { color: C.ink, bold: true, alignment: "center" },
  );

  setNotes(slide, [
    "Teaching status: this is an illustration of affine Q4_K-style reconstruction for the Qwen3-1.7B FP16 → Q4_K_M experiment. The range and weights are illustrative, not extracted model weights, and the slide is not the exact Q4_K fitting or calibration algorithm.",
    "Derivation: unsigned four-bit storage has codes 0 through 15—16 codes separated by 15 gaps. For the illustrative range [−2, 5.5], s = (5.5 − (−2)) / 15 = 0.5 weight units per code and m = −2 is the value represented by q = 0. Encoding subtracts m to start at zero, divides by s to count steps, rounds to the nearest integer, and clips to 0 through 15. Reconstruction reverses those operations: multiply q by s to restore weight units, then add m to restore the offset.",
    "Worked checks: 3.08 gives 10.16 steps, so q = 10 and w-hat = 3.00. Also, 3.02 → q 10 → 3.00; −1.74 → q 1 → −1.50; and the aligned anchors are −2 → 0, 0 → 4, and 5.5 → 15.",
    "Actual llama.cpp Q4_K packs four-bit values with block and sub-block scale/min metadata, including quantized scale and offset information. This teaching range is not a claim that the implementation simply takes the measured minimum and maximum.",
    "The visual-reference article demonstrates FP32 → signed INT8 with codes −128 through 127. It uses the reciprocal scale convention (codes per weight); this slide defines s as weight units per code, matching w-hat = m + s × q.",
    `Visual-structure inspiration: ${METHOD_SOURCES.visualInspiration}\nPinned Q4_K layout: ${METHOD_SOURCES.q4Layout}\nPinned Q4_K implementation: ${METHOD_SOURCES.q4Implementation}`,
  ].join("\n\n"));
}

// 4 — Quantization error
{
  const slide = contentSlide("Quantization error", "Quantization method", "Visual inspiration: Maarten Grootendorst");
  textBox(slide, "TEACHING EXAMPLE • s = 0.5, m = −2 • signed error = original − reconstructed", 48, 133, 1184, 24, 14, {
    color: C.muted,
    bold: true,
  });

  const addMatrix = (label, values, x) => {
    textBox(slide, label, x, 177, 330, 26, 17, { color: C.navy, bold: true, alignment: "center" });
    const matrix = nativeTable(slide, values, {
      x,
      y: 215,
      width: 330,
      height: 255,
      columnWidths: [110, 110, 110],
      fontSize: 21,
    });
    for (let row = 0; row < 3; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        const cell = matrix.getCell(row, column);
        cell.fill = "#EEF1F5";
        cell.text.style = {
          typeface: FONT,
          fontSize: 21,
          color: C.ink,
          bold: false,
          verticalAlignment: "middle",
          alignment: "center",
          insets: { left: 5, right: 5, top: 5, bottom: 5 },
          autoFit: "shrinkText",
          wrap: "square",
        };
      }
    }
    for (const [row, column] of [[0, 1], [2, 1]]) {
      const cell = matrix.getCell(row, column);
      cell.fill = C.blue;
      cell.text.style = {
        typeface: FONT,
        fontSize: 21,
        color: C.white,
        bold: true,
        verticalAlignment: "middle",
        alignment: "center",
        insets: { left: 5, right: 5, top: 5, bottom: 5 },
        autoFit: "shrinkText",
        wrap: "square",
      };
    }
    const zeroCell = matrix.getCell(1, 0);
    zeroCell.fill = C.ink;
    zeroCell.text.style = {
      typeface: FONT,
      fontSize: 21,
      color: C.white,
      bold: true,
      verticalAlignment: "middle",
      alignment: "center",
      insets: { left: 5, right: 5, top: 5, bottom: 5 },
      autoFit: "shrinkText",
      wrap: "square",
    };
    return matrix;
  };

  addMatrix("Original values", [
    ["1.12", "3.08", "−1.74"],
    ["0.00", "−0.82", "4.18"],
    ["5.47", "3.02", "−1.92"],
  ], 48);
  textBox(slide, "−", 388, 305, 40, 50, 36, { color: C.muted, bold: true, alignment: "center" });
  addMatrix("Reconstructed values", [
    ["1.00", "3.00", "−1.50"],
    ["0.00", "−1.00", "4.00"],
    ["5.50", "3.00", "−2.00"],
  ], 438);
  textBox(slide, "=", 778, 305, 40, 50, 34, { color: C.muted, bold: true, alignment: "center" });
  addMatrix("Signed error", [
    ["+0.12", "+0.08", "−0.24"],
    ["0.00", "+0.18", "+0.18"],
    ["−0.03", "+0.02", "+0.08"],
  ], 828);

  textBox(slide, "Two different weights can reconstruct to the same value.", 48, 516, 1184, 38, 24, {
    color: C.blue,
    bold: true,
    alignment: "center",
  });
  textBox(slide, "Blue: 3.08 and 3.02 both become 3.00     Charcoal: zero is represented exactly", 48, 568, 1184, 28, 16, {
    color: C.ink,
    alignment: "center",
  });
  textBox(slide, "Values are illustrative, not extracted from Qwen.", 48, 615, 1184, 22, 14, {
    color: C.muted,
    italic: true,
    alignment: "center",
  });
  setNotes(slide, [
    "Read the three matrices as original minus reconstructed equals signed error. The sign convention on this slide is e = w − w-hat.",
    "Point to the two blue positions: 3.08 and 3.02 receive the same code, q = 10, so both reconstruct to 3.00. The charcoal position shows an exact zero with code q = 4.",
    "The full code matrix is 6,10,1 / 4,2,12 / 15,10,0. The values, scale, and offset are illustrative and were not extracted from Qwen.",
    `Visual-structure inspiration: ${METHOD_SOURCES.visualInspiration}\nPinned Q4_K implementation context: ${METHOD_SOURCES.q4Implementation}`,
  ].join("\n\n"));
}

// 5 — Symmetric and asymmetric quantization
{
  const slide = contentSlide("Symmetric and asymmetric quantization", "Quantization method", "Conceptual comparison; teaching example");
  textBox(slide, "Symmetric uses a scale. Asymmetric also uses an offset.", 48, 136, 1184, 34, 20, {
    color: C.ink,
  });
  const table = nativeTable(slide, [
    ["Method", "Reconstruction rule", "Example: s = 0.5, q = 4", "Used by"],
    ["Symmetric / scale only", "ŵ = s × q", "signed q = 4 → 2.00", "Q6_K"],
    ["Asymmetric / scale + offset", "ŵ = s × q + m", "unsigned q = 4, m = −2 → 0.00", "Q4_K"],
  ], {
    x: 48,
    y: 204,
    width: 1184,
    height: 270,
    columnWidths: [255, 260, 419, 250],
    fontSize: 18,
    headerSize: 16,
    boldFirstColumn: true,
  });
  const symmetricRule = table.getCell(1, 1);
  symmetricRule.fill = C.paleCyan;
  symmetricRule.text.style = {
    typeface: FONT,
    fontSize: 18,
    color: C.cyan,
    bold: true,
    verticalAlignment: "middle",
    alignment: "left",
    insets: { left: 12, right: 10, top: 7, bottom: 7 },
    autoFit: "shrinkText",
    wrap: "square",
  };
  const asymmetricRule = table.getCell(2, 1);
  asymmetricRule.fill = C.paleBlue;
  asymmetricRule.text.style = {
    typeface: FONT,
    fontSize: 18,
    color: C.blue,
    bold: true,
    verticalAlignment: "middle",
    alignment: "left",
    insets: { left: 12, right: 10, top: 7, bottom: 7 },
    autoFit: "shrinkText",
    wrap: "square",
  };

  rect(slide, 48, 516, 1184, 1, {
    geometry: "rect",
    fill: C.line,
    line: { style: "solid", fill: C.line, width: 0 },
    borderRadius: 0,
    name: "comparison-divider",
  });
  textBox(slide, "Each block gets its own parameters; there is not one global scale or offset for the model.", 48, 540, 1184, 32, 18, {
    color: C.ink,
    bold: true,
    alignment: "center",
  });
  textBox(slide, "This example shows the effect of an offset. It does not compare accuracy.", 48, 592, 1184, 28, 15, {
    color: C.muted,
    italic: true,
    alignment: "center",
  });
  setNotes(slide, [
    "Use symmetric and asymmetric as high-level teaching terms. The more exact distinction here is signed scale-only Q6_K versus affine scale-plus-offset Q4_K.",
    "For the shared teaching values s = 0.5 and q = 4, scale-only reconstruction gives 2.00. Adding m = −2 gives 0.00. This isolates what the offset does; it does not compare accuracy or equal storage budgets.",
    "Q4_K does not store a conventional integer zero-point for every value. Its pinned reconstruction is x-hat = (d × s6) × q − (dmin × m6), using quantized local scale and minimum metadata. Q6_K is scale-only: x-hat = d × s8 × q.",
    `Pinned sources: ${METHOD_SOURCES.q4Layout}\n${METHOD_SOURCES.q4Implementation}\n${METHOD_SOURCES.q6Layout}\n${METHOD_SOURCES.q6Implementation}`,
  ].join("\n\n"));
}

// 6 — Experiment preset
{
  const slide = contentSlide("The preset used in this experiment", "Q4_K_M", "Pinned llama.cpp d81235049 • recorded local conversion");
  textBox(slide, "Q4_K_M stores different tensors at different precisions.", 48, 136, 1184, 34, 20, {
    color: C.ink,
    bold: true,
  });
  nativeTable(slide, [
    ["Representation", "What is stored", "Role in Q4_K_M"],
    ["Q4_K", "4-bit unsigned codes + quantized scale/min metadata", "Main quantized weight representation"],
    ["Q6_K", "6-bit signed codes + scale metadata", "Selected tensors receive more bits"],
    ["Floating point", "1-D and normalization tensors remain F32", "Kept outside the K-quant encoding"],
  ], {
    x: 48,
    y: 194,
    width: 1184,
    height: 272,
    columnWidths: [220, 500, 464],
    fontSize: 17,
    headerSize: 16,
    boldFirstColumn: true,
  });

  textBox(slide, "K", 48, 501, 48, 36, 26, { color: C.blue, bold: true });
  textBox(slide, "groups values into blocks", 92, 505, 330, 30, 18, { color: C.ink });
  textBox(slide, "M", 468, 501, 48, 36, 26, { color: C.cyan, bold: true });
  textBox(slide, "is the medium mixed-precision preset", 515, 505, 405, 30, 18, { color: C.ink });
  textBox(slide, "4-bit codes plus metadata and higher-precision portions explain why the file is not exactly one-quarter of FP16.", 48, 552, 1184, 34, 17, {
    color: C.ink,
    alignment: "center",
  });
  rect(slide, 48, 606, 1184, 42, {
    geometry: "rect",
    fill: C.navy,
    line: { style: "solid", fill: C.navy, width: 0 },
    borderRadius: 0,
    name: "preset-scope-line",
  });
  textBox(slide, "Comparison: FP16 versus Q4_K_M. We did not compare symmetric and asymmetric methods.", 64, 616, 1152, 20, 15, {
    color: C.white,
    bold: true,
    alignment: "center",
  });
  setNotes(slide, [
    "Explain the preset before discussing the experiment: Q4_K is the main representation, selected tensors use Q6_K, and 1-D or normalization tensors remain floating point under the pinned policy. Do not imply local per-type tensor counts; the Q4 GGUF header was not hydrated for that optional inspection.",
    "The pinned format specification groups weights into blocks. Q4_K includes scale/min metadata in addition to its codes, while Q6_K uses higher-bit signed codes and scale metadata. These are format mechanics, not pilot measurements or model-wide averages.",
    "The recorded command selected Q4_K_M. It did not set a separate symmetric/asymmetric flag and did not include an importance-matrix argument. This was post-training conversion with no fine-tuning.",
    `Pinned implementation: ${METHOD_SOURCES.mixedPreset}\nQ4_K: ${METHOD_SOURCES.q4Layout}\nQ6_K: ${METHOD_SOURCES.q6Layout}\nOriginal K-quant design discussion: ${METHOD_SOURCES.kQuantPr}`,
  ].join("\n\n"));
}


// 7 — Controlled comparison
{
  const slide = contentSlide("A controlled pair — with one known order confound", "Experimental design", "summary.json • model-artifacts.json");
  const runtimeLabel = `llama.cpp ${runtimeMetadata.upstream_version} • build ${runtimeMetadata.build}`;
  nativeTable(slide, [
    ["Dimension", "FP16 arm", "Q4 arm"],
    ["Checkpoint ancestry", "Pinned downloaded FP16 GGUF", "Locally quantized from that exact FP16"],
    ["Weight representation", "F16", "Q4_K_M mixed precision"],
    ["Runtime", runtimeLabel, runtimeLabel],
    ["Prompt + tokenizer", "Identical recorded input log", "Identical recorded input log"],
    ["Decode / context", "greedy (temp 0) • 8192 • 1 slot", "greedy (temp 0) • 8192 • 1 slot"],
    ["Cases + scorer", "Same 20 IDs • official checker", "Same 20 IDs • official checker"],
    ["Model / log path", summary.variants.fp16.model_file, summary.variants.q4.model_file],
  ], {
    x: 48,
    y: 152,
    width: 1184,
    height: 428,
    columnWidths: [250, 467, 467],
    fontSize: 16,
    headerSize: 17,
    boldFirstColumn: true,
  });
  rect(slide, 48, 603, 1184, 46, { fill: C.paleOrange, line: { style: "solid", fill: C.orange, width: 1 }, name: "order-confound" });
  textBox(slide, "Fixed execution order: FP16 → Q4 • one timing pass • one warmup per arm", 68, 615, 1138, 24, 16, {
    color: C.orange,
    bold: true,
    alignment: "center",
  });
  setNotes(slide, [
    "The runner verifies identical frozen IDs, identical input-token counts, and identical recorded inference_log prompts case by case. It also checks that server commands differ only in model and log-file paths. The log filename is incidental; the intended systematic change is the model weight representation.",
    `FP16 SHA-256: ${summary.variants.fp16.model_sha256}. Q4 SHA-256: ${summary.variants.q4.model_sha256}. The downloaded GGUF is pinned exactly, but its metadata does not embed the upstream Qwen source revision used by ggml-org; do not overstate that ancestry.`,
    `Runtime: ${runtimeMetadata.homebrew_formula}, build ${runtimeMetadata.build}, commit ${runtimeMetadata.commit}. Actual server commands are stored in summary.json under variants.*.server_command.`,
    "Controls: context 8192, one server slot, temperature 0, seed 1, prompt cache disabled, configured --gpu-layers 99 GPU offload request, same tokenizer, same non-thinking prefix, same checker. Default-verbosity server logs confirm model load and completed calls but do not independently trace Metal device placement. The fixed FP16-first order remains a timing confound.",
    `Sources: ${PRIMARY_SOURCES[1].url}\n${PRIMARY_SOURCES[4].url}`,
  ].join("\n\n"));
}

// 8 — Eight executed steps
{
  const slide = contentSlide("The eight executed steps", "Setup and run", "environment.txt • setup-logs/ • summary.json");
  const steps = [
    ["1", "Isolate the environment", `Python ${environment.python} • transformers ${environment.transformers} • editable BFCL`, C.blue],
    ["2", "Pin the benchmark", `BFCL ${summary.protocol.benchmark_commit.slice(0, 9)} • detached checkout`, C.cyan],
    ["3", "Measure the host", `${hardware.chip} • ${hardware.physical_cpu_cores} cores • ${hardware.memory_gib} GiB`, C.green],
    ["4", "Verify the FP16 GGUF", `${formatGiB(modelArtifacts.fp16.size_bytes)} • SHA ${shortHash(modelArtifacts.fp16.sha256)}`, C.orange],
    ["5", "Quantize locally", `llama-quantize Q4_K_M • exit 0 • build ${runtimeMetadata.build}`, C.blue],
    ["6", "Pin tokenizer + protocol", `tokenizer ${tokenizerArtifacts.revision.slice(0, 9)} • freeze 10 + 5 + 5 IDs`, C.cyan],
    ["7", "Run and score FP16", "warmup → 20 raw completions → official evaluate", C.green],
    ["8", "Run Q4, then pair", "same path → analyze cases, timing, tokens, and RSS", C.orange],
  ];
  steps.forEach(([number, title, detail, color], index) => {
    const column = index % 2;
    const row = Math.floor(index / 2);
    stepCard(slide, number, title, detail, 48 + column * 612, 145 + row * 108, color);
  });
  rect(slide, 48, 596, 1184, 52, { fill: C.navy, line: { style: "solid", fill: C.navy, width: 0 }, name: "measured-host-strip" });
  textBox(
    slide,
    `Measured host • ${hardware.chip} • ${hardware.physical_cpu_cores} physical / ${hardware.logical_cpu_cores} logical cores • ${hardware.memory_gib} GiB • ${hardware.platform} ${hardware.product_version}`,
    68,
    610,
    1144,
    24,
    16,
    { color: C.white, bold: true, alignment: "center" },
  );
  setNotes(slide, [
    "These are executed steps, not a proposed workflow. The presence and integrity checks for summary.json and case-comparisons.json mean this slide is generated only after both variants completed and were scored.",
    `Environment details: Python ${environment.python}; transformers ${environment.transformers}; qwen-agent 0.0.34 imported soundfile without declaring it, so soundfile 0.14.0 was installed as the minimal runtime fix. Python skipped setuptools' hidden editable .pth file, so a non-hidden bfcl_eval_editable.pth was added to point at the checkout. Those are environment wiring changes, not benchmark source changes. Source: environment.txt.`,
    "The only BFCL source patch is the recorded non-thinking generation prefix in generation-adapter.patch. The checker source is unchanged.",
    `Model provenance and checksums: setup-logs/model-artifacts.json. Runtime: setup-logs/runtime-metadata.json. Tokenizer: setup-logs/tokenizer-artifacts.json. Raw variant run records: runs/fp16/run.json and runs/q4/run.json.`,
  ].join("\n\n"));
}

// 9 — Request and scoring path
{
  const slide = contentSlide("The raw-completions path needed an explicit prefix", "BFCL request and scoring path", "generation-adapter.patch • official checker unchanged");
  const nodes = [
    ["1", "BFCL renders", "tools + user prompt"],
    ["2", "Prefix appended", "explicit empty think block"],
    ["3", "HTTP request", "POST /v1/completions"],
    ["4", "llama.cpp", "raw completion text"],
    ["5", "BFCL", "parse → official checker"],
  ];
  nodes.forEach(([number, title, detail], index) => {
    const x = 48 + index * 236;
    rect(slide, x, 156, 202, 105, { fill: index === 1 ? C.paleOrange : C.white, name: `request-node-${number}` });
    pill(slide, number, x + 14, 169, 42, index === 1 ? C.orange : C.blue, C.white);
    textBox(slide, title, x + 66, 170, 120, 26, 18, { bold: true, color: C.navy });
    textBox(slide, detail, x + 18, 211, 166, 34, 14, { color: C.muted, alignment: "center" });
    if (index < nodes.length - 1) arrow(slide, x + 207, 197, 24, 22, C.line);
  });

  rect(slide, 48, 310, 1184, 132, { fill: C.navy, line: { style: "solid", fill: C.navy, width: 0 }, name: "prefix-code" });
  textBox(slide, "RECORDED ONE-LINE SOURCE CHANGE", 72, 330, 390, 20, 12, { color: C.cyan, bold: true });
  textBox(slide, "+ <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n", 72, 366, 1110, 46, 25, {
    color: C.white,
    bold: true,
    name: "prefix-literal",
  });

  rect(slide, 48, 474, 572, 150, { fill: C.paleOrange, line: { style: "solid", fill: C.orange, width: 1 }, name: "why-prefix" });
  textBox(slide, "Why it was needed", 72, 494, 230, 28, 20, { color: C.orange, bold: true });
  textBox(
    slide,
    "BFCL uses raw /v1/completions here. A chat-only thinking switch does not write this assistant prefix into BFCL’s rendered prompt.",
    72,
    532,
    518,
    70,
    18,
    { color: C.ink },
  );
  rect(slide, 660, 474, 572, 150, { fill: C.paleGreen, line: { style: "solid", fill: C.green, width: 1 }, name: "checker-official" });
  textBox(slide, "What remained official", 684, 494, 270, 28, 20, { color: C.green, bold: true });
  textBox(
    slide,
    "BFCL parses the raw completion, then applies its unmodified AST checker or irrelevance rule. No tool or external API is executed.",
    684,
    532,
    518,
    70,
    18,
    { color: C.ink },
  );
  setNotes(slide, [
    "Walk left to right. BFCL's Qwen function-calling handler renders the full prompt, the local adapter appends the assistant prefix, the client posts to llama.cpp's /v1/completions endpoint, and BFCL parses the returned text before scoring it.",
    "The server chat thinking-off flag alone was insufficient for this raw-completions path because it does not author BFCL's rendered assistant prefix. The exact patch is one changed line in bfcl_eval/model_handler/local_inference/qwen_fc.py and is recorded in generation-adapter.patch.",
    "The final prefix is exactly <|im_start|>assistant followed by an empty <think> block and two newlines. This is an explicit prompt adapter, not a checker change. summary.json records official_checker_modified=false.",
    `Relevant categories use the official AST checker. The irrelevance category rewards the absence of a decoded tool call. Post-run manual review: ${verification.irrelevance_outputs_manual_review}`,
    `BFCL source: ${PRIMARY_SOURCES[0].url}\nllama.cpp server: ${PRIMARY_SOURCES[4].url}`,
  ].join("\n\n"));
}

// 10 — Frozen set
{
  const slide = contentSlide("Twenty frozen cases — a convenience pilot", "Test set", "test_case_ids_to_generate.json • BFCL v4 public data");
  const categoryCards = [
    ["SIMPLE PYTHON", "10", "One proposed call", "simple_python_0 … _9", C.paleBlue, C.blue],
    ["PARALLEL", "5", "Multiple proposed calls", "parallel_0 … _4", C.paleOrange, C.orange],
    ["IRRELEVANCE", "5", "No decoded call expected", "irrelevance_0 … _4", C.paleGreen, C.green],
  ];
  categoryCards.forEach(([label, count, meaning, ids, fill, accent], index) => {
    const cardX = 48 + index * 400;
    rect(slide, cardX, 166, 368, 218, { fill, line: { style: "solid", fill: accent, width: 1 }, name: `category-card-${index + 1}` });
    textBox(slide, label, cardX + 22, 188, 324, 22, 13, { color: accent, bold: true, alignment: "center" });
    textBox(slide, count, cardX + 22, 220, 324, 68, 52, { color: accent, bold: true, alignment: "center" });
    textBox(slide, meaning, cardX + 22, 296, 324, 28, 18, { color: C.ink, bold: true, alignment: "center" });
    textBox(slide, ids, cardX + 22, 339, 324, 22, 14, { color: C.muted, alignment: "center" });
  });
  rect(slide, 48, 430, 1184, 150, { fill: C.white, name: "test-set-caveat" });
  textBox(slide, "What these cases are", 72, 451, 245, 26, 18, { color: C.green, bold: true });
  textBox(slide, "Single-turn prompts scored as proposed calls; no real tool/API runs.", 72, 489, 465, 64, 17, { color: C.ink });
  textBox(slide, "What they are not", 663, 451, 245, 26, 18, { color: C.orange, bold: true });
  textBox(slide, "Not random or representative; training exposure is unknown. Not an overall BFCL leaderboard run.", 663, 489, 535, 64, 17, { color: C.ink });
  setNotes(slide, [
    "The set is exactly the first 10 simple_python IDs, first 5 parallel IDs, and first 5 irrelevance IDs. The runner rejects any changed selection. Source: test_case_ids_to_generate.json.",
    "These are public BFCL v4 cases. Public-data contamination is unknown. The fixed first IDs were selected for convenience and do not support population or leaderboard claims.",
    "The model proposes calls as text. The benchmark parser/checker evaluates those proposals; it does not execute the tools or external APIs.",
    `Case data paths: gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json, BFCL_v4_parallel.json, and BFCL_v4_irrelevance.json. Source revision: ${PRIMARY_SOURCES[0].url}`,
  ].join("\n\n"));
}

// 11 — Accuracy and paired outcomes
{
  const slide = contentSlide("Actual BFCL checker outcomes", "Accuracy and paired cases", "summary.json • case-comparisons.json");
  rect(slide, 48, 142, 1184, 50, { fill: C.navy, line: { style: "solid", fill: C.navy, width: 0 }, name: "accuracy-takeaway" });
  textBox(slide, outcomeNarrative(summary), 70, 154, 1140, 25, 17, { color: C.white, bold: true, alignment: "center" });

  textBox(slide, "CORRECT / TOTAL", 48, 219, 300, 20, 12, { color: C.blue, bold: true });
  nativeTable(slide, [
    ["Category", "FP16", "Q4_K_M"],
    ...Object.keys(EXPECTED_CATEGORY_COUNTS).map((category) => [
      CATEGORY_LABELS[category],
      `${summary.variants.fp16.categories[category].correct_count} / ${summary.variants.fp16.categories[category].total_count}`,
      `${summary.variants.q4.categories[category].correct_count} / ${summary.variants.q4.categories[category].total_count}`,
    ]),
    ["Overall pilot", `${summary.variants.fp16.correct} / ${summary.variants.fp16.total}`, `${summary.variants.q4.correct} / ${summary.variants.q4.total}`],
  ], {
    x: 48,
    y: 247,
    width: 620,
    height: 320,
    columnWidths: [300, 160, 160],
    fontSize: 20,
    headerSize: 18,
    boldFirstColumn: true,
    numericColumns: [1, 2],
  });

  textBox(slide, "PAIRED 2 × 2", 724, 219, 300, 20, 12, { color: C.blue, bold: true });
  textBox(slide, "Q4 correct", 870, 247, 160, 24, 15, { color: C.muted, bold: true, alignment: "center" });
  textBox(slide, "Q4 incorrect", 1041, 247, 160, 24, 15, { color: C.muted, bold: true, alignment: "center" });
  textBox(slide, "FP16 correct", 704, 307, 135, 48, 15, { color: C.muted, bold: true, alignment: "right", verticalAlignment: "middle" });
  textBox(slide, "FP16 incorrect", 704, 450, 135, 48, 15, { color: C.muted, bold: true, alignment: "right", verticalAlignment: "middle" });
  const matrix = [
    [summary.paired_outcomes.both_correct, "both correct", 852, 282, C.paleGreen, C.green],
    [summary.paired_outcomes.fp16_only_correct, "FP16 only", 1023, 282, C.paleOrange, C.orange],
    [summary.paired_outcomes.q4_only_correct, "Q4 only", 852, 425, C.paleBlue, C.blue],
    [summary.paired_outcomes.both_incorrect, "both incorrect", 1023, 425, C.paleRed, C.red],
  ];
  matrix.forEach(([value, label, cellX, cellY, fill, accent]) => {
    rect(slide, cellX, cellY, 160, 120, { fill, line: { style: "solid", fill: accent, width: 1 }, name: `paired-${label}` });
    textBox(slide, value, cellX + 10, cellY + 17, 140, 54, 40, { color: accent, bold: true, alignment: "center" });
    textBox(slide, label, cellX + 10, cellY + 79, 140, 24, 14, { color: C.ink, bold: true, alignment: "center" });
  });
  textBox(slide, "Pilot correct/total only — not an official overall BFCL leaderboard score.", 48, 610, 1184, 30, 16, {
    color: C.muted,
    italic: true,
    alignment: "center",
  });
  setNotes(slide, [
    "Read the category table first, then the paired matrix. The table reports official checker correct/total counts from this fixed 20-case run. The matrix shows whether the same individual case passed under both representations or only one.",
    `${outcomeNarrative(summary)} This is a descriptive pilot result, not a significance claim and not a leaderboard score.`,
    `Paired outcomes: both correct ${summary.paired_outcomes.both_correct}; both incorrect ${summary.paired_outcomes.both_incorrect}; FP16 only correct ${summary.paired_outcomes.fp16_only_correct}; Q4 only correct ${summary.paired_outcomes.q4_only_correct}.`,
    "Source paths: summary.json for aggregate/category counts and case-comparisons.json for every paired verdict and transition.",
  ].join("\n\n"));
}

// 12 — Efficiency outcomes
{
  const slide = contentSlide("File, latency, token, and sampled-memory metrics", "Efficiency outcomes", "summary.json • results.csv • runs/*/memory-samples.csv");
  const fp16 = summary.variants.fp16;
  const q4 = summary.variants.q4;
  nativeTable(slide, [
    ["Observed metric", "FP16", "Q4_K_M", "Q4 vs FP16"],
    ["GGUF file size", formatGiB(fp16.model_file_bytes), formatGiB(q4.model_file_bytes), signedPercent(q4.model_file_bytes, fp16.model_file_bytes)],
    ["Median request latency", formatSeconds(fp16.median_latency_seconds), formatSeconds(q4.median_latency_seconds), signedPercent(q4.median_latency_seconds, fp16.median_latency_seconds)],
    ["Total input tokens • 20", formatInteger(fp16.total_input_tokens), formatInteger(q4.total_input_tokens), signedInteger(q4.total_input_tokens - fp16.total_input_tokens)],
    ["Total output tokens • 20", formatInteger(fp16.total_output_tokens), formatInteger(q4.total_output_tokens), signedInteger(q4.total_output_tokens - fp16.total_output_tokens)],
    ["Max sampled server RSS", formatGiB(fp16.memory_measurement.max_sampled_rss_bytes), formatGiB(q4.memory_measurement.max_sampled_rss_bytes), signedPercent(q4.memory_measurement.max_sampled_rss_bytes, fp16.memory_measurement.max_sampled_rss_bytes)],
  ], {
    x: 48,
    y: 154,
    width: 1184,
    height: 408,
    columnWidths: [390, 240, 240, 314],
    fontSize: 18,
    headerSize: 17,
    boldFirstColumn: true,
    numericColumns: [1, 2, 3],
  });
  rect(slide, 48, 589, 1184, 58, { fill: C.paleOrange, line: { style: "solid", fill: C.orange, width: 1 }, name: "measurement-definition" });
  textBox(
    slide,
    "RSS = server process sampled by ps every 0.5 s across load, warmup, and generation — not peak GPU VRAM or total machine memory.",
    70,
    603,
    1140,
    30,
    15,
    { color: C.orange, bold: true, alignment: "center" },
  );
  setNotes(slide, [
    "Model file size is the on-disk GGUF byte count. Displayed GiB uses bytes divided by 2^30; exact bytes and SHA-256 values remain in summary.json and setup-logs/model-artifacts.json.",
    "Latency and token values come from per-request BFCL metadata. Median latency is across the 20 selected requests in one pass. Request latency includes HTTP overhead and varies with output length. One out-of-sample “Reply with the word OK” warmup request was sent before each measured arm; it is not one of the 20 scored cases.",
    `Memory method for both arms: ${fp16.memory_measurement.method}; scope: ${fp16.memory_measurement.scope}. It is sampled process RSS, not peak GPU VRAM and not total unified-memory use. Raw samples: runs/fp16/memory-samples.csv and runs/q4/memory-samples.csv.`,
    "The execution order was FP16 first and Q4 second with one timing pass, so latency and RSS differences are descriptive and potentially order-confounded.",
    "Aggregate source paths: summary.json and results.csv.",
  ].join("\n\n"));
}

// 13 — Selected actual example
{
  const slide = contentSlide("One selected real pair", "Case-level evidence", "case-comparisons.json • BFCL case and possible-answer files");
  const fp16Result = selectedCase.variants.fp16;
  const q4Result = selectedCase.variants.q4;
  const rawIdentical = fp16Result.response === q4Result.response;
  const verdictIdentical = fp16Result.correct === q4Result.correct;
  pill(slide, `${selectedCase.id} • ${CATEGORY_LABELS[selectedCase.category]}`, 48, 141, 330, C.paleBlue, C.blue);
  pill(slide, transitionLabel(selectedCase.transition), 394, 141, 184, verdictIdentical ? C.paleGreen : C.paleOrange, verdictIdentical ? C.green : C.orange);
  textBox(
    slide,
    verdictIdentical
      ? `${rawIdentical ? "Raw completions and" : "Checker"} verdicts are identical across arms.`
      : "This case changed official checker verdict across arms.",
    604,
    145,
    626,
    24,
    15,
    { color: verdictIdentical ? C.green : C.orange, bold: true, alignment: "right" },
  );

  rect(slide, 48, 188, 1184, 66, { fill: C.white, name: "example-question" });
  textBox(slide, "USER REQUEST", 66, 201, 140, 18, 11, { color: C.muted, bold: true });
  textBox(slide, excerpt(selectedEvidence.question, 250), 212, 198, 995, 40, 17, { color: C.ink, bold: true, verticalAlignment: "middle" });

  rect(slide, 48, 270, 1184, 82, { fill: C.paleCyan, line: { style: "solid", fill: C.cyan, width: 1 }, name: "example-expected" });
  textBox(slide, selectedCase.category === "irrelevance" ? "EXPECTED" : "ONE ACCEPTED REFERENCE", 66, 286, 236, 18, 11, { color: C.cyan, bold: true });
  textBox(slide, selectedEvidence.expected, 310, 283, 896, 50, 16, { color: C.ink, bold: true, verticalAlignment: "middle" });

  const resultCards = [
    ["FP16", fp16Result, 48, C.blue, C.paleBlue],
    ["Q4_K_M", q4Result, 650, C.orange, C.paleOrange],
  ];
  resultCards.forEach(([label, result, cardX, accent, fill]) => {
    rect(slide, cardX, 370, 582, 240, { fill, line: { style: "solid", fill: accent, width: 1 }, name: `example-${label}` });
    textBox(slide, label, cardX + 22, 390, 160, 28, 21, { color: accent, bold: true });
    pill(slide, result.correct ? "PASS" : "FAIL", cardX + 438, 386, 112, result.correct ? C.green : C.red, C.white);
    textBox(slide, "RAW COMPLETION EXCERPT", cardX + 22, 433, 250, 18, 11, { color: C.muted, bold: true });
    textBox(slide, excerpt(result.response, 360), cardX + 22, 459, 538, 103, 16, { color: C.ink });
    textBox(
      slide,
      result.correct ? "official checker: pass" : `checker: ${excerpt(failureSummary(result.official_failure), 90)}`,
      cardX + 22,
      574,
      538,
      22,
      12,
      { color: result.correct ? C.green : C.red, bold: true },
    );
  });
  textBox(slide, "Slide text is excerpted for readability; full raw completions and checker payloads are in the speaker notes.", 48, 632, 1184, 22, 13, {
    color: C.muted,
    italic: true,
    alignment: "center",
  });
  setNotes(slide, [
    `Selection rule: prefer an actual checker disagreement; if none exists, prefer a shared failure; otherwise show a shared success. Within that class, prefer a relevant category and the shortest combined raw responses. Selected case: ${selectedCase.id} (${selectedCase.category}), transition ${selectedCase.transition}.`,
    `User request: ${selectedEvidence.question}`,
    `Expected reference: ${selectedEvidence.expectedFull}`,
    `FP16 verdict: ${fp16Result.correct ? "PASS" : "FAIL"}. Full raw completion:\n${fp16Result.response}\nChecker payload: ${JSON.stringify(fp16Result.official_failure, null, 2)}`,
    `Q4 verdict: ${q4Result.correct ? "PASS" : "FAIL"}. Full raw completion:\n${q4Result.response}\nChecker payload: ${JSON.stringify(q4Result.official_failure, null, 2)}`,
    `The raw completions are ${rawIdentical ? "byte-for-byte identical" : "different"}; the official grades are ${verdictIdentical ? "the same" : "different"}. No quantization-specific failure is claimed unless the actual pair shows one.`,
    `Source paths: case-comparisons.json; ${selectedEvidence.dataPath}${selectedEvidence.answerPath ? `; ${selectedEvidence.answerPath}` : ""}.`,
  ].join("\n\n"));
}

// 14 — Caveats and next experiment
{
  const slide = contentSlide("What this pilot cannot establish — and the next test", "Caveats and next step", "summary.json limitations • next experiment is planned, not observed");
  textBox(slide, "RECORDED LIMITATIONS", 48, 140, 260, 20, 12, { color: C.red, bold: true });
  summary.limitations.forEach((limitation, index) => {
    const column = index % 2;
    const row = Math.floor(index / 2);
    const cardX = 48 + column * 612;
    const cardY = 168 + row * 94;
    rect(slide, cardX, cardY, 572, 78, { fill: index % 2 === 0 ? C.white : C.paleRed, name: `limitation-${index + 1}` });
    textBox(slide, String(index + 1), cardX + 16, cardY + 18, 32, 32, 17, { color: C.red, bold: true, alignment: "center", verticalAlignment: "middle" });
    textBox(slide, limitation, cardX + 58, cardY + 13, 492, 52, 15, { color: C.ink, verticalAlignment: "middle" });
  });

  textBox(slide, "NEXT • NOT OBSERVED", 48, 470, 260, 20, 12, { color: C.green, bold: true });
  const nextSteps = [
    ["1", "Freeze a larger stratified subset", "Predeclare categories and IDs before any new run."],
    ["2", "Repeat and counterbalance timing", "Multiple passes; alternate FP16/Q4 order."],
    ["3", "Expand only after reliability", "Optionally add Q8; keep any safety study narrow and separate."],
  ];
  nextSteps.forEach(([number, title, detail], index) => {
    const cardX = 48 + index * 400;
    rect(slide, cardX, 498, 368, 132, { fill: C.paleGreen, line: { style: "solid", fill: C.green, width: 1 }, name: `next-${number}` });
    pill(slide, number, cardX + 18, 514, 42, C.green, C.white);
    textBox(slide, title, cardX + 72, 514, 270, 38, 17, { color: C.green, bold: true });
    textBox(slide, detail, cardX + 20, 566, 328, 48, 14, { color: C.ink, alignment: "center" });
  });
  setNotes(slide, [
    "The six limitation cards are copied from summary.json so the deck cannot silently detach from the runner's recorded caveats.",
    `The requested irrelevance-output inspection is complete: ${verification.irrelevance_outputs_manual_review}`,
    "Twenty public first-index cases are a convenience pilot. Public-data contamination is unknown. This was inference-only; no training or fine-tuning occurred. The non-thinking prompt adapter is explicit and the checker is unchanged.",
    "This is not an official overall BFCL leaderboard reproduction, not a safety evaluation, and not evidence about scheming. One timing pass in a fixed order cannot isolate runtime performance from order or thermal effects.",
    "The next experiment is prospective: freeze a larger stratified subset, repeat timing with counterbalanced order, and only then consider Q8 or a separately scoped safety evaluation. No result is implied for those future runs.",
  ].join("\n\n"));
}

// 15 — Sources and reproducibility
{
  const slide = contentSlide("Primary sources and local artifacts", "Reproducibility", "Pinned source URLs • exact local result and export paths");
  textBox(slide, "PRIMARY SOURCES", 48, 140, 280, 20, 12, { color: C.blue, bold: true });
  PRIMARY_SOURCES.forEach((source, index) => {
    sourceLink(slide, source.label, source.url, 48, 166 + index * 79, 560);
  });

  textBox(slide, "LOCAL EVIDENCE", 670, 140, 280, 20, 12, { color: C.green, bold: true });
  const paths = [
    ["Aggregate results", "summary.json • results.csv"],
    ["Paired cases", "case-comparisons.json"],
    ["Raw runs", "runs/{fp16,q4}/result • score • logs"],
    ["Protocol", "test_case_ids_to_generate.json • generation-adapter.patch"],
    ["Provenance", "hardware.json • environment.txt • verification.json • setup-logs/"],
    ["Exports", "presentation/quantization-pilot-meeting-expanded.* • presentation/expanded-slides/"],
  ];
  paths.forEach(([label, value], index) => {
    const y = 169 + index * 62;
    rect(slide, 670, y, 562, 50, { fill: index % 2 === 0 ? C.white : C.paleGreen, name: `artifact-path-${index + 1}` });
    textBox(slide, label, 686, y + 9, 145, 24, 14, { color: C.green, bold: true, verticalAlignment: "middle" });
    textBox(slide, value, 840, y + 9, 372, 28, 13, { color: C.ink, verticalAlignment: "middle" });
  });

  rect(slide, 48, 590, 1184, 60, { fill: C.navy, line: { style: "solid", fill: C.navy, width: 0 }, name: "launch-command" });
  textBox(slide, "EXACT BUILDER LAUNCH", 68, 603, 190, 16, 11, { color: C.cyan, bold: true });
  textBox(
    slide,
    "/bin/bash /Users/spencer/Documents/ChatGPT/independentstudy/quantization-pilot/presentation/run-presentation.sh",
    270,
    600,
    940,
    28,
    14,
    { color: C.white, bold: true, verticalAlignment: "middle" },
  );
  setNotes(slide, [
    "This slide lists the primary source repositories and the local immutable evidence used to build the presentation. Click the blue source labels in PowerPoint to open their URLs.",
    `BFCL commit: ${summary.protocol.benchmark_commit}. FP16 GGUF revision: ${modelArtifacts.fp16.download_revision}. Tokenizer revision: ${tokenizerArtifacts.revision}. llama.cpp runtime commit: ${runtimeMetadata.commit}.`,
    `Exact builder launch command:\n/bin/bash /Users/spencer/Documents/ChatGPT/independentstudy/quantization-pilot/presentation/run-presentation.sh`,
    `Expected exports:\n${OUTPUT_PPTX}\n${OUTPUT_PDF}\n${SLIDES_DIR}/slide-01.png through slide-${SLIDE_COUNT}.png\n${OUTPUT_MONTAGE}`,
    "The PDF is a rasterized preview assembled from the 15 full-slide Artifact Tool PNGs with the bundled runtime Python/Pillow. The PPTX remains the editable source of truth.",
    `Primary sources:\n${PRIMARY_SOURCES.map((source) => `${source.label}: ${source.url}`).join("\n")}`,
  ].join("\n\n"));
}

invariant(slideNumber === SLIDE_COUNT, `builder authored ${slideNumber} slides, expected ${SLIDE_COUNT}`);

const requirements = {
  explicitTotalSlideCount: SLIDE_COUNT,
  requiredNativeTableOwnerSlides: [...tableOwners].sort((left, right) => left - right),
  requiredNativeChartOwnerSlides: [],
  fontPolicy: FONT_POLICY,
  expectedSlideSizeEmu: EXPECTED_SLIDE_SIZE_EMU,
};
await fs.writeFile(path.join(BUILD_DIR, "requirements.json"), `${JSON.stringify(requirements, null, 2)}\n`);
await (await PresentationFile.exportPptx(presentation)).save(CANDIDATE_PPTX);

await finalizePresentation({
  ...requirements,
  workspaceDir: ROOT,
  candidatePath: CANDIDATE_PPTX,
  finalPath: VALIDATED_PPTX,
  pythonExecutable: RUNTIME_PYTHON,
  integrityValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", EXPECTED_SLIDE_SIZE_EMU,
    "--cover-role", "cover",
    "--cover-word-limit", "60",
    "--validate-heading-fit",
    "--require-uniform-font-family",
    ...[...tableOwners].sort((left, right) => left - right).flatMap((number) => ["--require-native-table-slide", String(number)]),
  ],
  requiredNativeTableOwnerSlides: [...tableOwners].sort((left, right) => left - right),
  requiredNativeChartOwnerSlides: [],
  fontPolicy: FONT_POLICY,
  verifyArtifactToolImport: true,
  receiptPath: RECEIPT_PATH,
});

const finalPresentation = await PresentationFile.importPptx(await FileBlob.load(VALIDATED_PPTX));
invariant(finalPresentation.slides.items.length === SLIDE_COUNT, "validated presentation changed slide count");

for (let index = 0; index < finalPresentation.slides.items.length; index += 1) {
  const slide = finalPresentation.slides.items[index];
  const stem = `slide-${String(index + 1).padStart(2, "0")}`;
  const png = await finalPresentation.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(VALIDATED_SLIDES_DIR, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
  const layout = await slide.export({ format: "layout" });
  await fs.writeFile(path.join(LAYOUT_DIR, `${stem}.layout.json`), await layout.text());
}

const renderedSlidePaths = Array.from(
  { length: SLIDE_COUNT },
  (_, index) => path.join(VALIDATED_SLIDES_DIR, `slide-${String(index + 1).padStart(2, "0")}.png`),
);
const pdfExport = spawnSync(
  RUNTIME_PYTHON,
  [
    path.join(HERE, "pngs_to_pdf.py"),
    "--output", VALIDATED_PDF,
    "--expected-count", String(SLIDE_COUNT),
    ...renderedSlidePaths,
  ],
  {
    cwd: HERE,
    env: process.env,
    encoding: "utf8",
  },
);
if (pdfExport.error) {
  fail(`rasterized PDF preview export could not start (${pdfExport.error.message})`);
}
if (pdfExport.status !== 0) {
  fail(
    `rasterized PDF preview export exited ${pdfExport.status}: ${compactWhitespace(pdfExport.stderr || pdfExport.stdout || "no diagnostic output")}`,
  );
}
invariant(await exists(VALIDATED_PDF), "Python/Pillow did not produce the requested rasterized PDF preview");
const montage = await finalPresentation.export({ format: "webp", montage: true });
await fs.writeFile(VALIDATED_MONTAGE, new Uint8Array(await montage.arrayBuffer()));
const inspection = await finalPresentation.inspect({
  select: "$.slides[*]",
  include: [
    "id",
    "index",
    "elements.id",
    "elements.kind",
    "elements.name",
    "elements.text",
    "elements.position",
    "elements.style",
    "notes.text",
  ],
});
await fs.writeFile(path.join(BUILD_DIR, "inspect.ndjson"), inspection.ndjson);
await fs.writeFile(path.join(BUILD_DIR, "build-manifest.json"), `${JSON.stringify({
  slideCount: SLIDE_COUNT,
  inputs: ["summary.json", "case-comparisons.json", "results.csv", "verification.json"],
  selectedExample: selectedCase.id,
  pdfEngine: "bundled runtime Python/Pillow from 15 full-slide Artifact Tool PNGs (rasterized preview)",
  outputs: {
    pptx: path.relative(ROOT, OUTPUT_PPTX),
    pdf: path.relative(ROOT, OUTPUT_PDF),
    slides: path.relative(ROOT, SLIDES_DIR),
    montage: path.relative(ROOT, OUTPUT_MONTAGE),
  },
}, null, 2)}\n`);

await fs.copyFile(VALIDATED_PPTX, OUTPUT_PPTX);
await fs.copyFile(VALIDATED_PDF, OUTPUT_PDF);
await fs.copyFile(VALIDATED_MONTAGE, OUTPUT_MONTAGE);
await fs.rm(SLIDES_DIR, { recursive: true, force: true });
await fs.cp(VALIDATED_SLIDES_DIR, SLIDES_DIR, { recursive: true });

console.log(`Built ${SLIDE_COUNT} slides from actual pilot results.`);
console.log(OUTPUT_PPTX);
console.log(OUTPUT_PDF);
console.log(SLIDES_DIR);
console.log(OUTPUT_MONTAGE);
