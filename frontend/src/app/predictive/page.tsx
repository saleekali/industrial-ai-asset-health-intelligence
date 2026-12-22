
"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import {
 Activity, ArrowLeft, BrainCircuit, CheckCircle2, ChevronDown,
Clock3, Download, FileJson, FileSpreadsheet, Play, RefreshCw,
ShieldCheck, UploadCloud, Zap, Gauge,
} from "lucide-react";

const API = "/api/backend";

type EngineCycle = {
  cycle: number;
  setting_1: number;
  setting_2: number;
  setting_3: number;
  [key: string]: number;
};

type ModelName = "lstm" | "random_forest" | "xgboost";

type Prediction = {
  status: string;
  dataset: string;
  prediction: {
    engine_id: number;
    last_cycle: number;
    model: string;
    predicted_rul_cycles: number;
  };
};

type Contribution = {
  feature: string;
  feature_value: number;
  shap_value: number;
  impact: "increases_predicted_rul" | "decreases_predicted_rul" | "no_impact";
};

type Explanation = {
  status: string;
  dataset: string;
  explanation: {
    engine_id: number;
    last_cycle: number;
    model: string;
    predicted_rul_cycles: number;
    baseline_rul_cycles: number;
    reconstructed_prediction_cycles: number;
    additivity_error: number;
    feature_count: number;
    top_features: Contribution[];
    note: string;
  };
};

const SENSOR_COLUMNS = Array.from({ length: 21 }, (_, i) => `sensor_${i + 1}`);
const REQUIRED_COLUMNS = [
  "cycle", "setting_1", "setting_2", "setting_3", ...SENSOR_COLUMNS,
];

const MODEL_LABELS: Record<ModelName, string> = {
  lstm: "LSTM",
  random_forest: "Random Forest",
  xgboost: "XGBoost",
};

function parseCSV(text: string): EngineCycle[] {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) throw new Error("The CSV must contain a header and at least one data row.");

  const headers = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
  const missing = REQUIRED_COLUMNS.filter((column) => !headers.includes(column));

  if (missing.length) {
    throw new Error(`Missing CSV columns: ${missing.join(", ")}. Use the downloadable template.`);
  }

  return lines.slice(1).map((line, index) => {
    const values = line.split(",").map((v) => v.trim().replace(/^"|"$/g, ""));
    const row: Record<string, number> = {};

    headers.forEach((header, i) => {
      if (REQUIRED_COLUMNS.includes(header)) {
        const value = Number(values[i]);
        if (!Number.isFinite(value)) {
          throw new Error(`Invalid numeric value in row ${index + 2}, column ${header}.`);
        }
        row[header] = value;
      }
    });

    return row as EngineCycle;
  });
}

function downloadTemplate() {
  const headers = REQUIRED_COLUMNS.join(",");
  const example = REQUIRED_COLUMNS.map((column) =>
    column === "cycle" ? "1" : "0"
  ).join(",");
  const csv = `${headers}\n${example}\n`;
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "nasa_fd001_engine_cycles_template.csv";
  anchor.click();
  URL.revokeObjectURL(url);
}

function formatNumber(value?: number, digits = 2) {
  return value === undefined || !Number.isFinite(value) ? "—" : value.toFixed(digits);
}

export default function PredictivePage() {
  const [engineId, setEngineId] = useState("1");
  const [model, setModel] = useState<ModelName>("lstm");
  const [cycles, setCycles] = useState<EngineCycle[]>([]);
  const [fileName, setFileName] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [busy, setBusy] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<Prediction[]>([]);

  const requestBody = useMemo(() => ({
    engine_id: Number(engineId),
    model,
    cycles,
  }), [engineId, model, cycles]);

  async function loadFile(file?: File) {
    if (!file) return;
    setError("");
    setPrediction(null);
    setExplanation(null);

    try {
      const content = await file.text();
      let parsed: EngineCycle[];

      if (file.name.toLowerCase().endsWith(".json")) {
        const json = JSON.parse(content);
        if (Array.isArray(json)) {
          parsed = json;
        } else {
          if (json.engine_id) setEngineId(String(json.engine_id));
          if (json.model && ["lstm", "random_forest", "xgboost"].includes(json.model)) {
            setModel(json.model);
          }
          if (!Array.isArray(json.cycles)) {
            throw new Error("JSON must contain a cycles array.");
          }
          parsed = json.cycles;
        }
      } else if (file.name.toLowerCase().endsWith(".csv")) {
        parsed = parseCSV(content);
      } else {
        throw new Error("Please upload a .csv or .json file.");
      }

      if (!parsed.length) throw new Error("No engine-cycle records found.");

      const sorted = [...parsed].sort((a, b) => Number(a.cycle) - Number(b.cycle));
      if (sorted.some((row) => !Number.isInteger(Number(row.cycle)) || Number(row.cycle) <= 0)) {
        throw new Error("Every cycle must be a positive integer.");
      }

      setCycles(sorted);
      setFileName(file.name);
    } catch (e) {
      setCycles([]);
      setFileName("");
      setError(e instanceof Error ? e.message : "Could not read the file.");
    }
  }

  async function runPrediction() {
    setError("");
    setPrediction(null);
    setExplanation(null);

    if (!Number.isInteger(Number(engineId)) || Number(engineId) <= 0) {
      setError("Enter a valid positive engine ID.");
      return;
    }
    if (!cycles.length) {
      setError("Upload an engine-cycle CSV or JSON file first.");
      return;
    }

    setBusy(true);
    try {
      const response = await fetch(`${API}/predict/rul`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody),
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail ?? `Prediction request failed (${response.status}).`);
      }

      const result = data as Prediction;
      setPrediction(result);
      setHistory((old) => [result, ...old].slice(0, 10));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  async function runExplanation() {
    if (!prediction) return;
    setError("");
    setExplaining(true);

    try {
      const response = await fetch(`${API}/explain/rul`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody),
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail ?? `SHAP request failed (${response.status}).`);
      }

      setExplanation(data as Explanation);
    } catch (e) {
      setError(e instanceof Error ? e.message : "SHAP explanation failed.");
    } finally {
      setExplaining(false);
    }
  }

  const result = prediction?.prediction;
  const shap = explanation?.explanation;
  const maxImpact = Math.max(
    0.0001,
    ...(shap?.top_features.map((item) => Math.abs(item.shap_value)) ?? [])
  );

  return (
    <main className="min-h-screen bg-[#080f16] text-[#e8f0f5]">
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-[#263641] bg-[#0b131c]/95 px-5 py-4 backdrop-blur">
        <div className="flex items-center gap-3">
          <Link href="/" className="rounded-lg border border-[#2b3b48] p-2 text-[#a8bac7] hover:text-white">
            <ArrowLeft size={17} />
          </Link>
          <div>
            <div className="text-xs font-bold tracking-[0.18em] text-[#45c8df]">ASSET HEALTH INTELLIGENCE</div>
            <div className="text-sm font-semibold">Predictive Intelligence</div>
          </div>
        </div>
        <span className="rounded-full border border-[#286c5b] bg-[#12352f] px-3 py-1.5 text-xs text-[#51d5a5]">
          NASA FD001
        </span>
      </header>

      <div className="mx-auto max-w-7xl space-y-6 px-5 py-8">
        <section>
          <div className="text-xs font-bold tracking-[0.2em] text-[#45c8df]">AI INTELLIGENCE / REMAINING USEFUL LIFE</div>
          <h1 className="mt-2 text-3xl font-bold tracking-tight">Engine RUL Prediction</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-[#91a4b2]">
            Estimate remaining useful life from NASA C-MAPSS FD001 engine-cycle sensor data and inspect model explanations.
          </p>
        </section>

        <section className="grid gap-4 md:grid-cols-3">
          {[
            ["PREDICTION MODELS", "3", "LSTM · Random Forest · XGBoost"],
            ["INPUT DATASET", "NASA FD001", "Simulated turbofan degradation"],
            ["EXPLAINABILITY", "SHAP", "Feature contribution analysis"],
          ].map(([label, value, note]) => (
            <div key={label} className="rounded-xl border border-[#263641] bg-[#111c27] p-5">
              <div className="text-[10px] font-bold tracking-widest text-[#8195a4]">{label}</div>
              <div className="mt-3 text-2xl font-bold">{value}</div>
              <div className="mt-2 text-xs text-[#8195a4]">{note}</div>
            </div>
          ))}
        </section>

        <section className="grid gap-5 lg:grid-cols-[1.05fr_0.95fr]">
          <div className="rounded-xl border border-[#263641] bg-[#111c27]">
            <div className="flex items-center gap-2 border-b border-[#263641] px-5 py-4">
              <UploadCloud size={18} className="text-[#45c8df]" />
              <h2 className="font-semibold">Prediction input</h2>
            </div>
            <div className="space-y-5 p-5">
              <div className="grid gap-4 sm:grid-cols-2">
                <label className="space-y-2 text-xs text-[#9aabb7]">
                  ENGINE ID
                  <input
                    value={engineId}
                    onChange={(e) => setEngineId(e.target.value)}
                    type="number"
                    min="1"
                    className="w-full rounded-lg border border-[#304351] bg-[#0a131c] px-3 py-3 text-sm text-white outline-none focus:border-[#45c8df]"
                  />
                </label>
                <label className="space-y-2 text-xs text-[#9aabb7]">
                  PREDICTION MODEL
                  <span className="relative block">
                    <select
                      value={model}
                      onChange={(e) => setModel(e.target.value as ModelName)}
                      className="w-full appearance-none rounded-lg border border-[#304351] bg-[#0a131c] px-3 py-3 text-sm text-white outline-none focus:border-[#45c8df]"
                    >
                      <option value="lstm">LSTM</option>
                      <option value="random_forest">Random Forest</option>
                      <option value="xgboost">XGBoost</option>
                    </select>
                    <ChevronDown size={15} className="pointer-events-none absolute right-3 top-3 text-[#8195a4]" />
                  </span>
                </label>
              </div>

              <div className="rounded-xl border border-dashed border-[#3b5968] bg-[#0b1721] p-5 text-center">
                <FileSpreadsheet size={28} className="mx-auto text-[#45c8df]" />
                <div className="mt-3 text-sm font-semibold">Upload engine-cycle data</div>
                <p className="mt-2 text-xs leading-5 text-[#8195a4]">
                  Supported formats: CSV and JSON. Include all 26 required input fields per cycle.
                </p>
                <label className="mt-4 inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[#36505f] bg-[#172734] px-4 py-2.5 text-xs font-semibold hover:border-[#45c8df]">
                  <UploadCloud size={15} /> Choose file
                  <input
                    type="file"
                    accept=".csv,.json,application/json,text/csv"
                    className="hidden"
                    onChange={(e) => void loadFile(e.target.files?.[0])}
                  />
                </label>
                <button onClick={downloadTemplate} className="mx-auto mt-3 flex items-center gap-2 text-xs text-[#45c8df] hover:underline">
                  <Download size={14} /> Download CSV template
                </button>
              </div>

              {fileName && (
                <div className="flex items-center justify-between rounded-lg border border-[#286c5b] bg-[#102820] px-4 py-3">
                  <div className="flex items-center gap-2 text-xs text-[#8ee2bd]">
                    <FileJson size={16} /> {fileName}
                  </div>
                  <span className="text-xs">{cycles.length} cycles loaded</span>
                </div>
              )}

              <div className="rounded-lg border border-[#263641] bg-[#0b141d] p-4">
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <Activity size={15} className="text-[#45c8df]" /> INPUT VALIDATION
                </div>
                <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
                  <div className="text-[#91a4b2]">Engine ID <span className="float-right text-white">{engineId || "—"}</span></div>
                  <div className="text-[#91a4b2]">Cycles loaded <span className="float-right text-white">{cycles.length}</span></div>
                  <div className="text-[#91a4b2]">Selected model <span className="float-right text-white">{MODEL_LABELS[model]}</span></div>
                  <div className="text-[#91a4b2]">Last cycle <span className="float-right text-white">{cycles.length ? cycles[cycles.length - 1].cycle : "—"}</span></div>
                </div>
              </div>

              <button
                onClick={() => void runPrediction()}
                disabled={busy || !cycles.length}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#167f98] px-4 py-3.5 text-sm font-bold text-white transition hover:bg-[#199bb5] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {busy ? <RefreshCw size={17} className="animate-spin" /> : <Play size={17} />}
                {busy ? "Running prediction..." : "Run RUL prediction"}
              </button>

              <p className="text-[11px] leading-5 text-[#8195a4]">
                The model uses the uploaded engine history. Do not use this research interface for real aircraft maintenance or safety decisions.
              </p>
            </div>
          </div>

          <div className="space-y-5">
            <section className="rounded-xl border border-[#263641] bg-[#111c27]">
              <div className="flex items-center gap-2 border-b border-[#263641] px-5 py-4">
                <Zap size={18} className="text-[#45c8df]" />
                <h2 className="font-semibold">Prediction result</h2>
              </div>
              <div className="p-5">
                {result ? (
                  <>
                    <div className="text-xs font-bold tracking-widest text-[#8195a4]">PREDICTED REMAINING USEFUL LIFE</div>
                    <div className="mt-3 flex items-end gap-3">
                      <div className="text-6xl font-bold tracking-tight text-[#45c8df]">{formatNumber(result.predicted_rul_cycles, 2)}</div>
                      <div className="pb-2 text-sm text-[#9aabb7]">cycles</div>
                    </div>
                    <div className="mt-5 grid grid-cols-2 gap-3">
                      <div className="rounded-lg bg-[#0a141e] p-3"><div className="text-[10px] text-[#8195a4]">ENGINE ID</div><div className="mt-1 font-semibold">{result.engine_id}</div></div>
                      <div className="rounded-lg bg-[#0a141e] p-3"><div className="text-[10px] text-[#8195a4]">LAST OBSERVED CYCLE</div><div className="mt-1 font-semibold">{result.last_cycle}</div></div>
                      <div className="rounded-lg bg-[#0a141e] p-3"><div className="text-[10px] text-[#8195a4]">MODEL</div><div className="mt-1 font-semibold">{MODEL_LABELS[model]}</div></div>
                      <div className="rounded-lg bg-[#0a141e] p-3"><div className="text-[10px] text-[#8195a4]">DATASET</div><div className="mt-1 text-xs font-semibold">NASA FD001</div></div>
                    </div>
                    <button
                      onClick={() => void runExplanation()}
                      disabled={explaining}
                      className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg border border-[#34788a] bg-[#102936] px-4 py-3 text-sm font-semibold text-[#71d8e8] hover:bg-[#173a49] disabled:opacity-50"
                    >
                      {explaining ? <RefreshCw size={16} className="animate-spin" /> : <BrainCircuit size={16} />}
                      {explaining ? "Calculating SHAP..." : "Explain prediction with SHAP"}
                    </button>
                  </>
                ) : (
                  <div className="flex min-h-[300px] flex-col items-center justify-center text-center">
                    <div className="rounded-full bg-[#17303c] p-4"><Gauge size={30} className="text-[#45c8df]" /></div>
                    <div className="mt-4 font-semibold">Awaiting prediction</div>
                    <p className="mt-2 max-w-xs text-xs leading-5 text-[#8195a4]">Upload valid engine-cycle data and run a model to see the predicted RUL.</p>
                  </div>
                )}
              </div>
            </section>

            <section className="rounded-xl border border-[#263641] bg-[#111c27] p-5">
              <div className="flex items-center gap-2">
                <ShieldCheck size={17} className="text-[#45c8df]" />
                <h2 className="font-semibold">Model information</h2>
              </div>
              <div className="mt-4 space-y-3">
                {[
                  ["LSTM", "Sequence-based prediction · 30 cycles"],
                  ["Random Forest", "Engineered sensor features"],
                  ["XGBoost", "Engineered sensor features"],
                ].map(([name, description]) => (
                  <div key={name} className="flex items-start justify-between gap-3 border-b border-[#263641] pb-3 last:border-0">
                    <div><div className="text-sm font-semibold">{name}</div><div className="mt-1 text-xs text-[#8195a4]">{description}</div></div>
                    {model === name.toLowerCase().replace(" ", "_") && <CheckCircle2 size={16} className="text-[#51d5a5]" />}
                  </div>
                ))}
              </div>
            </section>
          </div>
        </section>

        {error && (
          <div className="rounded-xl border border-[#873f48] bg-[#351a22] p-4 text-sm text-[#ffb5bb]">
            <strong>Request error:</strong> {error}
          </div>
        )}

        {shap && (
          <section className="rounded-xl border border-[#263641] bg-[#111c27]">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#263641] px-5 py-4">
              <div className="flex items-center gap-2"><BrainCircuit size={19} className="text-[#45c8df]" /><h2 className="font-semibold">SHAP explanation</h2></div>
              <span className="rounded-full border border-[#286c5b] bg-[#12352f] px-3 py-1 text-xs text-[#51d5a5]">MODEL EXPLANATION</span>
            </div>
            <div className="grid gap-4 p-5 sm:grid-cols-3">
              {[
                ["BASELINE RUL", `${formatNumber(shap.baseline_rul_cycles)} cycles`],
                ["MODEL PREDICTION", `${formatNumber(shap.predicted_rul_cycles)} cycles`],
                ["ADDITIVITY ERROR", formatNumber(shap.additivity_error, 6)],
              ].map(([label, value]) => (
                <div key={label} className="rounded-lg bg-[#0a141e] p-4">
                  <div className="text-[10px] font-bold tracking-widest text-[#8195a4]">{label}</div>
                  <div className="mt-2 text-xl font-bold">{value}</div>
                </div>
              ))}
            </div>
            <div className="px-5 pb-3 text-xs font-bold tracking-widest text-[#8195a4]">TOP FEATURE CONTRIBUTIONS</div>
            <div className="space-y-4 p-5 pt-2">
              {shap.top_features.map((item) => {
                const positive = item.shap_value > 0;
                const width = Math.max(2, Math.abs(item.shap_value) / maxImpact * 100);
                return (
                  <div key={item.feature}>
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold">{item.feature}</span>
                      <span className={positive ? "text-[#51d5a5]" : "text-[#ff858b]"}>
                        {positive ? "+" : ""}{formatNumber(item.shap_value, 4)}
                      </span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-[#253441]">
                      <div
                        className={`h-full rounded-full ${positive ? "bg-[#39c995]" : "bg-[#e16d78]"}`}
                        style={{ width: `${width}%` }}
                      />
                    </div>
                    <div className="mt-1 text-[10px] text-[#8195a4]">
                      {positive ? "Increases predicted RUL" : item.shap_value < 0 ? "Decreases predicted RUL" : "No impact"} · Feature value: {formatNumber(item.feature_value, 4)}
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="border-t border-[#263641] px-5 py-4 text-xs leading-5 text-[#91a4b2]">
              {shap.note}
              <br />SHAP describes model attribution, not causation or a guaranteed physical failure mechanism.
            </div>
          </section>
        )}

        {history.length > 0 && (
          <section className="rounded-xl border border-[#263641] bg-[#111c27]">
            <div className="flex items-center gap-2 border-b border-[#263641] px-5 py-4">
              <Clock3 size={17} className="text-[#45c8df]" />
              <h2 className="font-semibold">Recent prediction runs</h2>
            </div>
            {history.map((item, index) => (
              <div key={`${item.prediction.engine_id}-${index}`} className="flex flex-wrap items-center justify-between gap-3 border-b border-[#263641] px-5 py-4 last:border-0">
                <div><div className="text-sm font-semibold">Engine {item.prediction.engine_id}</div><div className="mt-1 text-xs text-[#8195a4]">{item.prediction.model} · Cycle {item.prediction.last_cycle}</div></div>
                <div className="text-right"><div className="text-lg font-bold text-[#45c8df]">{formatNumber(item.prediction.predicted_rul_cycles)} cycles</div><div className="text-[10px] text-[#8195a4]">Predicted RUL</div></div>
              </div>
            ))}
          </section>
        )}

        <div className="rounded-lg border border-[#594c2d] bg-[#272315] p-4 text-xs leading-5 text-[#d9c68c]">
          Research-use notice: NASA C-MAPSS FD001 represents simulated turbofan degradation. These predictions are not validated aircraft maintenance recommendations. Use only the model's supported input schema and research evaluation context.
        </div>
      </div>
    </main>
  );
}
