
"use client";

import { useState } from "react";
import Link from "next/link";
import {
  Activity, ArrowLeft, BrainCircuit, CheckCircle2, FileUp,
  RefreshCw, ShieldAlert, ShieldCheck, Waves, Zap,
  AlertTriangle, Gauge, Database
} from "lucide-react";

const API = "/api/backend";

type AnomalyResult = {
  status: string;
  dataset: string;
  prediction: {
    bearing_id: string | null;
    recording_name: string;
    model: string;
    anomaly_score: number;
    threshold: number;
    predicted_label: number;
    classification: "HEALTHY" | "ANOMALY";
    sampling_rate_hz: number;
    sample_count: number;
    features_used: string[];
  };
};

type FaultResult = {
  status: string;
  dataset: string;
  prediction: {
    bearing_id: string | null;
    recording_name: string;
    model: string;
    predicted_label: number;
    predicted_class: string;
    classification: string;
    confidence: number;
    class_probabilities: Record<string, number>;
    sampling_rate_hz: number;
    sample_count: number;
    features_used: string[];
  };
};

function fmt(value: number | undefined, digits = 4) {
  return value === undefined || !Number.isFinite(value)
    ? "—"
    : value.toFixed(digits);
}

function percent(value: number) {
  return `${(value * 100).toFixed(2)}%`;
}

function humanise(value: string) {
  return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function ResultTag({ value }: { value: string }) {
  const critical = value === "ANOMALY" || value === "combined_inner_outer";
  const healthy = value === "HEALTHY" || value === "healthy";

  const color = critical
    ? "border-red-500/30 bg-red-500/10 text-red-300"
    : healthy
      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
      : "border-amber-500/30 bg-amber-500/10 text-amber-300";

  return (
    <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold ${color}`}>
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {humanise(value)}
    </span>
  );
}

function Metric({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note: string;
}) {
  return (
    <div className="rounded-xl border border-[#263641] bg-[#0b151f] p-4">
      <div className="text-[10px] font-bold tracking-widest text-[#8195a4]">{label}</div>
      <div className="mt-2 break-words text-xl font-bold text-white">{value}</div>
      <div className="mt-1 text-xs text-[#8195a4]">{note}</div>
    </div>
  );
}

function Panel({
  title,
  icon,
  children,
}: {
  title: string;
  icon: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="overflow-hidden rounded-xl border border-[#263641] bg-[#111c27]">
      <div className="flex items-center gap-2 border-b border-[#263641] px-5 py-4">
        <span className="text-[#45c8df]">{icon}</span>
        <h2 className="font-semibold">{title}</h2>
      </div>
      <div className="p-5">{children}</div>
    </section>
  );
}

export default function DiagnosticsPage() {
  const [file, setFile] = useState<File | null>(null);
  const [anomaly, setAnomaly] = useState<AnomalyResult | null>(null);
  const [fault, setFault] = useState<FaultResult | null>(null);
  const [anomalyBusy, setAnomalyBusy] = useState(false);
  const [faultBusy, setFaultBusy] = useState(false);
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState<"anomaly" | "fault">("anomaly");

  function selectFile(nextFile?: File) {
    setError("");
    setAnomaly(null);
    setFault(null);

    if (!nextFile) {
      setFile(null);
      return;
    }

    if (!nextFile.name.toLowerCase().endsWith(".mat")) {
      setFile(null);
      setError("Please select a MATLAB .mat recording.");
      return;
    }

    if (nextFile.size > 100 * 1024 * 1024) {
      setFile(null);
      setError("The file exceeds the API upload limit of 100 MB.");
      return;
    }

    setFile(nextFile);
  }

  async function submitPrediction(task: "anomaly" | "fault") {
    if (!file) {
      setError("Upload a Paderborn .mat recording first.");
      return;
    }

    setError("");
    if (task === "anomaly") {
      setAnomaly(null);
      setAnomalyBusy(true);
    } else {
      setFault(null);
      setFaultBusy(true);
    }

    try {
      const body = new FormData();
      body.append("file", file, file.name);

      const response = await fetch(
        `${API}/predict/${task}`,
        { method: "POST", body }
      );

      const data = await response.json();

      if (!response.ok) {
        const detail = typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail ?? data);
        throw new Error(detail || `API request failed (${response.status}).`);
      }

      if (task === "anomaly") {
        setAnomaly(data as AnomalyResult);
        setActiveTab("anomaly");
      } else {
        setFault(data as FaultResult);
        setActiveTab("fault");
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "The model request failed.");
    } finally {
      if (task === "anomaly") setAnomalyBusy(false);
      else setFaultBusy(false);
    }
  }

  const a = anomaly?.prediction;
  const f = fault?.prediction;

  return (
    <main className="min-h-screen bg-[#080f16] text-[#e8f0f5]">
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-[#263641] bg-[#0b131c]/95 px-5 py-4 backdrop-blur">
        <div className="flex items-center gap-3">
          <Link href="/" className="rounded-lg border border-[#2b3b48] p-2 text-[#a8bac7] hover:text-white">
            <ArrowLeft size={17} />
          </Link>
          <div>
            <div className="text-xs font-bold tracking-[0.18em] text-[#45c8df]">ASSET HEALTH INTELLIGENCE</div>
            <div className="text-sm font-semibold">Bearing Diagnostics</div>
          </div>
        </div>
        <span className="rounded-full border border-[#286c5b] bg-[#12352f] px-3 py-1.5 text-xs text-[#51d5a5]">
          PADERBORN DATASET
        </span>
      </header>

      <div className="mx-auto max-w-7xl space-y-6 px-5 py-8">
        <section>
          <div className="text-xs font-bold tracking-[0.2em] text-[#45c8df]">AI INTELLIGENCE / BEARING HEALTH</div>
          <h1 className="mt-2 text-3xl font-bold tracking-tight">Fault & Anomaly Diagnostics</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-[#91a4b2]">
            Analyse Paderborn University bearing vibration recordings using the deployed anomaly detection and fault diagnosis models.
          </p>
        </section>

        <section className="grid gap-4 md:grid-cols-3">
          <Metric label="ANOMALY DETECTION" value="One-Class SVM" note="Robust-scaled vibration features" />
          <Metric label="FAULT DIAGNOSIS" value="Random Forest" note="Four bearing condition classes" />
          <Metric label="INPUT FORMAT" value="MATLAB .mat" note="Paderborn vibration recordings" />
        </section>

        <Panel title="Recording input" icon={<FileUp size={18} />}>
          <div className="rounded-xl border border-dashed border-[#3b5968] bg-[#0b1721] p-7 text-center">
            <Waves size={32} className="mx-auto text-[#45c8df]" />
            <h3 className="mt-3 font-semibold">Upload bearing vibration recording</h3>
            <p className="mx-auto mt-2 max-w-lg text-xs leading-5 text-[#8195a4]">
              Select a Paderborn MATLAB .mat recording. The backend applies the original research feature extraction pipeline.
            </p>
            <label className="mt-5 inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[#36505f] bg-[#172734] px-4 py-3 text-xs font-semibold hover:border-[#45c8df]">
              <FileUp size={15} /> Choose .mat file
              <input
                type="file"
                accept=".mat,application/octet-stream"
                className="hidden"
                onChange={(event) => selectFile(event.target.files?.[0])}
              />
            </label>
          </div>

          {file && (
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#286c5b] bg-[#102820] px-4 py-3">
              <div className="flex items-center gap-2 text-sm text-[#8ee2bd]">
                <Database size={16} />
                <span className="break-all">{file.name}</span>
              </div>
              <span className="text-xs text-[#8ee2bd]">{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
            </div>
          )}

          <div className="mt-5 grid gap-3 sm:grid-cols-2">
            <button
              onClick={() => void submitPrediction("anomaly")}
              disabled={!file || anomalyBusy}
              className="flex items-center justify-center gap-2 rounded-lg bg-[#167f98] px-4 py-3.5 text-sm font-bold text-white transition hover:bg-[#199bb5] disabled:cursor-not-allowed disabled:opacity-40"
            >
              {anomalyBusy ? <RefreshCw size={16} className="animate-spin" /> : <ShieldCheck size={17} />}
              {anomalyBusy ? "Detecting anomalies..." : "Run anomaly detection"}
            </button>
            <button
              onClick={() => void submitPrediction("fault")}
              disabled={!file || faultBusy}
              className="flex items-center justify-center gap-2 rounded-lg border border-[#34788a] bg-[#102936] px-4 py-3.5 text-sm font-bold text-[#71d8e8] transition hover:bg-[#173a49] disabled:cursor-not-allowed disabled:opacity-40"
            >
              {faultBusy ? <RefreshCw size={16} className="animate-spin" /> : <BrainCircuit size={17} />}
              {faultBusy ? "Diagnosing fault..." : "Run fault diagnosis"}
            </button>
          </div>

          <p className="mt-4 text-[11px] leading-5 text-[#8195a4]">
            Maximum upload size: 100 MB. Run each model separately. Results apply to the selected recording and do not establish machine-wide safety.
          </p>
        </Panel>

        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-200">
            <div className="flex items-center gap-2 font-semibold"><AlertTriangle size={16} /> Request error</div>
            <p className="mt-2 break-words">{error}</p>
          </div>
        )}

        {(anomaly || fault) && (
          <div className="flex flex-wrap gap-2">
            {anomaly && (
              <button
                onClick={() => setActiveTab("anomaly")}
                className={`rounded-lg px-4 py-2 text-xs font-semibold ${activeTab === "anomaly" ? "bg-[#167f98] text-white" : "border border-[#304351] text-[#9aabb7]"}`}
              >
                Anomaly result
              </button>
            )}
            {fault && (
              <button
                onClick={() => setActiveTab("fault")}
                className={`rounded-lg px-4 py-2 text-xs font-semibold ${activeTab === "fault" ? "bg-[#167f98] text-white" : "border border-[#304351] text-[#9aabb7]"}`}
              >
                Fault diagnosis result
              </button>
            )}
          </div>
        )}

        {activeTab === "anomaly" && a && (
          <div className="space-y-5">
            <Panel title="Anomaly detection result" icon={<ShieldAlert size={18} />}>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <div className="text-xs font-bold tracking-widest text-[#8195a4]">PREDICTED CONDITION</div>
                  <div className="mt-3"><ResultTag value={a.classification} /></div>
                </div>
                <div className="text-right">
                  <div className="text-xs text-[#8195a4]">ANOMALY SCORE</div>
                  <div className={`mt-2 text-3xl font-bold ${a.predicted_label === 1 ? "text-red-300" : "text-emerald-300"}`}>
                    {fmt(a.anomaly_score, 6)}
                  </div>
                </div>
              </div>

              <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <Metric label="DECISION THRESHOLD" value={fmt(a.threshold, 6)} note="Configured model threshold" />
                <Metric label="PREDICTED LABEL" value={String(a.predicted_label)} note="0 healthy · 1 anomaly" />
                <Metric label="SAMPLING RATE" value={`${fmt(a.sampling_rate_hz, 1)} Hz`} note="Extracted from recording" />
                <Metric label="SAMPLE COUNT" value={a.sample_count.toLocaleString()} note="Vibration samples processed" />
              </div>

              <div className="mt-5 rounded-lg border border-[#263641] bg-[#0b151f] p-4">
                <div className="text-xs font-bold tracking-widest text-[#8195a4]">MODEL INFORMATION</div>
                <div className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
                  <div><span className="text-[#8195a4]">Model: </span>{a.model}</div>
                  <div><span className="text-[#8195a4]">Bearing ID: </span>{a.bearing_id ?? "Not supplied"}</div>
                  <div className="break-all sm:col-span-2"><span className="text-[#8195a4]">Recording: </span>{a.recording_name}</div>
                </div>
              </div>

              <div className="mt-5">
                <div className="mb-2 text-xs font-bold tracking-widest text-[#8195a4]">FEATURES USED</div>
                <div className="flex flex-wrap gap-2">
                  {a.features_used.map((feature) => (
                    <span key={feature} className="rounded-md border border-[#304351] bg-[#0b151f] px-2.5 py-1.5 text-xs text-[#b7c8d3]">{feature}</span>
                  ))}
                </div>
              </div>
            </Panel>
          </div>
        )}

        {activeTab === "fault" && f && (
          <div className="space-y-5">
            <Panel title="Fault diagnosis result" icon={<BrainCircuit size={18} />}>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <div className="text-xs font-bold tracking-widest text-[#8195a4]">PREDICTED BEARING CONDITION</div>
                  <div className="mt-3"><ResultTag value={f.predicted_class} /></div>
                </div>
                <div className="text-right">
                  <div className="text-xs text-[#8195a4]">MODEL CONFIDENCE</div>
                  <div className="mt-2 text-3xl font-bold text-[#45c8df]">{percent(f.confidence)}</div>
                </div>
              </div>

              <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <Metric label="CLASS LABEL" value={String(f.predicted_label)} note="Encoded predicted class" />
                <Metric label="SAMPLING RATE" value={`${fmt(f.sampling_rate_hz, 1)} Hz`} note="Extracted from recording" />
                <Metric label="SAMPLE COUNT" value={f.sample_count.toLocaleString()} note="Vibration samples processed" />
                <Metric label="MODEL" value="Random Forest" note="Deployment refit model" />
              </div>

              <div className="mt-6">
                <div className="mb-4 text-xs font-bold tracking-widest text-[#8195a4]">CLASS PROBABILITIES</div>
                <div className="space-y-4">
                  {Object.entries(f.class_probabilities).map(([name, value]) => (
                    <div key={name}>
                      <div className="mb-2 flex items-center justify-between gap-3 text-xs">
                        <span className="font-semibold">{humanise(name)}</span>
                        <span className="text-[#b8c8d2]">{percent(value)}</span>
                      </div>
                      <div className="h-2.5 overflow-hidden rounded-full bg-[#253441]">
                        <div
                          className={`h-full rounded-full ${name === f.predicted_class ? "bg-[#45c8df]" : "bg-[#527083]"}`}
                          style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="mt-6 rounded-lg border border-[#263641] bg-[#0b151f] p-4">
                <div className="text-xs font-bold tracking-widest text-[#8195a4]">RECORDING INFORMATION</div>
                <div className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
                  <div><span className="text-[#8195a4]">Bearing ID: </span>{f.bearing_id ?? "Not supplied"}</div>
                  <div><span className="text-[#8195a4]">Classification: </span>{f.classification}</div>
                  <div className="break-all sm:col-span-2"><span className="text-[#8195a4]">Recording: </span>{f.recording_name}</div>
                </div>
              </div>

              <div className="mt-5">
                <div className="mb-2 text-xs font-bold tracking-widest text-[#8195a4]">FEATURES USED</div>
                <div className="flex flex-wrap gap-2">
                  {f.features_used.map((feature) => (
                    <span key={feature} className="rounded-md border border-[#304351] bg-[#0b151f] px-2.5 py-1.5 text-xs text-[#b7c8d3]">{feature}</span>
                  ))}
                </div>
              </div>
            </Panel>
          </div>
        )}

        {!a && !f && (
          <Panel title="Analysis results" icon={<Activity size={18} />}>
            <div className="flex min-h-52 flex-col items-center justify-center text-center">
              <div className="rounded-full bg-[#17303c] p-4"><Gauge size={30} className="text-[#45c8df]" /></div>
              <div className="mt-4 font-semibold">Awaiting bearing analysis</div>
              <p className="mt-2 max-w-md text-xs leading-5 text-[#8195a4]">
                Upload a Paderborn .mat file and run either model to display its actual inference result here.
              </p>
            </div>
          </Panel>
        )}

        <Panel title="Dataset and model notes" icon={<Database size={18} />}>
          <div className="space-y-3 text-xs leading-6 text-[#91a4b2]">
            <p><strong className="text-white">Anomaly detection:</strong> One-Class SVM trained using healthy Paderborn bearing recordings, with robust scaling and eight selected statistical features.</p>
            <p><strong className="text-white">Fault diagnosis:</strong> Random Forest deployment refit using 29 vibration features and four bearing-condition classes.</p>
            <p><strong className="text-white">Interpretation:</strong> Confidence and anomaly scores are model outputs, not calibrated probabilities of physical failure. Research validation results are separate from an individual upload prediction.</p>
          </div>
        </Panel>

        <footer className="border-t border-[#263641] pt-5 text-xs text-[#8195a4]">
          ASSET HEALTH INTELLIGENCE · PADERBORN BEARING DIAGNOSTICS
        </footer>
      </div>
    </main>
  );
}
