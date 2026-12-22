
"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  Activity, AlertTriangle, ArrowLeft, BrainCircuit, CheckCircle2,
  ChevronRight, Cpu, Download, Gauge, LayoutDashboard, Menu,
  Radio, RefreshCw, Search, Server, Settings2, ShieldCheck,
  Thermometer, Waves, Zap, X, Clock, Database,
} from "lucide-react";
import {
  Area, AreaChart, CartesianGrid, ReferenceLine, Tooltip, XAxis, YAxis,
} from "recharts";

const API = "/api/backend";

type Section =
  | "overview"
  | "analytics"
  | "assets"
  | "telemetry"
  | "alerts"
  | "connectivity"
  | "models";

type Reading = {
  machine_id: string;
  machine_type: string;
  timestamp: string;
  vibration_rms_g: number;
  temperature_c: number;
  pressure_bar: number;
  motor_current_a: number;
  rotational_speed_rpm: number;
  operating_status: "RUNNING" | "IDLE" | "STOPPED";
};

type Machine = {
  id: string;
  history: Reading[];
  latest?: Reading;
};

type Thresholds = {
  vibrationWarning: number;
  vibrationCritical: number;
  temperatureWarning: number;
  temperatureCritical: number;
  pressureWarning: number;
  pressureCritical: number;
};

const DEFAULT_THRESHOLDS: Thresholds = {
  vibrationWarning: 0.5,
  vibrationCritical: 1.0,
  temperatureWarning: 70,
  temperatureCritical: 90,
  pressureWarning: 4.5,
  pressureCritical: 6,
};

async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(`API request failed: ${response.status}`);
  }
  return response.json() as Promise<T>;
}

function fmt(value?: number, digits = 2): string {
  return value === undefined || !Number.isFinite(value)
    ? "—"
    : value.toFixed(digits);
}

function fmtTime(value?: string): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "—"
    : date.toLocaleString();
}

function fmtClock(value?: string): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "—"
    : date.toLocaleTimeString();
}

function downloadCSV(machine: Machine) {
  const headers = [
    "machine_id",
    "machine_type",
    "timestamp_utc",
    "vibration_rms_g",
    "temperature_c",
    "pressure_bar",
    "motor_current_a",
    "rotational_speed_rpm",
    "operating_status",
  ];

  const escapeCSV = (value: unknown) =>
    `"${String(value ?? "").replace(/"/g, '""')}"`;

  const rows = machine.history.map((r) =>
    [
      r.machine_id,
      r.machine_type,
      r.timestamp,
      r.vibration_rms_g,
      r.temperature_c,
      r.pressure_bar,
      r.motor_current_a,
      r.rotational_speed_rpm,
      r.operating_status,
    ].map(escapeCSV).join(",")
  );

  const content = [headers.join(","), ...rows].join("\r\n");
  const blob = new Blob(["\uFEFF", content], {
    type: "text/csv;charset=utf-8;",
  });

  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${machine.id}_telemetry.csv`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function statusClass(value: string) {
  if (value === "RUNNING" || value === "NORMAL") return "status-green";
  if (value === "IDLE" || value === "WARNING") return "status-amber";
  if (value === "STOPPED" || value === "CRITICAL") return "status-red";
  return "status-neutral";
}

function Status({ value }: { value: string }) {
  return (
    <span className={`status-pill ${statusClass(value)}`}>
      <span className="status-dot" />
      {value}
    </span>
  );
}

function Card({
  icon: Icon,
  label,
  value,
  note,
}: {
  icon: typeof Activity;
  label: string;
  value: string | number;
  note: string;
}) {
  return (
    <div className="stat-card">
      <div className="stat-icon"><Icon size={17} /></div>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      <div className="muted small" style={{ marginTop: 9 }}>{note}</div>
    </div>
  );
}

function evaluateMachine(machine: Machine, thresholds: Thresholds) {
  const r = machine.latest;

  if (!r) {
    return {
      level: "UNKNOWN",
      reasons: ["No sensor readings available"],
    };
  }

  const reasons: string[] = [];
  let level = "NORMAL";

  const check = (
    name: string,
    value: number,
    warning: number,
    critical: number
  ) => {
    if (value >= critical) {
      reasons.push(`${name} exceeds configured critical threshold`);
      level = "CRITICAL";
    } else if (value >= warning) {
      reasons.push(`${name} exceeds configured warning threshold`);
      if (level !== "CRITICAL") level = "WARNING";
    }
  };

  check("Vibration", r.vibration_rms_g,
    thresholds.vibrationWarning, thresholds.vibrationCritical);
  check("Temperature", r.temperature_c,
    thresholds.temperatureWarning, thresholds.temperatureCritical);
  check("Pressure", r.pressure_bar,
    thresholds.pressureWarning, thresholds.pressureCritical);

  if (!reasons.length) reasons.push("No configured threshold exceeded");

  return { level, reasons };
}

/* Explicit chart width: no ResponsiveContainer dependency. */
function ChartPanel({
  title,
  subtitle,
  data,
  dataKey,
  label,
  color,
  unit,
  threshold,
  digits = 2,
}: {
  title: string;
  subtitle: string;
  data: Array<Record<string, string | number>>;
  dataKey: string;
  label: string;
  color: string;
  unit: string;
  threshold?: number;
  digits?: number;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;

    const measure = () => {
      const nextWidth = Math.floor(
        element.getBoundingClientRect().width
      );
      if (nextWidth > 0) setWidth(nextWidth);
    };

    measure();

    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", measure);
      return () => window.removeEventListener("resize", measure);
    }

    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return (
    <section className="panel" style={{ minWidth: 0 }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">{title}</div>
          <div className="muted small" style={{ marginTop: 5 }}>
            {subtitle}
          </div>
        </div>
        <Activity size={17} color={color} />
      </div>

      <div
        ref={containerRef}
        className="panel-body"
        style={{
          width: "100%",
          minWidth: 0,
          height: 330,
          overflow: "hidden",
        }}
      >
        {!data.length ? (
          <div className="empty-state">No historical readings available.</div>
        ) : width <= 0 ? (
          <div className="empty-state">Preparing chart...</div>
        ) : (
          <AreaChart
            width={width}
            height={280}
            data={data}
            margin={{ top: 15, right: 12, left: 0, bottom: 5 }}
          >
            <defs>
              <linearGradient id={`fill-${dataKey}-${title.replace(/\W/g, "")}`}
                x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={color} stopOpacity={0.3} />
                <stop offset="95%" stopColor={color} stopOpacity={0.02} />
              </linearGradient>
            </defs>

            <CartesianGrid stroke="#263641" strokeDasharray="3 5" />

            <XAxis
              dataKey="timeLabel"
              stroke="#8295a3"
              tick={{ fontSize: 10 }}
              minTickGap={25}
            />

            <YAxis stroke="#8295a3" tick={{ fontSize: 10 }} width={45} />

            <Tooltip
              wrapperStyle={{ zIndex: 20, outline: "none" }}
              contentStyle={{
                background: "#101923",
                border: "1px solid #2a3a47",
                borderRadius: 8,
                color: "#e5edf3",
                maxWidth: 240,
                whiteSpace: "normal",
              }}
              labelStyle={{ color: "#9db0bd" }}
              labelFormatter={(value, payload) => {
                const timestamp = payload?.[0]?.payload?.timestamp;
                return timestamp ? fmtTime(String(timestamp)) : String(value);
              }}
              formatter={(value) => [
                `${Number(value).toFixed(digits)} ${unit}`,
                label,
              ]}
            />

            {threshold !== undefined && (
              <ReferenceLine
                y={threshold}
                stroke="#f0b65c"
                strokeDasharray="5 5"
                label={{
                  value: "Warning",
                  fill: "#f0b65c",
                  fontSize: 10,
                }}
              />
            )}

            <Area
              type="monotone"
              dataKey={dataKey}
              name={label}
              stroke={color}
              strokeWidth={2.5}
              fill={`url(#fill-${dataKey}-${title.replace(/\W/g, "")})`}
              dot={false}
              activeDot={{ r: 5 }}
              isAnimationActive={false}
              connectNulls={false}
            />
          </AreaChart>
        )}
      </div>
    </section>
  );
}

function makeChartData(history: Reading[]) {
  return [...history]
    .sort(
      (a, b) =>
        new Date(a.timestamp).getTime() -
        new Date(b.timestamp).getTime()
    )
    .map((r, index) => ({
      index: index + 1,
      timeLabel: fmtClock(r.timestamp),
      timestamp: r.timestamp,
      vibration: r.vibration_rms_g,
      temperature: r.temperature_c,
      pressure: r.pressure_bar,
      current: r.motor_current_a,
      rpm: r.rotational_speed_rpm,
    }));
}

/* Individual machine page. */
function MachineDetail({
  machine,
  thresholds,
  onBack,
  onSettings,
}: {
  machine: Machine;
  thresholds: Thresholds;
  onBack: () => void;
  onSettings: () => void;
}) {
  const r = machine.latest;
  const condition = evaluateMachine(machine, thresholds);
  const chartData = makeChartData(machine.history);

  const values = [
    { icon: Activity, label: "VIBRATION RMS", value: `${fmt(r?.vibration_rms_g, 3)} g` },
    { icon: Thermometer, label: "TEMPERATURE", value: `${fmt(r?.temperature_c)} °C` },
    { icon: Gauge, label: "PRESSURE", value: `${fmt(r?.pressure_bar)} bar` },
    { icon: Zap, label: "MOTOR CURRENT", value: `${fmt(r?.motor_current_a)} A` },
    { icon: Waves, label: "ROTATIONAL SPEED", value: `${fmt(r?.rotational_speed_rpm, 0)} RPM` },
    { icon: Database, label: "LOADED READINGS", value: String(machine.history.length) },
  ];

  return (
    <div style={{ marginTop: 25 }}>
      <div style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        flexWrap: "wrap",
        gap: 12,
      }}>
        <button className="action-button" onClick={onBack}>
          <ArrowLeft size={15} /> Back to Fleet
        </button>

        <button
          className="action-button"
          onClick={() => downloadCSV(machine)}
          disabled={!machine.history.length}
        >
          <Download size={15} /> Export machine CSV
        </button>
      </div>

      <div style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        flexWrap: "wrap",
        gap: 15,
        marginTop: 25,
      }}>
        <div>
          <div className="eyebrow">ASSET INTELLIGENCE / MACHINE DETAIL</div>
          <h1 className="page-title">{machine.id}</h1>
          <p className="muted small">
            {r?.machine_type ?? "Industrial asset"}
          </p>
        </div>

        <div style={{ display: "flex", gap: 9, flexWrap: "wrap" }}>
          <Status value={r?.operating_status ?? "UNKNOWN"} />
          <Status value={condition.level} />
        </div>
      </div>

      <div className="stat-grid">
        {values.map(({ icon, label, value }) => (
          <Card
            key={label}
            icon={icon}
            label={label}
            value={value}
            note="Latest available machine data"
          />
        ))}
      </div>

      <section className="panel" style={{ marginTop: 18 }}>
        <div className="panel-header">
          <div>
            <div className="panel-title">Machine condition assessment</div>
            <div className="muted small" style={{ marginTop: 5 }}>
              Configurable demonstration rules
            </div>
          </div>
          <Status value={condition.level} />
        </div>

        <div className="panel-body">
          {condition.reasons.map((reason) => (
            <div className="model-row" key={reason}>
              <span className="small">{reason}</span>
            </div>
          ))}

          <button
            className="action-button"
            style={{ marginTop: 15 }}
            onClick={onSettings}
          >
            <Settings2 size={14} /> Configure thresholds
          </button>

          <p className="muted small" style={{ lineHeight: 1.8, marginTop: 14 }}>
            These thresholds are illustrative demonstration rules, not validated
            engineering safety limits or trained AI fault predictions.
          </p>
        </div>
      </section>

      <div style={{ marginTop: 22 }}>
        <div className="eyebrow" style={{ marginBottom: 13 }}>
          MACHINE-SPECIFIC HISTORICAL SENSOR ANALYSIS
        </div>

        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))",
          gap: 18,
        }}>
          <ChartPanel
            title="Vibration analysis"
            subtitle="Vibration RMS · g"
            data={chartData}
            dataKey="vibration"
            label="Vibration"
            color="#45c8df"
            unit="g"
            threshold={thresholds.vibrationWarning}
            digits={3}
          />

          <ChartPanel
            title="Thermal monitoring"
            subtitle="Motor temperature · °C"
            data={chartData}
            dataKey="temperature"
            label="Temperature"
            color="#f0b65c"
            unit="°C"
            threshold={thresholds.temperatureWarning}
          />

          <ChartPanel
            title="Pressure monitoring"
            subtitle="Operating pressure · bar"
            data={chartData}
            dataKey="pressure"
            label="Pressure"
            color="#39c995"
            unit="bar"
            threshold={thresholds.pressureWarning}
          />

          <ChartPanel
            title="Electrical monitoring"
            subtitle="Motor current · A"
            data={chartData}
            dataKey="current"
            label="Motor current"
            color="#a78bfa"
            unit="A"
          />
        </div>
      </div>

      <section className="panel" style={{ marginTop: 18 }}>
        <div className="panel-header">
          <div className="panel-title">Recent machine observations</div>
          <span className="status-pill status-neutral">
            {machine.history.length} LOADED
          </span>
        </div>

        <div className="panel-body" style={{ overflowX: "auto" }}>
          <table style={{
            width: "100%",
            borderCollapse: "collapse",
            minWidth: 650,
            fontSize: 12,
          }}>
            <thead>
              <tr style={{ color: "#8295a3", textAlign: "left" }}>
                {["Timestamp (UTC)", "Vibration (g)", "Temperature (°C)",
                  "Pressure (bar)", "Current (A)", "Status"].map((item) => (
                  <th key={item} style={{ padding: 10, borderBottom: "1px solid var(--border)" }}>
                    {item}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[...machine.history].reverse().slice(0, 20).map((item, index) => (
                <tr key={`${item.timestamp}-${index}`}>
                  <td style={{ padding: 10, borderBottom: "1px solid var(--border)" }}>
                    {fmtTime(item.timestamp)}
                  </td>
                  <td style={{ padding: 10 }}>{fmt(item.vibration_rms_g, 3)}</td>
                  <td style={{ padding: 10 }}>{fmt(item.temperature_c)}</td>
                  <td style={{ padding: 10 }}>{fmt(item.pressure_bar)}</td>
                  <td style={{ padding: 10 }}>{fmt(item.motor_current_a)}</td>
                  <td style={{ padding: 10 }}><Status value={item.operating_status} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="muted small" style={{ marginTop: 12, lineHeight: 1.8 }}>
        CSV export contains the readings currently loaded by the dashboard.
        It does not represent the complete database history unless all records
        have been retrieved from the backend.
      </div>
    </div>
  );
}

export default function Home() {
  const [section, setSection] = useState<Section>("overview");
  const [health, setHealth] = useState<{
    status: string;
    project?: string;
    version?: string;
  } | null>(null);

  const [models, setModels] = useState<Array<{
    name: string;
    task: string;
    dataset: string;
    available: boolean;
  }>>([]);

  const [machineIds, setMachineIds] = useState<string[]>([]);
  const [readings, setReadings] = useState<Record<string, Reading[]>>({});
  const [selectedMachineId, setSelectedMachineId] = useState<string | null>(null);
  const [thresholds, setThresholds] = useState<Thresholds>(DEFAULT_THRESHOLDS);
  const [showSettings, setShowSettings] = useState(false);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [assetSearch, setAssetSearch] = useState("");

  const refresh = useCallback(async (initial = false) => {
    if (initial) setLoading(true);
    else setRefreshing(true);

    try {
      const [h, m, machineResponse] = await Promise.all([
        apiGet<{ status: string; project?: string; version?: string }>("/health"),
        apiGet<{ models: typeof models }>("/models"),
        apiGet<{ machines: string[] }>("/industrial/machines"),
      ]);

      setHealth(h);
      setModels(m.models ?? []);

      const ids = machineResponse.machines ?? [];
      setMachineIds(ids);

      const entries = await Promise.all(
        ids.map(async (id) => {
          try {
            const result = await apiGet<{ readings: Reading[] }>(
              `/industrial/machines/${encodeURIComponent(id)}/readings?limit=100`
            );

            return [id, result.readings ?? []] as const;
          } catch {
            return [id, []] as const;
          }
        })
      );

      setReadings(Object.fromEntries(entries));
      setError(null);
      setLastUpdated(new Date().toISOString());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Backend connection failed.");
      setHealth(null);
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void refresh(true);
    const timer = window.setInterval(() => void refresh(false), 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const machines = useMemo<Machine[]>(() =>
    machineIds.map((id) => {
      const history = [...(readings[id] ?? [])].sort(
        (a, b) =>
          new Date(a.timestamp).getTime() -
          new Date(b.timestamp).getTime()
      );

      return {
        id,
        history,
        latest: history.length ? history[history.length - 1] : undefined,
      };
    }).sort((a, b) => a.id.localeCompare(b.id)),
    [machineIds, readings]
  );

  const selectedMachine = machines.find((m) => m.id === selectedMachineId);
  const allReadings = machines.flatMap((m) => m.history);
  const totalReadings = allReadings.length;

  const running = machines.filter(
    (m) => m.latest?.operating_status === "RUNNING"
  ).length;

  const assessments = machines.map((machine) => ({
    machine,
    condition: evaluateMachine(machine, thresholds),
  }));

  const warnings = assessments.filter(
    (x) => x.condition.level === "WARNING"
  ).length;

  const critical = assessments.filter(
    (x) => x.condition.level === "CRITICAL"
  ).length;

  const normal = assessments.filter(
    (x) => x.condition.level === "NORMAL"
  ).length;

  const connected = health?.status === "healthy";
  const connectionClass = connected
    ? "status-green"
    : error ? "status-red" : "status-neutral";

  const filteredMachines = machines.filter((machine) => {
    const query = assetSearch.trim().toLowerCase();
    return (
      !query ||
      machine.id.toLowerCase().includes(query) ||
      (machine.latest?.machine_type ?? "").toLowerCase().includes(query)
    );
  });

  const fleetTrend = [...allReadings]
    .sort(
      (a, b) =>
        new Date(a.timestamp).getTime() -
        new Date(b.timestamp).getTime()
    )
    .slice(-50)
    .map((r, index) => ({
      index: index + 1,
      timeLabel: fmtClock(r.timestamp),
      timestamp: r.timestamp,
      vibration: r.vibration_rms_g,
      temperature: r.temperature_c,
      pressure: r.pressure_bar,
      current: r.motor_current_a,
    }));

  const nav: [string, string, typeof Activity][] = [
    ["overview", "Fleet overview", LayoutDashboard],
    ["analytics", "Fleet analytics", Activity],
    ["assets", "Asset registry", Cpu],
    ["telemetry", "Live telemetry", Waves],
    ["predictive", "Predictive maintenance", Gauge],
    ["diagnostics", "Fault & anomaly AI", BrainCircuit],
    ["models", "Model intelligence", ShieldCheck],
    ["alerts", "Alert centre", AlertTriangle],
    ["connectivity", "Connectivity", Radio],
  ];

  const pageInfo: Record<Section, {
    eyebrow: string;
    title: string;
    description: string;
  }> = {
    overview: {
      eyebrow: "OPERATIONS / OVERVIEW",
      title: "Fleet Command Centre",
      description: "Unified operational visibility across connected industrial assets.",
    },
    analytics: {
      eyebrow: "INDUSTRIAL INTELLIGENCE / ANALYTICS",
      title: "Fleet Analytics",
      description: "Multi-sensor performance analysis across registered industrial assets.",
    },
    assets: {
      eyebrow: "OPERATIONS / ASSETS",
      title: "Asset Registry",
      description: "Registered industrial machines and their latest sensor information.",
    },
    telemetry: {
      eyebrow: "OPERATIONS / TELEMETRY",
      title: "Live Telemetry",
      description: "Sensor readings received through the industrial ingestion API.",
    },
    alerts: {
      eyebrow: "OPERATIONS / ALERTS",
      title: "Condition & Alert Centre",
      description: "Machine conditions assessed against configurable demonstration thresholds.",
    },
    connectivity: {
      eyebrow: "INFRASTRUCTURE",
      title: "Industrial Connectivity",
      description: "Backend health and industrial integration evidence.",
    },
    models: {
      eyebrow: "AI INTELLIGENCE / MODELS",
      title: "Model Intelligence",
      description: "Registered machine learning inference models.",
    },
  };

  function go(next: string) {
    if (next === "predictive" || next === "diagnostics") {
      window.location.href = next === "predictive"
        ? "/predictive"
        : "/diagnostics";
      return;
    }

    setSection(next as Section);
    setSelectedMachineId(null);
    setMobileNavOpen(false);
  }

  function thresholdEditor() {
    return (
      <section className="panel" style={{ marginTop: 18 }}>
        <div className="panel-header">
          <div>
            <div className="panel-title">Condition threshold configuration</div>
            <div className="muted small" style={{ marginTop: 5 }}>
              Demonstration rules applied in this browser session
            </div>
          </div>
          <Settings2 size={17} color="#45c8df" />
        </div>

        <div className="panel-body">
          {([
            ["Vibration warning (g)", "vibrationWarning", "vibrationCritical"],
            ["Temperature warning (°C)", "temperatureWarning", "temperatureCritical"],
            ["Pressure warning (bar)", "pressureWarning", "pressureCritical"],
          ] as const).map(([label, warningKey, criticalKey]) => (
            <div key={warningKey} className="model-row" style={{ flexWrap: "wrap" }}>
              <div style={{ minWidth: 150 }}>
                <div className="small">{label}</div>
                <div className="muted small" style={{ marginTop: 5 }}>
                  Warning / Critical
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <input
                  aria-label={`${label} warning value`}
                  type="number"
                  step="0.1"
                  value={thresholds[warningKey]}
                  onChange={(e) => setThresholds((old) => ({
                    ...old,
                    [warningKey]: Math.max(
                      0,
                      Math.min(Number(e.target.value), old[criticalKey] - 0.1)
                    ),
                  }))}
                  style={{
                    width: 90,
                    padding: 9,
                    borderRadius: 7,
                    border: "1px solid var(--border)",
                    background: "#0c131b",
                    color: "white",
                  }}
                />

                <span className="muted small">/</span>

                <input
                  aria-label={`${label} critical value`}
                  type="number"
                  step="0.1"
                  value={thresholds[criticalKey]}
                  onChange={(e) => setThresholds((old) => ({
                    ...old,
                    [criticalKey]: Math.max(
                      Number(e.target.value), old[warningKey] + 0.1
                    ),
                  }))}
                  style={{
                    width: 90,
                    padding: 9,
                    borderRadius: 7,
                    border: "1px solid var(--border)",
                    background: "#0c131b",
                    color: "white",
                  }}
                />
              </div>
            </div>
          ))}

          <button
            className="action-button"
            style={{ marginTop: 15 }}
            onClick={() => setThresholds(DEFAULT_THRESHOLDS)}
          >
            Reset demonstration thresholds
          </button>

          <p className="muted small" style={{ lineHeight: 1.8, marginTop: 14 }}>
            Thresholds are illustrative settings, not validated engineering
            safety limits. Changes are held in browser memory.
          </p>
        </div>
      </section>
    );
  }

  return (
    <div className="dashboard-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Activity size={21} /></div>
          <div>
            <div className="brand-name">ASSET INTELLIGENCE</div>
            <div className="brand-subtitle">INDUSTRIAL AI PLATFORM</div>
          </div>
        </div>

        <div className="nav-label">PLATFORM NAVIGATION</div>

        {nav.map(([key, label, Icon]) => (
          <button
            key={key}
            className={`nav-item ${section === key && !selectedMachineId ? "active" : ""}`}
            onClick={() => go(key)}
          >
            <Icon size={16} />
            {label}
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="eyebrow">PLATFORM STATUS</div>
          <div style={{ marginTop: 12 }}>
            <span className={`status-pill ${connectionClass}`}>
              <span className="status-dot" />
              {connected ? "API CONNECTED" : error ? "API OFFLINE" : "CHECKING"}
            </span>
          </div>
          <div className="muted small" style={{ marginTop: 11 }}>
            Asset Health Intelligence
          </div>
          <div className="muted small" style={{ marginTop: 4 }}>
            Platform v1.0
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <button
              className="action-button mobile-menu"
              onClick={() => setMobileNavOpen(!mobileNavOpen)}
              aria-label="Toggle navigation"
            >
              {mobileNavOpen ? <X size={16} /> : <Menu size={16} />}
            </button>
            <div className="muted small">
              INDUSTRIAL AI <ChevronRight size={12} style={{ display: "inline" }} /> CONTROL CENTRE
            </div>
          </div>

          <div className="topbar-right">
            <span className={`status-pill ${connectionClass}`}>
              <span className="status-dot" />
              {connected ? "SYSTEM ONLINE" : error ? "API OFFLINE" : "CHECKING"}
            </span>

            <button
              className="action-button"
              onClick={() => void refresh(false)}
              disabled={refreshing}
            >
              <RefreshCw size={14} />
              <span className="small">{refreshing ? "Refreshing" : "Refresh"}</span>
            </button>
          </div>
        </header>

        {mobileNavOpen && (
          <div style={{
            padding: 12,
            display: "grid",
            gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
            gap: 7,
            borderBottom: "1px solid var(--border)",
            background: "#0b141d",
          }}>
            {nav.map(([key, label, Icon]) => (
              <button
                key={key}
                className={`nav-item ${section === key ? "active" : ""}`}
                onClick={() => go(key)}
              >
                <Icon size={15} />
                {label}
              </button>
            ))}
          </div>
        )}

        <div className="content">
          {selectedMachine ? (
            <MachineDetail
              machine={selectedMachine}
              thresholds={thresholds}
              onBack={() => setSelectedMachineId(null)}
              onSettings={() => setShowSettings(true)}
            />
          ) : (
            <>
              <div style={{
                display: "flex",
                justifyContent: "space-between",
                gap: 15,
                flexWrap: "wrap",
              }}>
                <div>
                  <div className="eyebrow">{pageInfo[section].eyebrow}</div>
                  <h1 className="page-title">{pageInfo[section].title}</h1>
                  <p className="muted small">{pageInfo[section].description}</p>
                </div>

                <div className="muted small" style={{ textAlign: "right" }}>
                  <div>DATA REFRESH: 5 SECONDS</div>
                  <div style={{ marginTop: 6 }}>
                    Last update: {fmtClock(lastUpdated ?? undefined)}
                  </div>
                </div>
              </div>

              {error && (
                <div className="panel" style={{ marginTop: 20, padding: 15, color: "var(--red)" }}>
                  Backend connection issue: {error}
                </div>
              )}

              {showSettings && thresholdEditor()}

              {/* OVERVIEW */}
              {section === "overview" && (
                <>
                  <div className="stat-grid">
                    <Card icon={Cpu} label="REGISTERED ASSETS" value={machines.length} note="Machines reported by API" />
                    <Card icon={CheckCircle2} label="RUNNING MACHINES" value={running} note="Latest reported operating status" />
                    <Card icon={AlertTriangle} label="CONDITION WARNINGS" value={warnings + critical} note={`${warnings} warning · ${critical} critical by demo rules`} />
                    <Card icon={Activity} label="LOADED READINGS" value={totalReadings} note="Up to 100 readings per asset" />
                  </div>

                  <div className="two-column">
                    <ChartPanel
                      title="Fleet vibration activity"
                      subtitle="Recent observations from the loaded fleet"
                      data={fleetTrend}
                      dataKey="vibration"
                      label="Vibration RMS"
                      color="#45c8df"
                      unit="g"
                      digits={3}
                    />

                    <section className="panel">
                      <div className="panel-header">
                        <div className="panel-title">AI platform intelligence</div>
                        <BrainCircuit color="#45c8df" size={18} />
                      </div>

                      <div className="panel-body">
                        {[
                          ["RUL prediction", "NASA C-MAPSS FD001", "/predictive"],
                          ["Anomaly detection", "Paderborn bearing dataset", "/diagnostics"],
                          ["Fault diagnosis", "Paderborn bearing dataset", "/diagnostics"],
                        ].map(([name, dataset, href]) => (
                          <div className="model-row" key={name}>
                            <div>
                              <div className="small">{name}</div>
                              <div className="muted small" style={{ marginTop: 5 }}>{dataset}</div>
                            </div>
                            <Link href={href} className="status-pill status-green">
                              AVAILABLE
                            </Link>
                          </div>
                        ))}

                        <button className="action-button" style={{ marginTop: 15 }} onClick={() => go("models")}>
                          Explore models <ChevronRight size={14} />
                        </button>
                      </div>
                    </section>
                  </div>

                  <section className="panel" style={{ marginTop: 18 }}>
                    <div className="panel-header">
                      <div>
                        <div className="panel-title">Industrial asset fleet</div>
                        <div className="muted small" style={{ marginTop: 5 }}>
                          Select a machine to inspect its health and telemetry
                        </div>
                      </div>
                      <button className="action-button" onClick={() => go("assets")}>
                        View all <ChevronRight size={14} />
                      </button>
                    </div>

                    {machines.length ? machines.slice(0, 6).map((machine) => (
                      <div className="machine-row" key={machine.id}>
                        <div>
                          <button
                            className="machine-id"
                            style={{ background: "none", border: 0, padding: 0, textAlign: "left" }}
                            onClick={() => setSelectedMachineId(machine.id)}
                          >
                            {machine.id} →
                          </button>
                          <div className="muted small" style={{ marginTop: 5 }}>
                            {machine.latest?.machine_type ?? "Industrial asset"}
                          </div>
                        </div>

                        <div>
                          <div className="metric-label">VIBRATION</div>
                          <div className="metric-value">{fmt(machine.latest?.vibration_rms_g, 3)} g</div>
                        </div>

                        <div>
                          <div className="metric-label">TEMPERATURE</div>
                          <div className="metric-value">{fmt(machine.latest?.temperature_c)} °C</div>
                        </div>

                        <div>
                          <div className="metric-label">CONDITION</div>
                          <ConditionBadge level={evaluateMachine(machine, thresholds).level} />
                        </div>

                        <Status value={machine.latest?.operating_status ?? "UNKNOWN"} />
                      </div>
                    )) : (
                      <div className="empty-state">
                        {loading ? "Loading machines..." : "No registered machines. Send simulator readings to begin."}
                      </div>
                    )}
                  </section>

                  <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 18 }}>
                    <button className="action-button" onClick={() => go("analytics")}>
                      Open Fleet Analytics <ChevronRight size={14} />
                    </button>
                  </div>
                </>
              )}

              {/* FLEET ANALYTICS */}
              {section === "analytics" && (
                <>
                  <div className="stat-grid">
                    <Card icon={Activity} label="LOADED READINGS" value={totalReadings} note="Available sensor observations" />
                    <Card
                      icon={Thermometer}
                      label="AVERAGE TEMPERATURE"
                      value={totalReadings ? `${fmt(allReadings.reduce((s, r) => s + r.temperature_c, 0) / totalReadings)} °C` : "—"}
                      note="Across loaded readings"
                    />
                    <Card
                      icon={Gauge}
                      label="AVERAGE PRESSURE"
                      value={totalReadings ? `${fmt(allReadings.reduce((s, r) => s + r.pressure_bar, 0) / totalReadings)} bar` : "—"}
                      note="Across loaded readings"
                    />
                    <Card
                      icon={Zap}
                      label="AVERAGE MOTOR CURRENT"
                      value={totalReadings ? `${fmt(allReadings.reduce((s, r) => s + r.motor_current_a, 0) / totalReadings)} A` : "—"}
                      note="Across loaded readings"
                    />
                  </div>

                  <div style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))",
                    gap: 18,
                    marginTop: 20,
                  }}>
                    <ChartPanel title="Vibration analytics" subtitle="Mechanical vibration · RMS" data={fleetTrend} dataKey="vibration" label="Vibration RMS" color="#45c8df" unit="g" threshold={thresholds.vibrationWarning} digits={3} />
                    <ChartPanel title="Thermal analytics" subtitle="Motor operating temperature" data={fleetTrend} dataKey="temperature" label="Temperature" color="#f0b65c" unit="°C" threshold={thresholds.temperatureWarning} />
                    <ChartPanel title="Pressure analytics" subtitle="Operating pressure" data={fleetTrend} dataKey="pressure" label="Pressure" color="#39c995" unit="bar" threshold={thresholds.pressureWarning} />
                    <ChartPanel title="Electrical analytics" subtitle="Motor electrical current" data={fleetTrend} dataKey="current" label="Motor current" color="#a78bfa" unit="A" />
                  </div>

                  <section className="panel" style={{ marginTop: 20 }}>
                    <div className="panel-header">
                      <div>
                        <div className="panel-title">Fleet machine comparison</div>
                        <div className="muted small" style={{ marginTop: 5 }}>
                          Latest available measurement per asset
                        </div>
                      </div>
                      <Activity size={18} color="#45c8df" />
                    </div>

                    {machines.map((machine) => (
                      <div className="machine-row" key={machine.id}>
                        <div>
                          <button className="machine-id" style={{ background: "none", border: 0, padding: 0 }} onClick={() => setSelectedMachineId(machine.id)}>
                            {machine.id} →
                          </button>
                          <div className="muted small">{machine.latest?.machine_type}</div>
                        </div>
                        <div>
                          <div className="metric-label">VIBRATION</div>
                          <div className="metric-value">{fmt(machine.latest?.vibration_rms_g, 3)} g</div>
                        </div>
                        <div>
                          <div className="metric-label">TEMPERATURE</div>
                          <div className="metric-value">{fmt(machine.latest?.temperature_c)} °C</div>
                        </div>
                        <div>
                          <div className="metric-label">PRESSURE</div>
                          <div className="metric-value">{fmt(machine.latest?.pressure_bar)} bar</div>
                        </div>
                        <div>
                          <div className="metric-label">CURRENT</div>
                          <div className="metric-value">{fmt(machine.latest?.motor_current_a)} A</div>
                        </div>
                        <Status value={evaluateMachine(machine, thresholds).level} />
                      </div>
                    ))}

                    {!machines.length && <div className="empty-state">No machine data available.</div>}
                  </section>

                  <section className="panel" style={{ marginTop: 18 }}>
                    <div className="panel-header">
                      <div className="panel-title">Analytics methodology</div>
                      <ShieldCheck size={18} color="#45c8df" />
                    </div>
                    <div className="panel-body">
                      <div className="model-row">
                        <span className="small">Data source</span>
                        <span className="muted small">FastAPI industrial readings endpoint</span>
                      </div>
                      <div className="model-row">
                        <span className="small">Observation window</span>
                        <span className="muted small">Latest 100 readings per asset</span>
                      </div>
                      <div className="model-row">
                        <span className="small">Fleet trend</span>
                        <span className="muted small">Latest 50 observations across loaded assets</span>
                      </div>
                      <div className="model-row">
                        <span className="small">Refresh interval</span>
                        <span className="muted small">5-second HTTP polling</span>
                      </div>
                      <p className="muted small" style={{ lineHeight: 1.8, marginTop: 14 }}>
                        Fleet trends are descriptive and combine observations from multiple assets.
                        Individual machine detail views should be used for machine-specific temporal
                        interpretation. These plots do not establish predictive accuracy or safety.
                      </p>
                    </div>
                  </section>
                </>
              )}

              {/* ASSET REGISTRY */}
              {section === "assets" && (
                <section className="panel" style={{ marginTop: 22 }}>
                  <div className="panel-header">
                    <div className="panel-title">Registered assets</div>
                    <span className="status-pill status-neutral">{machines.length} MACHINES</span>
                  </div>

                  <div className="panel-body">
                    <div style={{ position: "relative", maxWidth: 420 }}>
                      <Search size={16} style={{
                        position: "absolute",
                        left: 12,
                        top: "50%",
                        transform: "translateY(-50%)",
                        color: "#8295a3",
                      }} />
                      <input
                        value={assetSearch}
                        onChange={(e) => setAssetSearch(e.target.value)}
                        placeholder="Search machine ID or type..."
                        aria-label="Search assets"
                        style={{
                          width: "100%",
                          padding: "11px 12px 11px 38px",
                          borderRadius: 8,
                          border: "1px solid var(--border)",
                          background: "#0c131b",
                          color: "white",
                        }}
                      />
                    </div>
                  </div>

                  {filteredMachines.map((machine) => (
                    <div className="machine-row" key={machine.id}>
                      <div>
                        <button className="machine-id" style={{ background: "none", border: 0, padding: 0 }} onClick={() => setSelectedMachineId(machine.id)}>
                          {machine.id} →
                        </button>
                        <div className="muted small">{machine.latest?.machine_type}</div>
                      </div>
                      <div>
                        <div className="metric-label">VIBRATION</div>
                        <div className="metric-value">{fmt(machine.latest?.vibration_rms_g, 3)} g</div>
                      </div>
                      <div>
                        <div className="metric-label">TEMPERATURE</div>
                        <div className="metric-value">{fmt(machine.latest?.temperature_c)} °C</div>
                      </div>
                      <div>
                        <div className="metric-label">CONDITION</div>
                        <Status value={evaluateMachine(machine, thresholds).level} />
                      </div>
                      <Status value={machine.latest?.operating_status ?? "UNKNOWN"} />
                    </div>
                  ))}

                  {!filteredMachines.length && (
                    <div className="empty-state">
                      {machines.length ? "No assets match your search." : "No machines found."}
                    </div>
                  )}
                </section>
              )}

              {/* TELEMETRY */}
              {section === "telemetry" && (
                <>
                  <div className="stat-grid">
                    <Card icon={Waves} label="LOADED READINGS" value={totalReadings} note="Up to 100 readings per asset" />
                    <Card icon={Thermometer} label="AVERAGE TEMPERATURE" value={totalReadings ? `${fmt(allReadings.reduce((s, r) => s + r.temperature_c, 0) / totalReadings)} °C` : "—"} note="Across loaded readings" />
                    <Card icon={Activity} label="AVERAGE VIBRATION" value={totalReadings ? `${fmt(allReadings.reduce((s, r) => s + r.vibration_rms_g, 0) / totalReadings, 3)} g` : "—"} note="Across loaded readings" />
                    <Card icon={Zap} label="AVERAGE CURRENT" value={totalReadings ? `${fmt(allReadings.reduce((s, r) => s + r.motor_current_a, 0) / totalReadings)} A` : "—"} note="Across loaded readings" />
                  </div>

                  <div style={{ display: "grid", gap: 18, marginTop: 18 }}>
                    <ChartPanel title="Vibration trend" subtitle="Vibration RMS" data={fleetTrend} dataKey="vibration" label="Vibration" color="#45c8df" unit="g" digits={3} />
                    <ChartPanel title="Temperature trend" subtitle="Motor temperature" data={fleetTrend} dataKey="temperature" label="Temperature" color="#f0b65c" unit="°C" />
                    <ChartPanel title="Pressure trend" subtitle="Operating pressure" data={fleetTrend} dataKey="pressure" label="Pressure" color="#39c995" unit="bar" />
                    <ChartPanel title="Motor current trend" subtitle="Electrical current" data={fleetTrend} dataKey="current" label="Motor current" color="#a78bfa" unit="A" />
                  </div>

                  <p className="muted small" style={{ marginTop: 12, lineHeight: 1.8 }}>
                    The dashboard polls the API every five seconds. This is periodic HTTP polling,
                    not a WebSocket or guaranteed real-time stream.
                  </p>
                </>
              )}

              {/* ALERT CENTRE */}
              {section === "alerts" && (
                <>
                  <div className="stat-grid">
                    <Card icon={CheckCircle2} label="NORMAL" value={normal} note="No configured threshold exceeded" />
                    <Card icon={AlertTriangle} label="WARNING" value={warnings} note="Demonstration warning rules" />
                    <Card icon={AlertTriangle} label="CRITICAL" value={critical} note="Demonstration critical rules" />
                    <Card icon={Cpu} label="TOTAL ASSETS" value={machines.length} note="Currently registered" />
                  </div>

                  {thresholdEditor()}

                  <section className="panel" style={{ marginTop: 18 }}>
                    <div className="panel-header">
                      <div className="panel-title">Machine condition overview</div>
                    </div>

                    {assessments.map(({ machine, condition }) => (
                      <div className="machine-row" key={machine.id}>
                        <div className="machine-id">{machine.id}</div>
                        <div>
                          <div className="metric-label">VIBRATION</div>
                          <div className="metric-value">{fmt(machine.latest?.vibration_rms_g, 3)} g</div>
                        </div>
                        <div>
                          <div className="metric-label">TEMPERATURE</div>
                          <div className="metric-value">{fmt(machine.latest?.temperature_c)} °C</div>
                        </div>
                        <div>
                          <div className="metric-label">CONDITION</div>
                          <Status value={condition.level} />
                        </div>
                        <button className="action-button" onClick={() => setSelectedMachineId(machine.id)}>
                          Inspect
                        </button>
                      </div>
                    ))}

                    {!machines.length && <div className="empty-state">No assets to assess.</div>}
                  </section>

                  <p className="muted small" style={{ lineHeight: 1.8, marginTop: 15 }}>
                    Warning and critical classifications are produced by configurable demonstration
                    thresholds, not by the trained bearing or NASA models. They are not validated safety limits.
                  </p>
                </>
              )}

              {/* CONNECTIVITY */}
              {section === "connectivity" && (
                <div style={{ display: "grid", gap: 18, marginTop: 22 }}>
                  <section className="panel">
                    <div className="panel-header">
                      <div className="panel-title">Backend status</div>
                      <Server size={18} color="#45c8df" />
                    </div>

                    <div className="panel-body">
                      <div className="model-row">
                        <span className="muted small">FastAPI health endpoint</span>
                        <Status value={connected ? "HEALTHY" : error ? "UNAVAILABLE" : "CHECKING"} />
                      </div>
                      <div className="model-row">
                        <span className="muted small">API version</span>
                        <span className="small">{health?.version ?? "—"}</span>
                      </div>
                      <div className="model-row">
                        <span className="muted small">Project</span>
                        <span className="small">{health?.project ?? "—"}</span>
                      </div>
                      <div className="model-row">
                        <span className="muted small">Machine records</span>
                        <span className="small">{machines.length}</span>
                      </div>
                    </div>
                  </section>

                  <section className="panel">
                    <div className="panel-header">
                      <div className="panel-title">Industrial integration evidence</div>
                      <Radio size={18} color="#45c8df" />
                    </div>

                    <div className="panel-body">
                      {[
                        ["TimescaleDB", "Database-backed machine data store configured", "CONFIGURED"],
                        ["MQTT", "Local broker publish test completed", "TESTED"],
                        ["OPC UA", "Read test against simulated OPC UA server", "TESTED"],
                        ["Simulator / API ingestion", "Machine readings can be submitted through ingestion API", "IMPLEMENTED"],
                      ].map(([name, description, status]) => (
                        <div className="model-row" key={name}>
                          <div>
                            <div className="small">{name}</div>
                            <div className="muted small" style={{ marginTop: 4 }}>{description}</div>
                          </div>
                          <span className="status-pill status-neutral">{status}</span>
                        </div>
                      ))}

                      <p className="muted small" style={{ lineHeight: 1.8, marginTop: 15 }}>
                        These labels describe implementation and test evidence, not continuous service health.
                        The OPC UA test used a simulated server, not a physical PLC. MQTT publish success alone
                        does not confirm subscriber persistence.
                      </p>
                    </div>
                  </section>
                </div>
              )}

              {/* MODEL INTELLIGENCE */}
              {section === "models" && (
                <section className="panel" style={{ marginTop: 22 }}>
                  <div className="panel-header">
                    <div className="panel-title">Registered inference models</div>
                    <span className="status-pill status-green">
                      {models.filter((m) => m.available).length} AVAILABLE
                    </span>
                  </div>

                  {models.map((model, index) => (
                    <div className="model-row" key={`${model.name}-${index}`} style={{ padding: "17px 20px" }}>
                      <div>
                        <div className="small" style={{ fontWeight: 700 }}>{model.name}</div>
                        <div className="muted small" style={{ marginTop: 6 }}>{model.task}</div>
                        <div className="muted small" style={{ marginTop: 4 }}>{model.dataset}</div>
                      </div>
                      <span className={`status-pill ${model.available ? "status-green" : "status-neutral"}`}>
                        {model.available ? "AVAILABLE" : "UNAVAILABLE"}
                      </span>
                    </div>
                  ))}

                  {!models.length && (
                    <div className="empty-state">No model catalogue available.</div>
                  )}

                  <div className="panel-body" style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                    <Link href="/predictive" className="action-button">
                      Open RUL prediction <ChevronRight size={14} />
                    </Link>
                    <Link href="/diagnostics" className="action-button">
                      Open bearing diagnostics <ChevronRight size={14} />
                    </Link>
                  </div>
                </section>
              )}

              <footer className="muted small" style={{
                display: "flex",
                justifyContent: "space-between",
                flexWrap: "wrap",
                gap: 12,
                marginTop: 35,
                paddingTop: 18,
                borderTop: "1px solid var(--border)",
              }}>
                <span>ASSET HEALTH INTELLIGENCE · INDUSTRIAL AI</span>
                <span>PLATFORM INTERFACE</span>
              </footer>
            </>
          )}
        </div>
      </main>
    </div>
  );
}

/* Small reusable condition badge. */
function ConditionBadge({ level }: { level: string }) {
  return (
    <span className={`status-pill ${statusClass(level)}`}>
      <span className="status-dot" />
      {level}
    </span>
  );
}
