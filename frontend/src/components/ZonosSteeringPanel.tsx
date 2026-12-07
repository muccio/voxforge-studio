import React, { useEffect, useState } from "react";
import { AlertTriangle, ChevronDown, ChevronUp, Download, Loader2, RotateCcw } from "lucide-react";
import { api } from "../api";
import { ttsApi } from "../ttsApi";
import { ZonosControlDef, ZonosControls, ZonosControlsMeta } from "../ttsTypes";

export const DEFAULT_ZONOS_CONTROLS: ZonosControls = {
  speaker_mode: "embedding",
  decoder: "zac-keep2",
  controls: {},
  control_spans: [],
  accent: null,
  accent_strength: 1.0,
  steer_onset_seconds: 4.0,
  steer_ramp_seconds: 1.0,
  steer_hold: 0.35,
  controls_cfg_scale: 1.0,
  speaker_cfg_scale: 1.0,
  speaking_rate: 15.2,
  loudness: -20.0,
  fmax: 20000,
  top_p: 0.69,
  top_k: 80,
  repetition_penalty: 2.4,
  text_normalization: false,
};

interface ZonosSteeringPanelProps {
  value: ZonosControls;
  onChange: (next: ZonosControls) => void;
  onNotify: (msg: string) => void;
}

export const ZonosSteeringPanel: React.FC<ZonosSteeringPanelProps> = ({
  value,
  onChange,
  onNotify,
}) => {
  const [meta, setMeta] = useState<ZonosControlsMeta | null>(null);
  const [dlProgress, setDlProgress] = useState<number>(0);
  const [downloadingMissing, setDownloadingMissing] = useState<boolean>(false);
  const [openSec, setOpenSec] = useState<Record<string, boolean>>({
    cast: false,
    accent: false,
    emotions: false,
    acoustics: false,
  });

  const loadMeta = async () => {
    try {
      setMeta(await ttsApi.zonosControls());
    } catch {
      // keep existing meta
    }
  };

  useEffect(() => {
    loadMeta();
  }, []);

  useEffect(() => {
    if (!downloadingMissing) return;
    const es = api.subscribeModels((list) => {
      const z = list.find((m) => m.id === "zonos3_mini");
      if (!z) return;
      setDlProgress(z.progress);
      if (!z.downloading) {
        setDownloadingMissing(false);
        loadMeta();
        if (z.error) onNotify(`Errore download ZONOS3: ${z.error}`);
        else onNotify("File companion ZONOS3-Mini scaricati.");
      }
    });
    return () => es.close();
  }, [downloadingMissing]);

  const handleDownloadMissing = async () => {
    try {
      setDownloadingMissing(true);
      setDlProgress(2);
      await api.downloadMissingModel("zonos3_mini");
    } catch (err) {
      setDownloadingMissing(false);
      onNotify(`Errore avvio download: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const setCtrl = (key: string, val: number, neutral = 0) => {
    const next = { ...value.controls };
    if (Math.abs(val - neutral) < 1e-6) delete next[key];
    else next[key] = Number(val.toFixed(2));
    onChange({ ...value, controls: next });
  };

  const isRaw = value.speaker_mode === "raw";
  const castGroups = (meta?.groups || []).filter((g) => g.section === "cast");
  const emoGroups = (meta?.groups || []).filter((g) => g.section === "emotions");

  const countActive = (defs: ZonosControlDef[]) =>
    defs.filter((d) => Math.abs((value.controls[d.key] ?? d.default) - d.default) > 1e-6).length;

  const castActive = castGroups.reduce((acc, g) => acc + countActive(g.controls), 0);
  const emoActive = emoGroups.reduce((acc, g) => acc + countActive(g.controls), 0);
  const needsDownload = Boolean(
    meta && (!meta.steering_ready || !meta.accents_ready || meta.missing_files.length > 0)
  );

  const toggle = (k: string) => setOpenSec((p) => ({ ...p, [k]: !p[k] }));

  const renderSlider = (d: ZonosControlDef, disabled: boolean) => {
    const cur = value.controls[d.key] ?? d.default;
    const active = Math.abs(cur - d.default) > 1e-6;
    return (
      <div
        key={d.key}
        className={`flex flex-col gap-0.5 ${disabled ? "opacity-40 pointer-events-none" : ""}`}
        title={disabled ? "Disponibile solo in modalità Embedding" : "Doppio clic per ripristinare"}
      >
        <div className="flex justify-between text-[10px]">
          <span className={active ? "text-[#10b981] font-medium" : "text-slate-400"}>{d.label}</span>
          <span className="font-mono text-slate-200">{cur.toFixed(1)}</span>
        </div>
        <input
          type="range"
          min={d.min}
          max={d.max}
          step={d.step}
          value={cur}
          disabled={disabled}
          onDoubleClick={() => setCtrl(d.key, d.default, d.default)}
          onChange={(e) => setCtrl(d.key, parseFloat(e.target.value), d.default)}
          className="accent-[#3b82f6] h-1.5"
        />
      </div>
    );
  };

  return (
    <div className="mt-1 pt-2 border-t border-[#242936] flex flex-col gap-2 text-[11px]">
      <div className="flex items-center justify-between">
        <span className="font-semibold text-slate-200 uppercase tracking-wider text-[10px]">
          ZONOS3-Mini Steering &amp; Cast
        </span>
        <button
          onClick={() => onChange(DEFAULT_ZONOS_CONTROLS)}
          className="text-[10px] text-[#3b82f6] hover:underline flex items-center gap-0.5"
        >
          <RotateCcw className="w-2.5 h-2.5" /> Ripristina parametri
        </button>
      </div>

      {/* Missing companion files banner */}
      {needsDownload && (
        <div className="p-2 rounded bg-amber-500/10 border border-amber-500/35 text-[10px] text-amber-200 flex flex-col gap-1.5">
          <div className="flex items-start gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            <span>
              File mancanti:{" "}
              <span className="font-mono">
                {(meta?.missing_files || []).map((f) => f.split("/").pop()).join(", ")}
              </span>
            </span>
          </div>
          {downloadingMissing ? (
            <div className="flex items-center gap-2">
              <Loader2 className="w-3 h-3 animate-spin" />
              <div className="flex-1 h-1.5 bg-[#0e1014] rounded-full overflow-hidden">
                <div className="h-full bg-amber-400" style={{ width: `${dlProgress}%` }} />
              </div>
              <span className="font-mono">{dlProgress.toFixed(0)}%</span>
            </div>
          ) : (
            <button
              onClick={handleDownloadMissing}
              className="self-start px-2 py-1 rounded bg-amber-500/25 hover:bg-amber-500/35 border border-amber-500/40 text-amber-100 font-medium flex items-center gap-1"
            >
              <Download className="w-3 h-3" /> Scarica file mancanti
            </button>
          )}
        </div>
      )}

      {/* Speaker Mode Toggle */}
      <div className="grid grid-cols-2 gap-1 bg-[#0e1014] p-0.5 rounded border border-[#242936]">
        <button
          onClick={() => onChange({ ...value, speaker_mode: "embedding" })}
          className={`py-1 px-1.5 rounded text-[10px] font-medium ${
            !isRaw ? "bg-[#10b981]/20 text-[#10b981] border border-[#10b981]/40" : "text-slate-400"
          }`}
        >
          Embedding (Cast attivo)
        </button>
        <button
          onClick={() => onChange({ ...value, speaker_mode: "raw" })}
          className={`py-1 px-1.5 rounded text-[10px] font-medium ${
            isRaw ? "bg-[#3b82f6]/20 text-[#3b82f6] border border-[#3b82f6]/40" : "text-slate-400"
          }`}
        >
          Riferimento Raw
        </button>
      </div>

      {/* 1. Cast / Caratteristiche Vocali */}
      <div
        className={`bg-[#0e1014] border border-[#242936] rounded p-2 ${isRaw ? "opacity-55" : ""}`}
        title={isRaw ? "Disponibile solo in modalità Embedding" : undefined}
      >
        <button
          onClick={() => !isRaw && toggle("cast")}
          className="w-full flex items-center justify-between text-[11px] font-medium text-slate-200"
        >
          <span>
            Cast / Caratteristiche {castActive > 0 ? `(${castActive})` : ""}
          </span>
          {openSec.cast && !isRaw ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
        {openSec.cast && !isRaw && (
          <div className="mt-2 flex flex-col gap-2.5">
            {castGroups.map((g) => (
              <div key={g.id} className="flex flex-col gap-1.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
                  {g.title}
                </div>
                {g.controls.map((d) => renderSlider(d, isRaw))}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 2. Accento LoRA */}
      <div className="bg-[#0e1014] border border-[#242936] rounded p-2">
        <button
          onClick={() => toggle("accent")}
          className="w-full flex items-center justify-between text-[11px] font-medium text-slate-200"
        >
          <span>Accento LoRA {value.accent ? "(1)" : ""}</span>
          {openSec.accent ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
        {openSec.accent && (
          <div className="mt-2 flex flex-col gap-2">
            <select
              value={value.accent || ""}
              onChange={(e) => onChange({ ...value, accent: e.target.value || null })}
              className="bg-[#161920] border border-[#242936] rounded px-2 py-1 text-[11px] text-slate-100"
            >
              <option value="">Nessuno</option>
              {(meta?.accents || []).map((a) => (
                <option key={a.id} value={a.id}>
                  {a.label}
                </option>
              ))}
            </select>
            <div className="flex flex-col gap-0.5">
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>Intensità Accento</span>
                <span className="font-mono text-slate-200">{value.accent_strength.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={value.accent_strength}
                onDoubleClick={() => onChange({ ...value, accent_strength: 1.0 })}
                onChange={(e) => onChange({ ...value, accent_strength: parseFloat(e.target.value) })}
                className="accent-[#10b981] h-1.5"
              />
            </div>
          </div>
        )}
      </div>

      {/* 3. Emozioni & Delivery */}
      <div className="bg-[#0e1014] border border-[#242936] rounded p-2">
        <button
          onClick={() => toggle("emotions")}
          className="w-full flex items-center justify-between text-[11px] font-medium text-slate-200"
        >
          <span>Emozioni &amp; Delivery {emoActive > 0 ? `(${emoActive})` : ""}</span>
          {openSec.emotions ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
        {openSec.emotions && (
          <div className="mt-2 flex flex-col gap-2.5">
            {emoGroups.map((g) => (
              <div key={g.id} className="flex flex-col gap-1.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
                  {g.title}
                </div>
                {g.controls.map((d) => renderSlider(d, false))}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 4. Steer-then-Hold, CFG & Acustica */}
      <div className="bg-[#0e1014] border border-[#242936] rounded p-2">
        <button
          onClick={() => toggle("acoustics")}
          className="w-full flex items-center justify-between text-[11px] font-medium text-slate-200"
        >
          <span>Steer-then-Hold, CFG &amp; Acustica</span>
          {openSec.acoustics ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
        {openSec.acoustics && (
          <div className="mt-2 flex flex-col gap-1.5 text-[10px]">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Decoder</span>
              <select
                value={value.decoder}
                onChange={(e) => onChange({ ...value, decoder: e.target.value as "zac-keep2" | "zac" })}
                className="bg-[#161920] border border-[#242936] rounded px-1.5 py-0.5 text-[10px] text-slate-100"
              >
                <option value="zac-keep2">zac-keep2 (veloce)</option>
                <option value="zac">zac (full_mr)</option>
              </select>
            </div>
            {[
              { label: "Speaker CFG", key: "speaker_cfg_scale", min: 0, max: 2.5, step: 0.05, def: 1.0, disabled: false },
              { label: "Controls CFG", key: "controls_cfg_scale", min: 0, max: 3.0, step: 0.05, def: 1.0, disabled: isRaw },
              { label: "Steer Onset (s)", key: "steer_onset_seconds", min: 0, max: 15, step: 0.5, def: 4.0, disabled: false },
              { label: "Steer Ramp (s)", key: "steer_ramp_seconds", min: 0, max: 5, step: 0.25, def: 1.0, disabled: false },
              { label: "Steer Hold", key: "steer_hold", min: 0, max: 1, step: 0.05, def: 0.35, disabled: false },
              { label: "Speaking Rate (b/s)", key: "speaking_rate", min: 6.5, max: 29, step: 0.5, def: 15.2, disabled: false },
              { label: "Loudness (LUFS)", key: "loudness", min: -30, max: -14, step: 1, def: -20, disabled: false },
              { label: "Fmax (Hz)", key: "fmax", min: 8000, max: 22050, step: 500, def: 20000, disabled: false },
              { label: "Top-P", key: "top_p", min: 0.1, max: 1.0, step: 0.02, def: 0.69, disabled: false },
              { label: "Top-K", key: "top_k", min: 1, max: 200, step: 1, def: 80, disabled: false },
              { label: "Rep. Penalty", key: "repetition_penalty", min: 1.0, max: 4.0, step: 0.1, def: 2.4, disabled: false },
            ].map((s) => {
              const cur = Number(value[s.key as keyof ZonosControls]);
              return (
                <div
                  key={s.key}
                  className={`flex flex-col gap-0.5 ${s.disabled ? "opacity-40 pointer-events-none" : ""}`}
                  title={s.disabled ? "Disponibile solo in modalità Embedding" : "Doppio clic per ripristinare"}
                >
                  <div className="flex justify-between text-slate-400">
                    <span>{s.label}</span>
                    <span className="font-mono text-slate-200">{cur}</span>
                  </div>
                  <input
                    type="range"
                    min={s.min}
                    max={s.max}
                    step={s.step}
                    value={cur}
                    disabled={s.disabled}
                    onDoubleClick={() => onChange({ ...value, [s.key]: s.def })}
                    onChange={(e) => onChange({ ...value, [s.key]: parseFloat(e.target.value) })}
                    className="accent-[#3b82f6] h-1.5"
                  />
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
