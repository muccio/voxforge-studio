import React, { useEffect, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  ArrowRightCircle,
  Download,
  FileAudio,
  Film,
  FolderOpen,
  Loader2,
  Music,
  Pause,
  Play,
  SkipBack,
  Sparkles,
  Upload,
} from "lucide-react";
import { api } from "../api";
import {
  ModelInfo,
  StemFormat,
  StemHandoffResponse,
  StemItem,
  StemMode,
  StemProgressEvent,
  StemQuality,
} from "../types";

interface StemStudioViewProps {
  models: ModelInfo[];
  onHandoffToVoice: (handoff: StemHandoffResponse) => void;
  onNotify: (msg: string) => void;
}

const MODE_REQUIRED_MODEL: Record<StemMode, string> = {
  music_6: "stem_bs_roformer_sw",
  music_4_roformer: "stem_bs_roformer_sw",
  music_4_fast: "stem_htdemucs_ft",
  music_2: "stem_bs_roformer_2s",
  music_deformer_m: "stem_deformer_m",
  music_deformer_s: "stem_deformer_s",
  dme_bandit: "dme_bandit_v2",
};

const DEFORMER_STEM_OPTIONS: { id: string; label: string }[] = [
  { id: "vocals", label: "Voce" },
  { id: "drums", label: "Batteria" },
  { id: "bass", label: "Basso" },
  { id: "piano", label: "Piano" },
  { id: "ac_guitar", label: "Chit. Acustica" },
  { id: "e_guitar", label: "Chit. Elettrica" },
  { id: "keys", label: "Tastiere" },
  { id: "strings", label: "Archi" },
  { id: "wind", label: "Fiati" },
  { id: "pitched_perc", label: "Perc. Intonate" },
  { id: "sitar", label: "Sitar" },
  { id: "sfx", label: "SFX" },
];

interface TrackMixState {
  muted: boolean;
  solo: boolean;
  volume: number;
  selectedForExport: boolean;
}

export const StemStudioView: React.FC<StemStudioViewProps> = ({
  models,
  onHandoffToVoice,
  onNotify,
}) => {
  const [section, setSection] = useState<"music" | "dme">("music");
  const [musicMode, setMusicMode] = useState<StemMode>("music_6");
  const [quality, setQuality] = useState<StemQuality>("balanced");
  const [exportFormat, setExportFormat] = useState<StemFormat>("wav24");
  const [deformerOverlap, setDeformerOverlap] = useState<number>(0.25);
  const [deformerBatchSize, setDeformerBatchSize] = useState<number>(1);
  const [deformerStems, setDeformerStems] = useState<string[]>(
    DEFORMER_STEM_OPTIONS.map((o) => o.id)
  );

  const [jobId, setJobId] = useState<string | null>(null);
  const [filename, setFilename] = useState<string>("");
  const [duration, setDuration] = useState<number>(0);
  const [stems, setStems] = useState<StemItem[]>([]);
  const [mixState, setMixState] = useState<Record<string, TrackMixState>>({});

  const [isProcessing, setIsProcessing] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [progressEv, setProgressEv] = useState<StemProgressEvent | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioRefs = useRef<Record<string, HTMLAudioElement | null>>({});

  const activeMode: StemMode = section === "dme" ? "dme_bandit" : musicMode;
  const isDeformer = activeMode === "music_deformer_m" || activeMode === "music_deformer_s";
  const requiredModelId = MODE_REQUIRED_MODEL[activeMode];
  const requiredModel = models.find((m) => m.id === requiredModelId);

  const allTracks: StemItem[] = jobId
    ? [
        {
          id: "original",
          label: "Originale (Mix)",
          url: api.stemsAudioUrl(jobId, "original"),
          peak_db: 0,
          duration,
        },
        ...stems,
      ]
    : [];

  // Initialize mix state whenever tracks change
  useEffect(() => {
    setMixState((prev) => {
      const next: Record<string, TrackMixState> = {};
      for (const t of allTracks) {
        next[t.id] = prev[t.id] || {
          muted: t.id === "original" && stems.length > 0,
          solo: false,
          volume: 100,
          selectedForExport: t.id !== "original",
        };
      }
      return next;
    });
  }, [jobId, stems.length]);

  // Apply Solo / Mute / Volume to HTMLAudioElements
  useEffect(() => {
    const anySolo = Object.values(mixState).some((s) => s.solo);
    for (const [id, el] of Object.entries(audioRefs.current)) {
      if (!el) continue;
      const st = mixState[id];
      if (!st) continue;
      const audible = anySolo ? st.solo : !st.muted;
      el.muted = !audible;
      el.volume = Math.max(0, Math.min(1, st.volume / 100));
    }
  }, [mixState, stems.length, jobId]);

  // Spacebar play/pause
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space" && document.activeElement?.tagName !== "INPUT" && document.activeElement?.tagName !== "TEXTAREA") {
        if (!jobId) return;
        e.preventDefault();
        togglePlay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const handleUploadPath = async (filePath: string) => {
    try {
      onNotify("Importazione media per separazione Stem/DME...");
      const res = await api.stemsUploadByPath(filePath);
      setJobId(res.job_id);
      setFilename(res.filename);
      setDuration(res.duration);
      setStems([]);
      setCurrentTime(0);
      setIsPlaying(false);
      onNotify(`Media pronto: ${res.filename}`);
    } catch (err) {
      onNotify(`Errore importazione: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleUploadFile = async (file: File) => {
    try {
      onNotify("Caricamento media...");
      const res = await api.stemsUploadFile(file);
      setJobId(res.job_id);
      setFilename(res.filename);
      setDuration(res.duration);
      setStems([]);
      setCurrentTime(0);
      setIsPlaying(false);
      onNotify(`Media pronto: ${res.filename}`);
    } catch (err) {
      onNotify(`Errore upload: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handlePickMedia = async () => {
    try {
      const selected = await open({
        multiple: false,
        filters: [
          {
            name: "Audio/Video",
            extensions: ["wav", "flac", "mp3", "m4a", "mp4", "mov", "mkv"],
          },
        ],
      });
      if (typeof selected === "string" && selected) {
        await handleUploadPath(selected);
      }
    } catch {
      fileInputRef.current?.click();
    }
  };

  const handleSeparate = async () => {
    if (!jobId) return;
    setIsProcessing(true);
    setProgressEv({ stage: "init", progress: 2, message: "Avvio separazione...", done: false });
    const es = api.stemsSubscribe(jobId, (ev) => {
      setProgressEv(ev);
      if (ev.done) {
        es.close();
        setIsProcessing(false);
        if (ev.stems) {
          setStems(ev.stems);
          onNotify(`Separazione completata (${ev.stems.length} stem pronti).`);
        } else if (ev.stage === "error") {
          onNotify(ev.message);
        }
      }
    });
    try {
      await api.stemsSeparate(jobId, {
        mode: activeMode,
        quality,
        output_format: exportFormat,
        ...(isDeformer
          ? {
              deformer_overlap: deformerOverlap,
              deformer_batch_size: deformerBatchSize,
              deformer_stems: deformerStems.length > 0 ? deformerStems : undefined,
            }
          : {}),
      });
    } catch (err) {
      es.close();
      setIsProcessing(false);
      onNotify(`Errore avvio separazione: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const togglePlay = () => {
    const els = Object.values(audioRefs.current).filter(Boolean) as HTMLAudioElement[];
    if (els.length === 0) return;
    if (isPlaying) {
      els.forEach((a) => a.pause());
      setIsPlaying(false);
    } else {
      const t = currentTime;
      els.forEach((a) => {
        if (Math.abs(a.currentTime - t) > 0.05) a.currentTime = t;
        a.play().catch(() => {});
      });
      setIsPlaying(true);
    }
  };

  const seekAll = (t: number) => {
    setCurrentTime(t);
    Object.values(audioRefs.current).forEach((a) => {
      if (a) a.currentTime = t;
    });
  };

  const handleExport = async () => {
    if (!jobId) return;
    const selectedIds = stems
      .filter((s) => mixState[s.id]?.selectedForExport)
      .map((s) => s.id);
    if (selectedIds.length === 0) {
      onNotify("Seleziona almeno uno stem da esportare.");
      return;
    }
    try {
      const folder = await open({ directory: true, multiple: false });
      if (typeof folder !== "string" || !folder) return;
      setIsExporting(true);
      const res = await api.stemsExport(jobId, {
        stem_ids: selectedIds,
        output_dir: folder,
        format: exportFormat,
      });
      onNotify(`Esportati ${res.exported_files.length} stem in ${folder}`);
    } catch (err) {
      onNotify(`Errore export stem: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsExporting(false);
    }
  };

  const handleHandoff = async (stemId: string) => {
    if (!jobId) return;
    try {
      onNotify("Invio traccia a Restauro Voce...");
      const res = await api.stemsSendToVoice(jobId, stemId);
      onHandoffToVoice(res);
    } catch (err) {
      onNotify(`Errore handoff: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const fmt = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

  return (
    <div
      className="flex-1 min-h-0 flex flex-col gap-3 p-3 overflow-hidden"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        e.stopPropagation();
        const f = e.dataTransfer.files?.[0];
        if (f) handleUploadFile(f);
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,video/*,.mkv"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUploadFile(f);
        }}
      />

      {/* Mode & Controls Bar */}
      <div className="bg-[#161920] border border-[#242936] rounded-lg px-3 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 bg-[#0e1014] p-0.5 rounded-md border border-[#242936]">
            <button
              onClick={() => setSection("music")}
              className={`px-3 py-1 rounded text-xs font-medium flex items-center gap-1.5 ${
                section === "music" ? "bg-[#3b82f6] text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Music className="w-3.5 h-3.5" /> Musica (Stem)
            </button>
            <button
              onClick={() => setSection("dme")}
              className={`px-3 py-1 rounded text-xs font-medium flex items-center gap-1.5 ${
                section === "dme" ? "bg-[#10b981] text-slate-950 font-semibold" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Film className="w-3.5 h-3.5" /> Cinema / Broadcast (DME)
            </button>
          </div>

          {section === "music" ? (
            <select
              value={musicMode}
              onChange={(e) => setMusicMode(e.target.value as StemMode)}
              className="bg-[#0e1014] border border-[#242936] rounded-md px-2.5 py-1.5 text-xs text-slate-100"
            >
              <option value="music_6">6 Stem (BS-RoFormer-SW)</option>
              <option value="music_4_roformer">4 Stem Qualità (BS-RoFormer-SW)</option>
              <option value="music_4_fast">4 Stem Rapido (HTDemucs FT)</option>
              <option value="music_2">2 Stem Voce/Base (BS-RoFormer)</option>
              <option value="music_deformer_m">12 Stem Meta DeFormer-M (152M, Studio)</option>
              <option value="music_deformer_s">12 Stem Meta DeFormer-S (46M, Rapido)</option>
            </select>
          ) : (
            <div className="flex items-center gap-2 text-xs">
              <span className="px-2.5 py-1 rounded bg-[#0e1014] border border-[#242936] text-slate-200">
                BandIt v2 — Dialoghi / Musica / Effetti (48 kHz)
              </span>
              <select
                value={quality}
                onChange={(e) => setQuality(e.target.value as StemQuality)}
                className="bg-[#0e1014] border border-[#242936] rounded-md px-2 py-1 text-xs text-slate-100"
              >
                <option value="balanced">Bilanciata (hop 4s)</option>
                <option value="studio">Studio (hop 2s)</option>
              </select>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handlePickMedia}
            className="px-3 py-1.5 rounded-md text-xs font-medium bg-[#0e1014] hover:bg-[#1e2330] border border-[#242936] text-slate-200 flex items-center gap-1.5"
          >
            <Upload className="w-3.5 h-3.5" /> Importa Audio/Video
          </button>
          <button
            onClick={handleSeparate}
            disabled={!jobId || isProcessing || !requiredModel?.installed}
            className="px-4 py-1.5 rounded-md text-xs font-semibold bg-[#10b981] hover:bg-[#059669] disabled:opacity-40 text-slate-950 flex items-center gap-1.5"
          >
            {isProcessing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            {isProcessing ? "Separazione..." : "Separa Stem"}
          </button>
        </div>
      </div>

      {/* DeFormer 12-Stem Parameters Bar */}
      {isDeformer && (
        <div className="bg-[#161920] border border-[#242936] rounded-lg px-3 py-2 flex flex-col gap-2 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-4">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#3b82f6]">
                Parametri DeFormer (12 Stem)
              </span>
              <label className="flex items-center gap-2 text-slate-300">
                <span className="text-slate-400">Overlap</span>
                <input
                  type="range"
                  min={0}
                  max={0.85}
                  step={0.05}
                  value={deformerOverlap}
                  onChange={(e) => setDeformerOverlap(parseFloat(e.target.value))}
                  className="w-24 accent-[#3b82f6]"
                />
                <span className="font-mono text-[11px] w-9">{deformerOverlap.toFixed(2)}</span>
              </label>
              <label className="flex items-center gap-2 text-slate-300">
                <span className="text-slate-400">Batch Size</span>
                <select
                  value={deformerBatchSize}
                  onChange={(e) => setDeformerBatchSize(parseInt(e.target.value, 10))}
                  className="bg-[#0e1014] border border-[#242936] rounded px-2 py-0.5 text-xs text-slate-100"
                >
                  {[1, 2, 4, 8].map((b) => (
                    <option key={b} value={b}>
                      {b} finestre
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="flex items-center gap-2 text-[11px]">
              <button
                onClick={() => setDeformerStems(DEFORMER_STEM_OPTIONS.map((o) => o.id))}
                className="text-[#10b981] hover:underline"
              >
                Tutti (12)
              </button>
              <span className="text-slate-600">|</span>
              <button
                onClick={() => setDeformerStems(["vocals", "drums", "bass"])}
                className="text-[#3b82f6] hover:underline"
              >
                Solo Voce/Batteria/Basso
              </button>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {DEFORMER_STEM_OPTIONS.map((opt) => {
              const active = deformerStems.includes(opt.id);
              return (
                <button
                  key={opt.id}
                  onClick={() =>
                    setDeformerStems((prev) =>
                      prev.includes(opt.id)
                        ? prev.length > 1
                          ? prev.filter((x) => x !== opt.id)
                          : prev
                        : [...prev, opt.id]
                    )
                  }
                  className={`px-2 py-0.5 rounded text-[11px] border transition-colors ${
                    active
                      ? "bg-[#3b82f6]/20 border-[#3b82f6]/50 text-slate-100"
                      : "bg-[#0e1014] border-[#242936] text-slate-500 hover:text-slate-300"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Inline Missing-Model Guard */}
      {requiredModel && !requiredModel.installed && (
        <div className="px-3 py-2 rounded-lg bg-amber-500/10 border border-amber-500/35 flex items-center justify-between gap-3 text-xs text-amber-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              Modello richiesto non installato: <b>{requiredModel.name}</b> ({requiredModel.size_mb} MB)
            </span>
          </div>
          {requiredModel.downloading ? (
            <div className="flex items-center gap-2 min-w-[180px]">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              <div className="flex-1 h-1.5 bg-[#0e1014] rounded-full overflow-hidden">
                <div className="h-full bg-amber-400" style={{ width: `${requiredModel.progress}%` }} />
              </div>
              <span className="font-mono">{requiredModel.progress.toFixed(0)}%</span>
            </div>
          ) : (
            <button
              onClick={() => api.downloadModel(requiredModel.id)}
              className="px-3 py-1 rounded bg-amber-500/25 hover:bg-amber-500/35 border border-amber-500/40 text-amber-100 font-medium flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" /> Scarica modello
            </button>
          )}
        </div>
      )}

      {/* Progress Bar */}
      {isProcessing && progressEv && (
        <div className="px-3 py-2 rounded-lg bg-[#161920] border border-[#242936] flex items-center gap-3 text-xs">
          <Loader2 className="w-3.5 h-3.5 text-[#3b82f6] animate-spin shrink-0" />
          <span className="text-slate-200">{progressEv.message}</span>
          <div className="flex-1 h-1.5 bg-[#0e1014] rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-[#3b82f6] to-[#10b981] transition-all"
              style={{ width: `${Math.max(4, progressEv.progress)}%` }}
            />
          </div>
          <span className="font-mono text-slate-400">{Math.round(progressEv.progress)}%</span>
        </div>
      )}

      {/* Main Mixer / Dropzone */}
      {!jobId ? (
        <div
          onClick={handlePickMedia}
          className="flex-1 bg-[#161920] border-2 border-dashed border-[#242936] hover:border-[#3b82f6] rounded-lg flex flex-col items-center justify-center gap-2 cursor-pointer transition-colors"
        >
          <FileAudio className="w-10 h-10 text-[#3b82f6]" />
          <div className="text-sm font-medium text-slate-200">
            Trascina qui un brano musicale o un file Video/Cinema (WAV, FLAC, MP3, MP4, MKV)
          </div>
          <div className="text-xs text-slate-500">
            Separazione GPU Apple Silicon nativa (MLX BS-RoFormer / HTDemucs / BandIt v2 DME 48 kHz)
          </div>
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col gap-3 overflow-hidden">
          {/* Master Transport */}
          <div className="bg-[#161920] border border-[#242936] rounded-lg px-3 py-2.5 flex items-center gap-3">
            <button
              onClick={togglePlay}
              className="w-8 h-8 rounded-md bg-[#10b981] hover:bg-[#059669] text-slate-950 flex items-center justify-center shrink-0"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 fill-current" />}
            </button>
            <button
              onClick={() => seekAll(0)}
              className="p-1.5 rounded-md bg-[#0e1014] hover:bg-[#1e2330] border border-[#242936] text-slate-300"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <span className="text-xs font-mono text-slate-300 w-24 shrink-0">
              {fmt(currentTime)} / {fmt(duration)}
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(0.1, duration)}
              step={0.05}
              value={currentTime}
              onChange={(e) => seekAll(parseFloat(e.target.value))}
              className="flex-1 accent-[#10b981]"
            />
            <span className="text-xs text-slate-400 truncate max-w-[200px]">{filename}</span>
          </div>

          {/* Stem Tracks */}
          <div className="flex-1 min-h-0 overflow-y-auto flex flex-col gap-2 pr-1">
            {allTracks.map((t, idx) => {
              const st = mixState[t.id] || {
                muted: false,
                solo: false,
                volume: 100,
                selectedForExport: t.id !== "original",
              };
              const canHandoff = t.id === "dialogue" || t.id === "vocals";
              const levelPct = Math.max(8, Math.min(100, 100 + t.peak_db * 1.5));
              return (
                <div
                  key={t.id}
                  className="bg-[#161920] border border-[#242936] rounded-lg px-3 py-2.5 flex items-center gap-3"
                >
                  <audio
                    ref={(el) => {
                      audioRefs.current[t.id] = el;
                    }}
                    src={t.url}
                    preload="auto"
                    onTimeUpdate={(e) => {
                      if (idx === 0) setCurrentTime(e.currentTarget.currentTime);
                    }}
                    onEnded={() => {
                      if (idx === 0) setIsPlaying(false);
                    }}
                  />

                  {t.id !== "original" ? (
                    <input
                      type="checkbox"
                      checked={st.selectedForExport}
                      onChange={(e) =>
                        setMixState((p) => ({
                          ...p,
                          [t.id]: { ...st, selectedForExport: e.target.checked },
                        }))
                      }
                      className="accent-[#10b981]"
                    />
                  ) : (
                    <div className="w-3.5" />
                  )}

                  <div className="w-36 shrink-0">
                    <div className="text-xs font-semibold text-slate-100">{t.label}</div>
                    <div className="text-[10px] font-mono text-slate-400">
                      {t.id === "original" ? `${fmt(duration)}` : `Peak ${t.peak_db} dB`}
                    </div>
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      onClick={() =>
                        setMixState((p) => ({ ...p, [t.id]: { ...st, solo: !st.solo } }))
                      }
                      className={`w-7 h-7 rounded text-xs font-bold border ${
                        st.solo
                          ? "bg-amber-500/25 border-amber-400 text-amber-200"
                          : "bg-[#0e1014] border-[#242936] text-slate-400 hover:text-slate-200"
                      }`}
                      title="Solo"
                    >
                      S
                    </button>
                    <button
                      onClick={() =>
                        setMixState((p) => ({ ...p, [t.id]: { ...st, muted: !st.muted } }))
                      }
                      className={`w-7 h-7 rounded text-xs font-bold border ${
                        st.muted
                          ? "bg-rose-500/25 border-rose-400 text-rose-200"
                          : "bg-[#0e1014] border-[#242936] text-slate-400 hover:text-slate-200"
                      }`}
                      title="Mute"
                    >
                      M
                    </button>
                  </div>

                  <div className="flex items-center gap-2 w-36 shrink-0">
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={st.volume}
                      onChange={(e) =>
                        setMixState((p) => ({
                          ...p,
                          [t.id]: { ...st, volume: parseInt(e.target.value, 10) },
                        }))
                      }
                      className="flex-1 accent-[#3b82f6] h-1.5"
                    />
                    <span className="text-[10px] font-mono text-slate-300 w-8 text-right">
                      {st.volume}%
                    </span>
                  </div>

                  <div className="flex-1 h-2 bg-[#0e1014] rounded-full overflow-hidden border border-[#242936]">
                    <div
                      className={`h-full transition-all ${
                        t.id === "original"
                          ? "bg-slate-500"
                          : canHandoff
                          ? "bg-gradient-to-r from-[#3b82f6] to-[#10b981]"
                          : "bg-[#3b82f6]/70"
                      }`}
                      style={{ width: `${st.muted ? 0 : levelPct}%` }}
                    />
                  </div>

                  {canHandoff && (
                    <button
                      onClick={() => handleHandoff(t.id)}
                      className="px-2.5 py-1 rounded text-[11px] font-medium bg-[#3b82f6]/20 hover:bg-[#3b82f6]/30 border border-[#3b82f6]/40 text-[#3b82f6] flex items-center gap-1 shrink-0"
                    >
                      <ArrowRightCircle className="w-3.5 h-3.5" /> Invia a Restauro Voce
                    </button>
                  )}
                </div>
              );
            })}
          </div>

          {/* Export Footer */}
          {stems.length > 0 && (
            <div className="bg-[#161920] border border-[#242936] rounded-lg px-3 py-2 flex items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-xs">
                <span className="text-slate-400">Formato export:</span>
                <select
                  value={exportFormat}
                  onChange={(e) => setExportFormat(e.target.value as StemFormat)}
                  className="bg-[#0e1014] border border-[#242936] rounded px-2 py-1 text-xs text-slate-100"
                >
                  <option value="wav24">WAV 24-bit</option>
                  <option value="flac24">FLAC 24-bit</option>
                </select>
              </div>
              <button
                onClick={handleExport}
                disabled={isExporting}
                className="px-4 py-1.5 rounded-md text-xs font-semibold bg-[#3b82f6] hover:bg-blue-600 disabled:opacity-40 text-white flex items-center gap-1.5"
              >
                {isExporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FolderOpen className="w-3.5 h-3.5" />}
                Esporta Stem Selezionati
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
