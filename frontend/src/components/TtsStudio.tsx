import React, { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  ArrowRightCircle,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  Loader2,
  Mic,
  Pause,
  Play,
  RotateCcw,
  Save,
  SkipBack,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import { ttsApi } from "../ttsApi";
import { AudioStudioStem, TtsJob, TtsMode, TtsModelInfo, TtsStatus, ZonosControls } from "../ttsTypes";

const ZONOS_VOICE_LABELS: Record<string, string> = {
  lorenzo: "🇮🇹 Lorenzo (Italiano M)",
  ginevra: "🇮🇹 Ginevra (Italiano F)",
  gaspard: "🇫🇷 Gaspard (Français)",
  liesel: "🇩🇪 Liesel (Deutsch)",
  wolfgang: "🇩🇪 Wolfgang (Deutsch)",
  leonor: "🇪🇸 Leonor (Español)",
  rodrigo: "🇪🇸 Rodrigo (Español)",
  ximena: "🇪🇸 Ximena (Español)",
  thiago: "🇧🇷 Thiago (Português)",
  jett: "🇺🇸 Jett (English)",
  cillian: "🇬🇧 Cillian (English)",
  imogen: "🇬🇧 Imogen (English)",
  morgana: "🇬🇧 Morgana (English)",
  rupert: "🇬🇧 Rupert (English)",
  savannah: "🇺🇸 Savannah (English)",
  thaddeus: "🇺🇸 Thaddeus (English)",
  willow: "🇺🇸 Willow (English)",
  wyatt: "🇺🇸 Wyatt (English)",
  haoran: "🇨🇳 Haoran (中文)",
  meilin: "🇨🇳 Meilin (中文)",
  sakura: "🇯🇵 Sakura (日本語)",
  minjun: "🇰🇷 Minjun (한국어)",
  seoyeon: "🇰🇷 Seoyeon (한국어)",
  ananya: "🇮🇳 Ananya (Hindi/EN)",
  arjun: "🇮🇳 Arjun (Hindi/EN)",
  chaitanya: "🇮🇳 Chaitanya (Hindi/EN)",
  sravya: "🇮🇳 Sravya (Hindi/EN)",
};

const DEFAULT_ZONOS: ZonosControls = {
  speaker_cfg_scale: 1.0,
  speaking_rate: 15.2,
  loudness: -20.0,
  fmax: 20000,
  top_p: 0.69,
  top_k: 80,
  repetition_penalty: 2.4,
  text_normalization: false,
};

interface TtsStudioProps {
  onSendToAudioStudio: (audioPath: string) => void;
  onNotify: (msg: string) => void;
}

const LANGUAGES = [
  { code: "it", label: "Italiano" },
  { code: "en", label: "English" },
  { code: "auto", label: "Auto (Rileva)" },
  { code: "es", label: "Español" },
  { code: "fr", label: "Français" },
  { code: "de", label: "Deutsch" },
  { code: "pt", label: "Português" },
  { code: "nl", label: "Nederlands" },
  { code: "pl", label: "Polski" },
  { code: "ru", label: "Русский" },
  { code: "zh", label: "中文 (Mandarino)" },
  { code: "ja", label: "日本語 (Giapponese)" },
  { code: "ko", label: "한국어 (Coreano)" },
  { code: "ar", label: "العربية (Arabo)" },
  { code: "tr", label: "Türkçe" },
  { code: "hi", label: "हिन्दी (Hindi)" },
  { code: "sv", label: "Svenska" },
  { code: "el", label: "Ελληνικά (Greco)" },
  { code: "uk", label: "Українська" },
  { code: "cs", label: "Čeština" },
  { code: "ro", label: "Română" },
  { code: "ca", label: "Català" },
];

export const TtsStudio: React.FC<TtsStudioProps> = ({
  onSendToAudioStudio,
  onNotify,
}) => {
  const [status, setStatus] = useState<TtsStatus | null>(null);
  const [models, setModels] = useState<TtsModelInfo[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("voxcpm2");
  const [jobs, setJobs] = useState<TtsJob[]>([]);
  const [activeJob, setActiveJob] = useState<TtsJob | null>(null);
  const [stems, setStems] = useState<AudioStudioStem[]>([]);

  // Generation parameters
  const [text, setText] = useState<string>(
    "Benvenuto in VoxForge Studio. Questa è una voce sintetica generata interamente in locale su Apple Silicon."
  );
  const [mode, setMode] = useState<TtsMode>("standard");
  const [selectedVoice, setSelectedVoice] = useState<string>("");
  const [voiceDescription, setVoiceDescription] = useState<string>(
    "Voce maschile calda, tono radiofonico professionale, dizione chiara e ritmo naturale."
  );
  const [refAudioPath, setRefAudioPath] = useState<string>("");
  const [refLabel, setRefLabel] = useState<string>("");
  const [refSampleRate, setRefSampleRate] = useState<number>(0);
  const [refText, setRefText] = useState<string>("");
  const [isTranscribingRef, setIsTranscribingRef] = useState<boolean>(false);

  // Advanced controls
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [language, setLanguage] = useState<string>("it");
  const [speed, setSpeed] = useState<number>(1.0);
  const [temperature, setTemperature] = useState<number>(0.7);
  const [fixedSeed, setFixedSeed] = useState<boolean>(false);
  const [seed, setSeed] = useState<number>(42);
  const [zonos, setZonos] = useState<ZonosControls>(DEFAULT_ZONOS);

  const [generatingJobId, setGeneratingJobId] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);

  const textAreaRef = useRef<HTMLTextAreaElement | null>(null);
  const refInputRef = useRef<HTMLInputElement | null>(null);
  const waveContainerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);

  const selectedModel = models.find((m) => m.id === selectedModelId) || models[0] || null;

  const refreshAll = async () => {
    try {
      const [st, mList, jList, stemList] = await Promise.all([
        ttsApi.status(),
        ttsApi.listModels(),
        ttsApi.listJobs(),
        ttsApi.listAudioStudioStems(),
      ]);
      setStatus(st);
      setModels(mList);
      setJobs(jList);
      setStems(stemList);
      if (!activeJob && jList.length > 0) {
        const latestDone = jList.find((j) => j.status === "done");
        if (latestDone) setActiveJob(latestDone);
      }
    } catch {
      // Backend may not be ready yet
    }
  };

  useEffect(() => {
    refreshAll();
  }, []);

  // Poll while any model is downloading or preloading into RAM
  const anyDownloading = models.some((m) => m.downloading);
  const isPreloading = Boolean(status?.loading_model_id);
  useEffect(() => {
    if (!anyDownloading && !isPreloading) return;
    const t = setInterval(async () => {
      try {
        const [st, mList] = await Promise.all([ttsApi.status(), ttsApi.listModels()]);
        setStatus(st);
        setModels(mList);
      } catch {
        // ignore transient poll error
      }
    }, 800);
    return () => clearInterval(t);
  }, [anyDownloading, isPreloading]);

  // Poll active generating job + live status
  useEffect(() => {
    if (!generatingJobId) return;
    const t = setInterval(async () => {
      try {
        const [j, st] = await Promise.all([ttsApi.getJob(generatingJobId), ttsApi.status()]);
        setActiveJob(j);
        setStatus(st);
        setJobs((prev) => [j, ...prev.filter((x) => x.job_id !== j.job_id)]);
        if (j.status === "done" || j.status === "error" || j.status === "cancelled") {
          setGeneratingJobId(null);
          const mList = await ttsApi.listModels();
          setModels(mList);
          if (j.status === "done") onNotify(`TTS completato (${j.duration}s @ ${j.sample_rate} Hz).`);
          if (j.status === "error") onNotify(j.message);
        }
      } catch {
        // ignore transient poll error
      }
    }, 600);
    return () => clearInterval(t);
  }, [generatingJobId]);

  // Ensure mode stays valid when switching models; default Italian ZONOS3 voice to Lorenzo
  useEffect(() => {
    if (!selectedModel) return;
    if (mode === "voice_design" && !selectedModel.supports_voice_design) {
      setMode("standard");
    } else if (mode === "clone" && !selectedModel.supports_cloning) {
      setMode("standard");
    }
    if (selectedModel.id === "zonos3_mini" && !selectedVoice && language === "it") {
      setSelectedVoice("lorenzo");
    }
  }, [selectedModelId, models.length]);

  // Wavesurfer v7 player for activeJob
  useEffect(() => {
    if (!waveContainerRef.current) return;
    wsRef.current?.destroy();
    wsRef.current = null;
    setIsPlaying(false);
    setCurrentTime(0);

    if (!activeJob || activeJob.status !== "done") return;

    const ws = WaveSurfer.create({
      container: waveContainerRef.current,
      waveColor: "#475569",
      progressColor: "#10b981",
      cursorColor: "#34d399",
      height: 76,
      barWidth: 2,
      barGap: 1,
      normalize: true,
      url: `${ttsApi.audioUrl(activeJob.job_id)}?t=${activeJob.created_at}`,
    });

    ws.on("timeupdate", (t) => setCurrentTime(t));
    ws.on("finish", () => setIsPlaying(false));
    wsRef.current = ws;

    return () => {
      ws.destroy();
      wsRef.current = null;
    };
  }, [activeJob?.job_id, activeJob?.status]);

  const insertSnippet = (snippet: string) => {
    const el = textAreaRef.current;
    if (!el) {
      setText((prev) => `${prev}${snippet}`);
      return;
    }
    const start = el.selectionStart ?? text.length;
    const end = el.selectionEnd ?? text.length;
    const next = text.slice(0, start) + snippet + text.slice(end);
    setText(next);
    setTimeout(() => {
      el.focus();
      el.setSelectionRange(start + snippet.length, start + snippet.length);
    }, 0);
  };

  const handleDownload = async (modelId: string) => {
    try {
      await ttsApi.downloadModel(modelId);
      const mList = await ttsApi.listModels();
      setModels(mList);
      onNotify("Download modello TTS avviato su SSD esterno...");
    } catch (err) {
      onNotify(`Errore download TTS: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCancelDownload = async (modelId: string) => {
    try {
      await ttsApi.cancelDownload(modelId);
      setModels(await ttsApi.listModels());
    } catch {
      // ignore
    }
  };

  const handleDeleteModel = async (modelId: string) => {
    try {
      await ttsApi.deleteModel(modelId);
      const [st, mList] = await Promise.all([ttsApi.status(), ttsApi.listModels()]);
      setStatus(st);
      setModels(mList);
      onNotify("Modello TTS eliminato.");
    } catch (err) {
      onNotify(`Errore eliminazione: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleUnload = async () => {
    try {
      await ttsApi.unloadModel();
      const [st, mList] = await Promise.all([ttsApi.status(), ttsApi.listModels()]);
      setStatus(st);
      setModels(mList);
      onNotify("Memoria Metal/RAM TTS rilasciata.");
    } catch (err) {
      onNotify(`Errore unload: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handlePreload = async () => {
    if (!selectedModel || !selectedModel.installed) return;
    try {
      await ttsApi.loadModel(selectedModel.id);
      setStatus(await ttsApi.status());
      onNotify(`Caricamento ${selectedModel.name} in RAM/Metal...`);
    } catch (err) {
      onNotify(`Errore caricamento modello: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handlePickRefFile = async () => {
    try {
      const selected = await open({
        multiple: false,
        filters: [{ name: "Audio", extensions: ["wav", "mp3", "m4a", "flac"] }],
      });
      if (typeof selected === "string" && selected) {
        const res = await ttsApi.uploadRefPath(selected);
        setRefAudioPath(res.ref_audio_path);
        setRefLabel(res.filename);
        setRefSampleRate(res.sample_rate);
      }
    } catch {
      refInputRef.current?.click();
    }
  };

  const handleBrowserRefFile = async (file: File) => {
    try {
      const res = await ttsApi.uploadRefFile(file);
      setRefAudioPath(res.ref_audio_path);
      setRefLabel(file.name);
      setRefSampleRate(res.sample_rate);
    } catch (err) {
      onNotify(`Errore caricamento riferimento: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleTranscribeRef = async () => {
    if (!refAudioPath) return;
    setIsTranscribingRef(true);
    try {
      const res = await ttsApi.transcribeRef(refAudioPath);
      setRefText(res.ref_text);
      if (res.sample_rate) setRefSampleRate(res.sample_rate);
      onNotify("Audio di riferimento trascritto con Faster-Whisper.");
    } catch (err) {
      onNotify(`Errore trascrizione ref: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsTranscribingRef(false);
    }
  };

  const handleGenerate = async () => {
    if (!selectedModel || !selectedModel.installed || !text.trim()) return;
    try {
      const job = await ttsApi.generate({
        model_id: selectedModel.id,
        text: text.trim(),
        language,
        mode,
        voice: mode === "standard" ? selectedVoice : "",
        voice_description: mode === "voice_design" ? voiceDescription : "",
        ref_audio_path: mode === "clone" ? refAudioPath : "",
        ref_text: mode === "clone" ? refText : "",
        speed,
        temperature,
        seed: fixedSeed ? seed : null,
        zonos_controls: selectedModel.id === "zonos3_mini" ? zonos : undefined,
      });
      setActiveJob(job);
      setGeneratingJobId(job.job_id);
      setJobs((prev) => [job, ...prev.filter((x) => x.job_id !== job.job_id)]);
    } catch (err) {
      onNotify(`Errore avvio TTS: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCancelGenerate = async () => {
    if (!generatingJobId) return;
    try {
      await ttsApi.cancelJob(generatingJobId);
      setGeneratingJobId(null);
      await refreshAll();
      onNotify("Generazione TTS annullata.");
    } catch {
      // ignore
    }
  };

  const handleExportWav = async () => {
    if (!activeJob || activeJob.status !== "done") return;
    try {
      const dest = await save({
        defaultPath: `voxforge_tts_${activeJob.job_id}.wav`,
        filters: [{ name: "WAV Audio", extensions: ["wav"] }],
      });
      if (dest) {
        await ttsApi.exportJob(activeJob.job_id, dest);
        onNotify(`WAV esportato in ${dest}`);
      }
    } catch {
      // Fallback browser download
      const a = document.createElement("a");
      a.href = ttsApi.audioUrl(activeJob.job_id);
      a.download = `voxforge_tts_${activeJob.job_id}.wav`;
      a.click();
    }
  };

  const handleReuseJob = (j: TtsJob) => {
    setSelectedModelId(j.model_id);
    setText(j.text);
    setLanguage(j.language || "it");
    setMode(j.mode || "standard");
    setVoiceDescription(j.voice_description || "");
    setRefAudioPath(j.ref_audio_path || "");
    setRefLabel(j.ref_audio_path ? j.ref_audio_path.split("/").pop() || "" : "");
    setRefText(j.ref_text || "");
    setSpeed(j.speed || 1.0);
    setTemperature(j.temperature || 0.7);
    if (j.seed !== null && j.seed !== undefined) {
      setFixedSeed(true);
      setSeed(j.seed);
    } else {
      setFixedSeed(false);
    }
    setActiveJob(j);
    onNotify("Parametri caricati dallo storico.");
  };

  const handleDeleteJob = async (jobId: string) => {
    try {
      await ttsApi.deleteJob(jobId);
      setJobs((prev) => prev.filter((x) => x.job_id !== jobId));
      if (activeJob?.job_id === jobId) setActiveJob(null);
    } catch {
      // ignore
    }
  };

  const togglePlay = () => {
    if (!wsRef.current) return;
    if (isPlaying) {
      wsRef.current.pause();
      setIsPlaying(false);
    } else {
      wsRef.current.play();
      setIsPlaying(true);
    }
  };

  const estSeconds = Math.max(1, Math.round((text.trim().length / 14.5) / Math.max(0.5, speed)));
  const fmt = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const ms = Math.floor((sec % 1) * 10);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${ms}`;
  };

  const lowRefSrWarning =
    mode === "clone" &&
    refSampleRate > 0 &&
    selectedModel &&
    refSampleRate < Math.max(44100, selectedModel.min_ref_sample_rate);

  return (
    <div className="flex-1 min-h-0 flex flex-col gap-3 p-3 overflow-hidden">
      <input
        ref={refInputRef}
        type="file"
        accept="audio/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleBrowserRefFile(f);
        }}
      />

      {/* 1. Model Bar */}
      <div className="bg-[#161920] border border-[#242936] rounded-lg px-3 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
              Modello TTS
            </span>
            <select
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="bg-[#0e1014] border border-[#242936] rounded-md px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-[#3b82f6]"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} {m.recommended ? "★" : ""} {m.installed ? "✓" : "(non scaricato)"}
                </option>
              ))}
            </select>
          </div>

          {selectedModel && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              <span className="px-2 py-0.5 rounded bg-[#0e1014] border border-[#242936] text-slate-300 font-mono">
                {(selectedModel.sample_rate / 1000).toFixed(1)} kHz
              </span>
              <span
                className={`px-2 py-0.5 rounded border font-mono ${
                  selectedModel.ram_gb_estimate >= 20
                    ? "bg-amber-500/15 border-amber-500/40 text-amber-300"
                    : "bg-[#0e1014] border-[#242936] text-slate-300"
                }`}
              >
                ~{selectedModel.ram_gb_estimate} GB RAM
              </span>
              <span className="px-2 py-0.5 rounded bg-[#0e1014] border border-[#242936] text-slate-400">
                {selectedModel.license}
              </span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          {selectedModel && !selectedModel.installed && !selectedModel.downloading && (
            <button
              onClick={() => handleDownload(selectedModel.id)}
              className="px-3 py-1.5 rounded-md text-xs font-medium bg-[#3b82f6] hover:bg-[#2563eb] text-white flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              Scarica (~{(selectedModel.expected_mb / 1024).toFixed(1)} GB)
            </button>
          )}
          {selectedModel?.downloading && (
            <div className="flex items-center gap-2 bg-[#0e1014] border border-[#242936] rounded-md px-2.5 py-1 text-xs">
              <Loader2 className="w-3.5 h-3.5 text-[#3b82f6] animate-spin" />
              <span className="font-mono text-slate-200">{selectedModel.progress}%</span>
              <button
                onClick={() => handleCancelDownload(selectedModel.id)}
                className="text-slate-400 hover:text-rose-400"
                title="Annulla download"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          {selectedModel?.installed && !selectedModel.downloading && (
            <button
              onClick={() => handleDeleteModel(selectedModel.id)}
              className="p-1.5 rounded-md bg-[#0e1014] hover:bg-rose-500/20 border border-[#242936] text-slate-400 hover:text-rose-300"
              title="Elimina pesi modello da SSD"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}

          <div className="h-5 w-px bg-[#242936]" />

          <div className="flex items-center gap-1.5 text-xs px-2.5 py-1 rounded bg-[#0e1014] border border-[#242936]">
            {status?.loading_model_id ? (
              <>
                <Loader2 className="w-3.5 h-3.5 text-[#3b82f6] animate-spin" />
                <span className="text-[#3b82f6]">
                  Caricamento {status.loading_model_id}... {Math.round(status.loading_progress || 0)}%
                </span>
              </>
            ) : (
              <>
                <Cpu className={`w-3.5 h-3.5 ${status?.loaded_model_id ? "text-[#10b981]" : "text-slate-500"}`} />
                <span className="text-slate-300">
                  {status?.loaded_model_id
                    ? `Pronto: ${status.loaded_model_id}${status.memory_gb > 0 ? ` (${status.memory_gb.toFixed(1)} GB)` : ""}`
                    : "Nessun modello in RAM"}
                </span>
              </>
            )}
          </div>

          {selectedModel?.installed &&
            status?.loaded_model_id !== selectedModel.id &&
            !status?.loading_model_id &&
            !generatingJobId && (
              <button
                onClick={handlePreload}
                className="px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#3b82f6]/15 hover:bg-[#3b82f6]/25 border border-[#3b82f6]/40 text-[#3b82f6]"
              >
                Carica in RAM
              </button>
            )}

          <button
            onClick={handleUnload}
            disabled={!status?.loaded_model_id}
            className="px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#0e1014] hover:bg-[#1e2330] disabled:opacity-40 border border-[#242936] text-slate-200"
          >
            Unload RAM
          </button>
        </div>
      </div>

      {status?.loading_model_id && !generatingJobId && (
        <div className="px-3 py-2 rounded-md bg-[#161920] border border-[#3b82f6]/40 flex items-center gap-3 text-xs">
          <Loader2 className="w-3.5 h-3.5 text-[#3b82f6] animate-spin shrink-0" />
          <span className="text-slate-200">{status.loading_message || "Caricamento modello in RAM/Metal..."}</span>
          <div className="flex-1 h-1.5 bg-[#0e1014] rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-[#3b82f6] to-[#10b981] transition-all duration-300"
              style={{ width: `${Math.max(8, status.loading_progress || 15)}%` }}
            />
          </div>
          <span className="font-mono text-slate-400">{Math.round(status.loading_progress || 0)}%</span>
        </div>
      )}

      {status && !status.available && (
        <div className="px-3 py-2 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-200 text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{status.error || "Runtime mlx-audio non disponibile."}</span>
        </div>
      )}

      {/* Main 2-column DAW Workspace */}
      <div className="flex-1 min-h-0 flex gap-3 overflow-hidden">
        {/* Left: Script Editor + Output Player */}
        <div className="flex-1 min-w-0 flex flex-col gap-3 overflow-hidden">
          {/* 2. Script & Direction Editor */}
          <div className="flex-1 min-h-0 bg-[#161920] border border-[#242936] rounded-lg p-3 flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
                Script &amp; Tag Espressivi
              </div>
              <div className="flex flex-wrap items-center gap-1">
                {(selectedModel?.tags || []).map((tag) => {
                  const colorCls =
                    tag.category === "speaker"
                      ? "text-[#3b82f6] border-[#3b82f6]/30"
                      : tag.category === "emotion"
                      ? "text-amber-300 border-amber-500/30"
                      : tag.category === "pause"
                      ? "text-[#10b981] border-[#10b981]/30"
                      : "text-slate-300 border-[#242936]";
                  return (
                    <button
                      key={`${tag.category}-${tag.label}`}
                      onClick={() => insertSnippet(tag.snippet)}
                      className={`px-2 py-0.5 rounded bg-[#0e1014] hover:bg-[#1e2330] border text-[11px] font-mono transition-colors ${colorCls}`}
                      title={`Inserisci ${tag.snippet.trim()}`}
                    >
                      {tag.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <textarea
              ref={textAreaRef}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Scrivi qui il testo da sintetizzare in italiano o altra lingua..."
              className="flex-1 w-full resize-none bg-[#0e1014] border border-[#242936] focus:border-[#3b82f6] rounded-md p-3 text-sm text-slate-100 leading-relaxed focus:outline-none"
            />

            <div className="flex items-center justify-between text-xs text-slate-400">
              <div className="flex items-center gap-3 font-mono">
                <span>{text.length} caratteri</span>
                <span>~{estSeconds}s stimati</span>
                {selectedModel && <span className="text-slate-500">{selectedModel.description}</span>}
              </div>

              <div className="flex items-center gap-2">
                {generatingJobId ? (
                  <button
                    onClick={handleCancelGenerate}
                    className="px-3.5 py-1.5 rounded-md text-xs font-semibold bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-200 flex items-center gap-1.5"
                  >
                    <Square className="w-3.5 h-3.5 fill-current" />
                    Annulla
                  </button>
                ) : (
                  <button
                    onClick={handleGenerate}
                    disabled={!selectedModel?.installed || !text.trim() || !status?.available}
                    className="px-4 py-1.5 rounded-md text-xs font-semibold bg-[#10b981] hover:bg-[#059669] disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 flex items-center gap-1.5"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    Genera Voce
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* 5. Output Player & DAW Integration */}
          <div className="bg-[#161920] border border-[#242936] rounded-lg p-3 flex flex-col gap-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  onClick={togglePlay}
                  disabled={!activeJob || activeJob.status !== "done"}
                  className="w-8 h-8 rounded-md bg-[#10b981] hover:bg-[#059669] disabled:opacity-40 text-slate-950 flex items-center justify-center"
                >
                  {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 fill-current" />}
                </button>
                <button
                  onClick={() => {
                    wsRef.current?.setTime(0);
                    setCurrentTime(0);
                  }}
                  disabled={!activeJob || activeJob.status !== "done"}
                  className="p-1.5 rounded-md bg-[#0e1014] hover:bg-[#1e2330] disabled:opacity-40 border border-[#242936] text-slate-300"
                >
                  <SkipBack className="w-3.5 h-3.5" />
                </button>
                <div className="text-xs font-mono text-slate-300">
                  {fmt(currentTime)} / {fmt(activeJob?.duration || 0)}
                </div>
                {activeJob?.status === "done" && (
                  <span className="px-2 py-0.5 rounded bg-[#0e1014] border border-[#242936] text-[11px] font-mono text-[#10b981]">
                    {activeJob.sample_rate} Hz WAV
                  </span>
                )}
                {activeJob && (activeJob.status === "queued" || activeJob.status === "running") && (
                  <span className="flex items-center gap-1.5 text-xs text-[#3b82f6]">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    {activeJob.message}
                  </span>
                )}
                {activeJob?.status === "error" && (
                  <span className="text-xs text-rose-400 truncate max-w-md">{activeJob.message}</span>
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={handleExportWav}
                  disabled={!activeJob || activeJob.status !== "done"}
                  className="px-3 py-1.5 rounded-md text-xs font-medium bg-[#0e1014] hover:bg-[#1e2330] disabled:opacity-40 border border-[#242936] text-slate-200 flex items-center gap-1.5"
                >
                  <Save className="w-3.5 h-3.5" />
                  Export WAV
                </button>
                <button
                  onClick={() => activeJob && onSendToAudioStudio(activeJob.audio_path)}
                  disabled={!activeJob || activeJob.status !== "done"}
                  className="px-3 py-1.5 rounded-md text-xs font-semibold bg-[#3b82f6] hover:bg-[#2563eb] disabled:opacity-40 text-white flex items-center gap-1.5"
                >
                  <ArrowRightCircle className="w-3.5 h-3.5" />
                  Invia ad Audio Studio
                </button>
              </div>
            </div>

            {activeJob && (activeJob.status === "queued" || activeJob.status === "running") && (
              <div className="flex items-center gap-3 text-xs bg-[#0e1014] border border-[#242936] rounded-md px-2.5 py-1.5">
                <Loader2 className="w-3.5 h-3.5 text-[#3b82f6] animate-spin shrink-0" />
                <span className="text-slate-200 truncate">{activeJob.message}</span>
                <div className="flex-1 h-1.5 bg-[#161920] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-[#3b82f6] to-[#10b981] transition-all duration-300"
                    style={{ width: `${Math.max(5, activeJob.progress)}%` }}
                  />
                </div>
                <span className="font-mono text-slate-400">{Math.round(activeJob.progress)}%</span>
              </div>
            )}

            <div
              ref={waveContainerRef}
              className="w-full min-h-[76px] bg-[#0e1014] border border-[#242936] rounded-md px-2 flex items-center justify-center"
            >
              {(!activeJob || activeJob.status !== "done") && (
                <span className="text-xs text-slate-500">
                  La forma d&apos;onda apparirà qui al termine della generazione.
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Right Column: Voice Control + Advanced + History */}
        <aside className="w-80 shrink-0 flex flex-col gap-3 overflow-y-auto pr-0.5">
          {/* 3. Voice Control Panel */}
          <div className="bg-[#161920] border border-[#242936] rounded-lg p-3 flex flex-col gap-2.5">
            <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
              Controllo Voce
            </div>

            <div className="grid grid-cols-3 gap-1 bg-[#0e1014] p-1 rounded-md border border-[#242936]">
              <button
                onClick={() => setMode("standard")}
                className={`py-1 rounded text-[11px] font-medium ${
                  mode === "standard"
                    ? "bg-[#3b82f6]/20 text-[#3b82f6] border border-[#3b82f6]/40"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                Standard
              </button>
              <button
                onClick={() => setMode("voice_design")}
                disabled={!selectedModel?.supports_voice_design}
                className={`py-1 rounded text-[11px] font-medium disabled:opacity-30 ${
                  mode === "voice_design"
                    ? "bg-[#3b82f6]/20 text-[#3b82f6] border border-[#3b82f6]/40"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                Voice Design
              </button>
              <button
                onClick={() => setMode("clone")}
                disabled={!selectedModel?.supports_cloning}
                className={`py-1 rounded text-[11px] font-medium disabled:opacity-30 ${
                  mode === "clone"
                    ? "bg-[#3b82f6]/20 text-[#3b82f6] border border-[#3b82f6]/40"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                Voice Clone
              </button>
            </div>

            {mode === "standard" && (
              <div className="flex flex-col gap-2">
                {(selectedModel?.voices || []).length > 0 ? (
                  <div className="flex flex-col gap-1">
                    <label className="text-[11px] text-slate-400">
                      Cast Voci ({selectedModel?.voices?.length} integrate)
                    </label>
                    <select
                      value={selectedVoice}
                      onChange={(e) => setSelectedVoice(e.target.value)}
                      className="bg-[#0e1014] border border-[#242936] rounded-md px-2 py-1.5 text-xs text-slate-100"
                    >
                      <option value="none">🌐 Nessuna voce (accento nativo libero)</option>
                      {["lorenzo", "ginevra"]
                        .filter((v) => (selectedModel?.voices || []).includes(v))
                        .map((v) => (
                          <option key={v} value={v}>
                            {ZONOS_VOICE_LABELS[v] || v}
                          </option>
                        ))}
                      {(selectedModel?.voices || [])
                        .filter((v) => v !== "lorenzo" && v !== "ginevra")
                        .map((v) => (
                          <option key={v} value={v}>
                            {ZONOS_VOICE_LABELS[v] || v}
                          </option>
                        ))}
                    </select>
                    {selectedModel?.id === "zonos3_mini" && language === "it" && selectedVoice && !["lorenzo", "ginevra", "none"].includes(selectedVoice) && (
                      <div className="p-1.5 rounded bg-amber-500/10 border border-amber-500/30 text-[10px] text-amber-200">
                        Tip: per italiano naturale usa <b>Lorenzo</b>, <b>Ginevra</b>, <b>Nessuna voce</b> oppure abbassa <b>Speaker Guidance</b>.
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Usa la voce predefinita del modello selezionato. Ottimale per test rapidi e lettura neutra.
                  </p>
                )}
              </div>
            )}

            {selectedModel?.id === "zonos3_mini" && (
              <div className="mt-1 pt-2 border-t border-[#242936] flex flex-col gap-2 text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-300 uppercase tracking-wider text-[10px]">
                    Controlli ZONOS3-Mini
                  </span>
                  <button
                    onClick={() => setZonos(DEFAULT_ZONOS)}
                    className="text-[10px] text-[#3b82f6] hover:underline"
                  >
                    Reset
                  </button>
                </div>

                <div className="flex flex-col gap-0.5">
                  <div className="flex justify-between text-slate-400">
                    <span>Speaker Guidance (CFG)</span>
                    <span className="font-mono text-slate-200">{zonos.speaker_cfg_scale.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2.5}
                    step={0.05}
                    value={zonos.speaker_cfg_scale}
                    onChange={(e) => setZonos({ ...zonos, speaker_cfg_scale: parseFloat(e.target.value) })}
                    className="accent-[#10b981]"
                  />
                </div>

                <div className="flex flex-col gap-0.5">
                  <div className="flex justify-between text-slate-400">
                    <span>Speaking Rate</span>
                    <span className="font-mono text-slate-200">{zonos.speaking_rate.toFixed(1)} b/s</span>
                  </div>
                  <input
                    type="range"
                    min={6.5}
                    max={28.0}
                    step={0.5}
                    value={zonos.speaking_rate}
                    onChange={(e) => setZonos({ ...zonos, speaking_rate: parseFloat(e.target.value) })}
                    className="accent-[#3b82f6]"
                  />
                </div>

                <div className="flex flex-col gap-0.5">
                  <div className="flex justify-between text-slate-400">
                    <span>Loudness</span>
                    <span className="font-mono text-slate-200">{zonos.loudness.toFixed(0)} LUFS</span>
                  </div>
                  <input
                    type="range"
                    min={-30}
                    max={-14}
                    step={1}
                    value={zonos.loudness}
                    onChange={(e) => setZonos({ ...zonos, loudness: parseFloat(e.target.value) })}
                    className="accent-[#3b82f6]"
                  />
                </div>

                <div className="flex flex-col gap-0.5">
                  <div className="flex justify-between text-slate-400">
                    <span>Bandwidth (Fmax)</span>
                    <span className="font-mono text-slate-200">{(zonos.fmax / 1000).toFixed(1)} kHz</span>
                  </div>
                  <input
                    type="range"
                    min={8000}
                    max={22050}
                    step={500}
                    value={zonos.fmax}
                    onChange={(e) => setZonos({ ...zonos, fmax: parseInt(e.target.value, 10) })}
                    className="accent-[#3b82f6]"
                  />
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-slate-400">
                      <span>Top-P</span>
                      <span className="font-mono text-slate-200">{zonos.top_p.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.02}
                      value={zonos.top_p}
                      onChange={(e) => setZonos({ ...zonos, top_p: parseFloat(e.target.value) })}
                      className="accent-[#3b82f6]"
                    />
                  </div>
                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-slate-400">
                      <span>Rep. Pen.</span>
                      <span className="font-mono text-slate-200">{zonos.repetition_penalty.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={1.0}
                      max={4.0}
                      step={0.1}
                      value={zonos.repetition_penalty}
                      onChange={(e) => setZonos({ ...zonos, repetition_penalty: parseFloat(e.target.value) })}
                      className="accent-[#3b82f6]"
                    />
                  </div>
                </div>
              </div>
            )}

            {mode === "voice_design" && (
              <div className="flex flex-col gap-2">
                {(selectedModel?.voice_design_presets || []).length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {(selectedModel?.voice_design_presets || []).map((p) => (
                      <button
                        key={p.label}
                        onClick={() => setVoiceDescription(p.prompt)}
                        className="px-2 py-0.5 rounded bg-[#0e1014] hover:bg-[#1e2330] border border-[#242936] text-[10px] text-[#10b981]"
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                )}
                <label className="text-[11px] text-slate-400">
                  Descrizione timbro, età, ritmo, emozione
                </label>
                <textarea
                  rows={3}
                  value={voiceDescription}
                  onChange={(e) => setVoiceDescription(e.target.value)}
                  className="w-full bg-[#0e1014] border border-[#242936] rounded-md p-2 text-xs text-slate-100 focus:outline-none focus:border-[#3b82f6]"
                />
              </div>
            )}

            {mode === "clone" && (
              <div
                className="flex flex-col gap-2"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  const f = e.dataTransfer.files?.[0];
                  if (f) handleBrowserRefFile(f);
                }}
              >
                <button
                  onClick={handlePickRefFile}
                  className="w-full py-2 px-2.5 rounded-md border border-dashed border-[#242936] hover:border-[#3b82f6] bg-[#0e1014] text-xs text-slate-300 flex items-center justify-center gap-1.5"
                >
                  <Upload className="w-3.5 h-3.5 text-[#3b82f6]" />
                  {refLabel ? `Ref: ${refLabel}` : "Carica o trascina clip audio (3–15s)"}
                </button>

                {stems.length > 0 && (
                  <div className="flex flex-col gap-1">
                    <label className="text-[11px] text-slate-400 flex items-center gap-1">
                      <Wand2 className="w-3 h-3 text-[#10b981]" />
                      Usa Stem da Audio Studio
                    </label>
                    <select
                      value={stems.some((s) => s.path === refAudioPath) ? refAudioPath : ""}
                      onChange={(e) => {
                        const s = stems.find((x) => x.path === e.target.value);
                        if (s) {
                          setRefAudioPath(s.path);
                          setRefLabel(s.label);
                          setRefSampleRate(s.sample_rate);
                        }
                      }}
                      className="bg-[#0e1014] border border-[#242936] rounded-md px-2 py-1.5 text-xs text-slate-200"
                    >
                      <option value="">Seleziona stem esistente...</option>
                      {stems.map((s) => (
                        <option key={s.path} value={s.path}>
                          {s.label} ({s.duration}s, {(s.sample_rate / 1000).toFixed(1)} kHz)
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {lowRefSrWarning && (
                  <div className="p-2 rounded bg-amber-500/15 border border-amber-500/40 text-[11px] text-amber-200 flex items-start gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                    <span>
                      Sample rate riferimento ({refSampleRate} Hz) inferiore a 44.1 kHz: qualità cloning ridotta.
                    </span>
                  </div>
                )}

                <div className="flex flex-col gap-1">
                  <div className="flex items-center justify-between">
                    <label className="text-[11px] text-slate-400">Trascrizione riferimento (ref_text)</label>
                    <button
                      onClick={handleTranscribeRef}
                      disabled={!refAudioPath || isTranscribingRef}
                      className="text-[11px] text-[#10b981] hover:underline disabled:opacity-40 flex items-center gap-1"
                    >
                      {isTranscribingRef ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Mic className="w-3 h-3" />
                      )}
                      Auto-trascrivi (Whisper)
                    </button>
                  </div>
                  <textarea
                    rows={2}
                    value={refText}
                    onChange={(e) => setRefText(e.target.value)}
                    placeholder="Testo pronunciato nella clip di riferimento..."
                    className="w-full bg-[#0e1014] border border-[#242936] rounded-md p-2 text-xs text-slate-100 focus:outline-none focus:border-[#3b82f6]"
                  />
                </div>
              </div>
            )}
          </div>

          {/* 4. Collapsible Advanced Controls */}
          <div className="bg-[#161920] border border-[#242936] rounded-lg p-3 flex flex-col gap-2">
            <button
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex items-center justify-between text-xs font-semibold text-slate-200 uppercase tracking-wider"
            >
              <span>Parametri Avanzati</span>
              {showAdvanced ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>

            {showAdvanced && (
              <div className="flex flex-col gap-2.5 pt-1 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-400">Lingua</span>
                  <select
                    value={language}
                    onChange={(e) => setLanguage(e.target.value)}
                    className="bg-[#0e1014] border border-[#242936] rounded px-2 py-1 text-xs text-slate-100"
                  >
                    {LANGUAGES.map((l) => (
                      <option key={l.code} value={l.code}>
                        {l.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex flex-col gap-1">
                  <div className="flex justify-between text-slate-400">
                    <span>Velocità</span>
                    <span className="font-mono text-slate-200">{speed.toFixed(2)}x</span>
                  </div>
                  <input
                    type="range"
                    min={0.6}
                    max={1.6}
                    step={0.05}
                    value={speed}
                    onChange={(e) => setSpeed(parseFloat(e.target.value))}
                    className="accent-[#3b82f6]"
                  />
                </div>

                <div className="flex flex-col gap-1">
                  <div className="flex justify-between text-slate-400">
                    <span>Temperatura</span>
                    <span className="font-mono text-slate-200">{temperature.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1.2}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => setTemperature(parseFloat(e.target.value))}
                    className="accent-[#3b82f6]"
                  />
                </div>

                <div className="flex items-center justify-between gap-2">
                  <label className="flex items-center gap-1.5 text-slate-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={fixedSeed}
                      onChange={(e) => setFixedSeed(e.target.checked)}
                      className="accent-[#10b981]"
                    />
                    Seed fisso
                  </label>
                  <input
                    type="number"
                    disabled={!fixedSeed}
                    value={seed}
                    onChange={(e) => setSeed(parseInt(e.target.value || "0", 10))}
                    className="w-24 bg-[#0e1014] border border-[#242936] disabled:opacity-40 rounded px-2 py-1 font-mono text-xs text-slate-100"
                  />
                </div>
              </div>
            )}
          </div>

          {/* 5b. Compact History */}
          <div className="flex-1 min-h-[160px] bg-[#161920] border border-[#242936] rounded-lg p-3 flex flex-col gap-2">
            <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
              Storico Generazioni ({jobs.length})
            </div>
            <div className="flex-1 overflow-y-auto flex flex-col gap-1.5">
              {jobs.length === 0 && (
                <div className="text-xs text-slate-500">Nessuna generazione ancora.</div>
              )}
              {jobs.map((j) => (
                <div
                  key={j.job_id}
                  onClick={() => setActiveJob(j)}
                  className={`p-2 rounded-md border cursor-pointer transition-colors ${
                    activeJob?.job_id === j.job_id
                      ? "bg-[#1e2330] border-[#3b82f6]/50"
                      : "bg-[#0e1014] border-[#242936] hover:border-slate-600"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 text-[11px]">
                    <span className="font-medium text-slate-200 truncate">{j.model_id}</span>
                    <span className="font-mono text-slate-400">
                      {j.status === "done" ? `${j.duration}s` : j.status}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 line-clamp-2 mt-0.5">{j.text}</p>
                  <div className="flex items-center justify-end gap-2 mt-1.5">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        handleReuseJob(j);
                      }}
                      className="text-[10px] text-[#3b82f6] hover:underline flex items-center gap-0.5"
                    >
                      <RotateCcw className="w-3 h-3" />
                      Riusa
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteJob(j.job_id);
                      }}
                      className="text-[10px] text-slate-500 hover:text-rose-400"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
};
