import React, { useEffect, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { FileAudio, Loader2 } from "lucide-react";
import { api } from "./api";
import { InspectorPanel } from "./components/InspectorPanel";
import { ModelManagerModal } from "./components/ModelManagerModal";
import { StemStudioView } from "./components/StemStudioView";
import { StudioTab, TopBar } from "./components/TopBar";
import { TranscriptEditor } from "./components/TranscriptEditor";
import { TtsStudio } from "./components/TtsStudio";
import { WaveformStage } from "./components/WaveformStage";
import {
  EdlCut,
  ExportFormat,
  HealthStatus,
  ModelInfo,
  ModelsDirSettings,
  PipelineProgressEvent,
  ProcessParams,
  SubtitleFormat,
  WordToken,
} from "./types";

export default function App() {
  const [activeTab, setActiveTab] = useState<StudioTab>("audio");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [dirSettings, setDirSettings] = useState<ModelsDirSettings | null>(null);
  const [modelsOpen, setModelsOpen] = useState(false);

  const [jobId, setJobId] = useState<string | null>(null);
  const [duration, setDuration] = useState(0);
  const [isVideo, setIsVideo] = useState(false);
  const [tracks, setTracks] = useState<string[]>([]);
  const [words, setWords] = useState<WordToken[]>([]);
  const [edlCuts, setEdlCuts] = useState<EdlCut[]>([]);
  const [currentTime, setCurrentTime] = useState(0);
  const [seekRequest, setSeekRequest] = useState<number | null>(null);

  const [params, setParams] = useState<ProcessParams>({
    stages: { separate: true, enhance: true, transcribe: true },
    speakers: "auto",
    denoise: 65,
    enhance: 50,
    temperature: 0.5,
    dry_wet: 85,
  });

  const [exportFormat, setExportFormat] = useState<ExportFormat>("master_wav");
  const [normalizeLufs, setNormalizeLufs] = useState(true);
  const [subtitleFormat, setSubtitleFormat] = useState<SubtitleFormat>("srt");
  const [outputDir, setOutputDir] = useState("~/Desktop");

  const [isProcessing, setIsProcessing] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [progressInfo, setProgressInfo] = useState<PipelineProgressEvent | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Startup health gate + initial model scan
  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const h = await api.health();
        if (!active) return;
        setHealth(h);
        const [mList, mDir] = await Promise.all([api.listModels(), api.getModelsDir()]);
        if (!active) return;
        setModels(mList);
        setDirSettings(mDir);
      } catch {
        if (active) setTimeout(poll, 800);
      }
    };
    poll();
    return () => {
      active = false;
    };
  }, []);

  // Subscribe to model download progress SSE
  useEffect(() => {
    if (!health) return;
    const es = api.subscribeModels(setModels);
    return () => es.close();
  }, [Boolean(health)]);

  // Tauri native drag-and-drop
  useEffect(() => {
    let unlisten: (() => void) | null = null;
    (async () => {
      try {
        const webview = getCurrentWebview();
        unlisten = await webview.onDragDropEvent((event) => {
          if (event.payload.type === "drop" && event.payload.paths.length > 0) {
            handleImportPath(event.payload.paths[0]);
          }
        });
      } catch {
        // Fallback when running in pure Vite browser
      }
    })();
    return () => {
      unlisten?.();
    };
  }, []);

  const handleImportPath = async (filePath: string) => {
    try {
      setToast("Estrazione audio con FFmpeg...");
      const res = await api.uploadByPath(filePath);
      setJobId(res.job_id);
      setDuration(res.duration);
      setIsVideo(res.is_video);
      setTracks(["original"]);
      setWords([]);
      setEdlCuts([]);
      setToast("Media pronto.");
    } catch (err) {
      setToast(`Errore importazione: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleImportClick = async () => {
    try {
      const selected = await open({
        multiple: false,
        filters: [
          {
            name: "Audio/Video",
            extensions: ["mp4", "mov", "mkv", "wav", "mp3", "m4a", "flac"],
          },
        ],
      });
      if (typeof selected === "string" && selected) {
        await handleImportPath(selected);
      }
    } catch {
      fileInputRef.current?.click();
    }
  };

  const handleBrowserFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      setToast("Caricamento media...");
      const res = await api.uploadFile(file);
      setJobId(res.job_id);
      setDuration(res.duration);
      setIsVideo(res.is_video);
      setTracks(["original"]);
      setWords([]);
      setEdlCuts([]);
      setToast("Media pronto.");
    } catch (err) {
      setToast(`Errore upload: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRunPipeline = async () => {
    if (!jobId) return;
    setIsProcessing(true);
    setProgressInfo({
      stage: "init",
      progress: 1,
      message: "Avvio pipeline AI...",
      memory_used_gb: health?.memory_used_gb ?? 0,
      done: false,
    });

    const es = api.subscribeJob(jobId, (ev) => {
      setProgressInfo(ev);
      if (ev.done) {
        es.close();
        setIsProcessing(false);
        if (ev.result) {
          setTracks(ev.result.tracks);
          setWords(ev.result.words);
          setDuration(ev.result.duration);
          setToast("Pipeline completata.");
        } else if (ev.stage === "error") {
          setToast(ev.message);
        }
      }
    });

    try {
      await api.processJob(jobId, params);
    } catch (err) {
      es.close();
      setIsProcessing(false);
      setToast(`Errore avvio pipeline: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCutWord = (w: WordToken) => {
    const mid = (w.start + w.end) * 0.5;
    const exists = edlCuts.some((c) => mid >= c.start && mid <= c.end);
    if (exists) return;
    setEdlCuts((prev) => [...prev, { start: w.start, end: w.end, wordId: w.id }]);
  };

  const handleUndoCut = () => {
    setEdlCuts((prev) => prev.slice(0, -1));
  };

  const handleExport = async () => {
    if (!jobId) return;
    setIsExporting(true);
    try {
      const res = await api.exportJob(jobId, {
        format: exportFormat,
        normalize_lufs: normalizeLufs,
        subtitle_format: subtitleFormat,
        edl_cuts: edlCuts.map((c) => ({ start: c.start, end: c.end })),
        output_dir: outputDir,
      });
      setToast(`Esportati ${res.exported_files.length} file in ${outputDir}`);
    } catch (err) {
      setToast(`Errore export: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsExporting(false);
    }
  };

  const missingModels = models.some(
    (m) =>
      !m.installed &&
      ((m.stage === "separate" && params.stages.separate) ||
        (m.stage === "enhance" && params.stages.enhance) ||
        (m.stage === "transcribe" && params.stages.transcribe))
  );

  if (!health) {
    return (
      <div className="h-screen w-screen bg-[#0e1014] flex flex-col items-center justify-center gap-3 text-slate-300">
        <Loader2 className="w-7 h-7 text-[#3b82f6] animate-spin" />
        <div className="text-sm font-medium">Avvio backend audio VoxForge Studio...</div>
        <div className="text-xs text-slate-500">In attesa di 127.0.0.1:18421/api/health</div>
      </div>
    );
  }

  return (
    <div
      className="h-screen w-screen bg-[#0e1014] text-slate-100 flex flex-col overflow-hidden"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        const file = e.dataTransfer.files?.[0];
        if (file) {
          api.uploadFile(file).then((res) => {
            setJobId(res.job_id);
            setDuration(res.duration);
            setIsVideo(res.is_video);
            setTracks(["original"]);
            setWords([]);
            setEdlCuts([]);
          });
        }
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,video/*,.mkv"
        className="hidden"
        onChange={handleBrowserFileChange}
      />

      <TopBar
        activeTab={activeTab}
        onChangeTab={setActiveTab}
        health={health}
        stages={params.stages}
        onToggleStage={(key) =>
          setParams({
            ...params,
            stages: { ...params.stages, [key]: !params.stages[key] },
          })
        }
        missingModels={missingModels}
        onOpenModels={() => setModelsOpen(true)}
        onImportClick={handleImportClick}
        onRunPipeline={handleRunPipeline}
        canRun={Boolean(jobId) && !missingModels}
        isProcessing={isProcessing}
      />

      {activeTab === "audio" && isProcessing && progressInfo && (
        <div className="px-4 py-2 bg-[#161920] border-b border-[#242936] flex items-center gap-4 text-xs">
          <span className="text-[#10b981] font-medium uppercase">{progressInfo.stage}</span>
          <div className="flex-1 h-1.5 bg-[#0e1014] rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-[#3b82f6] to-[#10b981] transition-all"
              style={{ width: `${progressInfo.progress}%` }}
            />
          </div>
          <span className="text-slate-300">{progressInfo.message}</span>
          <span className="font-mono text-slate-400">{progressInfo.progress}%</span>
        </div>
      )}

      <main className={`flex-1 min-h-0 p-3 flex gap-3 ${activeTab === "audio" ? "" : "hidden"}`}>
        <div className="flex-1 min-w-0 flex flex-col gap-3">
          {!jobId ? (
            <div
              onClick={handleImportClick}
              className="flex-1 bg-[#161920] border-2 border-dashed border-[#242936] hover:border-[#3b82f6] rounded-lg flex flex-col items-center justify-center gap-2 cursor-pointer transition-colors"
            >
              <FileAudio className="w-10 h-10 text-[#3b82f6]" />
              <div className="text-sm font-medium text-slate-200">
                Trascina qui un file Audio o Video (MP4, MKV, WAV, MP3)
              </div>
              <div className="text-xs text-slate-500">
                oppure clicca per selezionare dal Finder
              </div>
            </div>
          ) : (
            <>
              <WaveformStage
                jobId={jobId}
                availableTracks={tracks}
                duration={duration}
                currentTime={currentTime}
                onTimeChange={setCurrentTime}
                edlCuts={edlCuts}
                seekRequest={seekRequest}
              />
              <TranscriptEditor
                words={words}
                currentTime={currentTime}
                edlCuts={edlCuts}
                onSeek={(t) => setSeekRequest(t)}
                onCutWord={handleCutWord}
                onUndoCut={handleUndoCut}
              />
            </>
          )}
        </div>

        <InspectorPanel
          params={params}
          onChangeParams={setParams}
          exportFormat={exportFormat}
          onChangeExportFormat={setExportFormat}
          normalizeLufs={normalizeLufs}
          onChangeNormalizeLufs={setNormalizeLufs}
          subtitleFormat={subtitleFormat}
          onChangeSubtitleFormat={setSubtitleFormat}
          outputDir={outputDir}
          onChangeOutputDir={setOutputDir}
          onExport={handleExport}
          canExport={Boolean(jobId)}
          isExporting={isExporting}
          isVideo={isVideo}
        />
      </main>

      <div className={`flex-1 min-h-0 flex flex-col ${activeTab === "tts" ? "" : "hidden"}`}>
        <TtsStudio
          onSendToAudioStudio={async (audioPath) => {
            await handleImportPath(audioPath);
            setActiveTab("audio");
          }}
          onNotify={setToast}
        />
      </div>

      <div className={`flex-1 min-h-0 flex flex-col ${activeTab === "stems" ? "" : "hidden"}`}>
        <StemStudioView
          models={models}
          onHandoffToVoice={(handoff) => {
            setJobId(handoff.voice_job_id);
            setDuration(handoff.duration);
            setIsVideo(false);
            setTracks(["original"]);
            setWords([]);
            setEdlCuts([]);
            setActiveTab("audio");
            setToast("Stem caricato in Restauro Voce.");
          }}
          onNotify={setToast}
        />
      </div>

      {toast && (
        <div className="h-7 shrink-0 bg-[#161920] border-t border-[#242936] px-4 flex items-center justify-between text-xs text-slate-300">
          <span>{toast}</span>
          <button onClick={() => setToast(null)} className="text-slate-500 hover:text-slate-200">
            Chiudi
          </button>
        </div>
      )}

      <ModelManagerModal
        isOpen={modelsOpen}
        onClose={() => setModelsOpen(false)}
        models={models}
        dirSettings={dirSettings}
        onRefreshSettings={(nextDir, nextModels) => {
          setDirSettings(nextDir);
          if (nextModels) setModels(nextModels);
        }}
      />
    </div>
  );
}
