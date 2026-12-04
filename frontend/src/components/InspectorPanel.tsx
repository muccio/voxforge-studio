import React from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { Download, FolderOpen, Sliders } from "lucide-react";
import {
  ExportFormat,
  ProcessParams,
  SpeakerMode,
  SubtitleFormat,
} from "../types";

interface InspectorPanelProps {
  params: ProcessParams;
  onChangeParams: (next: ProcessParams) => void;
  exportFormat: ExportFormat;
  onChangeExportFormat: (fmt: ExportFormat) => void;
  normalizeLufs: boolean;
  onChangeNormalizeLufs: (v: boolean) => void;
  subtitleFormat: SubtitleFormat;
  onChangeSubtitleFormat: (fmt: SubtitleFormat) => void;
  outputDir: string;
  onChangeOutputDir: (dir: string) => void;
  onExport: () => void;
  canExport: boolean;
  isExporting: boolean;
  isVideo: boolean;
}

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  params,
  onChangeParams,
  exportFormat,
  onChangeExportFormat,
  normalizeLufs,
  onChangeNormalizeLufs,
  subtitleFormat,
  onChangeSubtitleFormat,
  outputDir,
  onChangeOutputDir,
  onExport,
  canExport,
  isExporting,
  isVideo,
}) => {
  const nfe = Math.round(32 + (params.enhance / 100) * 32);

  const pickOutputFolder = async () => {
    try {
      const selected = await open({ directory: true, multiple: false });
      if (typeof selected === "string" && selected) {
        onChangeOutputDir(selected);
      }
    } catch {
      // ignore if outside Tauri
    }
  };

  return (
    <aside className="w-80 shrink-0 bg-[#161920] border border-[#242936] rounded-lg p-4 flex flex-col gap-5 overflow-y-auto">
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
          <Sliders className="w-3.5 h-3.5 text-[#3b82f6]" />
          Parametri AI Pipeline
        </div>

        <div className="space-y-1.5">
          <label className="text-xs text-slate-400 block">Parlanti (ClearerVoice)</label>
          <div className="grid grid-cols-3 gap-1 bg-[#0e1014] p-1 rounded border border-[#242936]">
            {(["1", "2", "auto"] as SpeakerMode[]).map((mode) => (
              <button
                key={mode}
                onClick={() => onChangeParams({ ...params, speakers: mode })}
                className={`py-1 rounded text-xs font-medium capitalize ${
                  params.speakers === mode
                    ? "bg-[#3b82f6] text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {mode === "auto" ? "Auto" : mode}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Denoise (UNet)</span>
            <span className="font-mono text-slate-200">{params.denoise}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={params.denoise}
            onChange={(e) =>
              onChangeParams({ ...params, denoise: Number(e.target.value) })
            }
            className="w-full accent-[#3b82f6]"
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Qualità Studio (NFE {nfe})</span>
            <span className="font-mono text-slate-200">{params.enhance}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={params.enhance}
            onChange={(e) =>
              onChangeParams({ ...params, enhance: Number(e.target.value) })
            }
            className="w-full accent-[#10b981]"
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Naturalezza (CFM τ)</span>
            <span className="font-mono text-slate-200">{params.temperature.toFixed(1)}</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={1.0}
            step={0.1}
            value={params.temperature}
            onChange={(e) =>
              onChangeParams({ ...params, temperature: Number(e.target.value) })
            }
            className="w-full accent-[#3b82f6]"
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Dry / Wet Mix</span>
            <span className="font-mono text-slate-200">{params.dry_wet}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={params.dry_wet}
            onChange={(e) =>
              onChangeParams({ ...params, dry_wet: Number(e.target.value) })
            }
            className="w-full accent-[#10b981]"
          />
        </div>
      </div>

      <div className="h-px bg-[#242936]" />

      <div className="space-y-3">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Esportazione
        </div>

        <div className="space-y-1">
          <label className="text-xs text-slate-400 block">Formato Output</label>
          <select
            value={exportFormat}
            onChange={(e) => onChangeExportFormat(e.target.value as ExportFormat)}
            className="w-full bg-[#0e1014] border border-[#242936] rounded px-2.5 py-1.5 text-xs text-slate-200"
          >
            <option value="master_wav">Master WAV (24-bit / 48 kHz)</option>
            <option value="stems_wav">Stems Separati WAV (24-bit / 48 kHz)</option>
            <option value="video_mux" disabled={!isVideo}>
              Video Remux (Audio Master)
            </option>
          </select>
        </div>

        <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
          <span>Normalizzazione Broadcast -16 LUFS</span>
          <input
            type="checkbox"
            checked={normalizeLufs}
            onChange={(e) => onChangeNormalizeLufs(e.target.checked)}
            className="accent-[#10b981]"
          />
        </label>

        <div className="space-y-1">
          <label className="text-xs text-slate-400 block">Sottotitoli / Testo</label>
          <select
            value={subtitleFormat}
            onChange={(e) => onChangeSubtitleFormat(e.target.value as SubtitleFormat)}
            className="w-full bg-[#0e1014] border border-[#242936] rounded px-2.5 py-1.5 text-xs text-slate-200"
          >
            <option value="none">Nessuno</option>
            <option value="srt">SRT (SubRip)</option>
            <option value="vtt">VTT (WebVTT)</option>
            <option value="txt">TXT (Trascrizione)</option>
          </select>
        </div>

        <div className="space-y-1">
          <label className="text-xs text-slate-400 block">Cartella Destinazione</label>
          <div className="flex gap-1.5">
            <input
              type="text"
              value={outputDir}
              onChange={(e) => onChangeOutputDir(e.target.value)}
              placeholder="~/Desktop/VoxForgeExport"
              className="flex-1 min-w-0 bg-[#0e1014] border border-[#242936] rounded px-2 py-1.5 text-xs text-slate-200"
            />
            <button
              onClick={pickOutputFolder}
              className="px-2.5 py-1.5 rounded bg-[#0e1014] border border-[#242936] hover:bg-[#1e2330] text-slate-200"
              title="Scegli cartella..."
            >
              <FolderOpen className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <button
          onClick={onExport}
          disabled={!canExport || isExporting || !outputDir.trim()}
          className="w-full py-2 rounded-md text-xs font-semibold bg-[#3b82f6] hover:bg-blue-600 disabled:opacity-40 disabled:cursor-not-allowed text-white flex items-center justify-center gap-1.5"
        >
          <Download className="w-3.5 h-3.5" />
          {isExporting ? "Esportazione..." : "Esporta File"}
        </button>
      </div>
    </aside>
  );
};
