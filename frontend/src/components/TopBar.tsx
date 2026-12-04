import React from "react";
import { Cpu, HardDrive, Play, Sparkles, Upload, Wand2 } from "lucide-react";
import { HealthStatus, StageToggles } from "../types";

interface TopBarProps {
  health: HealthStatus | null;
  stages: StageToggles;
  onToggleStage: (key: keyof StageToggles) => void;
  missingModels: boolean;
  onOpenModels: () => void;
  onImportClick: () => void;
  onRunPipeline: () => void;
  canRun: boolean;
  isProcessing: boolean;
}

export const TopBar: React.FC<TopBarProps> = ({
  health,
  stages,
  onToggleStage,
  missingModels,
  onOpenModels,
  onImportClick,
  onRunPipeline,
  canRun,
  isProcessing,
}) => {
  const stageItems: { key: keyof StageToggles; label: string }[] = [
    { key: "separate", label: "Separa Voci" },
    { key: "enhance", label: "Studio Enhance" },
    { key: "transcribe", label: "Trascrizione" },
  ];

  return (
    <header className="h-14 shrink-0 bg-[#161920] border-b border-[#242936] px-4 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-md bg-gradient-to-br from-[#3b82f6] to-[#10b981] flex items-center justify-center">
            <Wand2 className="w-4 h-4 text-white" />
          </div>
          <span className="font-semibold tracking-tight text-sm text-white">
            VoxForge Studio
          </span>
        </div>

        <div className="h-5 w-px bg-[#242936]" />

        <div className="flex items-center gap-2 text-xs px-2.5 py-1 rounded bg-[#0e1014] border border-[#242936] text-slate-300">
          <Cpu className="w-3.5 h-3.5 text-[#10b981]" />
          <span>{health ? health.device.toUpperCase() : "CONNESSIONE..."}</span>
          {health && (
            <span className="text-slate-500">
              {health.memory_used_gb}/{health.memory_total_gb} GB
            </span>
          )}
        </div>
      </div>

      <div className="flex items-center gap-1.5 bg-[#0e1014] p-1 rounded-lg border border-[#242936]">
        {stageItems.map((s) => {
          const active = stages[s.key];
          return (
            <button
              key={s.key}
              onClick={() => onToggleStage(s.key)}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                active
                  ? "bg-[#3b82f6]/20 text-[#3b82f6] border border-[#3b82f6]/40"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              {s.label}
            </button>
          );
        })}
      </div>

      <div className="flex items-center gap-2">
        <button
          onClick={onImportClick}
          className="px-3 py-1.5 rounded-md text-xs font-medium bg-[#0e1014] hover:bg-[#1e2330] border border-[#242936] text-slate-200 flex items-center gap-1.5"
        >
          <Upload className="w-3.5 h-3.5" />
          Importa Media
        </button>

        <button
          onClick={onOpenModels}
          className="relative px-3 py-1.5 rounded-md text-xs font-medium bg-[#0e1014] hover:bg-[#1e2330] border border-[#242936] text-slate-200 flex items-center gap-1.5"
        >
          <HardDrive className="w-3.5 h-3.5 text-slate-300" />
          Modelli AI
          {missingModels && (
            <span
              title="Modelli AI mancanti"
              className="w-2 h-2 rounded-full bg-amber-400 animate-pulse"
            />
          )}
        </button>

        <button
          onClick={onRunPipeline}
          disabled={!canRun || isProcessing}
          className="px-4 py-1.5 rounded-md text-xs font-semibold bg-[#10b981] hover:bg-[#059669] disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 flex items-center gap-1.5 transition-colors"
        >
          {isProcessing ? (
            <Sparkles className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Play className="w-3.5 h-3.5 fill-current" />
          )}
          {isProcessing ? "Elaborazione..." : "Avvia Pipeline"}
        </button>
      </div>
    </header>
  );
};
