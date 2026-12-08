import React, { useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  CheckCircle2,
  Download,
  FolderOpen,
  RotateCcw,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import { ModelInfo, ModelsDirSettings } from "../types";

interface ModelManagerModalProps {
  isOpen: boolean;
  onClose: () => void;
  models: ModelInfo[];
  dirSettings: ModelsDirSettings | null;
  onRefreshSettings: (next: ModelsDirSettings, nextModels?: ModelInfo[]) => void;
}

export const ModelManagerModal: React.FC<ModelManagerModalProps> = ({
  isOpen,
  onClose,
  models,
  dirSettings,
  onRefreshSettings,
}) => {
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  if (!isOpen) return null;

  const anyDownloading = models.some((m) => m.downloading);

  const handleChooseFolder = async () => {
    if (anyDownloading) return;
    setErrorMsg(null);
    try {
      const selected = await open({ directory: true, multiple: false });
      if (typeof selected === "string" && selected) {
        const res = await api.setModelsDir(selected);
        onRefreshSettings(
          {
            models_dir: res.models_dir,
            free_space_gb: res.free_space_gb,
            writable: res.writable,
            default_dir: dirSettings?.default_dir || res.models_dir,
          },
          res.models
        );
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleResetDefault = async () => {
    if (anyDownloading || !dirSettings?.default_dir) return;
    setErrorMsg(null);
    try {
      const res = await api.setModelsDir(dirSettings.default_dir);
      onRefreshSettings(
        {
          models_dir: res.models_dir,
          free_space_gb: res.free_space_gb,
          writable: res.writable,
          default_dir: dirSettings.default_dir,
        },
        res.models
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDownloadAll = async () => {
    for (const m of models) {
      if (!m.installed && !m.downloading) {
        await api.downloadModel(m.id);
      }
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-2xl bg-[#161920] border border-[#242936] rounded-xl shadow-2xl overflow-hidden flex flex-col">
        <div className="px-5 py-3.5 border-b border-[#242936] flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white">Gestione Modelli AI</h2>
            <p className="text-xs text-slate-400">
              Scarica o gestisci i pesi locali su disco interno o SSD esterno
            </p>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded hover:bg-[#242936] text-slate-400 hover:text-white"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div className="bg-[#0e1014] border border-[#242936] rounded-lg p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-300">
                Cartella Modelli Attiva
              </span>
              <span className="text-xs font-mono text-[#10b981]">
                Spazio libero: {dirSettings ? `${dirSettings.free_space_gb.toFixed(1)} GB` : "--"}
              </span>
            </div>
            <div className="text-xs font-mono text-slate-400 break-all bg-[#161920] px-2.5 py-1.5 rounded border border-[#242936]">
              {dirSettings?.models_dir || "..."}
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={handleChooseFolder}
                disabled={anyDownloading}
                className="px-3 py-1.5 rounded text-xs font-medium bg-[#3b82f6] hover:bg-blue-600 disabled:opacity-40 text-white flex items-center gap-1.5"
              >
                <FolderOpen className="w-3.5 h-3.5" />
                Scegli cartella...
              </button>
              <button
                onClick={handleResetDefault}
                disabled={anyDownloading}
                className="px-3 py-1.5 rounded text-xs font-medium bg-[#161920] hover:bg-[#242936] border border-[#242936] disabled:opacity-40 text-slate-300 flex items-center gap-1.5"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Ripristina predefinita
              </button>
            </div>
            {errorMsg && <p className="text-xs text-rose-400">{errorMsg}</p>}
          </div>

          <div className="space-y-4 max-h-[55vh] overflow-y-auto pr-1">
            {[
              { title: "Restauro Voce & TTS", items: models.filter((m) => m.stage !== "stems") },
              { title: "Separazione Stem & DME", items: models.filter((m) => m.stage === "stems") },
            ]
              .filter((g) => g.items.length > 0)
              .map((group) => (
                <div key={group.title} className="space-y-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    {group.title}
                  </div>
                  {group.items.map((m) => (
              <div
                key={m.id}
                className="bg-[#0e1014] border border-[#242936] rounded-lg p-3.5 flex flex-col gap-2"
              >
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-xs font-semibold text-white">{m.name}</span>
                      {m.installed ? (
                        <span className="inline-flex items-center gap-1 text-[11px] text-[#10b981]">
                          <CheckCircle2 className="w-3.5 h-3.5" /> Installato
                        </span>
                      ) : (m.missing_files?.length ?? 0) > 0 && m.size_mb > 0 ? (
                        <span className="inline-flex items-center gap-1 text-[11px] text-amber-300">
                          Incompleto (mancano: {m.missing_files?.map((f) => f.split("/").pop()).join(", ")})
                        </span>
                      ) : null}
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono">
                      {m.size_mb} MB · Stage: {m.stage}
                    </div>
                  </div>

                  <div className="flex items-center gap-2">
                    {m.downloading ? (
                      <button
                        onClick={() => api.cancelModel(m.id)}
                        className="px-3 py-1 rounded text-xs font-medium bg-rose-500/20 text-rose-300 border border-rose-500/40 hover:bg-rose-500/30 flex items-center gap-1"
                      >
                        <XCircle className="w-3.5 h-3.5" /> Annulla
                      </button>
                    ) : m.installed ? (
                      <button
                        onClick={() => api.deleteModel(m.id)}
                        className="px-3 py-1 rounded text-xs font-medium bg-[#161920] hover:bg-rose-950/50 border border-[#242936] text-slate-300 hover:text-rose-300 flex items-center gap-1"
                      >
                        <Trash2 className="w-3.5 h-3.5" /> Elimina
                      </button>
                    ) : (m.missing_files?.length ?? 0) > 0 && m.size_mb > 0 ? (
                      <>
                        <button
                          onClick={() => api.downloadMissingModel(m.id)}
                          className="px-2.5 py-1 rounded text-xs font-medium bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 text-amber-200 flex items-center gap-1"
                        >
                          <Download className="w-3.5 h-3.5" /> Scarica mancanti
                        </button>
                        <button
                          onClick={() => api.deleteModel(m.id)}
                          className="px-2.5 py-1 rounded text-xs font-medium bg-[#161920] hover:bg-rose-950/50 border border-[#242936] text-slate-300 hover:text-rose-300 flex items-center gap-1"
                        >
                          <Trash2 className="w-3.5 h-3.5" /> Elimina
                        </button>
                      </>
                    ) : (
                      <button
                        onClick={() => api.downloadModel(m.id)}
                        className="px-3 py-1 rounded text-xs font-medium bg-[#10b981] hover:bg-[#059669] text-slate-950 flex items-center gap-1"
                      >
                        <Download className="w-3.5 h-3.5" /> Scarica
                      </button>
                    )}
                  </div>
                </div>

                {(m.downloading || m.progress > 0) && !m.installed && (
                  <div className="space-y-1">
                    <div className="h-1.5 w-full bg-[#161920] rounded-full overflow-hidden">
                      <div
                        className="h-full bg-[#3b82f6] transition-all"
                        style={{ width: `${m.progress}%` }}
                      />
                    </div>
                    <div className="text-[11px] text-slate-400 text-right font-mono">
                      {m.progress.toFixed(1)}%
                    </div>
                  </div>
                )}

                {m.error && <div className="text-xs text-rose-400">{m.error}</div>}
              </div>
                  ))}
                </div>
              ))}
          </div>
        </div>

        <div className="px-5 py-3 border-t border-[#242936] flex items-center justify-between">
          <button
            onClick={handleDownloadAll}
            disabled={anyDownloading || models.every((m) => m.installed)}
            className="px-4 py-1.5 rounded-md text-xs font-semibold bg-[#10b981] hover:bg-[#059669] disabled:opacity-40 text-slate-950 flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Scarica Tutti
          </button>
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-md text-xs font-medium bg-[#0e1014] border border-[#242936] hover:bg-[#1e2330] text-slate-200"
          >
            Chiudi
          </button>
        </div>
      </div>
    </div>
  );
};
