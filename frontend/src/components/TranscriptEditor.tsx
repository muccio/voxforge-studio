import React, { useState } from "react";
import { Scissors, Undo2, User } from "lucide-react";
import { EdlCut, WordToken } from "../types";

interface TranscriptEditorProps {
  words: WordToken[];
  currentTime: number;
  edlCuts: EdlCut[];
  onSeek: (time: number) => void;
  onCutWord: (word: WordToken) => void;
  onUndoCut: () => void;
}

export const TranscriptEditor: React.FC<TranscriptEditorProps> = ({
  words,
  currentTime,
  edlCuts,
  onSeek,
  onCutWord,
  onUndoCut,
}) => {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const isCut = (w: WordToken) => {
    const mid = (w.start + w.end) * 0.5;
    return edlCuts.some((c) => mid >= c.start && mid <= c.end);
  };

  const grouped: { speaker: string; items: WordToken[] }[] = [];
  for (const w of words) {
    const last = grouped[grouped.length - 1];
    if (!last || last.speaker !== w.speaker) {
      grouped.push({ speaker: w.speaker, items: [w] });
    } else {
      last.items.push(w);
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent, w: WordToken) => {
    if (e.key === "Backspace" || e.key === "Delete") {
      e.preventDefault();
      onCutWord(w);
    }
  };

  return (
    <div className="flex-1 min-h-0 bg-[#161920] border border-[#242936] rounded-lg flex flex-col">
      <div className="px-3 py-2 border-b border-[#242936] flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
          <span>Editor Trascrizione Non Distruttivo (EDL)</span>
          <span className="text-slate-500">
            Clic: posiziona · Backspace / Alt+Clic: taglia parola
          </span>
        </div>
        <button
          onClick={onUndoCut}
          disabled={edlCuts.length === 0}
          className="px-2.5 py-1 rounded text-xs bg-[#0e1014] border border-[#242936] hover:bg-[#1e2330] disabled:opacity-40 flex items-center gap-1 text-slate-200"
        >
          <Undo2 className="w-3.5 h-3.5" />
          Annulla Taglio ({edlCuts.length})
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {words.length === 0 ? (
          <div className="h-full flex items-center justify-center text-xs text-slate-500">
            Nessuna trascrizione disponibile. Importa un file e avvia la pipeline con Trascrizione attiva.
          </div>
        ) : (
          grouped.map((grp, gIdx) => (
            <div key={gIdx} className="space-y-1.5">
              <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#0e1014] border border-[#242936] text-[11px] font-medium text-[#3b82f6]">
                <User className="w-3 h-3" />
                {grp.speaker}
              </div>
              <div className="flex flex-wrap gap-1 leading-relaxed">
                {grp.items.map((w) => {
                  const cut = isCut(w);
                  const active = currentTime >= w.start && currentTime <= w.end;
                  const selected = selectedId === w.id;
                  return (
                    <span
                      key={w.id}
                      tabIndex={0}
                      onKeyDown={(e) => handleKeyDown(e, w)}
                      onClick={(e) => {
                        setSelectedId(w.id);
                        if (e.altKey) {
                          onCutWord(w);
                        } else {
                          onSeek(w.start);
                        }
                      }}
                      title={`${w.start.toFixed(2)}s - ${w.end.toFixed(2)}s (Backspace o Alt+Clic per tagliare)`}
                      className={`group relative inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-sm cursor-pointer select-none outline-none transition-colors ${
                        cut
                          ? "line-through text-rose-400/60 bg-rose-950/20"
                          : active
                          ? "bg-[#3b82f6] text-white font-medium"
                          : selected
                          ? "bg-[#242936] text-white ring-1 ring-[#3b82f6]"
                          : "text-slate-200 hover:bg-[#242936]/70"
                      }`}
                    >
                      {w.word}
                      {!cut && selected && (
                        <button
                          onClick={(ev) => {
                            ev.stopPropagation();
                            onCutWord(w);
                          }}
                          className="text-rose-400 hover:text-rose-300"
                          title="Taglia parola"
                        >
                          <Scissors className="w-3 h-3" />
                        </button>
                      )}
                    </span>
                  );
                })}
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
