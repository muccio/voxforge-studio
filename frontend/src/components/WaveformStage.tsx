import React, { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { Pause, Play, SkipBack, Volume2 } from "lucide-react";
import { api } from "../api";
import { EdlCut, TrackKey } from "../types";

interface WaveformStageProps {
  jobId: string | null;
  availableTracks: string[];
  duration: number;
  currentTime: number;
  onTimeChange: (t: number) => void;
  edlCuts: EdlCut[];
  seekRequest: number | null;
}

export const WaveformStage: React.FC<WaveformStageProps> = ({
  jobId,
  availableTracks,
  duration,
  currentTime,
  onTimeChange,
  edlCuts,
  seekRequest,
}) => {
  const origRef = useRef<HTMLDivElement | null>(null);
  const procRef = useRef<HTMLDivElement | null>(null);
  const wsOrig = useRef<WaveSurfer | null>(null);
  const wsProc = useRef<WaveSurfer | null>(null);

  const [activeCompare, setActiveCompare] = useState<"original" | "processed">("processed");
  const [selectedStem, setSelectedStem] = useState<TrackKey>("processed");
  const [isPlaying, setIsPlaying] = useState(false);

  const hasProcessed = availableTracks.includes("processed");

  useEffect(() => {
    if (!hasProcessed) {
      setActiveCompare("original");
      setSelectedStem("original");
    } else {
      setActiveCompare("processed");
      setSelectedStem("processed");
    }
  }, [hasProcessed, jobId]);

  useEffect(() => {
    if (!jobId || !origRef.current) return;

    wsOrig.current?.destroy();
    const orig = WaveSurfer.create({
      container: origRef.current,
      waveColor: "#475569",
      progressColor: "#3b82f6",
      cursorColor: "#60a5fa",
      height: 64,
      barWidth: 2,
      barGap: 1,
      normalize: true,
      url: api.audioUrl(jobId, "original"),
    });

    orig.on("timeupdate", (t) => {
      onTimeChange(t);
      const cut = edlCuts.find((c) => t >= c.start && t < c.end - 0.02);
      if (cut && orig.isPlaying()) {
        orig.setTime(cut.end);
        wsProc.current?.setTime(cut.end);
      }
    });

    orig.on("interaction", (t) => {
      wsProc.current?.setTime(t);
    });

    orig.on("finish", () => setIsPlaying(false));
    wsOrig.current = orig;

    return () => {
      orig.destroy();
      wsOrig.current = null;
    };
  }, [jobId]);

  useEffect(() => {
    if (!jobId || !procRef.current || !hasProcessed) return;
    const trackToLoad: TrackKey =
      selectedStem === "original" ? "processed" : selectedStem;

    wsProc.current?.destroy();
    const proc = WaveSurfer.create({
      container: procRef.current,
      waveColor: "#334155",
      progressColor: "#10b981",
      cursorColor: "#34d399",
      height: 64,
      barWidth: 2,
      barGap: 1,
      normalize: true,
      url: api.audioUrl(jobId, trackToLoad),
    });

    proc.on("interaction", (t) => {
      wsOrig.current?.setTime(t);
      onTimeChange(t);
    });

    wsProc.current = proc;
    return () => {
      proc.destroy();
      wsProc.current = null;
    };
  }, [jobId, hasProcessed, selectedStem]);

  useEffect(() => {
    if (wsOrig.current) {
      wsOrig.current.setMuted(activeCompare === "processed" && hasProcessed);
    }
    if (wsProc.current) {
      wsProc.current.setMuted(activeCompare === "original" || !hasProcessed);
    }
  }, [activeCompare, hasProcessed]);

  useEffect(() => {
    if (seekRequest === null) return;
    wsOrig.current?.setTime(seekRequest);
    wsProc.current?.setTime(seekRequest);
    onTimeChange(seekRequest);
  }, [seekRequest]);

  const togglePlay = () => {
    if (!wsOrig.current) return;
    if (isPlaying) {
      wsOrig.current.pause();
      wsProc.current?.pause();
      setIsPlaying(false);
    } else {
      const t = wsOrig.current.getCurrentTime();
      wsProc.current?.setTime(t);
      wsOrig.current.play();
      wsProc.current?.play();
      setIsPlaying(true);
    }
  };

  const resetPlayhead = () => {
    wsOrig.current?.setTime(0);
    wsProc.current?.setTime(0);
    onTimeChange(0);
  };

  const fmt = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const ms = Math.floor((sec % 1) * 10);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${ms}`;
  };

  return (
    <div className="bg-[#161920] border border-[#242936] rounded-lg p-3 flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2">
          <button
            onClick={resetPlayhead}
            disabled={!jobId}
            className="p-1.5 rounded bg-[#0e1014] border border-[#242936] hover:bg-[#1e2330] disabled:opacity-40"
            title="Riavvolgi"
          >
            <SkipBack className="w-4 h-4" />
          </button>
          <button
            onClick={togglePlay}
            disabled={!jobId}
            className="px-3 py-1.5 rounded bg-[#3b82f6] hover:bg-blue-600 disabled:opacity-40 text-white text-xs font-semibold flex items-center gap-1.5"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {isPlaying ? "Pausa" : "Riproduci"}
          </button>
          <span className="font-mono text-xs text-slate-400 ml-2">
            {fmt(currentTime)} / {fmt(duration)}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex items-center bg-[#0e1014] p-0.5 rounded border border-[#242936] text-xs">
            <button
              onClick={() => setActiveCompare("original")}
              className={`px-2.5 py-1 rounded transition-colors ${
                activeCompare === "original" || !hasProcessed
                  ? "bg-[#3b82f6] text-white font-medium"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              A: Originale
            </button>
            <button
              disabled={!hasProcessed}
              onClick={() => setActiveCompare("processed")}
              className={`px-2.5 py-1 rounded transition-colors disabled:opacity-30 ${
                activeCompare === "processed" && hasProcessed
                  ? "bg-[#10b981] text-slate-950 font-semibold"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              B: Elaborata
            </button>
          </div>

          {hasProcessed && (
            <select
              value={selectedStem}
              onChange={(e) => {
                setSelectedStem(e.target.value as TrackKey);
                setActiveCompare("processed");
              }}
              className="bg-[#0e1014] border border-[#242936] rounded px-2 py-1 text-xs text-slate-200"
            >
              <option value="processed">Master Mix</option>
              {availableTracks.includes("speaker_1") && (
                <option value="speaker_1">Speaker 1</option>
              )}
              {availableTracks.includes("speaker_2") && (
                <option value="speaker_2">Speaker 2</option>
              )}
            </select>
          )}
        </div>
      </div>

      <div className="space-y-2 relative">
        <div className="relative bg-[#0e1014] border border-[#242936] rounded p-2">
          <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-400 mb-1">
            <span className="flex items-center gap-1">
              <Volume2 className="w-3 h-3 text-[#3b82f6]" /> Originale
            </span>
            {edlCuts.length > 0 && (
              <span className="text-amber-400">{edlCuts.length} tagli EDL attivi</span>
            )}
          </div>
          <div ref={origRef} className="w-full" />
          {duration > 0 &&
            edlCuts.map((c, i) => (
              <div
                key={i}
                className="absolute top-6 bottom-2 bg-rose-500/25 border-x border-rose-500/70 pointer-events-none"
                style={{
                  left: `${(c.start / duration) * 100}%`,
                  width: `${Math.max(0.3, ((c.end - c.start) / duration) * 100)}%`,
                }}
              />
            ))}
        </div>

        {hasProcessed && (
          <div className="relative bg-[#0e1014] border border-[#242936] rounded p-2">
            <div className="text-[10px] uppercase tracking-wider text-[#10b981] mb-1">
              Elaborata ({selectedStem})
            </div>
            <div ref={procRef} className="w-full" />
            {duration > 0 &&
              edlCuts.map((c, i) => (
                <div
                  key={i}
                  className="absolute top-6 bottom-2 bg-rose-500/25 border-x border-rose-500/70 pointer-events-none"
                  style={{
                    left: `${(c.start / duration) * 100}%`,
                    width: `${Math.max(0.3, ((c.end - c.start) / duration) * 100)}%`,
                  }}
                />
              ))}
          </div>
        )}
      </div>
    </div>
  );
};
