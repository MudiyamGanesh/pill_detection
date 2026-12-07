import React from 'react';
import { Sliders, Sparkles } from 'lucide-react';

export default function DetectionSettings({
  confidence,
  setConfidence
}) {
  const presets = [
    { label: 'High Precision', value: 0.70, hint: '≥ 70%' },
    { label: 'Balanced', value: 0.50, hint: '50% (Calibrated)' },
    { label: 'High Sensitivity', value: 0.30, hint: '30%' }
  ];

  return (
    <div className="bg-white rounded-2xl border border-[#EAE8E3] shadow-xs p-5 space-y-4">
      
      {/* Header */}
      <div className="flex items-center justify-between pb-2.5 border-b border-[#EAE8E3]">
        <div className="flex items-center gap-2">
          <Sliders className="w-4 h-4 text-[#800020]" />
          <h2 className="text-sm font-semibold text-[#1C1917] tracking-tight">
            Sensitivity Tuning
          </h2>
        </div>
        <span className="inline-flex items-center gap-1 text-[11px] bg-[#FAF9F6] text-[#800020] font-medium px-2.5 py-0.5 rounded-full border border-[#800020]/20 font-mono">
          <Sparkles className="w-3 h-3" />
          <span>Pure Set Prediction</span>
        </span>
      </div>

      {/* Confidence Slider Row */}
      <div className="space-y-3">
        <div className="flex items-center justify-between text-xs">
          <span className="text-[#57534E] font-medium">Confidence Cutoff</span>
          <span className="font-mono font-bold text-xs text-[#800020] bg-[#800020]/10 px-2.5 py-0.5 rounded-full border border-[#800020]/20">
            {(confidence * 100).toFixed(0)}%
          </span>
        </div>

        {/* Minimal Slider */}
        <input
          type="range"
          min="0.05"
          max="0.95"
          step="0.05"
          value={confidence}
          onChange={(e) => setConfidence(parseFloat(e.target.value))}
          className="w-full accent-[#800020] cursor-pointer h-1.5 bg-[#EAE8E3] rounded-lg"
        />

        {/* 1-Click Preset Pills */}
        <div className="flex items-center gap-2 pt-1">
          {presets.map((preset) => {
            const isSelected = Math.abs(confidence - preset.value) < 0.01;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => setConfidence(preset.value)}
                className={`flex-1 py-1.5 px-2 rounded-xl text-xs font-medium border transition-all text-center ${
                  isSelected
                    ? 'border-[#800020] bg-[#800020] text-white shadow-2xs'
                    : 'border-[#EAE8E3] bg-[#FAF9F6] text-[#57534E] hover:border-[#800020]/40'
                }`}
              >
                <span>{preset.label}</span>
                <span className={`block text-[10px] ${isSelected ? 'text-white/80' : 'text-[#A8A29E]'}`}>
                  {preset.hint}
                </span>
              </button>
            );
          })}
        </div>

        {/* Stratification Legend Strip */}
        <div className="pt-1 flex items-center justify-between text-[11px] text-[#78716C] px-1">
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#15803D]" />
            <span>High (≥70%)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#F59E0B]" />
            <span>Medium (40-69%)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-[#DC2626]" />
            <span>Review (&lt;40%)</span>
          </div>
        </div>

      </div>

    </div>
  );
}
