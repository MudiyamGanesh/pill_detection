import React from 'react';

export default function Header({ serverOnline = true, activeModelName = "RT-DETR-L End-to-End" }) {
  return (
    <header className="border-b border-[#EAE8E3] bg-white/80 backdrop-blur-md sticky top-0 z-40 transition-all">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        
        {/* Brand Lockup */}
        <div className="flex items-center gap-3">
          <img
            src="/logo.jpg"
            alt="Pillora Logo"
            className="w-10 h-10 rounded-xl object-cover shadow-sm ring-1 ring-black/10"
          />
          <div>
            <h1 className="text-lg font-bold text-[#1C1917] tracking-tight leading-none">
              Pillora
            </h1>
            <p className="text-xs text-[#78716C] mt-1 font-normal">
              Autonomous visual instance detection & count verification
            </p>
          </div>
        </div>

        {/* Right Status */}
        <div className="flex items-center gap-3">
          {/* Live Inference Chip */}
          <div className="flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-[#FAF9F6] border border-[#EAE8E3] text-xs shadow-2xs">
            <span className="relative flex h-2 w-2">
              <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${serverOnline ? 'bg-emerald-400' : 'bg-rose-400'}`} />
              <span className={`relative inline-flex rounded-full h-2 w-2 ${serverOnline ? 'bg-[#15803D]' : 'bg-[#DC2626]'}`} />
            </span>
            <span className="font-medium text-[#292524] hidden md:inline">{activeModelName}</span>
            <span className="text-[#15803D] font-mono text-[11px] font-semibold">Live</span>
          </div>
        </div>

      </div>
    </header>
  );
}
