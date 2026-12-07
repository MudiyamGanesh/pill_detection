import React, { useRef, useEffect } from 'react';
import { Eye, Download, ShieldCheck, Clock, Cpu, CheckCircle2, AlertTriangle, Layers } from 'lucide-react';

export default function DetectionResults({
  detectionResult = null,
  viewMode = 'annotated',
  setViewMode = () => {},
  previewUrl = null,
  imageDimensions = { width: 0, height: 0 },
  filteredPredictions = [],
  hoveredBoxId = null,
  setHoveredBoxId = () => {},
  confidence = 0.50,
  confidenceThreshold = 0.50,
  handleDownloadDetection = null,
  onDownload = null,
  isDetecting = false
}) {
  const singleCanvasRef = useRef(null);
  const sideCanvasRef = useRef(null);
  const imageElementRef = useRef(null);

  const downloadHandler = handleDownloadDetection || onDownload || (() => {});
  const activeCutoff = confidence ?? confidenceThreshold ?? 0.50;

  // Derive predictions safely from either filteredPredictions prop or detectionResult
  const sourcePredictions = (Array.isArray(filteredPredictions) && filteredPredictions.length > 0)
    ? filteredPredictions
    : (detectionResult?.predictions || []);

  const effectivePredictions = sourcePredictions.filter(
    (p) => (p?.confidence ?? 0) >= activeCutoff
  );

  // Compute confidence stratification safely
  const highConf = effectivePredictions.filter((p) => (p?.confidence ?? 0) >= 0.70);
  const medConf = effectivePredictions.filter((p) => (p?.confidence ?? 0) >= 0.40 && (p?.confidence ?? 0) < 0.70);
  const lowConf = effectivePredictions.filter((p) => (p?.confidence ?? 0) < 0.40);
  const reviewRequired = lowConf.length > 0;

  const avgConfidence = effectivePredictions.length > 0
    ? (effectivePredictions.reduce((acc, p) => acc + (p?.confidence ?? 0), 0) / effectivePredictions.length * 100).toFixed(1)
    : 0;

  // Render bounding boxes onto HTML5 Canvas
  const drawScene = (canvas, isAnnotated) => {
    if (!canvas || !previewUrl) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = imageElementRef.current || new Image();
    const render = () => {
      canvas.width = img.naturalWidth || imageDimensions?.width || 640;
      canvas.height = img.naturalHeight || imageDimensions?.height || 640;

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      if (!isAnnotated) return;

      // Draw Accepted Pill Bounding Boxes
      effectivePredictions.forEach((pred, idx) => {
        const [x1_norm, y1_norm, x2_norm, y2_norm] = pred.box_normalized || [0, 0, 0, 0];
        const x = x1_norm * canvas.width;
        const y = y1_norm * canvas.height;
        const w = (x2_norm - x1_norm) * canvas.width;
        const h = (y2_norm - y1_norm) * canvas.height;

        const isHovered = hoveredBoxId === pred.id;
        const isBorderline = (pred.confidence ?? 0) < 0.40;

        let strokeColor = '#800020'; // Brand burgundy
        let fillColor = 'rgba(128, 0, 32, 0.12)';
        let lineWidth = Math.max(2.5, Math.round(canvas.width / 320));

        if (isHovered) {
          strokeColor = '#F59E0B'; // Highlight Gold
          fillColor = 'rgba(245, 158, 11, 0.28)';
          lineWidth = Math.max(4, Math.round(canvas.width / 220));
        } else if (isBorderline) {
          strokeColor = '#D97706';
          fillColor = 'rgba(217, 119, 6, 0.15)';
        }

        ctx.save();
        ctx.strokeStyle = strokeColor;
        ctx.fillStyle = fillColor;
        ctx.lineWidth = lineWidth;

        if (isBorderline && !isHovered && ctx.setLineDash) {
          ctx.setLineDash([8, 5]);
        } else if (ctx.setLineDash) {
          ctx.setLineDash([]);
        }

        ctx.beginPath();
        ctx.rect(x, y, w, h);
        ctx.fill();
        ctx.stroke();

        // Label Badge
        const labelText = `#${pred.rank || (idx + 1)} Pill ${((pred.confidence ?? 0) * 100).toFixed(0)}%`;
        const fontSize = Math.max(11, Math.round(canvas.width / 52));
        ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`;
        const textWidth = ctx.measureText(labelText).width;
        const padding = 4;

        ctx.fillStyle = strokeColor;
        ctx.fillRect(x, Math.max(0, y - fontSize - padding * 2), textWidth + padding * 2, fontSize + padding * 2);

        ctx.fillStyle = '#FFFFFF';
        ctx.fillText(labelText, x + padding, Math.max(fontSize + padding, y - padding));
        ctx.restore();
      });
    };

    if (img.complete && img.naturalWidth > 0) {
      render();
    } else {
      img.onload = render;
      if (!img.src) img.src = previewUrl;
    }
  };

  useEffect(() => {
    if (viewMode === 'side-by-side') {
      drawScene(singleCanvasRef.current, false);
      drawScene(sideCanvasRef.current, true);
    } else if (viewMode === 'original') {
      drawScene(singleCanvasRef.current, false);
    } else {
      drawScene(singleCanvasRef.current, true);
    }
  }, [previewUrl, effectivePredictions, viewMode, hoveredBoxId, imageDimensions]);

  const deviceLabel = detectionResult?.device?.includes('CUDA') || detectionResult?.device_used?.includes('CUDA')
    ? 'GPU Accelerated (ZeroGPU)'
    : (detectionResult ? 'Edge CPU' : 'Standby');

  const totalLatency = detectionResult?.total_request_latency_ms
    || detectionResult?.latency_breakdown?.total_ms
    || detectionResult?.model_inference_latency_ms
    || 0;

  const inferLatency = detectionResult?.model_inference_latency_ms
    || detectionResult?.latency_breakdown?.inference_ms
    || 0;

  const preLatency = detectionResult?.preprocess_latency_ms
    || detectionResult?.latency_breakdown?.preprocess_ms
    || 0;

  return (
    <div className="space-y-5">
      
      {/* Hidden cached image element for canvas source bitmap */}
      {previewUrl && (
        <img
          ref={imageElementRef}
          src={previewUrl}
          alt="Canvas Source"
          className="hidden"
          crossOrigin="anonymous"
        />
      )}

      {/* ─── 1. STUDIO CANVAS STAGE ─── */}
      <div className="bg-white rounded-2xl border border-[#EAE8E3] shadow-xs p-4 sm:p-5 relative overflow-hidden">
        
        {/* Floating Controls Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3.5 pb-3 border-b border-[#EAE8E3]">
          
          {/* Left Count Tag */}
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold bg-[#800020] text-white shadow-2xs">
              <span className={`w-1.5 h-1.5 rounded-full ${effectivePredictions.length > 0 ? 'bg-emerald-400 animate-pulse' : 'bg-slate-300'}`} />
              <span>{effectivePredictions.length} Pills Detected</span>
            </span>

            <span className="text-xs text-[#78716C] font-mono hidden sm:inline">
              Avg. Conf: <strong className="text-[#1C1917]">{avgConfidence}%</strong>
            </span>
          </div>

          {/* Right Mode Switcher & Export Actions */}
          <div className="flex items-center gap-2">
            
            {/* View Switcher Pills */}
            <div className="flex items-center bg-[#FAF9F6] p-0.5 rounded-full border border-[#EAE8E3] text-xs">
              <button
                type="button"
                onClick={() => setViewMode('annotated')}
                className={`px-3 py-1 rounded-full font-medium transition-all ${
                  viewMode === 'annotated'
                    ? 'bg-white text-[#1C1917] shadow-xs'
                    : 'text-[#78716C] hover:text-[#1C1917]'
                }`}
              >
                Annotated
              </button>
              <button
                type="button"
                onClick={() => setViewMode('side-by-side')}
                className={`px-3 py-1 rounded-full font-medium transition-all ${
                  viewMode === 'side-by-side'
                    ? 'bg-white text-[#1C1917] shadow-xs'
                    : 'text-[#78716C] hover:text-[#1C1917]'
                }`}
              >
                Side-by-Side
              </button>
              <button
                type="button"
                onClick={() => setViewMode('original')}
                className={`px-3 py-1 rounded-full font-medium transition-all ${
                  viewMode === 'original'
                    ? 'bg-white text-[#1C1917] shadow-xs'
                    : 'text-[#78716C] hover:text-[#1C1917]'
                }`}
              >
                Original
              </button>
            </div>

            {/* Download CTA */}
            <button
              type="button"
              onClick={downloadHandler}
              disabled={!previewUrl}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium border shadow-2xs transition-all active:scale-95 ${
                previewUrl
                  ? 'bg-white hover:bg-[#FAF9F6] text-[#292524] border-[#EAE8E3] hover:border-[#800020]/40'
                  : 'bg-slate-100 text-slate-400 border-slate-200 cursor-not-allowed shadow-none'
              }`}
              title="Download High-Resolution Annotated Image"
            >
              <Download className="w-3.5 h-3.5 text-[#800020]" />
              <span className="hidden sm:inline">Save Image</span>
            </button>

          </div>
        </div>

        {/* Canvas Display Viewport */}
        <div className="relative rounded-xl border border-[#EAE8E3] bg-[#FAF9F6] overflow-hidden flex items-center justify-center min-h-[380px] p-2">
          
          {/* Luminous Transformer Scanline Animation (when detecting) */}
          {isDetecting && (
            <div className="absolute inset-0 pointer-events-none z-20 overflow-hidden">
              <div className="w-full h-1 bg-gradient-to-r from-transparent via-[#800020] to-transparent animate-scanline shadow-[0_0_12px_rgba(128,0,32,0.8)]" />
            </div>
          )}

          {!previewUrl ? (
            <div className="flex flex-col items-center justify-center p-12 text-center text-[#78716C] space-y-3">
              <div className="w-14 h-14 rounded-2xl bg-white border border-[#EAE8E3] flex items-center justify-center text-[#800020] shadow-xs">
                <Eye className="w-6 h-6 stroke-[1.75]" />
              </div>
              <div className="max-w-xs space-y-1">
                <h3 className="text-sm font-semibold text-[#1C1917]">Visual Studio Stage</h3>
                <p className="text-xs text-[#78716C] leading-relaxed">
                  Upload a blister pack or tray photograph from the left panel to inspect RT-DETR-L Hungarian set prediction bounding boxes.
                </p>
              </div>
            </div>
          ) : viewMode === 'side-by-side' ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 w-full">
              <div className="space-y-1.5 text-center">
                <span className="text-[11px] font-medium text-[#78716C]">Original Photograph</span>
                <div className="relative rounded-lg overflow-hidden border border-[#EAE8E3] bg-white flex items-center justify-center">
                  <canvas ref={singleCanvasRef} className="max-h-[500px] w-auto max-w-full object-contain block mx-auto" />
                </div>
              </div>

              <div className="space-y-1.5 text-center">
                <span className="text-[11px] font-medium text-[#800020] font-semibold">RT-DETR-L Set Prediction</span>
                <div className="relative rounded-lg overflow-hidden border border-[#800020]/30 bg-white flex items-center justify-center">
                  <canvas ref={sideCanvasRef} className="max-h-[500px] w-auto max-w-full object-contain block mx-auto" />
                </div>
              </div>
            </div>
          ) : (
            <div className="relative w-full flex items-center justify-center">
              <canvas
                ref={singleCanvasRef}
                className="max-h-[560px] w-auto max-w-full object-contain rounded-lg shadow-2xs block mx-auto"
              />
            </div>
          )}

        </div>

      </div>

      {/* ─── 2. METRIC DATA BLOCKS ─── */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        
        {/* Metric Block 1: Count & Stratification */}
        <div className="bg-white rounded-2xl border border-[#EAE8E3] p-4 space-y-2.5 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-[#78716C]">
            <span className="font-medium text-[#1C1917]">Pill Count Summary</span>
            <span className="text-[10px] bg-emerald-50 text-[#15803D] font-mono px-2 py-0.5 rounded-full border border-emerald-200">
              Verified
            </span>
          </div>

          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#1C1917] tracking-tight font-mono">
              {effectivePredictions.length}
            </span>
            <span className="text-xs text-[#78716C] font-medium">pills detected</span>
          </div>

          <div className="flex items-center gap-1.5 pt-1 text-[11px]">
            <span className="px-2 py-0.5 rounded-full bg-emerald-50 text-[#15803D] border border-emerald-200">
              {highConf.length} High
            </span>
            <span className="px-2 py-0.5 rounded-full bg-amber-50 text-[#D97706] border border-amber-200">
              {medConf.length} Medium
            </span>
            {lowConf.length > 0 && (
              <span className="px-2 py-0.5 rounded-full bg-rose-50 text-[#DC2626] border border-rose-200">
                {lowConf.length} Review
              </span>
            )}
          </div>
        </div>

        {/* Metric Block 2: Latency Decomposition */}
        <div className="bg-white rounded-2xl border border-[#EAE8E3] p-4 space-y-2.5 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-[#78716C]">
            <span className="font-medium text-[#1C1917]">Execution Profile</span>
            <span className="text-[10px] text-[#78716C] bg-[#FAF9F6] px-2 py-0.5 rounded-full border border-[#EAE8E3]">
              {deviceLabel}
            </span>
          </div>

          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#1C1917] tracking-tight font-mono">
              {totalLatency}
            </span>
            <span className="text-xs text-[#78716C] font-medium">ms total</span>
          </div>

          <div className="text-[11px] text-[#78716C] flex items-center justify-between pt-1">
            <span>Forward: <strong className="font-mono text-[#1C1917]">{inferLatency} ms</strong></span>
            <span>Pre: <strong className="font-mono text-[#1C1917]">{preLatency} ms</strong></span>
          </div>
        </div>

        {/* Metric Block 3: Model Architecture */}
        <div className="bg-white rounded-2xl border border-[#EAE8E3] p-4 space-y-2.5 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-[#78716C]">
            <span className="font-medium text-[#1C1917]">Architecture</span>
            <span className="text-[10px] text-[#800020] bg-[#800020]/10 px-2 py-0.5 rounded-full border border-[#800020]/20 font-semibold font-mono">
              NMS-Free
            </span>
          </div>

          <div className="space-y-1">
            <p className="text-sm font-semibold text-[#1C1917] tracking-tight">
              RT-DETR-L Transformer
            </p>
            <p className="text-[11px] text-[#78716C]">
              Direct bipartite Hungarian matching queries
            </p>
          </div>

          <div className="text-[11px] text-[#78716C] pt-1">
            Input: <span className="font-mono text-[#1C1917]">{imageDimensions?.width || 0} × {imageDimensions?.height || 0} px</span>
          </div>
        </div>

      </div>

      {/* ─── 3. INTERACTIVE PILL INSTANCE CHIPS ─── */}
      <div className="bg-white rounded-2xl border border-[#EAE8E3] p-4 shadow-2xs">
        <div className="flex items-center justify-between mb-3 text-xs">
          <span className="font-semibold text-[#1C1917]">
            Detected Pill Instances ({effectivePredictions.length})
          </span>
          <span className="text-[11px] text-[#A8A29E]">
            Hover an item to highlight on canvas
          </span>
        </div>

        <div className="flex flex-wrap gap-2 max-h-40 overflow-y-auto pr-1">
          {effectivePredictions.length === 0 ? (
            <p className="text-xs text-[#A8A29E] italic py-2">
              {previewUrl
                ? (detectionResult ? 'No pills above current confidence threshold.' : 'Click "Analyze Pill Image" to evaluate pills.')
                : 'Upload an image on the left to begin pill auditing.'}
            </p>
          ) : (
            effectivePredictions.map((pred, i) => {
              const isHovered = hoveredBoxId === pred.id;
              const isBorderline = (pred.confidence ?? 0) < 0.40;
              return (
                <div
                  key={pred.id || i}
                  onMouseEnter={() => setHoveredBoxId(pred.id)}
                  onMouseLeave={() => setHoveredBoxId(null)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border cursor-pointer transition-all ${
                    isHovered
                      ? 'border-[#F59E0B] bg-[#F59E0B]/10 text-[#B45309] shadow-xs scale-105'
                      : isBorderline
                      ? 'border-[#D97706]/40 bg-amber-50/50 text-[#D97706]'
                      : 'border-[#EAE8E3] bg-[#FAF9F6] text-[#292524] hover:border-[#800020]/40'
                  }`}
                >
                  <span className="font-bold text-[#800020]">#{pred.rank || (i + 1)}</span>
                  <span>Pill</span>
                  <span className="font-mono text-[11px] text-[#78716C]">
                    {((pred.confidence ?? 0) * 100).toFixed(0)}%
                  </span>
                </div>
              );
            })
          )}
        </div>
      </div>

    </div>
  );
}
