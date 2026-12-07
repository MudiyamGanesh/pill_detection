import React, { useState, useRef, useEffect } from 'react';
import { Eye, RefreshCw, AlertCircle, Sparkles, ShieldAlert, CheckCircle2 } from 'lucide-react';
import Header from './components/Header';
import ImageUpload from './components/ImageUpload';
import DetectionSettings from './components/DetectionSettings';
import DetectionResults from './components/DetectionResults';

const isLocalHost =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

const REMOTE_API_BASE = (
  import.meta.env.VITE_API_URL || 'https://ramganeshm-pill-detection-backend.hf.space'
).replace(/\/+$/, '');

// Smart Backend Status Check
async function checkBackendStatus() {
  if (isLocalHost) {
    try {
      const res = await fetch('/api/status');
      if (res.ok) {
        const d = await res.json();
        return { online: true, name: d.active_checkpoint_name || 'Local RT-DETR-L' };
      }
    } catch {}
  }

  // Check Hugging Face Space config (native 200 endpoint on live Gradio Spaces)
  try {
    const res = await fetch(`${REMOTE_API_BASE}/config`);
    if (res.ok) {
      return { online: true, name: 'Fine-Tuned RT-DETR-L (ZeroGPU)' };
    }
  } catch {}

  // Fallback check
  try {
    const res = await fetch('/api/status');
    if (res.ok) return { online: true, name: 'RT-DETR-L Online' };
  } catch {}

  return { online: false, name: 'Offline' };
}

// Smart Inference Caller (Supports both Hugging Face Gradio ZeroGPU and local REST)
async function performInference(previewUrl, selectedFile, confidence) {
  // If local development with local server running
  if (isLocalHost) {
    try {
      const formData = new FormData();
      if (selectedFile) {
        formData.append('file', selectedFile);
      } else {
        const res = await fetch(previewUrl);
        const blob = await res.blob();
        formData.append('file', blob, 'upload.jpg');
      }
      const res = await fetch(`/api/predict?conf=${confidence}`, {
        method: 'POST',
        body: formData
      });
      if (res.ok) return await res.json();
    } catch (e) {
      console.warn('Local endpoint failed, attempting remote Hugging Face API...', e);
    }
  }

  // Hugging Face ZeroGPU Gradio 5 API
  let base64Url = previewUrl;
  if (!base64Url && selectedFile) {
    base64Url = await new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = (e) => resolve(e.target.result);
      reader.readAsDataURL(selectedFile);
    });
  }

  const postUrl = `${REMOTE_API_BASE}/gradio_api/call/predict`;
  const postResp = await fetch(postUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      data: [
        { url: base64Url },
        confidence
      ]
    })
  });

  if (!postResp.ok) {
    throw new Error(`Cloud inference call failed (${postResp.status})`);
  }

  const { event_id } = await postResp.json();
  if (!event_id) throw new Error('No event_id returned from Hugging Face ZeroGPU');

  // Fetch the SSE result stream
  const sseUrl = `${postUrl}/${event_id}`;
  const sseResp = await fetch(sseUrl);
  if (!sseResp.ok) throw new Error(`Inference stream failed (${sseResp.status})`);

  const sseText = await sseResp.text();
  const lines = sseText.split('\n');
  let lastErrorData = null;

  for (const line of lines) {
    if (line.startsWith('event: error')) {
      lastErrorData = 'Hugging Face backend returned an execution error.';
    }
    if (line.startsWith('data:')) {
      const jsonStr = line.replace(/^data:\s*/, '').trim();
      try {
        const parsed = JSON.parse(jsonStr);
        if (Array.isArray(parsed) && parsed.length >= 3) {
          const stats = parsed[2] || {};
          if (stats.error) {
            throw new Error(`Inference engine: ${stats.error}`);
          }
          return {
            ...stats,
            annotated_image_url: parsed[0]?.url,
            predicted_count: parsed[1] ?? stats.predicted_count ?? 0,
            device: stats.device_used || 'Cloud Engine',
            total_request_latency_ms: stats.latency_breakdown?.total_ms || 0,
            model_inference_latency_ms: stats.latency_breakdown?.inference_ms || 0,
            preprocess_latency_ms: stats.latency_breakdown?.preprocess_ms || 0,
            postprocess_latency_ms: stats.latency_breakdown?.postprocess_ms || 0,
            predictions: stats.predictions || []
          };
        }
      } catch (e) {
        if (e.message?.startsWith('Inference engine:')) throw e;
      }
    }
  }

  if (lastErrorData) throw new Error(lastErrorData);
  throw new Error('Could not parse pill detections from Hugging Face response');
}

export default function App() {
  // Image & File state
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [imageDimensions, setImageDimensions] = useState({ width: 0, height: 0 });
  const [isDragging, setIsDragging] = useState(false);

  // Detection Settings & State (Calibrated Optimal Baseline: 0.50)
  const [confidence, setConfidence] = useState(0.50);
  const [isDetecting, setIsDetecting] = useState(false);
  const [detectionResult, setDetectionResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  // UI View states
  const [viewMode, setViewMode] = useState('annotated'); // 'annotated' | 'original' | 'side-by-side'
  const [hoveredBoxId, setHoveredBoxId] = useState(null);

  // Server connectivity state
  const [serverOnline, setServerOnline] = useState(false);
  const [activeModelName, setActiveModelName] = useState('RT-DETR-L End-to-End');

  const imageRef = useRef(null);

  // Initialize server status probe
  useEffect(() => {
    async function init() {
      const status = await checkBackendStatus();
      setServerOnline(status.online);
      setActiveModelName(status.name);
    }
    init();
  }, []);

  const handleImageLoad = (e) => {
    setImageDimensions({
      width: e.target.naturalWidth || 640,
      height: e.target.naturalHeight || 640
    });
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      processSelectedFile(files[0]);
    }
  };

  const handleFileSelect = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      processSelectedFile(e.target.files[0]);
    }
  };

  const processSelectedFile = (file) => {
    if (!file.type.match(/^image\/(png|jpe?g|webp)$/i)) {
      setErrorMessage('Please upload a valid image file (PNG, JPG, JPEG, or WEBP).');
      return;
    }
    setSelectedFile(file);
    setDetectionResult(null);
    setErrorMessage(null);

    const reader = new FileReader();
    reader.onload = (e) => {
      setPreviewUrl(e.target.result);
    };
    reader.readAsDataURL(file);
  };

  const loadSampleImage = async () => {
    try {
      setErrorMessage(null);
      const res = await fetch('/sample_blister.jpg');
      if (!res.ok) throw new Error('Sample image not found on server.');
      const blob = await res.blob();
      const file = new File([blob], 'sample_blister.jpg', { type: 'image/jpeg' });
      processSelectedFile(file);
    } catch (err) {
      setErrorMessage('Could not load sample image: ' + err.message);
    }
  };

  const clearImage = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setDetectionResult(null);
    setErrorMessage(null);
  };

  // Perform Live RT-DETR Detection (Pure Set Prediction)
  const handleDetect = async () => {
    if (!selectedFile && !previewUrl) {
      setErrorMessage('Please upload an image first.');
      return;
    }

    setIsDetecting(true);
    setErrorMessage(null);

    try {
      const data = await performInference(previewUrl, selectedFile, confidence);
      setDetectionResult(data);
    } catch (err) {
      console.warn('Live inference request failed:', err);
      setErrorMessage(
        err.message || 'Live detection failed. Please ensure the backend server is running.'
      );
    } finally {
      setIsDetecting(false);
    }
  };

  // Download annotated image via HTML5 Canvas
  const handleDownloadDetection = () => {
    if (!previewUrl || !imageRef.current) return;

    const img = imageRef.current;
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = img.naturalWidth || imageDimensions.width || 640;
    canvas.height = img.naturalHeight || imageDimensions.height || 640;

    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    if (detectionResult && detectionResult.predictions) {
      detectionResult.predictions.forEach((pred) => {
        let [x1, y1, x2, y2] = pred.box_xyxy;

        if (x1 <= 1 && x2 <= 1 && y1 <= 1 && y2 <= 1) {
          x1 *= canvas.width;
          x2 *= canvas.width;
          y1 *= canvas.height;
          y2 *= canvas.height;
        }

        const color = pred.tier === 'high' ? '#10b981' : (pred.tier === 'medium' ? '#f59e0b' : '#ef4444');
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, Math.round(canvas.width / 400));
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const labelText = `Pill ${(pred.confidence * 100).toFixed(0)}%`;
        ctx.font = `600 ${Math.max(12, Math.round(canvas.width / 50))}px Inter, system-ui, sans-serif`;
        const textMetrics = ctx.measureText(labelText);
        const padding = 4;

        ctx.fillStyle = color;
        ctx.fillRect(x1, Math.max(0, y1 - 20), textMetrics.width + (padding * 2), 20);

        ctx.fillStyle = '#ffffff';
        ctx.fillText(labelText, x1 + padding, Math.max(14, y1 - 5));
      });
    }

    const link = document.createElement('a');
    link.download = `rtdetr-annotated-detection-${Date.now()}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  // Derive filtered predictions from raw Hungarian set predictions based on confidence cutoff
  const rawPredictions = detectionResult?.predictions || [];
  const filteredPredictions = rawPredictions.filter(
    (p) => (p?.confidence ?? 0) >= confidence
  );

  return (
    <div className="min-h-screen bg-[#FDFCFB] text-[#1D1D1F] flex flex-col font-sans antialiased">
      {/* Precision Navigation Header */}
      <Header
        serverOnline={serverOnline}
        activeModelName={activeModelName}
      />

      {/* Main Studio Viewport */}
      <main className="flex-1 w-full max-w-[1600px] mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {/* Error Alert Display */}
        {errorMessage && (
          <div className="mb-6 rounded-2xl bg-rose-50 border border-rose-200/80 p-4 shadow-sm flex items-start space-x-3 transition-all duration-200">
            <AlertCircle className="w-5 h-5 text-rose-600 flex-shrink-0 mt-0.5" />
            <div className="flex-1">
              <h3 className="text-sm font-semibold text-rose-900">Inference Notice</h3>
              <p className="text-xs text-rose-700 mt-0.5 leading-relaxed">{errorMessage}</p>
            </div>
            <button
              onClick={() => setErrorMessage(null)}
              className="text-xs font-medium text-rose-600 hover:text-rose-800 transition-colors"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* 12-Column Balanced Grid Layout */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column: Command & Configuration Controls (5 cols) */}
          <div className="lg:col-span-5 space-y-5">
            {/* Input Media Upload Pedestal */}
            <ImageUpload
              previewUrl={previewUrl}
              selectedFile={selectedFile}
              imageRef={imageRef}
              imageDimensions={imageDimensions}
              handleImageLoad={handleImageLoad}
              isDragging={isDragging}
              handleDragOver={handleDragOver}
              handleDragLeave={handleDragLeave}
              handleDrop={handleDrop}
              handleFileSelect={handleFileSelect}
              clearImage={clearImage}
              loadSampleImage={loadSampleImage}
              isDetecting={isDetecting}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onFileSelect={handleFileSelect}
              onLoadSample={loadSampleImage}
              onClear={clearImage}
              onImageLoad={handleImageLoad}
            />

            {/* Transformer Sensitivity & Presets */}
            <DetectionSettings
              confidence={confidence}
              setConfidence={setConfidence}
              isDetecting={isDetecting}
            />

            {/* Inference Action Trigger */}
            <div className="pt-2">
              <button
                onClick={handleDetect}
                disabled={(!selectedFile && !previewUrl) || isDetecting}
                className={`w-full py-3.5 px-6 rounded-2xl font-semibold text-sm shadow-md transition-all duration-200 flex items-center justify-center space-x-2.5 ${
                  (!selectedFile && !previewUrl) || isDetecting
                    ? 'bg-slate-200 text-slate-400 cursor-not-allowed shadow-none'
                    : 'bg-[#7A0019] hover:bg-[#620014] active:scale-[0.99] text-white shadow-[#7A0019]/20 hover:shadow-lg'
                }`}
              >
                {isDetecting ? (
                  <>
                    <RefreshCw className="w-4 h-4 animate-spin text-white" />
                    <span>Executing Hungarian Matching...</span>
                  </>
                ) : (
                  <>
                    <Eye className="w-4 h-4 text-white" />
                    <span>Analyze Pill Image</span>
                  </>
                )}
              </button>
            </div>

            {/* Clinical Confidence Guidance Footnote */}
            <div className="rounded-2xl bg-amber-500/5 border border-amber-500/15 p-4 text-xs text-slate-600 space-y-1.5 leading-relaxed">
              <div className="flex items-center space-x-1.5 text-amber-800 font-semibold">
                <ShieldAlert className="w-3.5 h-3.5" />
                <span>Clinical Decision Support System</span>
              </div>
              <p>
                Direct Hungarian set prediction for single-class (<span className="font-mono font-medium text-amber-900">pill</span>) object counting. Eliminates NMS duplicate loss. Mandatory licensed inspection required for dispensing.
              </p>
            </div>
          </div>

          {/* Right Column: Visual Canvas & Granular Audit Cards (7 cols) */}
          <div className="lg:col-span-7">
            <DetectionResults
              previewUrl={previewUrl}
              detectionResult={detectionResult}
              filteredPredictions={filteredPredictions}
              isDetecting={isDetecting}
              viewMode={viewMode}
              setViewMode={setViewMode}
              confidence={confidence}
              confidenceThreshold={confidence}
              hoveredBoxId={hoveredBoxId}
              setHoveredBoxId={setHoveredBoxId}
              imageRef={imageRef}
              imageDimensions={imageDimensions}
              handleDownloadDetection={handleDownloadDetection}
              onDownload={handleDownloadDetection}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
