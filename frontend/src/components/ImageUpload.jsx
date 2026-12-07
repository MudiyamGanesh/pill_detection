import React, { useRef } from 'react';
import { UploadCloud, X, Sparkles, Image as ImageIcon } from 'lucide-react';

export default function ImageUpload({
  previewUrl,
  selectedFile,
  imageRef,
  imageDimensions = { width: 0, height: 0 },
  handleImageLoad,
  isDragging,
  handleDragOver,
  handleDragLeave,
  handleDrop,
  handleFileSelect,
  clearImage,
  loadSampleImage,
  isDetecting,
  // Props with "on*" naming convention:
  onDragOver,
  onDragLeave,
  onDrop,
  onFileSelect,
  onLoadSample,
  onClear,
  onImageLoad
}) {
  const fileInputRef = useRef(null);

  const dragOverHandler = handleDragOver || onDragOver;
  const dragLeaveHandler = handleDragLeave || onDragLeave;
  const dropHandler = handleDrop || onDrop;
  const fileSelectHandler = handleFileSelect || onFileSelect;
  const clearHandler = clearImage || onClear;
  const loadSampleHandler = loadSampleImage || onLoadSample;
  const imageLoadHandler = handleImageLoad || onImageLoad;

  const width = imageDimensions?.width || 0;
  const height = imageDimensions?.height || 0;

  return (
    <div className="bg-white rounded-2xl border border-[#EAE8E3] shadow-xs p-5 space-y-4">
      
      {/* Card Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-[#1C1917] tracking-tight">
            Image Source
          </h2>
          <p className="text-xs text-[#78716C] mt-0.5">
            Clear photo of pill blister pack, tray, or loose tablets
          </p>
        </div>

        {previewUrl && (
          <button
            onClick={clearHandler}
            type="button"
            className="inline-flex items-center gap-1 text-xs text-[#78716C] hover:text-[#DC2626] font-medium transition-colors"
          >
            <X className="w-3.5 h-3.5" />
            <span>Clear</span>
          </button>
        )}
      </div>

      {/* Hidden File Input */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/jpg,image/webp"
        onChange={fileSelectHandler}
        className="hidden"
      />

      {/* Drag & Drop Zone */}
      {!previewUrl ? (
        <div className="space-y-3">
          <div
            onDragOver={dragOverHandler}
            onDragLeave={dragLeaveHandler}
            onDrop={dropHandler}
            onClick={() => fileInputRef.current?.click()}
            className={`border border-dashed rounded-xl p-8 text-center cursor-pointer transition-all ${
              isDragging 
                ? 'border-[#800020] bg-[#800020]/5 scale-[0.99]' 
                : 'border-[#D6D3D1] hover:border-[#800020]/60 hover:bg-[#FAF9F6]/60'
            }`}
          >
            <div className="w-11 h-11 rounded-full bg-[#FAF9F6] text-[#800020] flex items-center justify-center mx-auto mb-2.5 border border-[#EAE8E3]">
              <UploadCloud className="w-5 h-5 stroke-[1.75]" />
            </div>
            <p className="text-sm font-medium text-[#1C1917]">
              Drop pill image here, or <span className="text-[#800020] underline font-semibold">browse</span>
            </p>
            <p className="text-[11px] text-[#A8A29E] mt-1">
              Supports PNG, JPG, JPEG, WEBP (up to 20MB)
            </p>
          </div>

          {/* Quick Sample Trigger */}
          <div className="flex items-center justify-between pt-1">
            <span className="text-[11px] text-[#A8A29E]">No photo ready?</span>
            <button
              type="button"
              onClick={loadSampleHandler}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[#FAF9F6] hover:bg-[#800020]/10 text-[#800020] border border-[#EAE8E3] hover:border-[#800020]/30 transition-all active:scale-95"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Load Sample Blister Pack</span>
            </button>
          </div>
        </div>
      ) : (
        <div className="space-y-3">
          {/* Preview Well */}
          <div className="relative rounded-xl border border-[#EAE8E3] bg-[#FAF9F6] p-2 overflow-hidden flex items-center justify-center min-h-[220px] max-h-[340px]">
            <img
              ref={imageRef}
              src={previewUrl}
              alt="Upload preview"
              onLoad={imageLoadHandler}
              className="max-h-[320px] w-auto max-w-full object-contain rounded-lg shadow-2xs"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              type="button"
              className="absolute bottom-3 right-3 bg-white/95 backdrop-blur-md px-3 py-1.5 rounded-lg border border-[#EAE8E3] text-xs font-medium text-[#292524] shadow-xs hover:border-[#800020] transition-all"
            >
              Replace
            </button>
          </div>

          {/* Image Dimensions Info */}
          <div className="flex items-center justify-between text-xs text-[#78716C] px-1">
            <span className="flex items-center gap-1.5">
              <ImageIcon className="w-3.5 h-3.5 text-[#A8A29E]" />
              <span>Resolution: <strong className="font-mono text-[#1C1917]">{width} × {height} px</strong></span>
            </span>
            <span className="text-[11px] text-[#15803D] bg-emerald-50 px-2 py-0.5 rounded-full border border-emerald-200 font-medium">
              Ready
            </span>
          </div>
        </div>
      )}

    </div>
  );
}
