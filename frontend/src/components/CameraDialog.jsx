import { useEffect, useRef, useState } from "react";

export default function CameraDialog({ dialogRef, onCapture, onError }) {
  const videoRef = useRef(null);
  const [ready, setReady] = useState(false);
  const [active, setActive] = useState(false);

  useEffect(() => {
    if (!active) return undefined;
    let cancelled = false;
    let stream;
    const player = videoRef.current;

    async function connect() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
        } else if (player) {
          player.srcObject = stream;
        }
      } catch {
        if (!cancelled) {
          onError("Camera unavailable. Check browser permissions or upload a photo instead.");
          dialogRef.current?.close();
        }
      }
    }

    connect();
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((track) => track.stop());
      if (player) player.srcObject = null;
    };
  }, [active, dialogRef, onError]);

  function handleCapture() {
    const player = videoRef.current;
    if (!player || !ready) return;
    setReady(false);
    const canvas = document.createElement("canvas");
    canvas.width = player.videoWidth;
    canvas.height = player.videoHeight;
    canvas.getContext("2d").drawImage(player, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (!dialogRef.current?.open) return;
        if (blob) {
          onCapture([new File([blob], "camera-product.jpg", { type: "image/jpeg" })]);
        }
        dialogRef.current.close();
      },
      "image/jpeg",
      0.9
    );
  }

  return (
    <dialog
      id="camera-dialog"
      className="camera-dialog"
      ref={dialogRef}
      aria-labelledby="camera-title"
      onToggle={(event) => {
        setActive(event.newState === "open");
        setReady(false);
      }}
    >
      <div className="panel-head">
        <h2 id="camera-title">Capture product photo</h2>
        <button
          type="button"
          className="ghost-btn"
          id="camera-close"
          onClick={() => dialogRef.current?.close()}
        >
          Close
        </button>
      </div>
      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        onLoadedData={() => setReady(true)}
      />
      <div className="dialog-actions">
        <button
          type="button"
          className="primary-btn"
          id="camera-capture"
          disabled={!ready}
          onClick={handleCapture}
        >
          Take photo
        </button>
      </div>
    </dialog>
  );
}
