import { useEffect, useRef, useState } from "react";
import {
  fetchStudioStatus,
  requestBatchCaptions,
  requestCompareCaptions,
  requestSingleCaption,
} from "./lib/api";
import {
  ACCEPTED_TYPES,
  EMPTY_ATTRIBUTES,
  MAX_BATCH_FILES,
  MAX_FILE_BYTES,
  XP_REWARDS,
} from "./lib/constants";
import {
  loadTelemetry,
  recordModelLatency,
  recordModelWin,
  saveTelemetry,
} from "./lib/telemetry";
import Masthead from "./components/Masthead";
import ModeSwitcher from "./components/ModeSwitcher";
import LookbookDesk from "./components/LookbookDesk";
import ModelRunwayDuel from "./components/ModelRunwayDuel";
import BatchShootQueue from "./components/BatchShootQueue";
import TelemetryStrip from "./components/TelemetryStrip";
import XaiAtelier from "./components/XaiAtelier";
import CameraDialog from "./components/CameraDialog";

export default function App() {
  const [mode, setMode] = useState("lookbook");
  const [statusState, setStatusState] = useState({
    kind: "checking",
    label: "Checking studio models",
    models: [],
    ready: false,
  });
  const [selectedModel, setSelectedModel] = useState("");
  const [duelFirst, setDuelFirst] = useState("");
  const [duelSecond, setDuelSecond] = useState("");

  const [items, setItems] = useState([]);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [attributes, setAttributes] = useState(EMPTY_ATTRIBUTES);

  const [duelResults, setDuelResults] = useState([]);
  const [duelOverlayIndex, setDuelOverlayIndex] = useState(null);
  const [crownedModel, setCrownedModel] = useState("");

  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [telemetry, setTelemetry] = useState(loadTelemetry);

  const cameraRef = useRef(null);
  const toastTimerRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const info = await fetchStudioStatus(controller.signal);
        const count = info.models.length;
        setStatusState({
          kind: info.ready ? "ready" : "offline",
          label: info.ready
            ? `${count} ${count === 1 ? "model" : "models"} ready`
            : "No model loaded",
          models: info.models,
          ready: info.ready,
        });
        setSelectedModel(info.defaultModel || info.models[0] || "");
        if (info.models.length >= 2) {
          setDuelFirst(info.models[0]);
          setDuelSecond(info.models[1]);
        }
      } catch {
        if (!controller.signal.aborted) {
          setStatusState({
            kind: "offline",
            label: "API offline",
            models: [],
            ready: false,
          });
        }
      }
    }
    load();
    return () => controller.abort();
  }, []);

  useEffect(() => {
    saveTelemetry(telemetry);
  }, [telemetry]);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  function awardTelemetry({ xpGain = 0, incrementStreak = false, newRuns = [], winModel = "" }) {
    setTelemetry((prev) => {
      let nextLeaderboard = prev.leaderboard;
      for (const run of newRuns) {
        nextLeaderboard = recordModelLatency(nextLeaderboard, run.model, run.ms);
      }
      if (winModel) {
        nextLeaderboard = recordModelWin(nextLeaderboard, winModel);
      }
      const nextRuns = newRuns.length ? [...prev.runs, ...newRuns].slice(-16) : prev.runs;
      return {
        xp: prev.xp + xpGain,
        streak: incrementStreak ? prev.streak + 1 : prev.streak,
        runs: nextRuns,
        leaderboard: nextLeaderboard,
        lastXpToast: xpGain > 0 ? `+${xpGain} XP` : prev.lastXpToast,
      };
    });

    if (xpGain > 0) {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      toastTimerRef.current = setTimeout(() => {
        setTelemetry((prev) => ({ ...prev, lastXpToast: "" }));
      }, 2200);
    }
  }

  function replaceItems(nextItems) {
    for (const previous of items) {
      if (previous.file && previous.url) URL.revokeObjectURL(previous.url);
    }
    setItems(nextItems);
    setSelectedIndex(0);
    setDuelResults([]);
    setDuelOverlayIndex(null);
    setCrownedModel("");
    setFeedback("");
  }

  function handleClearPhoto() {
    if (busy) return;
    replaceItems([]);
  }

  function handlePickFiles(files) {
    if (!files.length || busy) return;
    if (files.length > MAX_BATCH_FILES) {
      setFeedback(`Choose up to ${MAX_BATCH_FILES} product photos at once.`);
      return;
    }
    const invalid = files.some(
      (file) =>
        (file.type && !ACCEPTED_TYPES.includes(file.type)) ||
        !file.size ||
        file.size > MAX_FILE_BYTES
    );
    if (invalid) {
      setFeedback("Choose non-empty JPEG, PNG, WebP, or AVIF photos up to 8 MiB each.");
      return;
    }
    const next = files.map((file, idx) => ({
      id: `${file.name}-${Date.now()}-${idx}`,
      file,
      url: URL.createObjectURL(file),
      name: file.name,
      results: [],
      error: "",
      running: false,
      overlayIndex: null,
    }));
    replaceItems(next);
    if (files.length > 1 && mode !== "batch") {
      setMode("batch");
    }
  }

  function handleAttributeChange(name, value) {
    setAttributes((prev) => ({ ...prev, [name]: value }));
    setFeedback("");
  }

  function handleClearAttributes() {
    setAttributes(EMPTY_ATTRIBUTES);
  }

  function validateYear() {
    const year = String(attributes.year ?? "").trim();
    if (year && !/^\d{4}$/.test(year)) {
      setFeedback("Year must be four digits (e.g. 2012) or left blank.");
      return false;
    }
    return true;
  }

  function countFilledAttributes() {
    return Object.values(attributes).filter((val) => String(val ?? "").trim() !== "").length;
  }

  function handleOpenCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setFeedback("Camera capture requires HTTPS or localhost in a supported browser.");
      return;
    }
    cameraRef.current?.showModal();
  }

  function handleToggleOverlay(resultIdx) {
    setItems((current) =>
      current.map((row, idx) => {
        if (idx !== selectedIndex) return row;
        const nextOverlay = row.overlayIndex === resultIdx ? null : resultIdx;
        return { ...row, overlayIndex: nextOverlay };
      })
    );
    awardTelemetry({ xpGain: XP_REWARDS.EXPLANATION });
  }

  async function handleLookbookSubmit(event) {
    event.preventDefault();
    const currentItem = items[selectedIndex] || items[0];
    if (!statusState.ready || busy || !currentItem || !validateYear()) return;
    setBusy(true);
    setFeedback("");
    setItems((prev) =>
      prev.map((row, idx) =>
        idx === selectedIndex ? { ...row, running: true, error: "", overlayIndex: null } : row
      )
    );
    try {
      const result = await requestSingleCaption(currentItem, attributes, selectedModel);
      setItems((prev) =>
        prev.map((row, idx) =>
          idx === selectedIndex ? { ...row, results: [result], running: false, error: "" } : row
        )
      );
      const richBonus = countFilledAttributes() >= 4 ? XP_REWARDS.RICH_METADATA : 0;
      awardTelemetry({
        xpGain: XP_REWARDS.CAPTION + richBonus,
        incrementStreak: true,
        newRuns:
          result.inference_ms != null
            ? [{ label: `Run ${telemetry.runs.length + 1}`, ms: result.inference_ms, model: result.model }]
            : [],
      });
    } catch (error) {
      setItems((prev) =>
        prev.map((row, idx) =>
          idx === selectedIndex
            ? { ...row, running: false, error: error.message || "Caption generation failed." }
            : row
        )
      );
    } finally {
      setBusy(false);
    }
  }

  async function handleDuelSubmit(event) {
    event.preventDefault();
    const currentItem = items[selectedIndex] || items[0];
    if (statusState.models.length < 2 || busy || !currentItem || !validateYear()) return;
    if (!duelFirst || !duelSecond || duelFirst === duelSecond) {
      setFeedback("Choose two different caption models for a runway duel.");
      return;
    }
    setBusy(true);
    setFeedback("");
    setCrownedModel("");
    setDuelOverlayIndex(null);
    try {
      const results = await requestCompareCaptions(currentItem, attributes, duelFirst, duelSecond);
      setDuelResults(results);
      const newRuns = results
        .filter((res) => res.inference_ms != null)
        .map((res, idx) => ({
          label: `Duel ${idx === 0 ? "A" : "B"}`,
          ms: res.inference_ms,
          model: res.model,
        }));
      awardTelemetry({
        xpGain: XP_REWARDS.DUEL,
        incrementStreak: true,
        newRuns,
      });
    } catch (error) {
      setFeedback(error.message || "Could not compare models.");
    } finally {
      setBusy(false);
    }
  }

  async function handleBatchSubmit(event) {
    event.preventDefault();
    if (!statusState.ready || busy || !items.length || !validateYear()) return;
    setBusy(true);
    setFeedback("");
    setItems((prev) =>
      prev.map((row) => ({ ...row, running: true, error: "", results: [], overlayIndex: null }))
    );
    try {
      const batchResponse = await requestBatchCaptions(items, attributes, selectedModel);
      setItems((prev) =>
        prev.map((row, idx) => {
          const matched = batchResponse[idx];
          if (!matched) {
            return { ...row, running: false, error: "No prediction returned." };
          }
          return {
            ...row,
            running: false,
            error: "",
            results: [matched.prediction],
          };
        })
      );
      const newRuns = batchResponse
        .filter((entry) => entry.prediction?.inference_ms != null)
        .map((entry, idx) => ({
          label: `Batch ${idx + 1}`,
          ms: entry.prediction.inference_ms,
          model: entry.prediction.model,
        }));
      awardTelemetry({
        xpGain: XP_REWARDS.BATCH,
        incrementStreak: true,
        newRuns,
      });
    } catch (error) {
      const message = error.message || "Batch captioning failed.";
      setFeedback(message);
      setItems((prev) => prev.map((row) => ({ ...row, running: false, error: message })));
    } finally {
      setBusy(false);
    }
  }

  function handleCrownPick(modelName) {
    if (crownedModel === modelName) return;
    setCrownedModel(modelName);
    awardTelemetry({
      xpGain: XP_REWARDS.CROWN_VOTE,
      winModel: modelName,
    });
  }

  function handleFirstModelChange(next) {
    setDuelFirst(next);
    if (next === duelSecond) {
      const alternative = statusState.models.find((name) => name !== next) || "";
      setDuelSecond(alternative);
    }
  }

  const activeItem = items[selectedIndex] || items[0] || null;
  const activeCaption =
    mode === "duel"
      ? duelResults[0]?.caption || activeItem?.results?.[0]?.caption || ""
      : activeItem?.results?.[0]?.caption || "";

  return (
    <div className="studio-shell">
      <Masthead
        statusState={statusState}
        xp={telemetry.xp}
        lastXpToast={telemetry.lastXpToast}
      />

      <main className="wrap studio-main">
        <section className="hero-band" aria-labelledby="studio-heading">
          <div className="hero-copy">
            <h1 id="studio-heading">Fashion caption studio</h1>
            <p>
              Pair product photography with catalog attributes to generate editorial copy,
              duel caption models side by side, and inspect batch telemetry.
            </p>
          </div>
          <ModeSwitcher
            mode={mode}
            onChange={setMode}
            batchCount={items.length}
            modelCount={statusState.models.length}
          />
        </section>

        {mode === "lookbook" && (
          <LookbookDesk
            item={activeItem}
            attributes={attributes}
            models={statusState.models}
            selectedModel={selectedModel}
            ready={statusState.ready}
            busy={busy}
            feedback={feedback}
            onSelectModel={setSelectedModel}
            onAttributeChange={handleAttributeChange}
            onClearAttributes={handleClearAttributes}
            onPickFiles={handlePickFiles}
            onClearPhoto={handleClearPhoto}
            onOpenCamera={handleOpenCamera}
            onToggleOverlay={handleToggleOverlay}
            onSubmit={handleLookbookSubmit}
          />
        )}

        {mode === "duel" && (
          <ModelRunwayDuel
            item={activeItem}
            attributes={attributes}
            models={statusState.models}
            firstModel={duelFirst}
            secondModel={duelSecond}
            duelResults={duelResults}
            duelOverlayIndex={duelOverlayIndex}
            crownedModel={crownedModel}
            busy={busy}
            feedback={feedback}
            onFirstModelChange={handleFirstModelChange}
            onSecondModelChange={setDuelSecond}
            onAttributeChange={handleAttributeChange}
            onClearAttributes={handleClearAttributes}
            onPickFiles={handlePickFiles}
            onClearPhoto={handleClearPhoto}
            onOpenCamera={handleOpenCamera}
            onToggleDuelOverlay={(idx) => {
              setDuelOverlayIndex(idx);
              if (idx !== null) awardTelemetry({ xpGain: XP_REWARDS.EXPLANATION });
            }}
            onCrownPick={handleCrownPick}
            onSubmit={handleDuelSubmit}
          />
        )}

        {mode === "batch" && (
          <BatchShootQueue
            items={items}
            selectedIndex={selectedIndex}
            attributes={attributes}
            models={statusState.models}
            selectedModel={selectedModel}
            ready={statusState.ready}
            busy={busy}
            feedback={feedback}
            onSelectIndex={setSelectedIndex}
            onSelectModel={setSelectedModel}
            onAttributeChange={handleAttributeChange}
            onClearAttributes={handleClearAttributes}
            onPickFiles={handlePickFiles}
            onClearPhoto={handleClearPhoto}
            onOpenCamera={handleOpenCamera}
            onToggleOverlay={handleToggleOverlay}
            onSubmit={handleBatchSubmit}
          />
        )}

        <XaiAtelier
          mode={mode}
          item={activeItem}
          duelResults={duelResults}
          attributes={attributes}
          ready={statusState.ready}
          onDeepXaiRun={() => awardTelemetry({ xpGain: 35 })}
        />

        <TelemetryStrip
          telemetry={telemetry}
          attributes={attributes}
          activeCaption={activeCaption}
        />
      </main>

      <footer className="wrap studio-footer">
        <span>Grand Theft Apparel · Vice Vogue Edition</span>
        <a
          href="https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset"
          target="_blank"
          rel="noreferrer"
        >
          Fashion Product Images dataset
        </a>
      </footer>

      <CameraDialog
        dialogRef={cameraRef}
        onCapture={handlePickFiles}
        onError={setFeedback}
      />
    </div>
  );
}
