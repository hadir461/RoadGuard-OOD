import { useCallback, useEffect, useRef, useState } from "react";
import { api as defaultApi, API_BASE_URL } from "./api";
import { DEFAULT_LIMITS, preparePreview, validateFile } from "./images";
import { Icon } from "./components/Icon";
import { ImageViewport } from "./components/ImageViewport";
import { ModelPanel } from "./components/ModelPanel";
import { Results } from "./components/Results";
import { Sidebar } from "./components/Sidebar";
import { ConsoleViews } from "./components/ConsoleViews";
import { useMobileNavigation, useView, VIEWS } from "./navigation";
import { AnimatedSection } from "./components/ui";
import { AnimatedLogo } from "./components/AnimatedLogo";
import { AnalysisSummary } from "./components/AnalysisSummary";
import { AmbientLight } from "./components/AmbientLight";
import { ThemeToggle } from "./components/ThemeToggle";
import { useTheme } from "./theme";

export default function App({ api = defaultApi }) {
  const [theme, toggleTheme] = useTheme();
  const view = useView();
  const mobile = useMobileNavigation();
  const [collapsed, setCollapsed] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const previousView = useRef(view);
  useEffect(() => {
    if (previousView.current !== view) {
      document.getElementById("main")?.focus();
      previousView.current = view;
    }
    setMenuOpen(false);
  }, [view, mobile]);
  const [connection, setConnection] = useState("loading");
  const [metadata, setMetadata] = useState(null);
  const [connectionError, setConnectionError] = useState("");
  const [selection, setSelection] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [phase, setPhase] = useState("idle");
  const [dragging, setDragging] = useState(false);
  const [showBoxes, setShowBoxes] = useState(false);
  const [selectedDetection, setSelectedDetection] = useState(0);
  const [alignmentMismatch, setAlignmentMismatch] = useState(false);
  const [serverPreview, setServerPreview] = useState(null);
  const input = useRef(null);
  const selectionId = useRef(0);
  const request = useRef(null);
  const connectionRequest = useRef(null);
  const busy = ["preparing", "analyzing", "visualizing"].includes(phase);
  const ready =
    connection === "online" &&
    metadata?.ready &&
    metadata.backend === "onnxruntime";
  const limits = metadata || DEFAULT_LIMITS;

  const refresh = useCallback(async () => {
    connectionRequest.current?.abort();
    const controller = new AbortController();
    connectionRequest.current = controller;
    setConnection("loading");
    setConnectionError("");
    try {
      const state = await api.connection(controller.signal);
      if (controller.signal.aborted) return;
      setMetadata(state.metadata);
      setConnection("online");
    } catch (e) {
      if (controller.signal.aborted) return;
      setMetadata(null);
      setConnection("offline");
      setConnectionError(e.message);
    }
  }, [api]);

  useEffect(() => {
    refresh();
    return () => connectionRequest.current?.abort();
  }, [refresh]);
  useEffect(
    () => () => {
      request.current?.abort();
      selectionId.current += 1;
    },
    [],
  );
  useEffect(
    () => () => {
      if (selection?.previewUrl) URL.revokeObjectURL(selection.previewUrl);
    },
    [selection],
  );
  useEffect(
    () => () => {
      if (serverPreview) URL.revokeObjectURL(serverPreview);
    },
    [serverPreview],
  );

  async function selectFiles(files) {
    if (busy) return;
    const id = ++selectionId.current;
    setError("");
    setResult(null);
    setSelection(null);
    setServerPreview(null);
    setAlignmentMismatch(false);
    setSelectedDetection(0);
    if (files.length !== 1) {
      setError("Importez une seule image à la fois.");
      return;
    }
    setPhase("preparing");
    try {
      const prepared = await preparePreview(files[0], limits);
      if (id !== selectionId.current) {
        URL.revokeObjectURL(prepared.previewUrl);
        return;
      }
      setSelection(prepared);
      setShowBoxes(false);
    } catch (e) {
      if (id === selectionId.current) setError(e.message);
    } finally {
      if (id === selectionId.current) setPhase("idle");
    }
  }

  async function analyze() {
    if (!selection || !ready || busy) return;
    setError("");
    setResult(null);
    setPhase("analyzing");
    setServerPreview(null);
    setAlignmentMismatch(false);
    setSelectedDetection(0);
    const controller = new AbortController();
    request.current = controller;
    try {
      validateFile(selection.file, limits);
      if (selection.width * selection.height > limits.max_image_pixels)
        throw new Error(
          "L’image dépasse la résolution autorisée par le serveur.",
        );
      const prediction = await api.predict(selection.file, controller.signal);
      if (controller.signal.aborted) return;
      if (prediction.model_version !== metadata.model_version)
        throw new Error(
          "Le modèle a changé. Actualisez la connexion avant de relancer l’analyse.",
        );
      if (
        prediction.image.width !== selection.width ||
        prediction.image.height !== selection.height
      ) {
        setResult(prediction);
        setAlignmentMismatch(true);
        setShowBoxes(false);
        setError(
          "L’orientation de l’aperçu ne correspond pas à celle du serveur. Utilisez la visualisation serveur pour afficher les boîtes correctement.",
        );
        return;
      }
      setResult(prediction);
      setShowBoxes(true);
    } catch (e) {
      if (controller.signal.aborted) return;
      setError(e.message);
      if (e.code === "network_error" || e.code === "timeout") {
        setConnection("offline");
        setMetadata(null);
        setConnectionError(e.message);
      }
      if (e.code === "model_unavailable")
        setMetadata((m) => ({
          ...m,
          ready: false,
          unavailable_reason: e.code,
        }));
    } finally {
      if (!controller.signal.aborted) setPhase("idle");
    }
  }

  async function loadServerPreview() {
    if (!selection || !result || busy || !ready) return;
    const controller = new AbortController();
    request.current = controller;
    setPhase("visualizing");
    setError("");
    try {
      const response = await api.visualize(selection.file, controller.signal);
      if (controller.signal.aborted) return;
      if (
        response.modelVersion !== result.model_version ||
        response.detectionCount !== result.detections.length
      ) {
        throw new Error(
          "Le modèle ou ses résultats ont changé. Relancez l’analyse avant d’afficher le PNG.",
        );
      }
      setServerPreview(URL.createObjectURL(response.blob));
      setShowBoxes(true);
    } catch (e) {
      if (!controller.signal.aborted) setError(e.message);
    } finally {
      if (!controller.signal.aborted) setPhase("idle");
    }
  }

  const status =
    connection === "loading"
      ? "Connexion en cours"
      : connection === "offline"
        ? "Backend indisponible"
        : ready
          ? "Backend connecté"
          : "Modèle indisponible";

  return (
    <div
      className="app-shell light-console"
      data-collapsed={collapsed && !mobile}
    >
      <a
        className="skip-link"
        href="#main"
        onClick={(event) => {
          event.preventDefault();
          document.getElementById("main")?.focus();
        }}
      >
        Aller à l’analyse
      </a>
      <Sidebar
        view={view}
        collapsed={collapsed}
        toggleCollapsed={() => setCollapsed((value) => !value)}
        mobile={mobile}
        open={menuOpen}
        close={() => setMenuOpen(false)}
        metadata={metadata}
      />
      <div
        className="app-surface"
        inert={mobile && menuOpen ? true : undefined}
      >
        <AmbientLight />
        <header className="topbar">
          <div className="topbar-inner">
            <a
              className="brand"
              href="#/overview"
              aria-label="RoadGuard-OOD, outil d’analyse"
            >
              <AnimatedLogo theme="light" width={210} />
            </a>
            <span className="view-breadcrumb">
              Console /{" "}
              <strong>{VIEWS.find((v) => v.id === view)?.label}</strong>
            </span>
            {mobile && (
              <button
                className="icon-button mobile-menu"
                aria-label="Ouvrir le menu"
                aria-expanded={menuOpen}
                aria-controls="navigation-panel"
                onClick={() => setMenuOpen(true)}
              >
                <Icon name="menu" size={23} />
              </button>
            )}
            <div className="header-right">
              {metadata && (
                <span className="version-tag">
                  {metadata.model_version} <span>· ONNX</span>
                </span>
              )}
              <span
                className={`connection ${ready ? "connected" : connection}`}
                role="status"
              >
                <i />
                {status}
              </span>
            </div>
          </div>
        </header>
        <main
          id="main"
          className={`page ${result ? "has-result" : ""}`}
          tabIndex={-1}
        >
          <AnimatedSection key={view} className="page-content">
            {view === "analysis" && (
              <section className="hero analysis-hero">
                <div>
                  <h1>Analyse routière</h1>
                  <p>
                    JPEG / PNG · Détection {metadata?.model_version || "modèle non confirmé"} ONNX · Vérification humaine
                    requise
                  </p>
                </div>
                <div className="page-heading-actions analysis-heading-actions">
                  <button className="button primary new-analysis-button" disabled={busy} onClick={() => input.current?.click()}>
                    <Icon name="upload" size={19} /> Nouvelle analyse
                  </button>
                  <ThemeToggle theme={theme} onToggle={toggleTheme} />
                </div>
                <ol className="journey" aria-label="Étapes de l’analyse">
                  {["Importer", "Analyser", "Explorer"].map((label, i) => {
                    const done =
                      i === 0
                        ? Boolean(selection)
                        : i === 1
                          ? Boolean(result)
                          : false;
                    const current = result
                      ? i === 2
                      : selection
                        ? i === 1
                        : i === 0;
                    return (
                      <li
                        key={label}
                        className={`${done ? "done" : ""} ${current ? "current" : ""}`}
                        aria-current={current ? "step" : undefined}
                      >
                        <span>
                          {done ? (
                            <Icon name="check" size={15} />
                          ) : (
                            <Icon
                              name={["upload", "scan", "target"][i]}
                              size={16}
                            />
                          )}
                        </span>
                        {label}
                      </li>
                    );
                  })}
                </ol>
              </section>
            )}
            {connection === "offline" && (
              <div className="alert connection-alert" role="alert">
                <Icon name="info" />
                <div>
                  <strong>Backend indisponible</strong>
                  <p>
                    {connectionError ||
                      "La connexion au serveur a été interrompue."}
                  </p>
                  <small>API configurée : {API_BASE_URL}</small>
                </div>
              </div>
            )}
            {connection === "online" && !ready && (
              <div className="alert" role="alert">
                <Icon name="info" />
                <div>
                  <strong>
                    {metadata?.backend === "mock"
                      ? "Un moteur simulé a été refusé"
                      : "Le modèle n’est pas chargé"}
                  </strong>
                  <p>
                    L’importation reste disponible. L’analyse sera activée
                    lorsqu’un moteur ONNX réel sera prêt.
                  </p>
                </div>
              </div>
            )}
            {view !== "analysis" && (
              <ConsoleViews
                view={view}
                theme={theme}
                onToggleTheme={toggleTheme}
                metadata={metadata}
                connection={connection}
                ready={ready}
                refresh={refresh}
                busy={busy}
                phase={phase}
                selection={selection}
                result={result}
              />
            )}
            {view === "analysis" && (
              <AnalysisSummary result={result} selection={selection} />
            )}
            {view === "analysis" && (
              <div id="workspace" className={`workspace-grid ${result ? "workspace-complete" : ""}`}>
                <div className="analysis-column">
                  <section
                    className="upload-card"
                    aria-labelledby="upload-title"
                    aria-busy={busy}
                  >
                    <div className="section-heading">
                      <div>
                        <span className="eyebrow">IMAGE SOURCE</span>
                        <h2 id="upload-title">
                          {result
                            ? "Inspection de l’image"
                            : selection
                              ? "Image prête à analyser"
                              : "Importer une image"}
                        </h2>
                      </div>
                      <span className="workspace-mark">
                        <Icon name={result ? "check" : "image"} size={18} />
                        {result ? "Image analysée" : "JPEG / PNG"}
                      </span>
                    </div>
                    <input
                      ref={input}
                      id="road-image"
                      className="sr-only"
                      type="file"
                      accept="image/jpeg,image/png"
                      aria-label="Choisir une image routière"
                      disabled={busy}
                      onChange={(e) => {
                        if (e.target.files.length)
                          selectFiles(Array.from(e.target.files));
                        e.target.value = "";
                      }}
                    />
                    {!selection ? (
                      <div
                        className={`dropzone ${dragging ? "dragging" : ""}`}
                        data-testid="dropzone"
                        onDragOver={(e) => {
                          e.preventDefault();
                          if (!busy) setDragging(true);
                        }}
                        onDragLeave={() => setDragging(false)}
                        onDrop={(e) => {
                          e.preventDefault();
                          setDragging(false);
                          selectFiles(Array.from(e.dataTransfer.files));
                        }}
                      >
                        <div className="drop-illustration">
                          <span className="illustration-dot" />
                          <Icon name="image" size={44} />
                          <span className="illustration-upload">
                            <Icon name="upload" size={17} />
                          </span>
                        </div>
                        <h3>
                          {phase === "preparing"
                            ? "Préparation de l’aperçu…"
                            : "Déposer une image"}
                        </h3>
                        <p>
                          Glissez-déposez une photo de chaussée
                          <br />
                          ou sélectionnez-la depuis votre appareil.
                        </p>
                        <button
                          className="button secondary file-button"
                          onClick={() => input.current.click()}
                          disabled={busy}
                        >
                          <Icon name="upload" size={17} />
                          Sélectionner une image
                        </button>
                        <small>
                          JPEG ou PNG ·{" "}
                          {(
                            limits.max_upload_bytes /
                            1024 /
                            1024
                          ).toLocaleString("fr-FR")}{" "}
                          Mio maximum
                        </small>
                      </div>
                    ) : (
                      <AnimatedSection
                        key={selection.previewUrl}
                        className="loaded-image"
                      >
                        <ImageViewport
                          onChangeImage={() => input.current.click()}
                          selection={selection}
                          result={alignmentMismatch ? null : result}
                          showBoxes={showBoxes}
                          selectedIndex={selectedDetection}
                          serverPreview={serverPreview}
                          busy={["analyzing", "visualizing"].includes(phase)}
                          phase={phase}
                          onImageError={() =>
                            setError(
                              "Le PNG du serveur ne peut pas être affiché.",
                            )
                          }
                        />
                        <div className="image-bottom">
                          <span>
                            {serverPreview && showBoxes
                              ? `${result.image.width} × ${result.image.height}`
                              : `${selection.width} × ${selection.height}`}{" "}
                            px{" "}
                            <span className="image-orientation">
                              · aperçu orienté
                            </span>
                          </span>
                          <div
                            className="view-switch"
                            role="group"
                            aria-label="Affichage de l’image"
                          >
                            <button
                              aria-pressed={!showBoxes}
                              onClick={() => setShowBoxes(false)}
                              disabled={busy || !result}
                            >
                              Originale
                            </button>
                            <button
                              aria-pressed={showBoxes}
                              onClick={() => setShowBoxes(true)}
                              disabled={
                                busy ||
                                !result ||
                                (alignmentMismatch && !serverPreview)
                              }
                            >
                              Détections
                            </button>
                          </div>
                        </div>
                      </AnimatedSection>
                    )}
                    {error && (
                      <div className="alert input-alert" role="alert">
                        <Icon name="info" size={18} />
                        <p>{error}</p>
                      </div>
                    )}
                    {alignmentMismatch && !serverPreview && (
                      <div className="server-fallback">
                        <p>
                          Le PNG sera généré par une seconde inférence,
                          uniquement à votre demande.
                        </p>
                        <button
                          className="button secondary"
                          onClick={loadServerPreview}
                          disabled={busy || !ready}
                        >
                          Afficher la visualisation serveur
                        </button>
                      </div>
                    )}
                    <div className="analyze-footer">
                      <div className="privacy-note">
                        <Icon name="info" size={16} />
                        <span>
                          L’image n’est pas conservée par l’application.
                        </span>
                      </div>
                      <button
                        className="button primary"
                        onClick={analyze}
                        disabled={!selection || !ready || busy}
                      >
                        {phase === "analyzing" ? (
                          <>
                            <Icon name="clock" size={18} />
                            Analyse en cours…
                          </>
                        ) : (
                          <>
                            <Icon name="scan" size={18} />
                            {result ? "Relancer sur cette image" : "Lancer l’analyse"}
                          </>
                        )}
                      </button>
                    </div>
                    <p className="analysis-status" role="status">
                      {phase === "preparing"
                        ? "Préparation de l’image…"
                        : phase === "analyzing"
                          ? "Analyse réelle sur le serveur en cours."
                          : result
                            ? "Analyse réussie. Explorez les détections et leurs détails."
                            : selection
                              ? "Image prête. Lancez l’analyse lorsque le modèle est disponible."
                              : "Aucune image importée."}
                    </p>
                  </section>
                </div>
                <div className="inspector-column">
                  <Results
                    key={result ? "result" : "empty"}
                    result={result}
                    selectedIndex={selectedDetection}
                    onSelect={setSelectedDetection}
                  />
                  <ModelPanel
                    metadata={metadata}
                    connection={connection}
                    refresh={refresh}
                    busy={busy}
                  />
                </div>
              </div>
            )}
          </AnimatedSection>
          <footer className="footer">
            <span>
              <strong>RoadGuard-OOD</strong> · Détection routière & étude ID/OOD
            </span>
            <span>
              Les prédictions ne constituent pas un diagnostic de sécurité
              routière.
            </span>
          </footer>
        </main>
      </div>
    </div>
  );
}
