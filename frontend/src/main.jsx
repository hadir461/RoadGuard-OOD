import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles.css";
import "./console.css";
import "./light.css";
import "./premium.css";
import "./theme.css";

// No development double effect: one explicit health/metadata load, no polling.
ReactDOM.createRoot(document.getElementById("root")).render(<App />);
