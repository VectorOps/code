import "./style.css";
import "./workspace.css";
import "./steps.css";
import { createRoot } from "react-dom/client";
import { readBootstrap } from "./communication/bootstrap";
import { RunnerScreen } from "./screens/RunnerScreen";
import { ProjectPicker } from "./screens/ProjectPicker";
import "./appearance.css";

createRoot(document.getElementById("root")!).render(
  new URLSearchParams(location.search).get("mode") === "picker" ? (
    <ProjectPicker />
  ) : (
    <RunnerScreen initial={readBootstrap()} />
  ),
);
