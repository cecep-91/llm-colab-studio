import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";
import { ErrorBoundary } from "@/components/ErrorBoundary";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary fullScreen fallbackTitle="Dashboard Application Error">
      <App />
    </ErrorBoundary>
  </StrictMode>
);
