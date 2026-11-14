import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";

const client = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false } } });

// `?read=<slug>` opens a writeup (src/writeups.ts) instead of the search app. A plain query string needs no server
// routes, so it works the same on the local server, the Vite dev server and the hosted demo.
const read = new URLSearchParams(location.search).get("read");
const Writeup = lazy(() => import("./Writeup"));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {read !== null ? (
      <Suspense fallback={null}><Writeup slug={read} /></Suspense>
    ) : (
      <QueryClientProvider client={client}>
        <App />
      </QueryClientProvider>
    )}
  </StrictMode>,
);
