import { useEffect, useState } from "react";
import { getHealth, END_TOKEN, type HealthResponse } from "./api";

export type ServerState =
  | { kind: "checking" }
  | { kind: "down" }
  | { kind: "loading"; health: HealthResponse }
  | { kind: "ready"; health: HealthResponse };

/**
 * Polls /health until the models are loaded, and keeps retrying while the
 * server is unreachable, so the page can say plainly whether "Run" will work.
 */
export function useServerState(): ServerState {
  const [state, setState] = useState<ServerState>({ kind: "checking" });

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const h = await getHealth();
        if (cancelled) return;
        setState(h.status === "ok" ? { kind: "ready", health: h } : { kind: "loading", health: h });
        if (h.status !== "ok") timer = window.setTimeout(poll, 2500);
      } catch {
        if (cancelled) return;
        setState({ kind: "down" });
        timer = window.setTimeout(poll, 4000);
      }
    };
    poll();

    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  return state;
}

/** A plain-English name for where the models run. */
export function deviceName(device: string): string {
  if (device === "mps") return "an Apple Silicon Mac (MPS)";
  if (device === "cuda") return "an NVIDIA GPU (CUDA)";
  if (device === "cpu") return "a CPU (no GPU)";
  return device;
}

/**
 * Makes a single token readable on its own. Tokens often start with a space or
 * are just a newline, which would be invisible in a chip.
 */
export function showToken(token: string): string {
  if (token === END_TOKEN) return "(end)";
  if (token === "\n" || token === "\n\n") return "↵";
  if (token.trim() === "") return "␣";
  return token.replace(/\n/g, "↵");
}

/** Respect the operating system's "reduce motion" setting. */
export function prefersReducedMotion(): boolean {
  try {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
}
