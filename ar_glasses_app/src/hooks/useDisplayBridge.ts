/**
 * Phase 3 glasses bridge — streams the AR display payload to the ESP32
 * over WebSocket.
 *
 * The `ARDisplay` component's props are the ground truth for the physical
 * display, so this hook takes exactly that payload and pushes it whenever
 * it changes. The firmware (ar_glasses_firmware/) renders it on the SPI
 * TFT; the Python emulator renders it in an OpenCV window for
 * hardware-free development. Reconnects automatically when the glasses
 * drop off.
 */
import { useEffect, useRef, useState } from "react";

import { CONFIG } from "../config";

export interface DisplayPayload {
  prompt: string;
  name: string;
  transcript: string;
}

export type BridgeStatus = "disabled" | "connecting" | "connected";

export interface BridgeDiagnostics {
  status: BridgeStatus;
  summary: string;
  reconnects: number;
  messagesSent: number;
  handshakeMs: number | null;
  connectedSinceMs: number | null;
  lastSentAtMs: number | null;
  helloReceived: boolean;
}

function formatRelativeAge(nowMs: number, eventMs: number | null): string {
  if (eventMs === null) {
    return "n/a";
  }
  const ageSeconds = Math.max(0, Math.round((nowMs - eventMs) / 1000));
  return `${ageSeconds}s ago`;
}

export function useDisplayBridge(payload: DisplayPayload): BridgeDiagnostics {
  const [status, setStatus] = useState<BridgeStatus>(
    CONFIG.GLASSES_ENABLED ? "connecting" : "disabled"
  );
  const [reconnects, setReconnects] = useState(0);
  const [messagesSent, setMessagesSent] = useState(0);
  const [handshakeMs, setHandshakeMs] = useState<number | null>(null);
  const [connectedSinceMs, setConnectedSinceMs] = useState<number | null>(null);
  const [lastSentAtMs, setLastSentAtMs] = useState<number | null>(null);
  const [helloReceived, setHelloReceived] = useState(false);
  const socketRef = useRef<WebSocket | null>(null);
  // Latest payload, so a freshly opened socket can send current state
  // immediately instead of waiting for the next change.
  const payloadRef = useRef<DisplayPayload>(payload);
  const connectStartedAtRef = useRef<number | null>(null);
  const reconnectDelayRef = useRef<number>(CONFIG.GLASSES_RECONNECT_MS);
  const helloReceivedRef = useRef(false);

  // Keep one auto-reconnecting socket for the app's lifetime.
  useEffect(() => {
    if (!CONFIG.GLASSES_ENABLED) {
      return;
    }
    let cancelled = false;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let helloTimer: ReturnType<typeof setTimeout> | null = null;

    const cleanupSocket = () => {
      if (helloTimer) {
        clearTimeout(helloTimer);
        helloTimer = null;
      }
      if (socketRef.current) {
        socketRef.current.onopen = null;
        socketRef.current.onmessage = null;
        socketRef.current.onclose = null;
        socketRef.current.onerror = null;
      }
    };

    const scheduleReconnect = () => {
      if (cancelled || reconnectTimer) {
        return;
      }
      setStatus("connecting");
      setReconnects((count: number) => count + 1);
      const delay = reconnectDelayRef.current;
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        reconnectDelayRef.current = Math.min(
          reconnectDelayRef.current * 2,
          CONFIG.GLASSES_RECONNECT_MAX_MS
        );
        connect();
      }, delay);
    };

    const connect = () => {
      if (cancelled) {
        return;
      }
      cleanupSocket();
      socketRef.current?.close();
      setStatus("connecting");
      setHelloReceived(false);
      helloReceivedRef.current = false;
      setHandshakeMs(null);
      connectStartedAtRef.current = Date.now();
      const socket = new WebSocket(CONFIG.GLASSES_WS_URL);
      socketRef.current = socket;

      socket.onopen = () => {
        if (cancelled) {
          return;
        }
        setStatus("connected");
        setConnectedSinceMs(Date.now());
        socket.send(JSON.stringify(payloadRef.current));
        setMessagesSent((count: number) => count + 1);
        setLastSentAtMs(Date.now());
        helloTimer = setTimeout(() => {
          if (!cancelled && !helloReceivedRef.current && socket.readyState === WebSocket.OPEN) {
            socket.close();
          }
        }, CONFIG.GLASSES_HELLO_TIMEOUT_MS);
      };
      socket.onmessage = (event) => {
        if (cancelled) {
          return;
        }
        try {
          const message = JSON.parse(String(event.data)) as { type?: string };
          if (message.type === "hello" && connectStartedAtRef.current !== null) {
            if (helloTimer) {
              clearTimeout(helloTimer);
              helloTimer = null;
            }
            reconnectDelayRef.current = CONFIG.GLASSES_RECONNECT_MS;
            helloReceivedRef.current = true;
            setHelloReceived(true);
            setHandshakeMs(Date.now() - connectStartedAtRef.current);
          }
        } catch {
          // Ignore non-JSON chatter; the bridge only depends on hello acks.
        }
      };
      socket.onclose = () => {
        if (cancelled) {
          return;
        }
        cleanupSocket();
        scheduleReconnect();
      };
      socket.onerror = () => {
        // onclose fires after onerror; reconnection is handled there.
        socket.close();
      };
    };

    connect();
    return () => {
      cancelled = true;
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
      }
      if (helloTimer) {
        clearTimeout(helloTimer);
      }
      cleanupSocket();
      socketRef.current?.close();
    };
  }, []);

  // Push every payload change to the glasses.
  useEffect(() => {
    payloadRef.current = payload;
    const socket = socketRef.current;
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(payload));
      setMessagesSent((count: number) => count + 1);
      setLastSentAtMs(Date.now());
    }
  }, [payload.prompt, payload.name, payload.transcript]);

  const now = Date.now();
  const summary =
    status === "disabled"
      ? "disabled"
      : status === "connecting"
        ? `connecting${reconnects > 0 ? ` (retries ${reconnects})` : ""}`
        : `connected${helloReceived ? "" : ", awaiting hello"}${handshakeMs !== null ? `, handshake ${handshakeMs}ms` : ""}, sent ${messagesSent}, last ${formatRelativeAge(now, lastSentAtMs)}`;

  return {
    status,
    summary,
    reconnects,
    messagesSent,
    handshakeMs,
    connectedSinceMs,
    lastSentAtMs,
    helloReceived,
  };
}
