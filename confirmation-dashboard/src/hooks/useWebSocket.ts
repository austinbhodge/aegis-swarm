import { useEffect, useRef, useState, useCallback } from "react";

interface UseWebSocketOptions {
  url: string;
  reconnectInterval?: number;
}

interface UseWebSocketResult {
  lastMessage: Blob | null;
  isConnected: boolean;
}

export function useWebSocket({
  url,
  reconnectInterval = 2000,
}: UseWebSocketOptions): UseWebSocketResult {
  const [lastMessage, setLastMessage] = useState<Blob | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(url);
    ws.binaryType = "blob";

    ws.onopen = () => setIsConnected(true);

    ws.onmessage = (event: MessageEvent) => {
      if (event.data instanceof Blob) {
        setLastMessage(event.data);
      }
    };

    ws.onclose = () => {
      setIsConnected(false);
      reconnectTimerRef.current = setTimeout(connect, reconnectInterval);
    };

    ws.onerror = () => ws.close();

    wsRef.current = ws;
  }, [url, reconnectInterval]);

  useEffect(() => {
    connect();
    return () => {
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      wsRef.current?.close();
    };
  }, [connect]);

  return { lastMessage, isConnected };
}
