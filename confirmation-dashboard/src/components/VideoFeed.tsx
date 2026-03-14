import { useEffect, useRef } from "react";
import { useWebSocket } from "../hooks/useWebSocket";

interface VideoFeedProps {
  wsUrl: string;
}

export function VideoFeed({ wsUrl }: VideoFeedProps) {
  const { lastMessage, isConnected } = useWebSocket({ url: wsUrl });
  const imgRef = useRef<HTMLImageElement>(null);
  const urlRef = useRef<string | null>(null);

  useEffect(() => {
    if (!lastMessage || !imgRef.current) return;

    // Revoke previous blob URL to prevent memory leaks
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);

    const url = URL.createObjectURL(lastMessage);
    urlRef.current = url;
    imgRef.current.src = url;

    return () => {
      if (urlRef.current) {
        URL.revokeObjectURL(urlRef.current);
        urlRef.current = null;
      }
    };
  }, [lastMessage]);

  return (
    <div style={styles.wrapper}>
      {!isConnected && (
        <div style={styles.overlay}>
          <div style={styles.dot} />
          <span>Connecting to CV pipeline...</span>
        </div>
      )}
      <img
        ref={imgRef}
        alt="Live feed"
        style={styles.image}
      />
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  wrapper: {
    position: "relative",
    width: "100%",
    height: "100%",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
  },
  image: {
    maxWidth: "100%",
    maxHeight: "100%",
    objectFit: "contain",
  },
  overlay: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    gap: 12,
    backgroundColor: "rgba(0,0,0,0.8)",
    color: "#888",
    fontSize: 16,
    zIndex: 10,
  },
  dot: {
    width: 10,
    height: 10,
    borderRadius: "50%",
    backgroundColor: "#f44",
    animation: "pulse 1.5s infinite",
  },
};
