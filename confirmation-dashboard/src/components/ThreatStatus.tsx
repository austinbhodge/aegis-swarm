import { useEffect, useState } from "react";

interface StatusData {
  threats: number;
  fps: number;
  streaming: boolean;
}

interface ThreatStatusProps {
  statusUrl: string;
  pollInterval?: number;
}

export function ThreatStatus({
  statusUrl,
  pollInterval = 1000,
}: ThreatStatusProps) {
  const [status, setStatus] = useState<StatusData | null>(null);

  useEffect(() => {
    let active = true;

    const poll = async () => {
      try {
        const res = await fetch(statusUrl);
        if (active && res.ok) {
          setStatus(await res.json());
        }
      } catch {
        if (active) setStatus(null);
      }
    };

    poll();
    const id = setInterval(poll, pollInterval);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [statusUrl, pollInterval]);

  const hasThreat = status !== null && status.threats > 0;

  return (
    <div>
      <h2 style={styles.heading}>System Status</h2>

      <div style={{ ...styles.card, borderColor: hasThreat ? "#f44" : "#2a2a2a" }}>
        <div style={styles.label}>THREAT LEVEL</div>
        <div
          style={{
            ...styles.value,
            color: hasThreat ? "#f44" : "#4f4",
            fontSize: 28,
          }}
        >
          {hasThreat ? `ACTIVE (${status.threats})` : "CLEAR"}
        </div>
      </div>

      <div style={styles.card}>
        <div style={styles.label}>PIPELINE FPS</div>
        <div style={styles.value}>{status?.fps ?? "—"}</div>
      </div>

      <div style={styles.card}>
        <div style={styles.label}>STREAM</div>
        <div style={{ ...styles.value, color: status?.streaming ? "#4f4" : "#888" }}>
          {status?.streaming ? "LIVE" : "OFFLINE"}
        </div>
      </div>

      <div style={{ ...styles.card, marginTop: 32 }}>
        <div style={styles.label}>PHASE 1 — VIEW ONLY</div>
        <div style={{ ...styles.value, fontSize: 12, color: "#666" }}>
          Confirmation controls will be added in Phase 2
        </div>
      </div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  heading: {
    fontSize: 14,
    fontWeight: 600,
    textTransform: "uppercase",
    letterSpacing: 1.5,
    color: "#666",
    marginBottom: 20,
  },
  card: {
    padding: "16px 20px",
    backgroundColor: "#1a1a1a",
    borderRadius: 8,
    border: "1px solid #2a2a2a",
    marginBottom: 12,
  },
  label: {
    fontSize: 11,
    fontWeight: 600,
    textTransform: "uppercase",
    letterSpacing: 1,
    color: "#666",
    marginBottom: 6,
  },
  value: {
    fontSize: 18,
    fontWeight: 700,
  },
};
