import { VideoFeed } from "./components/VideoFeed";
import { ThreatStatus } from "./components/ThreatStatus";

const WS_URL = "ws://localhost:8765/ws/feed";
const STATUS_URL = "http://localhost:8765/status";

export function App() {
  return (
    <div style={styles.container}>
      <header style={styles.header}>
        <h1 style={styles.title}>AEGIS SWARM</h1>
        <span style={styles.subtitle}>Confirmation Dashboard</span>
      </header>
      <main style={styles.main}>
        <div style={styles.feedContainer}>
          <VideoFeed wsUrl={WS_URL} />
        </div>
        <aside style={styles.sidebar}>
          <ThreatStatus statusUrl={STATUS_URL} />
        </aside>
      </main>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: "flex",
    flexDirection: "column",
    height: "100vh",
    backgroundColor: "#0a0a0a",
    color: "#ffffff",
    fontFamily: "'Segoe UI', system-ui, sans-serif",
    margin: 0,
  },
  header: {
    display: "flex",
    alignItems: "center",
    gap: 16,
    padding: "12px 24px",
    backgroundColor: "#111111",
    borderBottom: "1px solid #222",
  },
  title: {
    fontSize: 20,
    fontWeight: 700,
    margin: 0,
    letterSpacing: 2,
  },
  subtitle: {
    fontSize: 14,
    color: "#888",
  },
  main: {
    display: "flex",
    flex: 1,
    overflow: "hidden",
  },
  feedContainer: {
    flex: 3,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "#000",
    position: "relative",
  },
  sidebar: {
    flex: 1,
    minWidth: 280,
    maxWidth: 360,
    padding: 20,
    backgroundColor: "#111111",
    borderLeft: "1px solid #222",
    overflowY: "auto",
  },
};
