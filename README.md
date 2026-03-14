# Aegis Swarm

**An autonomous drone swarm system for active shooter neutralization.** Combines real-time computer vision weapon detection, acoustic gunshot triangulation, human-in-the-loop threat confirmation, and coordinated multi-drone engagement to protect lives in seconds.

<p align="center">
  <img src="docs/hero.svg" alt="Aegis Swarm system overview — isometric park scene showing camera and microphone sensor network detecting a threat among civilians, with a drone ready to engage from above" width="680"/>
</p>

> ⚠️ This project is in early development. Currently building the Phase 1 CV prototype.

## How It Works

### The Problem
Active shooter events unfold in seconds. Average police response time is 3-5 minutes. The gap between first shot and first response is where lives are lost.

### The Solution
Aegis Swarm closes that gap to under 3 seconds:
1. **Detect** — Acoustic arrays triangulate gunshots. CV identifies the weapon and computes a threat vector.
2. **Confirm** — A security officer sees the alert with live video and taps to authorize.
3. **Engage** — Pre-positioned drones silently dive from altitude and converge on the shooter with strobes, sirens, and sticky foam — blinding, deafening, and physically incapacitating them.

No lethal force. No autonomous engagement without human confirmation.

## System Architecture

| Subsystem | Purpose | Tech |
|---|---|---|
| `acoustic-detection/` | Gunshot triangulation via mic array | Python, NumPy, SciPy |
| `cv-pipeline/` | Weapon detection + threat vector | YOLOv8, MediaPipe, OpenCV |
| `sensor-fusion/` | Unified threat picture | Python |
| `confirmation-dashboard/` | Security officer UI | React, TypeScript, WebSocket |
| `drone-control/` | Swarm coordination + engagement | ROS 2, MAVLink, C++/Rust |

## Current Status

### Phase 1 — CV Prototype (In Progress)
- [ ] Weapon detection model (YOLOv8)
- [ ] Threat vector estimation from pose + weapon orientation
- [ ] Threat cone visualization
- [ ] Confirmation dashboard with live feed

### Phase 2 — Acoustic Integration
- [ ] Microphone array + TDOA localization
- [ ] Venue acoustic simulation
- [ ] Acoustic-visual sensor fusion

### Phase 3 — Drone Control
- [ ] Autonomous navigation + dive mode
- [ ] Multi-drone swarm coordination
- [ ] Payload integration (strobe, siren, foam)

### Phase 4 — Full Integration & Demo
- [ ] End-to-end pipeline
- [ ] Demo video for SBIR/funding applications
- [ ] Reliability and latency testing

## Getting Started

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/aegis-swarm.git
cd aegis-swarm

# CV Pipeline
cd cv-pipeline
pip install -r requirements.txt
python main.py --source webcam --display

# Dashboard
cd confirmation-dashboard
npm install
npm run dev
```

## Hardware

- NVIDIA GPU (GTX 3060+) for inference
- Raspberry Pi 5 for edge compute
- USB webcam or IP camera network
- FPV drone platforms (Phase 3)

## License

All rights reserved. This project is proprietary.

## Contact

Built by Austin — software engineer, roboticist, and builder based in Virginia Beach, VA.