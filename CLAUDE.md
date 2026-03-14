# CLAUDE.md — Aegis Swarm

## Project Overview

Aegis Swarm is an autonomous drone swarm system for active shooter neutralization. It combines real-time computer vision weapon detection, acoustic gunshot triangulation, human-in-the-loop threat confirmation, and coordinated multi-drone engagement to protect lives in seconds.

## Architecture

The system is composed of five core subsystems:

### 1. Acoustic Detection (`acoustic-detection/`)
- Microphone array-based gunshot triangulation
- Time-of-arrival (TDOA) 3D localization
- Pre-simulated acoustic environment modeling for venue-specific calibration
- Outputs: 3D coordinates of gunshot origin, confidence score, timestamp

### 2. Computer Vision Pipeline (`cv-pipeline/`)
- YOLOv8-based weapon detection from camera feeds (ground-mounted and drone-mounted)
- Pose estimation for shooter body/arm orientation
- Threat vector projection — geometric estimation of weapon aiming direction
- Threat cone visualization — which people/areas are in the line of fire
- Person tracking across multiple camera feeds
- Outputs: shooter ID, weapon bounding box, 3D threat vector, list of at-risk targets

### 3. Confirmation Dashboard (`confirmation-dashboard/`)
- Web-based UI for security personnel
- Displays live camera feeds with CV overlay (weapon detection, threat cones)
- Acoustic alert with 3D map showing triangulated gunshot origin
- Single-tap threat confirmation to authorize drone engagement
- Audit log of all detections and confirmations
- Outputs: authorized engagement signal with shooter ID and coordinates

### 4. Drone Swarm Control (`drone-control/`)
- Multi-drone coordination and path planning
- Loiter mode — high-altitude surveillance with silent hover
- Dive mode — props stacked vertically, silent freefall approach
- Swarm formation — multiple drones converge from different vectors simultaneously
- Payload deployment — strobe, siren, sticky foam delivery
- Collision avoidance between swarm members
- Communication via local mesh network
- Outputs: drone telemetry, engagement status, payload deployment confirmation

### 5. Sensor Fusion (`sensor-fusion/`)
- Combines acoustic and CV data into unified threat picture
- Resolves conflicts between sensor modalities
- Maintains world state: shooter position, movement, weapon status
- Feeds unified target coordinates to drone swarm control
- Outputs: fused threat object with position, velocity, confidence

## Tech Stack

- **Languages**: Python (CV, acoustic, fusion), TypeScript (dashboard), C++/Rust (drone firmware)
- **CV/ML**: YOLOv8, MediaPipe, OpenCV, PyTorch
- **Robotics**: ROS 2 (drone coordination), MAVLink (flight control)
- **Audio**: NumPy/SciPy (signal processing), custom TDOA implementation
- **Hardware**: Raspberry Pi 5 (edge compute), NVIDIA Jetson (GPU inference), FPV drone frames
- **Comms**: WiFi mesh for drone-to-base, WebSocket for dashboard
- **Dashboard**: React + WebSocket for real-time updates

## Development Environment

- Primary dev machine: Desktop with GTX 3060 (GPU inference and training)
- Edge compute: Raspberry Pi 5 with USB webcam
- OS: Ubuntu/WSL2 for development, Raspberry Pi OS on edge devices
- Package management: pip for Python, npm for dashboard
- Source control: Git, hosted on GitHub

## Conventions

- Python code follows PEP 8, type hints required on all function signatures
- Use `ruff` for Python linting and formatting
- TypeScript uses strict mode
- All ML models must have a corresponding evaluation script in `eval/`
- Configuration via YAML files in `config/`, never hardcoded
- Secrets and API keys go in `.env` files (gitignored)
- Every subsystem must have a standalone test mode that works without the others
- Commit messages follow Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`

## Running

Each subsystem can run independently for development:

```bash
# CV pipeline with webcam
cd cv-pipeline && python main.py --source webcam --display

# Acoustic detection with simulated input
cd acoustic-detection && python main.py --simulate

# Dashboard
cd confirmation-dashboard && npm run dev

# Drone control in simulation
cd drone-control && ros2 launch aegis_swarm sim_launch.py

# Full system integration
docker-compose up
```

## Key Design Principles

1. **Human-in-the-loop**: No autonomous engagement without security officer confirmation
2. **Subsystem independence**: Each module must function and be testable in isolation
3. **Fail safe**: If any subsystem fails, drones return to base — never engage on degraded data
4. **Latency budget**: Detection to engagement authorization < 3 seconds total
5. **Privacy**: Camera feeds are processed on-device, no cloud transmission of video data

## Roadmap

### Phase 1 — CV Prototype (Current)
- [ ] Weapon detection model (YOLOv8 fine-tuned on weapon datasets)
- [ ] Threat vector estimation from pose + weapon orientation
- [ ] Threat cone visualization overlay
- [ ] Basic confirmation dashboard with live feed

### Phase 2 — Acoustic Integration
- [ ] Microphone array hardware setup (4+ mics)
- [ ] TDOA gunshot localization algorithm
- [ ] Acoustic-visual fusion for shooter confirmation
- [ ] Venue acoustic simulation tooling

### Phase 3 — Drone Control
- [ ] Single drone autonomous navigation to GPS coordinates
- [ ] Dive mode flight controller firmware
- [ ] Multi-drone swarm coordination
- [ ] Payload integration (strobe, siren, foam)

### Phase 4 — Integration & Demo
- [ ] Full pipeline: acoustic + CV + confirmation + drone engagement
- [ ] Demo video for SBIR/pitch applications
- [ ] System reliability and latency testing
- [ ] Documentation for grant applications