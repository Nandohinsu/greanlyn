# AutoClips AI V3

V3 adds lightweight audio-energy analysis (RMS and peaks), FFmpeg scene-change detection, and transcript-boundary/context signals to rank candidate highlights. No paid API key is required.

## Run locally
```bash
cp .env.example .env
docker compose up --build
```
Open http://localhost:8000. Docker image installs FFmpeg; faster-whisper downloads its model on first use.

## Hosting guidance
This workload is CPU-heavy and needs temporary video storage. Free app tiers are suitable for demos only: Render free web services sleep after inactivity and have ephemeral local storage; they can lose uploaded videos when restarted or spun down. A production deployment needs persistent storage and a separate background worker, generally on a paid VPS.

## Limitations
The ranker is a transparent heuristic, not a model trained on real watch-time or engagement data; it cannot guarantee virality. Scene changes and audio peaks are supporting signals, not proof of a funny/interesting moment. Center crop is still used; face tracking is not included. URL import uses yt-dlp for accessible public VODs and may fail based on platform rules. Use only content you own or are authorized to process. Continuous live capture is not included.
