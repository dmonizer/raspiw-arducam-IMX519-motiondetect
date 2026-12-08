# raspiw-arducam-IMX519-motiondetect

Lightweight web UI, optional MJPEG live view, and hardware-encoded motion-triggered clip recorder for a **Raspberry Pi Zero W** (`armv6l`, Raspbian 11 Bullseye) with an **Arducam 16MP (IMX519)** CSI camera.

## Features

- **Motion detection (`lores` 320x240 YUV420 + NumPy):** Downsamples the luma plane into 4x4 blocks and median-compensates frame deltas to reduce false positives from lighting/auto-exposure shifts.
- **Pre-buffered 10s clips (`-2s` to `+8s`):** Uses Picamera2 `H264Encoder` + a timestamp-tracking `CircularOutput` ring buffer in RAM (`~2s` pre-trigger + `8s` post-trigger), remuxed locally via `ffmpeg -c:v copy -movflags +faststart` at the measured PTS frame rate into `.mp4` with a `.jpg` trigger thumbnail.
- **Optional Live View:** Hidden by default so motion detection stays active; opening Live View pauses motion detection and streams `/stream.mjpg` (resumes motion automatically when closed or after client disconnect).
- **Resolution switcher:** Supports full-FOV 4:3 modes (`640x480`, `1024x768`, `1280x960`, `1600x1200`, `2328x1748`) via the `2328x1748` sensor readout and 16:9 modes (`1280x720`, `1920x1080`). Motion H.264 recording automatically caps above `1920x1080` to `1024x768` to stay within VC4 CMA memory limits.
- **Focus lock & manual focus:** Defaults to autofocus locked (`AfModeEnum.Manual`) at the saved lens position (`cam_config.json`), with **Lock/Unlock AF**, **Refocus** (`autofocus_cycle`), and a `0.0`–`15.0 dpt` slider.
- **Schedule & configurable save path:** Web UI controls to start/stop motion detection, set an active `HH:MM`–`HH:MM` schedule (including overnight windows), choose sensitivity (`high` / `medium` / `low`), and set the clip save directory (e.g. local path, SMB, or SSHFS mount).
- **Clip gallery:** Thumbnail grid with timestamps, modal HTML5 `<video>` playback (with HTTP `Range` / `206 Partial Content` support), download, delete, and automatic pruning (`max_clips: 500`).

## Requirements on Raspberry Pi

- `python3-picamera2`, `python3-numpy`, `python3-pil`, `ffmpeg`
- `/boot/config.txt` configured with `dtoverlay=imx519`

## Installation (systemd)

```bash
cp cam_stream.py /home/pi/cam_stream.py
chmod +x /home/pi/cam_stream.py
# Edit User/paths in cam-stream.service if your Pi username is not "pi"
sudo cp cam-stream.service /etc/systemd/system/cam-stream.service
sudo systemctl daemon-reload
sudo systemctl enable --now cam-stream.service
```

Open `http://raspiw.local:8080/` (or the Pi's IP on port `8080`).

## Environment Variables

- `CAM_PORT` (default: `8080`)
- `CAM_CONFIG` (default: `cam_config.json` in the same directory as `cam_stream.py`)
- `CAM_SAVE_DIR` (optional override for `save_dir` in config)
