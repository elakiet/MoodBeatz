# MoodBeatz · Web

**Music that matches your mood.** MoodBeatz reads your facial expression and hand gestures in real time, detects your mood, and builds a playlist that fits it.

This web version runs **entirely in the browser**: the camera feed is never uploaded, there is no backend to wake up, and it can be hosted for free on any static host (Vercel, Netlify, GitHub Pages).

## Features
- **Bold, mood-reactive design**: the whole page (background, type and accents) switches to a high-contrast palette for each mood
- **3D animated hero**: a floating stack of mood cards that rotates in 3D, follows your mouse, and brings your detected mood to the front
- **Moving typographic background** and 3D scroll-in transitions
- **Real-time mood detection** (happy, sad, rock 🤘) from the webcam, with a live confidence breakdown
- **Mood-adaptive interface**: colors, glow and background shift with your detected mood
- **Personalized playlist**: choose a language and a favourite artist, then open the playlist on YouTube or Spotify
- **Private by design**: all processing happens on your device
- **Smooth, stable predictions**: results are averaged over recent frames to avoid flicker
- Responsive layout for desktop and mobile, keyboard accessible, reduced-motion support

## How it works
1. The webcam frame is mirrored (same as `cv2.flip` in the original Python app).
2. **MediaPipe Holistic** finds 468 face landmarks and 21 landmarks per hand.
3. Landmarks are turned into the same **1,020 features** used in training (face points relative to the nose point, hand points relative to the index fingertip).
4. A **3-layer neural network** (1020 → 512 → 256 → 3), trained in TensorFlow/Keras, classifies the mood. Its weights were exported from `model.h5` and run in plain JavaScript.
5. Mood + language + artist become a YouTube or Spotify search.

## Tech stack
HTML, CSS, JavaScript (no framework, no build step) · MediaPipe Holistic (WebAssembly) · model trained with TensorFlow/Keras · original prototype in Python, Flask and OpenCV

## Run locally
```bash
cd web
python3 -m http.server 8000
# open http://localhost:8000
```
(Camera access requires `localhost` or `https`.)

## Deploy
```bash
cd web
npx vercel --prod
```

## Project structure
```
web/
├── index.html        # layout
├── styles.css        # design system and mood themes
├── app.js            # camera, MediaPipe, features, model, UI
├── fx.js             # 3D card carousel, parallax, scroll reveals
├── model/            # model.json + weights.bin (exported from model.h5)
└── mediapipe/        # self-hosted MediaPipe Holistic runtime
```

## Recognition
Presented at **ICSTEM 2025** · **2nd place, Computer Science**, UNLV Graduate Symposium 2026

Built by **Elakiya Rajendran Sathiyamoorthi**
