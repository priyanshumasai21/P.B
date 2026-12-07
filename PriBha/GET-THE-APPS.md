# Get PriBha as a website and as apps

**PriBha** — created by Priyanshu Bhatia. © 2026 PriBha. All rights reserved.

| You want | Fastest way |
|---|---|
| Windows app now | Run **PriBha-Portable-1.0.0.exe** (no install). If Windows SmartScreen warns, click *More info → Run anyway* (the app isn't code-signed). |
| Public website link | Steps 1–3 below → `https://<your-username>.github.io/PriBha/` |
| Android app (APK) | Steps 1–3 below → download **PriBha-Android.apk** from the repo's *Releases* |
| Windows installer, Mac, Linux | Steps 1–3 below → also in *Releases* |
| iPhone | Open the website link in Safari → Share → **Add to Home Screen** |
| Android without the APK | Open the website link in Chrome → **Install app** (in PriBha's header) |

## Steps (one time, about 10 minutes, free)

1. **Create the repository.** Sign in at github.com → **New repository** → name it `PriBha` → *Public* → **Create**.
2. **Upload the project.** Easiest: install **GitHub Desktop**, choose *File → Add local repository*, pick the unzipped `PriBha` folder, then *Publish*.
   Or with git:
   ```bash
   cd PriBha
   git init -b main && git add . && git commit -m "PriBha 1.0"
   git remote add origin https://github.com/<your-username>/PriBha.git
   git push -u origin main
   ```
   (The browser upload page takes at most 100 files at a time; this project is under that, so dragging the folder's contents in works too. Keep the hidden `.github` folder — it holds the build recipe.)
3. **Turn on the website.** In the repository: **Settings → Pages → Source: GitHub Actions**. Then **Actions → Build PriBha → Run workflow**.

After about 10–15 minutes:

- **Website:** `https://<your-username>.github.io/PriBha/` (shown in *Settings → Pages*). It's installable as an app from there on any phone or computer.
- **Apps:** the **Releases** section (right side of the repo page) has `PriBha-Android.apk`, `PriBha-Setup-1.0.0.exe`, `PriBha-Portable-1.0.0.exe`, the Mac `.dmg` and the Linux `.AppImage`.

Every time you change something and push, everything rebuilds automatically.

## Installing the Android APK

Download `PriBha-Android.apk` on your phone → open it → allow **Install unknown apps** for your browser or Files app when asked → **Install**.
This APK is for direct sharing. Publishing on the Google Play Store needs a signed release build and a Play developer account.

## Building on your own computer instead

- **Desktop:** `cd desktop && npm install && npm start` (run) or `npm run dist` (build installers for your OS).
- **Android:** install Android Studio and Node.js 24, then
  `cd mobile && npm install && npm run copy-web && npx cap add android && npm run icons && npm run android`
  → in Android Studio: *Build → Build APK(s)*.
