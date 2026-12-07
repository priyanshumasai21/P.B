# PriBha mobile app

Wraps the PriBha website in a native Android app with Capacitor. The browser engine works fully offline on the phone; AI Studio connects to your PriBha Server over Wi‑Fi.

**Easiest:** let GitHub build the APK for you — see `../GET-THE-APPS.md`.

**On your computer** (Node.js 24 + Android Studio):

```bash
cd mobile
npm install
npm run copy-web
npx cap add android      # first time only
npm run icons            # PriBha app icon + splash screen
npm run android          # syncs and opens Android Studio → Build → Build APK(s)
```

In the app, open **AI Studio → Server connection** and enter your computer's address, e.g. `http://192.168.1.20:7860` (same Wi‑Fi, server started with `python app.py`).
**Save** opens the phone's share sheet, so you can save to Gallery, Files or Drive.

iOS: `npm install @capacitor/ios && npx cap add ios && npx cap open ios` (needs a Mac with Xcode and an Apple developer account to install on a device). Without that, iPhone users can install the website with Safari → Share → Add to Home Screen.
