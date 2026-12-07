// PriBha desktop app — created by Priyanshu Bhatia. © 2026 PriBha. All rights reserved.
const { app, BrowserWindow, shell, Menu, dialog } = require('electron');
const path = require('path');

const WEB = app.isPackaged ? path.join(process.resourcesPath, 'web') : path.join(__dirname, '..', 'web');

function createWindow() {
  const win = new BrowserWindow({
    width: 1440, height: 920, minWidth: 900, minHeight: 600,
    title: 'PriBha', backgroundColor: '#121012', autoHideMenuBar: true,
    icon: path.join(WEB, 'icon-512.png'),
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false }
  });
  win.loadFile(path.join(WEB, 'index.html'));
  // open outside links in the normal browser
  win.webContents.setWindowOpenHandler(({ url }) => { shell.openExternal(url); return { action: 'deny' }; });
  win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith('file:')) { e.preventDefault(); shell.openExternal(url); } });
}

Menu.setApplicationMenu(Menu.buildFromTemplate([
  { label: 'File', submenu: [{ role: 'quit' }] },
  { label: 'View', submenu: [{ role: 'reload' }, { role: 'togglefullscreen' }, { role: 'zoomIn' }, { role: 'zoomOut' }, { role: 'resetZoom' }] },
  { label: 'Help', submenu: [{ label: 'About PriBha', click: () => dialog.showMessageBox({ title: 'About PriBha', message: 'PriBha — Image & Video Enhancer', detail: 'Version ' + app.getVersion() + '\nCreated by Priyanshu Bhatia.\n© 2026 PriBha. All rights reserved.\n\nAI video: Wan2.1 (Apache-2.0). Super-resolution: Real-ESRGAN (BSD-3).' }) }] }
]));

app.whenReady().then(createWindow);
app.on('window-all-closed', () => app.quit());
app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
