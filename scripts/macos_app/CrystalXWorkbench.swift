import Cocoa
import WebKit
import Network

final class WorkbenchAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKUIDelegate, WKNavigationDelegate, WKDownloadDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var backendProcess: Process?
    private var activePort: Int = 8765
    private var repoPath: String = ""
    private var logPath: String = ""
    private var startedBackendBySelf = false
    private var pendingDownloads: [ObjectIdentifier: URL] = [:]

    func applicationDidFinishLaunching(_ notification: Notification) {
        repoPath = resolveRepoPath()
        let workbenchRoot = (repoPath as NSString).appendingPathComponent("runs/workbench")
        try? FileManager.default.createDirectory(atPath: workbenchRoot, withIntermediateDirectories: true)
        logPath = (workbenchRoot as NSString).appendingPathComponent("desktop_server.log")

        setupMenuBar()
        setupWindow()
        showSplash(status: "正在启动本地晶体学计算引擎 (CrystalX + GWEN v2.5)...")

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.bootstrapBackendAndLoad()
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        terminateBackendIfOwned()
    }

    // MARK: - Repo Resolution
    private func resolveRepoPath() -> String {
        let bundleURL = Bundle.main.bundleURL
        let parentDir = bundleURL.deletingLastPathComponent()
        let fm = FileManager.default
        if fm.fileExists(atPath: parentDir.appendingPathComponent("crystalx_api").path) {
            return parentDir.path
        }
        let grandParent = parentDir.deletingLastPathComponent()
        if fm.fileExists(atPath: grandParent.appendingPathComponent("crystalx_api").path) {
            return grandParent.path
        }
        if let saved = Bundle.main.object(forInfoDictionaryKey: "CrystalXRepoPath") as? String,
           fm.fileExists(atPath: (saved as NSString).appendingPathComponent("crystalx_api")) {
            return saved
        }
        return parentDir.path
    }

    // MARK: - Window & Menu
    private func setupWindow() {
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let width = min(1480, max(1120, screenFrame.width * 0.88))
        let height = min(960, max(760, screenFrame.height * 0.88))
        let originX = screenFrame.origin.x + (screenFrame.width - width) / 2.0
        let originY = screenFrame.origin.y + (screenFrame.height - height) / 2.0
        let rect = NSRect(x: originX, y: originY, width: width, height: height)

        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "CrystalX Scientific Crystallography Workbench"
        window.minSize = NSSize(width: 980, height: 680)
        window.delegate = self
        window.backgroundColor = NSColor(calibratedRed: 0.05, green: 0.07, blue: 0.11, alpha: 1.0)

        let config = WKWebViewConfiguration()
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")
        let prefs = WKWebpagePreferences()
        prefs.allowsContentJavaScript = true
        config.defaultWebpagePreferences = prefs

        webView = WKWebView(frame: window.contentView!.bounds, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.uiDelegate = self
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")

        window.contentView?.addSubview(webView)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func setupMenuBar() {
        let mainMenu = NSMenu()

        // App menu
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu(title: "CrystalX Workbench")
        appMenu.addItem(withTitle: "重新加载界面 (Reload)", action: #selector(reloadPage), keyEquivalent: "r")
        appMenu.addItem(withTitle: "在浏览器中打开 (Open in Browser)", action: #selector(openInBrowser), keyEquivalent: "b")
        appMenu.addItem(withTitle: "查看引擎日志 (Open Server Log)", action: #selector(openServerLog), keyEquivalent: "l")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "退出 CrystalX Workbench", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu

        // Edit menu (enables Cmd+C/V/X/A/Z in text inputs)
        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu

        // Window menu
        let winItem = NSMenuItem()
        mainMenu.addItem(winItem)
        let winMenu = NSMenu(title: "Window")
        winMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        winItem.submenu = winMenu

        NSApp.mainMenu = mainMenu
    }

    @objc private func reloadPage() {
        webView.reload()
    }

    @objc private func openInBrowser() {
        if let url = URL(string: "http://127.0.0.1:\(activePort)/") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func openServerLog() {
        NSWorkspace.shared.open(URL(fileURLWithPath: logPath))
    }

    // MARK: - Splash & Error Pages
    private func showSplash(status: String, isError: Bool = false, details: String = "") {
        let escapedStatus = status
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
        let escapedDetails = details
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
        let accent = isError ? "#f87171" : "#38bdf8"
        let spinner = isError ? "" : "<div class=\"spinner\"></div>"
        let detailBlock = details.isEmpty ? "" : "<pre>\(escapedDetails)</pre>"
        let html = """
        <!doctype html>
        <html>
        <head>
        <meta charset="utf-8">
        <style>
          body {
            margin: 0; height: 100vh; display: flex; flex-direction: column;
            align-items: center; justify-content: center;
            background: radial-gradient(circle at 50% 30%, #111b2e 0%, #090d16 70%);
            color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
            user-select: text;
          }
          .card {
            max-width: 680px; padding: 36px 42px; border-radius: 16px;
            background: rgba(15, 23, 42, 0.82); border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45); text-align: center;
          }
          h1 { margin: 0 0 8px 0; font-size: 22px; font-weight: 600; letter-spacing: 0.3px; }
          .sub { color: #94a3b8; font-size: 13px; margin-bottom: 22px; }
          .status { color: \(accent); font-size: 14px; font-weight: 500; margin-top: 12px; }
          .spinner {
            width: 34px; height: 34px; margin: 16px auto 6px;
            border: 3px solid rgba(56, 189, 248, 0.2); border-top-color: #38bdf8;
            border-radius: 50%; animation: spin 0.9s linear infinite;
          }
          @keyframes spin { to { transform: rotate(360deg); } }
          pre {
            margin-top: 18px; padding: 14px; border-radius: 10px; text-align: left;
            background: #020617; color: #cbd5e1; font-size: 11px; line-height: 1.45;
            max-height: 280px; overflow: auto; white-space: pre-wrap; word-break: break-all;
            border: 1px solid rgba(248, 113, 113, 0.25);
          }
        </style>
        </head>
        <body>
          <div class="card">
            <h1>CrystalX Scientific Crystallography Workbench</h1>
            <div class="sub">GWEN v2.5 · SHELXT / SHELXD / SHELXL · CrystalX GNN · 3D WebGL</div>
            \(spinner)
            <div class="status">\(escapedStatus)</div>
            \(detailBlock)
          </div>
        </body>
        </html>
        """
        DispatchQueue.main.async {
            self.webView.loadHTMLString(html, baseURL: nil)
        }
    }

    // MARK: - Backend Launch & Health Probe
    private func isCrystalXHealthy(port: Int) -> Bool {
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/health") else { return false }
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 1.0)
        req.httpMethod = "GET"
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        URLSession.shared.dataTask(with: req) { data, resp, _ in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200,
               let d = data, let text = String(data: d, encoding: .utf8),
               text.contains("\"status\"") {
                ok = true
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 1.2)
        return ok
    }

    private func isPortFree(_ port: Int) -> Bool {
        let sock = socket(AF_INET, SOCK_STREAM, 0)
        if sock < 0 { return false }
        defer { close(sock) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(port).bigEndian
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let res = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(sock, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return res == 0
    }

    private func bootstrapBackendAndLoad() {
        let pythonPath = (repoPath as NSString).appendingPathComponent(".venv/bin/python")
        let uiDistPath = (repoPath as NSString).appendingPathComponent("crystalx_ui/dist")
        let coreSrc = (repoPath as NSString).appendingPathComponent("crystalx_core/src")
        let apiSrc = (repoPath as NSString).appendingPathComponent("crystalx_api/src")
        let nativeSrc = (repoPath as NSString).appendingPathComponent("crystalx_native_tools/src")
        let workbenchRoot = (repoPath as NSString).appendingPathComponent("runs/workbench")

        guard FileManager.default.isExecutableFile(atPath: pythonPath) else {
            showSplash(
                status: "未找到项目 Python 运行环境 (.venv/bin/python)",
                isError: true,
                details: "Repo path: \(repoPath)\nExpected: \(pythonPath)"
            )
            return
        }

        // Pick a free port starting at 8765 (avoid conflicting with any stale server)
        var chosenPort = 8765
        for p in 8765...8790 {
            if isPortFree(p) {
                chosenPort = p
                break
            }
        }
        activePort = chosenPort

        FileManager.default.createFile(atPath: logPath, contents: nil)
        guard let logHandle = FileHandle(forWritingAtPath: logPath) else {
            showSplash(status: "无法写入日志文件", isError: true, details: logPath)
            return
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.currentDirectoryURL = URL(fileURLWithPath: repoPath)
        proc.arguments = [
            "-m", "crystalx_api.cli",
            "--host", "127.0.0.1",
            "--port", "\(chosenPort)",
        ]
        var env = ProcessInfo.processInfo.environment
        env["CRYSTALX_REPO"] = repoPath
        env["CRYSTALX_WORKBENCH_ROOT"] = workbenchRoot
        env["CRYSTALX_UI_DIST"] = uiDistPath
        env["PYTHONPATH"] = "\(coreSrc):\(apiSrc):\(nativeSrc)"
        env["PYTHONUNBUFFERED"] = "1"
        let basePath = "/opt/homebrew/bin:/usr/local/bin:/opt/X11/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        if let existing = env["PATH"], !existing.isEmpty {
            env["PATH"] = "\(basePath):\(existing)"
        } else {
            env["PATH"] = basePath
        }
        proc.environment = env
        proc.standardOutput = logHandle
        proc.standardError = logHandle

        do {
            try proc.run()
            backendProcess = proc
            startedBackendBySelf = true
        } catch {
            showSplash(
                status: "启动本地计算引擎失败",
                isError: true,
                details: "\(error.localizedDescription)\nPython: \(pythonPath)"
            )
            return
        }

        // Poll /api/health until ready (up to 30 seconds)
        let deadline = Date().addingTimeInterval(30.0)
        while Date() < deadline {
            if !proc.isRunning {
                let logTail = (try? String(contentsOfFile: logPath, encoding: .utf8)) ?? ""
                showSplash(
                    status: "后端引擎异常退出 (exit \(proc.terminationStatus))",
                    isError: true,
                    details: String(logTail.suffix(2500))
                )
                return
            }
            if isCrystalXHealthy(port: chosenPort) {
                DispatchQueue.main.async {
                    self.window.title = "CrystalX Workbench — 127.0.0.1:\(chosenPort)"
                    if let url = URL(string: "http://127.0.0.1:\(chosenPort)/") {
                        self.webView.load(URLRequest(url: url))
                    }
                }
                return
            }
            Thread.sleep(forTimeInterval: 0.18)
        }

        let logTail = (try? String(contentsOfFile: logPath, encoding: .utf8)) ?? ""
        showSplash(
            status: "等待本地服务就绪超时 (127.0.0.1:\(chosenPort))",
            isError: true,
            details: String(logTail.suffix(2500))
        )
    }

    private func terminateBackendIfOwned() {
        guard startedBackendBySelf, let proc = backendProcess, proc.isRunning else { return }
        proc.terminate()
        let deadline = Date().addingTimeInterval(2.0)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
        }
    }

    // MARK: - WKUIDelegate (Native File Picker + JS Dialogs)
    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping ([URL]?) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.beginSheetModal(for: window) { response in
            completionHandler(response == .OK ? panel.urls : nil)
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = "CrystalX Workbench"
        alert.informativeText = message
        alert.addButton(withTitle: "确定")
        alert.beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (Bool) -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = "CrystalX Workbench"
        alert.informativeText = message
        alert.addButton(withTitle: "确定")
        alert.addButton(withTitle: "取消")
        alert.beginSheetModal(for: window) { resp in
            completionHandler(resp == .alertFirstButtonReturn)
        }
    }

    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if navigationAction.targetFrame == nil, let url = navigationAction.request.url {
            if url.host == "127.0.0.1" || url.host == "localhost" {
                webView.load(navigationAction.request)
            } else {
                NSWorkspace.shared.open(url)
            }
        }
        return nil
    }

    // MARK: - WKNavigationDelegate & WKDownloadDelegate (Export CIF/RES/ZIP)
    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        if navigationAction.shouldPerformDownload {
            decisionHandler(.download)
            return
        }
        if let url = navigationAction.request.url,
           url.path.contains("/export/") {
            decisionHandler(.download)
            return
        }
        decisionHandler(.allow)
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse,
        decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void
    ) {
        if let http = navigationResponse.response as? HTTPURLResponse,
           let disp = http.value(forHTTPHeaderField: "Content-Disposition"),
           disp.lowercased().contains("attachment") {
            decisionHandler(.download)
            return
        }
        if navigationResponse.canShowMIMEType {
            decisionHandler(.allow)
        } else {
            decisionHandler(.download)
        }
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(
        _ download: WKDownload,
        decideDestinationUsing response: URLResponse,
        suggestedFilename: String,
        completionHandler: @escaping (URL?) -> Void
    ) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename.isEmpty ? "crystalx_export.cif" : suggestedFilename
        panel.beginSheetModal(for: window) { resp in
            if resp == .OK, let url = panel.url {
                self.pendingDownloads[ObjectIdentifier(download)] = url
                completionHandler(url)
            } else {
                completionHandler(nil)
            }
        }
    }

    func downloadDidFinish(_ download: WKDownload) {
        let key = ObjectIdentifier(download)
        if let dest = pendingDownloads.removeValue(forKey: key) {
            NSWorkspace.shared.activateFileViewerSelecting([dest])
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = WorkbenchAppDelegate()
app.delegate = delegate
app.run()
