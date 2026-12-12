from pathlib import Path
from datetime import datetime
import shutil

root = Path(".")
if (root / "src" / "App.jsx").exists() and (root / "src" / "App.css").exists():
    # Also support running from the web-ui folder.
    app = root / "src" / "App.jsx"
    css = root / "src" / "App.css"
else:
    app = root / "web-ui" / "src" / "App.jsx"
    css = root / "web-ui" / "src" / "App.css"

if not app.exists() or not css.exists():
    raise SystemExit("STOP: Run from the Personal-AI root or its web-ui folder.")

source = app.read_text(encoding="utf-8")
styles = css.read_text(encoding="utf-8")

backup_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
app_backup = app.with_name(f"App.jsx.before-composer-redesign-{backup_stamp}.bak")
css_backup = css.with_name(f"App.css.before-composer-redesign-{backup_stamp}.bak")
shutil.copy2(app, app_backup)
shutil.copy2(css, css_backup)

def replace_once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"STOP: Expected exactly one match for {label}; found {count}. Backups were created; source files not written.")
    return text.replace(old, new, 1)

# State for attachment picker/menu.
source = replace_once(
    source,
    "  const [settingsPage, setSettingsPage] = useState('Profile')\n",
    """  const [settingsPage, setSettingsPage] = useState('Profile')
  const [showUploadMenu, setShowUploadMenu] = useState(false)
  const [attachments, setAttachments] = useState([])
  const imageInputRef = useRef(null)
  const videoInputRef = useRef(null)
  const documentInputRef = useRef(null)

  function addSelectedFiles(event) {
    const selected = Array.from(event.target.files || [])
    if (selected.length) {
      setAttachments((previous) => [
        ...previous,
        ...selected.map((file) => ({
          id: crypto.randomUUID(),
          file,
        })),
      ])
    }
    event.target.value = ''
  }

  function removeAttachment(id) {
    setAttachments((previous) => previous.filter((item) => item.id !== id))
  }

  function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }
""",
    "attachment state",
)

# Replace mojibake mobile menu button with SVG menu icon.
source = replace_once(
    source,
    """<button className="sidebar-toggle mobile-toggle" onClick={() => setMobileSidebarOpen((value) => !value)} aria-label={mobileSidebarOpen ? 'Close menu' : 'Open menu'}>â˜°</button>""",
    """<button className="sidebar-toggle mobile-toggle" onClick={() => setMobileSidebarOpen((value) => !value)} aria-label={mobileSidebarOpen ? 'Close menu' : 'Open menu'}><NavIcon name="menu" /></button>""",
    "mobile menu symbol",
)

# Keep the sidebar mark untouched; change only the center welcome icon.
source = replace_once(
    source,
    '<div className="welcome-icon">Ã¢Å“Â³</div>',
    '<div className="welcome-icon"><img src="/favicon.svg" alt="" aria-hidden="true" /></div>',
    "center welcome logo",
)
source = replace_once(
    source,
    '<span className="history-dot">â€¢</span>',
    '<span className="history-dot" aria-hidden="true" />',
    "history dot",
)
source = replace_once(
    source,
    """                  Ã—
                </button>""",
    """                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17" /></svg>
                </button>""",
    "history delete symbol",
)
source = replace_once(
    source,
    'Personal-AI is thinkingÃ¢â‚¬Â¦',
    'Personal-AI is thinking...',
    "loading label",
)

old_composer = """          <form className="composer" onSubmit={sendMessage}>
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  event.currentTarget.form.requestSubmit()
                }
              }}
              placeholder="Message Personal-AIÃ¢â‚¬Â¦"
              rows={2}
              aria-label="Message Personal-AI"
            />

            <div className="composer-toolbar">


              <button
                className="send-button"
                type="submit"
                disabled={!input.trim() || loading}
                aria-label="Send message"
              >
                {loading ? 'Ã¢â‚¬Â¦' : 'Ã¢â€ â€˜'}
              </button>
            </div>
          </form>"""

new_composer = """          <form className="composer" onSubmit={sendMessage}>
            {attachments.length > 0 && (
              <div className="attachment-list" aria-label="Selected attachments">
                {attachments.map(({ id, file }) => (
                  <div className="attachment-chip" key={id}>
                    <span className="attachment-file-icon" aria-hidden="true">
                      {file.type.startsWith('image/') ? 'IMG' : file.type.startsWith('video/') ? 'VID' : 'DOC'}
                    </span>
                    <span className="attachment-file-details">
                      <span className="attachment-file-name" title={file.name}>{file.name}</span>
                      <span className="attachment-file-size">{formatFileSize(file.size)}</span>
                    </span>
                    <button type="button" className="attachment-remove" onClick={() => removeAttachment(id)} aria-label={`Remove ${file.name}`}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17" /></svg>
                    </button>
                  </div>
                ))}
                <p className="attachment-note">Files are attached for preview only; Personal-AI file processing is not connected yet.</p>
              </div>
            )}

            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  event.currentTarget.form.requestSubmit()
                }
              }}
              placeholder="Ask Personal-AI..."
              rows={2}
              aria-label="Message Personal-AI"
            />

            <input ref={imageInputRef} className="hidden-file-input" type="file" accept="image/*" multiple onChange={addSelectedFiles} />
            <input ref={videoInputRef} className="hidden-file-input" type="file" accept="video/*" multiple onChange={addSelectedFiles} />
            <input ref={documentInputRef} className="hidden-file-input" type="file" accept=".pdf,.doc,.docx,.txt,.md,.csv,.xls,.xlsx,.ppt,.pptx,.json" multiple onChange={addSelectedFiles} />

            <div className="composer-toolbar">
              <div className="upload-control">
                <button
                  className="upload-button"
                  type="button"
                  onClick={() => setShowUploadMenu((value) => !value)}
                  aria-expanded={showUploadMenu}
                  aria-haspopup="menu"
                >
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 16V4m-5 5 5-5 5 5M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4" /></svg>
                  <span>Upload</span>
                </button>
                {showUploadMenu && (
                  <div className="upload-menu" role="menu" aria-label="Choose file type">
                    <button type="button" role="menuitem" onClick={() => { setShowUploadMenu(false); imageInputRef.current?.click() }}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2" /><circle cx="8.5" cy="9" r="1.5" /><path d="m4 17 5-5 4 4 3-3 4 4" /></svg>
                      Image
                    </button>
                    <button type="button" role="menuitem" onClick={() => { setShowUploadMenu(false); videoInputRef.current?.click() }}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="13" height="14" rx="2" /><path d="m16 10 5-3v10l-5-3z" /></svg>
                      Video
                    </button>
                    <button type="button" role="menuitem" onClick={() => { setShowUploadMenu(false); documentInputRef.current?.click() }}>
                      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3h8l4 4v14H6z" /><path d="M14 3v5h5M9 13h6M9 17h6" /></svg>
                      Documents
                    </button>
                    <p>Choose a file from your device storage. Cloud Drive connection can be added later.</p>
                  </div>
                )}
              </div>

              <button
                className="send-button"
                type="submit"
                disabled={!input.trim() || loading}
                aria-label="Send message"
              >
                {loading ? (
                  <svg className="send-spinner" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8" /></svg>
                ) : (
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 19V5m-6 6 6-6 6 6" /></svg>
                )}
              </button>
            </div>
          </form>"""

import re
composer_pattern = r'(?s)          <form className="composer" onSubmit=\{sendMessage\}>.*?          </form>'
source, composer_count = re.subn(composer_pattern, lambda _match: new_composer, source, count=1)
if composer_count != 1:
    raise SystemExit(f"STOP: Could not safely identify the composer JSX (matches: {composer_count}). Source files were not written.")

# CSS overrides are appended to avoid disturbing existing styles.
styles += """

/* Reference-inspired welcome mark and accessible icon fixes */
.welcome-icon {
  width: 54px;
  height: 54px;
  padding: 12px;
  border: 1px solid #27354b;
  border-radius: 18px;
  background: radial-gradient(circle at 35% 25%, #1d3556, #111827 72%);
  box-shadow: 0 0 32px rgb(49 119 255 / 14%);
}
.welcome-icon img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
}

/* Scroll the sidebar while keeping Profile and Settings accessible */
.app-shell .sidebar {
  overflow-x: hidden;
  overflow-y: auto;
  scrollbar-width: thin;
  scrollbar-color: #30394a transparent;
}
.app-shell .sidebar-bottom.bottom-shortcuts {
  position: sticky;
  bottom: 0;
  z-index: 2;
  flex-shrink: 0;
  background: #10131b;
}
.history-dot {
  display: inline-block;
  flex: 0 0 5px;
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: #7b8ba8;
}
.history-delete svg,
.attachment-remove svg {
  width: 16px;
  height: 16px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.8;
  stroke-linecap: round;
}

/* Composer upload menu and selected-file preview */
.composer-toolbar {
  position: relative;
}
.upload-control {
  position: relative;
  display: flex;
  align-items: center;
}
.upload-button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  min-height: 36px;
  padding: 7px 12px;
  border: 1px solid #30394b;
  border-radius: 11px;
  background: #171d2a;
  color: #dce7fa;
  font-size: 13px;
  transition: background .18s, border-color .18s;
}
.upload-button:hover {
  background: #202b40;
  border-color: #435777;
}
.upload-button svg,
.upload-menu svg {
  width: 18px;
  height: 18px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.7;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.upload-menu {
  position: absolute;
  left: 0;
  bottom: calc(100% + 10px);
  z-index: 30;
  width: 220px;
  padding: 6px;
  border: 1px solid #30394b;
  border-radius: 13px;
  background: #111722;
  box-shadow: 0 16px 42px rgb(0 0 0 / 38%);
}
.upload-menu button {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  padding: 10px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: #e5ebf7;
  text-align: left;
  font-size: 13px;
}
.upload-menu button:hover {
  background: #202b40;
}
.upload-menu p {
  margin: 6px 8px 5px;
  color: #8f9bb0;
  font-size: 10px;
  line-height: 1.5;
}
.hidden-file-input {
  display: none;
}
.attachment-list {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 2px 2px 12px;
}
.attachment-chip {
  display: flex;
  align-items: center;
  gap: 8px;
  max-width: min(100%, 290px);
  padding: 8px;
  border: 1px solid #30394b;
  border-radius: 11px;
  background: #171d2a;
}
.attachment-file-icon {
  display: grid;
  place-items: center;
  flex: 0 0 34px;
  width: 34px;
  height: 38px;
  border-radius: 8px;
  background: #202d45;
  color: #a8c7ff;
  font-size: 9px;
  font-weight: 750;
  letter-spacing: .3px;
}
.attachment-file-details {
  display: flex;
  flex: 1;
  flex-direction: column;
  min-width: 0;
  gap: 3px;
}
.attachment-file-name {
  overflow: hidden;
  color: #e7edf8;
  font-size: 12px;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.attachment-file-size {
  color: #8e9bb1;
  font-size: 10px;
}
.attachment-remove {
  display: grid;
  place-items: center;
  width: 26px;
  height: 26px;
  flex: 0 0 26px;
  border: 0;
  border-radius: 7px;
  background: transparent;
  color: #aeb9cc;
}
.attachment-remove:hover {
  background: #30394b;
  color: #fff;
}
.attachment-note {
  flex-basis: 100%;
  margin: 0;
  color: #8f9bb0;
  font-size: 11px;
  line-height: 1.5;
}
.send-button svg {
  width: 19px;
  height: 19px;
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.send-spinner {
  animation: personal-ai-spin 1s linear infinite;
}
.send-spinner circle {
  stroke-dasharray: 34 18;
}
@keyframes personal-ai-spin {
  to { transform: rotate(360deg); }
}
@media (max-width: 520px) {
  .upload-menu {
    width: 205px;
  }
  .attachment-chip {
    max-width: 100%;
  }
}
"""

# Write only after all replacements were validated.
app.write_text(source, encoding="utf-8")
css.write_text(styles, encoding="utf-8")
print("SUCCESS: Updated welcome icon, mojibake controls, upload menu, attachment preview, and sidebar scrolling.")
print(f"App backup: {app_backup}")
print(f"CSS backup: {css_backup}")
print("Note: attachments are preview-only; no file content is sent to /api/chat yet.")
