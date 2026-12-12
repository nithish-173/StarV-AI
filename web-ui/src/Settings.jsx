
import { useEffect, useState } from 'react'
import './ProfileSettings.css'
import Terms from './legal/Terms'
import PrivacyPolicy from './legal/PrivacyPolicy'

const categories = [
    'General',
    'Profile',
    'Parental Control',
    'Security and Login',
    'AI Security & Permissions',
    'Storage',
    'Archived chats',
    'Data Control',
    'Appearance',
    'Legal',
]

export default function Settings() {
    const [category, setCategory] = useState('General')
    const [language, setLanguage] = useState('English')
    const [familyMember, setFamilyMember] = useState('')
    const [familyMembers, setFamilyMembers] = useState([])
    const [pin, setPin] = useState('')
    const [confirmPin, setConfirmPin] = useState('')
    const [theme, setTheme] = useState('Dark')
    const [accent, setAccent] = useState('Blue')
    const [reduceMotion, setReduceMotion] = useState(false)
    const [notice, setNotice] = useState('')
    const [legalPage, setLegalPage] = useState('')

    const [securitySettings, setSecuritySettings] = useState(null)
    const [securityLoading, setSecurityLoading] = useState(false)
    const [securityError, setSecurityError] = useState('')
    const [savingSecuritySetting, setSavingSecuritySetting] = useState('')

    useEffect(() => {
        if (category !== 'AI Security & Permissions') return

        let active = true

        async function loadSecuritySettings() {
            setSecurityLoading(true)
            setSecurityError('')

            try {
                const response = await fetch('/api/security/settings', {
                    credentials: 'same-origin',
                })

                if (!response.ok) {
                    throw new Error(
                        response.status === 401
                            ? 'Please sign in to manage AI security settings.'
                            : 'Could not load AI security settings.'
                    )
                }

                const data = await response.json()

                if (active) {
                    setSecuritySettings(data.settings)
                }
            } catch (error) {
                if (active) {
                    setSecurityError(error.message)
                }
            } finally {
                if (active) setSecurityLoading(false)
            }
        }

        loadSecuritySettings()

        return () => {
            active = false
        }
    }, [category])

    async function updateSecuritySetting(name, enabled) {
        if (savingSecuritySetting) return

        setSavingSecuritySetting(name)
        setSecurityError('')

        try {
            const response = await fetch(
                `/api/security/settings/${encodeURIComponent(name)}`,
                {
                    method: 'PUT',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ enabled }),
                }
            )

            const data = await response.json()

            if (!response.ok) {
                throw new Error(
                    data.detail || 'Could not update this security setting.'
                )
            }

            setSecuritySettings(data.settings)
            setNotice('AI security setting updated successfully.')
        } catch (error) {
            setSecurityError(error.message)
        } finally {
            setSavingSecuritySetting('')
        }
    }

    function addFamilyMember() {
        if (!familyMember.trim()) return
        setFamilyMembers((previous) => [...previous, familyMember.trim()])
        setFamilyMember('')
        setNotice('Added to this session. Sending invitations requires account integration.')
    }

    function exportSettings() {
        const data = { language, theme, accent, reduceMotion }
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
        const url = URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = 'starv-settings.json'
        link.click()
        URL.revokeObjectURL(url)
        setNotice('Settings export started.')
    }

    return (
        <section className="settings-page">
            <header className="settings-header">
                <div>
                    <h1>Settings</h1>
                    <p>Manage your StarV preferences and controls.</p>
                </div>
            </header>

            {notice && <p className="settings-notice" role="status">{notice}</p>}

            <div className="settings-layout">
                <nav className="settings-nav" aria-label="Settings categories">
                    {categories.map((item) => (
                        <button
                            key={item}
                            className={category === item ? 'selected' : ''}
                            onClick={() => setCategory(item)}
                        >
                            {item}
                        </button>
                    ))}
                </nav>

                <div className="settings-content">
                    {category === 'General' && (
                        <>
                            <h2>General</h2>
                            <label>
                                Language
                                <select value={language} onChange={(e) => setLanguage(e.target.value)}>
                                    <option>English</option>
                                    <option>Tamil</option>
                                    <option>Japanese</option>
                                    <option>Hindi</option>
                                </select>
                            </label>
                        </>
                    )}

                    {category === 'Profile' && (
                        <>
                            <h2>Profile details</h2>
                            <p>To edit your name, username, date of birth and account connections, open the separate Profile page using the profile icon in the sidebar.</p>
                        </>
                    )}

                    {category === 'Parental Control' && (
                        <>
                            <h2>Parental Control</h2>
                            <label>
                                Family member name or email
                                <input value={familyMember} onChange={(e) => setFamilyMember(e.target.value)} placeholder="Name or email" />
                            </label>
                            <button className="primary-action" onClick={addFamilyMember}>Add family member</button>
                            {familyMembers.map((member, index) => <p key={`${member}-${index}`}>{member}</p>)}
                            <p>Actual invitations and parental permissions require account services.</p>
                        </>
                    )}

                    {category === 'Security and Login' && (
                        <>
                            <h2>Security and Login</h2>
                            <div className="settings-row">
                                <div><strong>Passkeys and security keys</strong><p>Phishing-resistant authentication.</p></div>
                                <button onClick={() => setNotice('Passkeys require authentication backend configuration.')}>Add</button>
                            </div>
                            <div className="settings-row">
                                <div><strong>Password</strong><p>Manage account login credentials.</p></div>
                                <button onClick={() => setNotice('Password management requires account authentication.')}>Manage</button>
                            </div>
                            <div className="settings-row">
                                <div><strong>Account PIN</strong><p>4–6 digit local security PIN.</p></div>
                                <span>{pin ? 'Entered' : 'Not configured'}</span>
                            </div>
                            <label>PIN<input type="password" inputMode="numeric" maxLength={6} value={pin} onChange={(e) => setPin(e.target.value.replace(/\D/g, ''))} placeholder="4–6 digits" /></label>
                            <label>Confirm PIN<input type="password" inputMode="numeric" maxLength={6} value={confirmPin} onChange={(e) => setConfirmPin(e.target.value.replace(/\D/g, ''))} placeholder="Confirm PIN" /></label>
                            <button className="primary-action" onClick={() => {
                                if (!/^\d{4,6}$/.test(pin) || pin !== confirmPin) {
                                    setNotice('Enter matching PINs with 4–6 digits.')
                                } else {
                                    setNotice('PIN validation passed for this session only; secure enforcement is not yet implemented.')
                                    setPin('')
                                    setConfirmPin('')
                                }
                            }}>Validate PIN</button>
                            <div className="settings-row">
                                <div><strong>Multi-factor authentication</strong><p>Authenticator or verification codes.</p></div>
                                <button onClick={() => setNotice('MFA requires authentication backend configuration.')}>Configure</button>
                            </div>
                        </>
                    )}


                    {category === 'AI Security & Permissions' && (
                        <>
                            <h2>AI Security & Permissions</h2>
                            <p>Control which actions StarV is allowed to perform on this device.</p>

                            {securityLoading && (
                                <p role="status">Loading security settings...</p>
                            )}

                            {securityError && (
                                <p className="settings-notice" role="alert">
                                    {securityError}
                                </p>
                            )}

                            {securitySettings && Object.entries({
                                computer_control: {
                                    title: 'Computer Control',
                                    description: 'Allow StarV to control computer interactions.',
                                },
                                file_access: {
                                    title: 'File Access',
                                    description: 'Allow StarV to access permitted local files.',
                                },
                                code_execution: {
                                    title: 'Code Execution',
                                    description: 'Allow StarV to execute code.',
                                },
                                external_application_access: {
                                    title: 'External Application Access',
                                    description: 'Allow StarV to interact with external applications.',
                                },
                                build_approval_required: {
                                    title: 'Build Approval Required',
                                    description: 'Require approval before project build actions.',
                                },
                            }).map(([key, item]) => (
                                <label className="settings-row settings-switch" key={key}>
                                    <div>
                                        <strong>{item.title}</strong>
                                        <p>{item.description}</p>
                                        <small>
                                            {securitySettings[key] ? 'Enabled' : 'Disabled'}
                                        </small>
                                    </div>
                                    <input
                                        type="checkbox"
                                        checked={securitySettings[key] === true}
                                        disabled={
                                            securityLoading ||
                                            savingSecuritySetting !== '' ||
                                            securitySettings[key] === undefined
                                        }
                                        onChange={(event) =>
                                            updateSecuritySetting(key, event.target.checked)
                                        }
                                        aria-label={`Enable ${item.title}`}
                                    />
                                </label>
                            ))}

                            {savingSecuritySetting && (
                                <p role="status">Saving security setting...</p>
                            )}
                        </>
                    )}

                    {category === 'Storage' && (
                        <>
                            <h2>Storage</h2>
                            <div className="storage-meter"><span /></div>
                            <p>0 GB used of 4 GB available</p>
                            <p>Real usage will be calculated when local file and conversation storage is connected.</p>
                        </>
                    )}

                    {category === 'Archived chats' && (
                        <>
                            <h2>Archived chats</h2>
                            <p>Archived conversations will appear here when archive support is connected.</p>
                        </>
                    )}

                    {category === 'Data Control' && (
                        <>
                            <h2>Data Control</h2>
                            <div className="settings-row">
                                <div><strong>Export settings</strong><p>Download the current settings.</p></div>
                                <button onClick={exportSettings}>Export</button>
                            </div>
                            <div className="settings-row">
                                <div><strong>Archive all chats</strong><p>Archive management is not connected yet.</p></div>
                                <button onClick={() => setNotice('Chat archiving is not connected yet.')}>Archive</button>
                            </div>
                            <div className="settings-row">
                                <div><strong>Delete all chats</strong><p>Deletion is not enabled from this prototype.</p></div>
                                <button className="danger-action" onClick={() => setNotice('No chats were deleted.')}>Delete all</button>
                            </div>
                        </>
                    )}

                    {category === 'Legal' && (
                        <>
                            {!legalPage ? (
                                <>
                                    <h2>Legal</h2>
                                    <p>Review StarV's terms and privacy information.</p>
                                    <div className="settings-row">
                                        <div>
                                            <strong>Terms &amp; Conditions</strong>
                                            <p>Rules and conditions for using StarV.</p>
                                        </div>
                                        <button onClick={() => setLegalPage('terms')}>View terms</button>
                                    </div>
                                    <div className="settings-row">
                                        <div>
                                            <strong>Privacy Policy</strong>
                                            <p>How information may be processed and handled.</p>
                                        </div>
                                        <button onClick={() => setLegalPage('privacy')}>View policy</button>
                                    </div>
                                    <p>These documents are drafts and should be reviewed before public release.</p>
                                </>
                            ) : (
                                <>
                                    <button onClick={() => setLegalPage('')}>? Back to Legal</button>
                                    {legalPage === 'terms' ? <Terms /> : <PrivacyPolicy />}
                                </>
                            )}
                        </>
                    )}

                    {category === 'Appearance' && (
                        <>
                            <h2>Appearance</h2>
                            <label>
                                Mode
                                <select value={theme} onChange={(e) => setTheme(e.target.value)}>
                                    <option>System</option>
                                    <option>Light</option>
                                    <option>Dark</option>
                                </select>
                            </label>
                            <label>
                                Accent
                                <select value={accent} onChange={(e) => setAccent(e.target.value)}>
                                    <option>Blue</option>
                                    <option>Purple</option>
                                    <option>Cyan</option>
                                    <option>Gold</option>
                                </select>
                            </label>
                            <label>Background<input type="color" defaultValue="#050711" /></label>
                            <label>Foreground<input type="color" defaultValue="#EAF2FF" /></label>
                            <label className="settings-switch">
                                <span>Reduce motion</span>
                                <input type="checkbox" checked={reduceMotion} onChange={(e) => setReduceMotion(e.target.checked)} />
                            </label>
                            <p>Appearance preferences currently apply to this page session only.</p>
                        </>
                    )}
                </div>
            </div>
        </section>
    )
}

