
import { useState } from 'react'
import './ProfileSettings.css'

const categories = [
    'General',
    'Profile',
    'Parental Control',
    'Security and Login',
    'Storage',
    'Archived chats',
    'Data Control',
    'Appearance',
]

export default function ProfileSettings({ initialPage = 'Profile', onBack }) {
    const [page, setPage] = useState(initialPage)
    const [name, setName] = useState('')
    const [username, setUsername] = useState('')
    const [dob, setDob] = useState('')
    const [language, setLanguage] = useState('English')
    const [pinEnabled, setPinEnabled] = useState(false)
    const [pin, setPin] = useState('')
    const [confirmPin, setConfirmPin] = useState('')
    const [familyMember, setFamilyMember] = useState('')
    const [familyMembers, setFamilyMembers] = useState([])
    const [theme, setTheme] = useState('Dark')
    const [accent, setAccent] = useState('Blue')
    const [reduceMotion, setReduceMotion] = useState(false)
    const [notice, setNotice] = useState('')

    function notify(message) {
        setNotice(message)
    }

    function savePin() {
        if (!/^\d{4,6}$/.test(pin) || pin !== confirmPin) {
            notify('Enter a matching PIN containing 4–6 digits.')
            return
        }
        setPinEnabled(true)
        setPin('')
        setConfirmPin('')
        notify('PIN setup is ready for local security integration.')
    }

    function addFamilyMember() {
        const value = familyMember.trim()
        if (!value) return
        setFamilyMembers((previous) => [...previous, value])
        setFamilyMember('')
        notify('Family member added to this session.')
    }

    function exportData() {
        const data = {
            profile: { name, username, dateOfBirth: dob },
            settings: { language, theme, accent, reduceMotion },
        }
        const blob = new Blob([JSON.stringify(data, null, 2)], {
            type: 'application/json',
        })
        const url = URL.createObjectURL(blob)
        const anchor = document.createElement('a')
        anchor.href = url
        anchor.download = 'starv-data.json'
        anchor.click()
        URL.revokeObjectURL(url)
        notify('Profile and settings export started.')
    }

    return (
        <section className="settings-page">
            <header className="settings-header">
                <button className="settings-back" onClick={onBack}>← Back to chat</button>
                <div>
                    <h1>{page === 'Profile' ? 'Your Profile' : 'Settings'}</h1>
                    <p>Manage your StarV account and preferences.</p>
                </div>
            </header>

            {notice && <p className="settings-notice" role="status">{notice}</p>}

            <div className="settings-layout">
                <nav className="settings-nav" aria-label="Settings categories">
                    <button
                        className={page === 'Profile' ? 'selected' : ''}
                        onClick={() => setPage('Profile')}
                    >
                        Profile
                    </button>
                    {categories.map((category) => (
                        <button
                            key={category}
                            className={page === category ? 'selected' : ''}
                            onClick={() => setPage(category)}
                        >
                            {category}
                        </button>
                    ))}
                </nav>

                <div className="settings-content">
                    {page === 'Profile' && (
                        <>
                            <h2>Profile details</h2>
                            <div className="profile-avatar">P</div>
                            <label>
                                Name
                                <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Your name" />
                            </label>
                            <label>
                                Username
                                <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="@username" />
                            </label>
                            <label>
                                Date of birth
                                <input type="date" value={dob} onChange={(e) => setDob(e.target.value)} />
                            </label>
                            <button className="primary-action" onClick={() => notify('Profile details saved for this session.')}>
                                Save profile
                            </button>
                            <h2>Connect an account</h2>
                            <p>Real sign-in requires provider OAuth configuration.</p>
                            <div className="settings-actions">
                                <button onClick={() => notify('Google OAuth is not configured yet.')}>Continue with Google</button>
                                <button onClick={() => notify('Apple Sign in is not configured yet.')}>Continue with Apple</button>
                                <button onClick={() => notify('No external account is connected.')}>Sign out</button>
                            </div>
                        </>
                    )}

                    {page === 'General' && (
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
                            <p>Language preference is currently stored in this page session.</p>
                        </>
                    )}

                    {page === 'Parental Control' && (
                        <>
                            <h2>Parental Control</h2>
                            <p>Add a family member to prepare family controls.</p>
                            <label>
                                Family member name or email
                                <input value={familyMember} onChange={(e) => setFamilyMember(e.target.value)} placeholder="Name or email" />
                            </label>
                            <button className="primary-action" onClick={addFamilyMember}>Add family member</button>
                            {familyMembers.map((member, index) => <p key={`${member}-${index}`}>{member}</p>)}
                            <p>Actual family invitations and permissions require account services.</p>
                        </>
                    )}

                    {page === 'Security and Login' && (
                        <>
                            <h2>Security and Login</h2>
                            <div className="settings-row">
                                <div><strong>Account PIN</strong><p>Prepare a 4–6 digit PIN.</p></div>
                                <span>{pinEnabled ? 'Configured in this session' : 'Not configured'}</span>
                            </div>
                            <label>New PIN<input inputMode="numeric" type="password" maxLength={6} value={pin} onChange={(e) => setPin(e.target.value.replace(/\D/g, ''))} placeholder="4–6 digits" /></label>
                            <label>Confirm PIN<input inputMode="numeric" type="password" maxLength={6} value={confirmPin} onChange={(e) => setConfirmPin(e.target.value.replace(/\D/g, ''))} placeholder="Confirm PIN" /></label>
                            <button className="primary-action" onClick={savePin}>Set PIN</button>
                            <div className="settings-row"><div><strong>Passkeys and security keys</strong><p>Phishing-resistant sign-in.</p></div><button onClick={() => notify('Passkeys require backend authentication setup.')}>Add</button></div>
                            <div className="settings-row"><div><strong>Multi-factor authentication</strong><p>Authenticator and verification codes.</p></div><button onClick={() => notify('MFA requires backend authentication setup.')}>Configure</button></div>
                            <p>Note: this prototype does not store or enforce a secure authentication PIN.</p>
                        </>
                    )}

                    {page === 'Storage' && (
                        <>
                            <h2>Storage</h2>
                            <div className="storage-meter"><span /></div>
                            <p>0 GB used of 4 GB available</p>
                            <p>Storage usage will be connected to actual local files and conversation data later.</p>
                        </>
                    )}

                    {page === 'Archived chats' && (
                        <>
                            <h2>Archived chats</h2>
                            <p>Archived conversations will appear here after archive support is connected.</p>
                        </>
                    )}

                    {page === 'Data Control' && (
                        <>
                            <h2>Data Control</h2>
                            <div className="settings-row"><div><strong>Export data</strong><p>Download this profile's current settings.</p></div><button onClick={exportData}>Export</button></div>
                            <div className="settings-row"><div><strong>Archived chats</strong><p>Manage archived conversations.</p></div><button onClick={() => setPage('Archived chats')}>Manage</button></div>
                            <div className="settings-row"><div><strong>Delete all chats</strong><p>This prototype does not delete your chats from this screen.</p></div><button className="danger-action" onClick={() => notify('Chat deletion is not connected to this page.')}>Delete all</button></div>
                            <p>Data controls will be connected to conversation storage with confirmation safeguards.</p>
                        </>
                    )}

                    {page === 'Appearance' && (
                        <>
                            <h2>Appearance</h2>
                            <label>
                                Mode
                                <select value={theme} onChange={(e) => setTheme(e.target.value)}>
                                    <option>Dark</option>
                                    <option>Light</option>
                                    <option>System</option>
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
                            <label>
                                Background
                                <input type="color" defaultValue="#050711" />
                            </label>
                            <label>
                                Foreground
                                <input type="color" defaultValue="#EAF2FF" />
                            </label>
                            <label className="settings-switch">
                                <span>Reduce motion</span>
                                <input type="checkbox" checked={reduceMotion} onChange={(e) => setReduceMotion(e.target.checked)} />
                            </label>
                            <p>Theme and accent selections are currently a prototype and are not applied globally yet.</p>
                        </>
                    )}
                </div>
            </div>
        </section>
    )
}
