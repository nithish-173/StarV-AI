
import { useState } from 'react'
import './ProfileSettings.css'

export default function Profile() {
    const [name, setName] = useState('')
    const [username, setUsername] = useState('')
    const [dob, setDob] = useState('')
    const [notice, setNotice] = useState('')

    return (
        <section className="settings-page">
            <header className="settings-header">
                <div>
                    <h1>Profile</h1>
                    <p>Manage your Personal-AI account and personal details.</p>
                </div>
            </header>

            {notice && <p className="settings-notice" role="status">{notice}</p>}

            <div className="settings-content profile-page-content">
                <div className="profile-avatar">P</div>
                <h2>Personal details</h2>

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

                <button className="primary-action" onClick={() => setNotice('Profile details saved for this session.')}>
                    Save profile
                </button>

                <h2>Account connection</h2>
                <p>Connect an account after authentication is configured.</p>

                <div className="settings-actions">
                    <button onClick={() => setNotice('Google sign-in requires OAuth configuration.')}>
                        Continue with Google
                    </button>
                    <button onClick={() => setNotice('Apple sign-in requires Apple authentication configuration.')}>
                        Continue with Apple
                    </button>
                </div>

                <div className="settings-row">
                    <div>
                        <strong>Sign out</strong>
                        <p>End your current account session.</p>
                    </div>
                    <button onClick={() => setNotice('No external account is currently connected.')}>
                        Sign out
                    </button>
                </div>

                <p className="profile-security-note">
                    Security verification and connected-account status will become active when the authentication backend is configured.
                </p>
            </div>
        </section>
    )
}
